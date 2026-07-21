#!/usr/bin/env python3
"""Replace an existing TAPIP3D NPZ's queries with N seeds per SAM instance."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np


def sample_queries(
    path: Path,
    count: int,
    dense_instances: set[int],
    dense_count: int,
    dense_bottom_fraction: float,
) -> np.ndarray:
    with np.load(path, allow_pickle=False) as data:
        required = {
            "depths",
            "intrinsics",
            "extrinsics",
            "sam3_instance_labels",
        }
        missing = required.difference(data.files)
        if missing:
            raise ValueError(f"NPZ is missing: {', '.join(sorted(missing))}")
        depths = data["depths"]
        intrinsics = data["intrinsics"]
        extrinsics = data["extrinsics"]
        labels = data["sam3_instance_labels"]

    if labels.shape != depths.shape:
        raise ValueError("SAM3 labels and depths are not aligned")
    instance_ids = np.unique(labels)
    instance_ids = instance_ids[instance_ids != 0]
    if not len(instance_ids):
        raise ValueError("NPZ contains no SAM3 instances")
    missing_dense = dense_instances.difference(int(x) for x in instance_ids)
    if missing_dense:
        raise ValueError(
            "Dense SAM3 instance IDs are absent: "
            + ", ".join(str(x) for x in sorted(missing_dense))
        )

    rng = np.random.default_rng(0)
    kernel = np.ones((5, 5), dtype=np.uint8)
    queries = []
    for instance_id in instance_ids:
        instance_id = int(instance_id)
        is_dense = instance_id in dense_instances
        instance_count = dense_count if is_dense else count
        for frame_index in range(len(depths)):
            depth = depths[frame_index]
            valid = (
                (labels[frame_index] == instance_id)
                & np.isfinite(depth)
                & (depth > 0.0)
            )
            interior = cv2.erode(valid.astype(np.uint8), kernel).astype(bool)
            candidate_mask = interior if interior.any() else valid
            if is_dense and valid.any():
                rows = np.flatnonzero(valid.any(axis=1))
                cutoff = int(
                    np.floor(
                        rows[0]
                        + (1.0 - dense_bottom_fraction)
                        * (rows[-1] - rows[0] + 1)
                    )
                )
                bottom = np.zeros_like(valid)
                bottom[cutoff:] = True
                focused_interior = interior & bottom
                focused_valid = valid & bottom
                candidate_mask = (
                    focused_interior
                    if focused_interior.sum() >= instance_count
                    else focused_valid
                )
            candidates = np.flatnonzero(candidate_mask)
            if not candidates.size:
                continue

            selected = rng.choice(
                candidates,
                size=instance_count,
                replace=candidates.size < instance_count,
            )
            v, u = np.unravel_index(selected, valid.shape)
            pixels = np.stack((u, v, np.ones_like(u)), axis=1).astype(np.float32)
            rays = (np.linalg.inv(intrinsics[frame_index]) @ pixels.T).T
            camera_xyz = rays * depth[v, u, None]
            camera_h = np.concatenate(
                (
                    camera_xyz,
                    np.ones((instance_count, 1), dtype=np.float32),
                ),
                axis=1,
            )
            world_xyz = (
                np.linalg.inv(extrinsics[frame_index]) @ camera_h.T
            ).T[:, :3]
            times = np.full((instance_count, 1), frame_index, dtype=np.float32)
            queries.append(
                np.concatenate((times, world_xyz), axis=1).astype(np.float32)
            )
            print(
                f"Instance {instance_id}: {instance_count} queries at frame "
                f"{frame_index}"
                + (
                    f" (bottom {dense_bottom_fraction:.0%} of mask)"
                    if is_dense
                    else ""
                )
            )
            break
        else:
            raise ValueError(
                f"Instance {int(instance_id)} has no pixels with valid depth"
            )
    return np.concatenate(queries, axis=0)


def replace_queries(source: Path, output: Path, queries: np.ndarray) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="tapip_queries_") as directory:
        query_path = Path(directory) / "query_points.npy"
        np.save(query_path, queries)
        with tempfile.NamedTemporaryFile(
            dir=output.parent, suffix=".npz", delete=False
        ) as stream:
            temporary = Path(stream.name)
        try:
            shutil.copyfile(source, temporary)
            subprocess.run(
                ["zip", "-q", "-d", str(temporary), "query_points.npy"],
                check=True,
            )
            subprocess.run(
                ["zip", "-q", "-j", str(temporary), str(query_path)],
                check=True,
            )
            os.replace(temporary, output)
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("npz", type=Path)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--queries-per-instance", type=int, default=4)
    parser.add_argument(
        "--dense-instance",
        type=int,
        action="append",
        default=[],
        help="SAM3 label ID to sample more densely; repeat if needed",
    )
    parser.add_argument("--dense-queries-per-instance", type=int, default=16)
    parser.add_argument("--dense-bottom-fraction", type=float, default=0.5)
    args = parser.parse_args()
    if args.queries_per_instance <= 0:
        parser.error("--queries-per-instance must be positive")
    if args.dense_queries_per_instance <= 0:
        parser.error("--dense-queries-per-instance must be positive")
    if not 0.0 < args.dense_bottom_fraction <= 1.0:
        parser.error("--dense-bottom-fraction must be in (0, 1]")
    if any(instance <= 0 for instance in args.dense_instance):
        parser.error("--dense-instance must be a positive SAM3 label ID")

    source = args.npz.expanduser().resolve()
    if not source.is_file():
        parser.error(f"NPZ not found: {source}")
    output = (
        args.output.expanduser().resolve()
        if args.output is not None
        else source
    )
    queries = sample_queries(
        source,
        args.queries_per_instance,
        set(args.dense_instance),
        args.dense_queries_per_instance,
        args.dense_bottom_fraction,
    )
    replace_queries(source, output, queries)
    print(f"Saved {len(queries)} total queries to {output}")


if __name__ == "__main__":
    main()
