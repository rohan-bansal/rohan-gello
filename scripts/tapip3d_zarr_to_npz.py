#!/usr/bin/env python3
"""Export in-place GELLO TAPIP3D results to TAPIP3D's result NPZ format."""

from __future__ import annotations

import argparse
import os
import tempfile
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import zarr


GROUP_PATH = "processed/tapip3d"
REQUIRED_KEYS = (
    "video",
    "clean_depth",
    "intrinsics",
    "extrinsics",
    "tracks_3d",
    "track_visibilities",
)


def _copy_array(source: Any, destination: Path, dtype: np.dtype) -> None:
    output = np.lib.format.open_memmap(
        destination,
        mode="w+",
        dtype=dtype,
        shape=source.shape,
    )
    for start in range(0, source.shape[0], 8):
        stop = min(start + 8, source.shape[0])
        output[start:stop] = source[start:stop]
    output.flush()
    del output


def convert(zarr_path: Path, output_path: Path) -> None:
    root = zarr.open_group(str(zarr_path), mode="r")
    if GROUP_PATH not in root:
        raise KeyError(f"{zarr_path} has no {GROUP_PATH} group")
    group = root[GROUP_PATH]
    missing = [key for key in REQUIRED_KEYS if key not in group]
    if missing:
        raise KeyError(f"Missing TAPIP3D arrays: {', '.join(missing)}")
    if not group.attrs.get("tapip_complete", False):
        raise RuntimeError("The TAPIP3D stage is not marked complete")

    video = group["video"]
    if video.ndim != 4 or video.shape[-1] != 3:
        raise ValueError(f"Expected THWC video, got {video.shape}")
    frame_count, height, width, _ = video.shape
    if group["clean_depth"].shape != (frame_count, height, width):
        raise ValueError("clean_depth is not aligned with video")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    partial = output_path.with_name(output_path.name + ".partial")
    partial.unlink(missing_ok=True)
    try:
        with tempfile.TemporaryDirectory(
            dir=output_path.parent,
            prefix="tapip3d_npz_",
        ) as temporary:
            work = Path(temporary)
            video_output = np.lib.format.open_memmap(
                work / "video.npy",
                mode="w+",
                dtype=np.float32,
                shape=(frame_count, 3, height, width),
            )
            for start in range(0, frame_count, 8):
                stop = min(start + 8, frame_count)
                frames = np.asarray(video[start:stop], dtype=np.float32)
                video_output[start:stop] = frames.transpose(0, 3, 1, 2) / 255.0
                print(f"Video {stop}/{frame_count}", end="\r", flush=True)
            video_output.flush()
            del video_output
            print(f"Video {frame_count}/{frame_count}")

            exports = {
                "depths": (group["clean_depth"], np.dtype(np.float32)),
                "intrinsics": (group["intrinsics"], np.dtype(np.float32)),
                "extrinsics": (group["extrinsics"], np.dtype(np.float32)),
                "coords": (group["tracks_3d"], np.dtype(np.float32)),
                "visibs": (group["track_visibilities"], np.dtype(np.bool_)),
            }
            for name, (source, dtype) in exports.items():
                print(f"Copying {name}...")
                _copy_array(source, work / f"{name}.npy", dtype)

            with zipfile.ZipFile(
                partial,
                mode="w",
                compression=zipfile.ZIP_STORED,
                allowZip64=True,
            ) as archive:
                for name in ("video", *exports):
                    archive.write(work / f"{name}.npy", arcname=f"{name}.npy")
        os.replace(partial, output_path)
    except BaseException:
        partial.unlink(missing_ok=True)
        raise

    size_gib = output_path.stat().st_size / (1024**3)
    print(f"Saved {output_path} ({size_gib:.2f} GiB)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("zarr", type=Path, help="Recorded GELLO .zarr episode")
    parser.add_argument("output", type=Path, nargs="?", help="Output .result.npz")
    args = parser.parse_args()

    zarr_path = args.zarr.expanduser().resolve()
    if not zarr_path.is_dir():
        parser.error(f"Zarr episode not found: {zarr_path}")
    output = (
        args.output.expanduser().resolve()
        if args.output is not None
        else zarr_path.with_suffix(".tapip3d.result.npz")
    )
    if output.suffix != ".npz":
        output = Path(f"{output}.npz")
    convert(zarr_path, output)


if __name__ == "__main__":
    main()
