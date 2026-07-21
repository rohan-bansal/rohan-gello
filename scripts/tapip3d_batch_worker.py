#!/usr/bin/env python3
"""Persistent TAPIP3D inference worker for the batch conversion pipeline.

The model is loaded once. Jobs are newline-delimited JSON objects on stdin:

    {"id": "demo-name", "work_dir": "/absolute/path/to/work"}

Each work directory must contain ``video.npy``, ``clean_depth.npy``,
``intrinsics.npy``, ``extrinsics.npy``, and ``query_points.npy``. Results are
written to ``tracks_3d.npy`` and ``track_visibilities.npy`` in that directory.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import gc
import json
import os
from pathlib import Path
import sys
import traceback
from typing import Any

import cv2
import numpy as np
import torch


SENTINEL = "__GELLO_BATCH__ "


def _emit(status: str, **payload: Any) -> None:
    message = {"status": status, "event": status, **payload}
    print(SENTINEL + json.dumps(message, separators=(",", ":")), flush=True)


def _load_array(work_dir: Path, name: str) -> np.ndarray:
    path = work_dir / name
    if not path.is_file():
        raise FileNotFoundError(f"Missing worker input: {path}")
    return np.load(path, allow_pickle=False)


def _validate_inputs(
    video: np.ndarray,
    depths: np.ndarray,
    intrinsics: np.ndarray,
    extrinsics: np.ndarray,
    query_points: np.ndarray,
) -> None:
    if video.ndim != 4 or video.shape[-1] != 3 or video.dtype != np.uint8:
        raise ValueError(
            f"video.npy must be uint8 (T,H,W,3), got {video.shape} {video.dtype}"
        )
    frame_count, height, width, _ = video.shape
    if frame_count == 0 or height < 2 or width < 2:
        raise ValueError(f"video.npy has an invalid shape: {video.shape}")
    if depths.shape != (frame_count, height, width):
        raise ValueError(
            "clean_depth.npy must match the video frame count and resolution; "
            f"got {depths.shape}, expected {(frame_count, height, width)}"
        )
    if intrinsics.shape != (frame_count, 3, 3):
        raise ValueError(
            f"intrinsics.npy must have shape {(frame_count, 3, 3)}, "
            f"got {intrinsics.shape}"
        )
    if extrinsics.shape != (frame_count, 4, 4):
        raise ValueError(
            f"extrinsics.npy must have shape {(frame_count, 4, 4)}, "
            f"got {extrinsics.shape}"
        )
    if query_points.ndim != 2 or query_points.shape[1] != 4 or len(query_points) == 0:
        raise ValueError(
            "query_points.npy must be a non-empty (N,4) array of "
            "[frame, world_x, world_y, world_z]"
        )
    if not all(
        np.all(np.isfinite(array))
        for array in (depths, intrinsics, extrinsics, query_points)
    ):
        raise ValueError("Worker inputs contain non-finite values")
    query_times = query_points[:, 0]
    if not np.allclose(query_times, np.round(query_times)):
        raise ValueError("Query frame indices must be integers")
    if np.any(query_times < 0) or np.any(query_times >= frame_count):
        raise ValueError("Query frame indices are outside the video")
    if not np.any(depths > 0):
        raise ValueError("clean_depth.npy contains no valid positive depth")


def _atomic_save(path: Path, array: np.ndarray) -> None:
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as file:
        np.save(file, array, allow_pickle=False)
    os.replace(temporary, path)


def _prepare_inputs(
    *,
    work_dir: Path,
    inference_res: tuple[int, int],
    device: torch.device,
    resize_depth_bilinear: Any,
    filter_one_depth: Any,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    video = _load_array(work_dir, "video.npy")
    depths = _load_array(work_dir, "clean_depth.npy")
    intrinsics = _load_array(work_dir, "intrinsics.npy")
    extrinsics = _load_array(work_dir, "extrinsics.npy")
    query_points = _load_array(work_dir, "query_points.npy")
    _validate_inputs(video, depths, intrinsics, extrinsics, query_points)

    # Match TAPIP3D inference.py exactly: scale K with aligned-corner ratios,
    # bilinearly resize RGB/depth, then suppress depth/normal discontinuities.
    original_height, original_width = depths.shape[1:3]
    target_height, target_width = inference_res
    intrinsics = np.asarray(intrinsics, dtype=np.float32).copy()
    intrinsics[:, 0, :] *= (target_width - 1) / (original_width - 1)
    intrinsics[:, 1, :] *= (target_height - 1) / (original_height - 1)

    thread_count = min(8, len(video))
    with ThreadPoolExecutor(max_workers=thread_count) as executor:
        video_futures = [
            executor.submit(
                cv2.resize,
                frame,
                (target_width, target_height),
                interpolation=cv2.INTER_LINEAR,
            )
            for frame in video
        ]
        depth_futures = [
            executor.submit(
                resize_depth_bilinear, depth, (target_width, target_height)
            )
            for depth in depths
        ]
        video = np.stack([future.result() for future in video_futures])
        depths = np.stack([future.result() for future in depth_futures])

        filter_futures = [
            executor.submit(filter_one_depth, depth, 0.08, 15, intrinsic)
            for depth, intrinsic in zip(depths, intrinsics)
        ]
        depths = np.stack([future.result() for future in filter_futures])

    video_tensor = (
        torch.from_numpy(video).permute(0, 3, 1, 2).float().div_(255.0).to(device)
    )
    depth_tensor = torch.from_numpy(np.asarray(depths)).float().to(device)
    intrinsic_tensor = torch.from_numpy(intrinsics).float().to(device)
    extrinsic_tensor = torch.from_numpy(
        np.asarray(extrinsics, dtype=np.float32)
    ).float().to(device)
    query_tensor = torch.from_numpy(
        np.asarray(query_points, dtype=np.float32)
    ).float().to(device)
    return (
        video_tensor,
        depth_tensor,
        intrinsic_tensor,
        extrinsic_tensor,
        query_tensor,
    )


def _run_job(
    *,
    work_dir: Path,
    model: torch.nn.Module,
    inference_res: tuple[int, int],
    device: torch.device,
    num_iters: int,
    vis_threshold: float,
    tapip_inference: Any,
    resize_depth_bilinear: Any,
    filter_one_depth: Any,
) -> tuple[Path, Path]:
    if not work_dir.is_dir():
        raise NotADirectoryError(f"Job work_dir does not exist: {work_dir}")

    video, depths, intrinsics, extrinsics, query_points = _prepare_inputs(
        work_dir=work_dir,
        inference_res=inference_res,
        device=device,
        resize_depth_bilinear=resize_depth_bilinear,
        filter_one_depth=filter_one_depth,
    )

    model.set_image_size(inference_res)
    autocast = (
        torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        if device.type == "cuda"
        else torch.autocast(device_type="cpu", enabled=False)
    )
    with autocast:
        coords, visibilities = tapip_inference(
            model=model,
            video=video,
            depths=depths,
            intrinsics=intrinsics,
            extrinsics=extrinsics,
            query_point=query_points,
            num_iters=num_iters,
            grid_size=0,
            vis_threshold=vis_threshold,
        )

    tracks_path = work_dir / "tracks_3d.npy"
    visibilities_path = work_dir / "track_visibilities.npy"
    _atomic_save(
        tracks_path,
        coords.detach().cpu().numpy().astype(np.float32, copy=False),
    )
    _atomic_save(
        visibilities_path,
        visibilities.detach().cpu().numpy().astype(np.bool_, copy=False),
    )
    return tracks_path, visibilities_path


def _cleanup_cuda(device: torch.device) -> None:
    gc.collect()
    if device.type == "cuda":
        # An OOM can leave synchronization reporting the original asynchronous
        # failure. Cleanup must never terminate the persistent worker.
        try:
            torch.cuda.synchronize(device)
        except Exception:
            pass
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tapip_dir", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--resolution-factor", type=float, default=1.0)
    parser.add_argument("--num-iters", type=int, default=6)
    parser.add_argument("--vis-threshold", type=float, default=0.9)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    tapip_dir = args.tapip_dir.expanduser().resolve()
    checkpoint = args.checkpoint.expanduser().resolve()
    if not tapip_dir.is_dir():
        raise NotADirectoryError(f"TAPIP3D directory does not exist: {tapip_dir}")
    if not checkpoint.is_file():
        raise FileNotFoundError(f"TAPIP3D checkpoint does not exist: {checkpoint}")
    if args.resolution_factor <= 0:
        raise ValueError("--resolution-factor must be positive")
    if args.num_iters <= 0:
        raise ValueError("--num-iters must be positive")

    sys.path.insert(0, str(tapip_dir))
    from datasets.data_ops import _filter_one_depth
    from utils.inference_utils import (
        inference as tapip_inference,
        load_model,
        resize_depth_bilinear,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(str(checkpoint)).to(device)
    inference_res = (
        int(model.image_size[0] * np.sqrt(args.resolution_factor)),
        int(model.image_size[1] * np.sqrt(args.resolution_factor)),
    )
    model.set_image_size(inference_res)
    _emit(
        "ready",
        device=str(device),
        inference_resolution=list(inference_res),
    )

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        job_id: Any = None
        try:
            job = json.loads(line)
            if not isinstance(job, dict):
                raise ValueError("Each worker job must be a JSON object")
            job_id = job.get("id")
            if "work_dir" not in job:
                raise ValueError("Worker job is missing work_dir")
            work_dir = Path(job["work_dir"]).expanduser().resolve()
            tracks_path, visibilities_path = _run_job(
                work_dir=work_dir,
                model=model,
                inference_res=inference_res,
                device=device,
                num_iters=args.num_iters,
                vis_threshold=args.vis_threshold,
                tapip_inference=tapip_inference,
                resize_depth_bilinear=resize_depth_bilinear,
                filter_one_depth=_filter_one_depth,
            )
            _emit(
                "done",
                id=job_id,
                tracks_3d=str(tracks_path),
                track_visibilities=str(visibilities_path),
            )
        except Exception as error:
            traceback.print_exc(file=sys.stderr)
            _emit(
                "error",
                id=job_id,
                error=f"{type(error).__name__}: {error}",
            )
        finally:
            _cleanup_cuda(device)


if __name__ == "__main__":
    main()
