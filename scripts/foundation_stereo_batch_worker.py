#!/usr/bin/env python3
"""Persistent FoundationStereo worker used by batch_zarr_to_tapip3d.py."""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path

import numpy as np


SENTINEL = "__GELLO_BATCH__ "


def emit(status: str, **values: object) -> None:
    print(SENTINEL + json.dumps({"status": status, **values}), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("foundation_dir", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--valid-iters", type=int, default=32)
    args = parser.parse_args()

    sys.path.insert(0, str(args.foundation_dir))
    import torch
    from omegaconf import OmegaConf

    from core.foundation_stereo import FoundationStereo
    from core.utils.utils import InputPadder

    if not torch.cuda.is_available():
        raise RuntimeError("FoundationStereo requires a CUDA GPU")
    config = OmegaConf.load(str(args.checkpoint.parent / "cfg.yaml"))
    if "vit_size" not in config:
        config["vit_size"] = "vitl"
    config["valid_iters"] = args.valid_iters
    torch.manual_seed(0)
    torch.autograd.set_grad_enabled(False)
    model = FoundationStereo(config)
    checkpoint = torch.load(args.checkpoint)
    model.load_state_dict(checkpoint["model"])
    model.cuda().eval()
    emit("ready")

    for line in sys.stdin:
        if not line.strip():
            continue
        job = json.loads(line)
        job_id = str(job["id"])
        try:
            work_dir = Path(job["work_dir"])
            fx = float(job["fx"])
            baseline = float(job["baseline"])
            z_far = float(job["z_far"])
            left_files = sorted(work_dir.glob("*_left.npy"))
            if not left_files:
                raise ValueError(f"No stereo frames in {work_dir}")

            for index, left_file in enumerate(left_files):
                prefix = left_file.name.removesuffix("_left.npy")
                right_file = work_dir / f"{prefix}_right.npy"
                left = np.load(left_file)
                right = np.load(right_file)
                if left.shape != right.shape or left.ndim != 2:
                    raise ValueError(
                        f"Invalid stereo pair {left_file}, {right_file}"
                    )
                height, width = left.shape
                left_rgb = np.repeat(left[:, :, None], 3, axis=2)
                right_rgb = np.repeat(right[:, :, None], 3, axis=2)
                image0 = (
                    torch.as_tensor(left_rgb)
                    .cuda()
                    .float()[None]
                    .permute(0, 3, 1, 2)
                )
                image1 = (
                    torch.as_tensor(right_rgb)
                    .cuda()
                    .float()[None]
                    .permute(0, 3, 1, 2)
                )
                padder = InputPadder(
                    image0.shape, divis_by=32, force_square=False
                )
                image0, image1 = padder.pad(image0, image1)
                with torch.inference_mode(), torch.cuda.amp.autocast(True):
                    disparity = model.forward(
                        image0,
                        image1,
                        iters=args.valid_iters,
                        test_mode=True,
                    )
                disparity = padder.unpad(disparity.float())
                disparity = disparity.cpu().numpy().reshape(height, width)
                _, xx = np.meshgrid(
                    np.arange(height), np.arange(width), indexing="ij"
                )
                disparity[xx - disparity < 0] = np.inf
                depth = (fx * baseline / disparity).astype(np.float32)
                depth[
                    ~np.isfinite(depth) | (depth <= 0.0) | (depth > z_far)
                ] = 0.0
                np.save(work_dir / f"{prefix}_depth.npy", depth)
                if (index + 1) % 25 == 0 or index + 1 == len(left_files):
                    print(
                        f"[{job_id}] FoundationStereo "
                        f"{index + 1}/{len(left_files)}",
                        flush=True,
                    )
            emit("done", id=job_id, frames=len(left_files))
        except Exception as error:
            traceback.print_exc()
            emit("error", id=job_id, message=str(error))


if __name__ == "__main__":
    main()
