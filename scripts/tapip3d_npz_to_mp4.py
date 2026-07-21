#!/usr/bin/env python3
"""Render TAPIP3D RGB and depth arrays side by side as an MP4."""

import argparse
from pathlib import Path

import cv2
import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("npz", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--fps", type=float, default=15.0)
    parser.add_argument("--min-depth", type=float, default=None)
    parser.add_argument("--max-depth", type=float, default=None)
    args = parser.parse_args()

    data = np.load(args.npz)
    video = data["video"]
    depths = data["depths"]
    if video.shape[:3] != depths.shape or video.shape[-1] != 3:
        raise ValueError(
            f"Incompatible video/depth shapes: {video.shape}, {depths.shape}"
        )

    sampled = np.asarray(depths[:, ::8, ::8])
    sampled = sampled[np.isfinite(sampled) & (sampled > 0.0)]
    if sampled.size == 0:
        raise ValueError("The NPZ contains no valid depth values")
    min_depth = (
        args.min_depth
        if args.min_depth is not None
        else float(np.percentile(sampled, 2.0))
    )
    max_depth = (
        args.max_depth
        if args.max_depth is not None
        else float(np.percentile(sampled, 98.0))
    )
    if max_depth <= min_depth:
        raise ValueError("--max-depth must be greater than --min-depth")
    print(f"Depth color range: {min_depth:.3f} to {max_depth:.3f} m")

    frames, height, width = depths.shape
    args.output.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(args.output),
        cv2.VideoWriter_fourcc(*"mp4v"),
        args.fps,
        (2 * width, height),
    )
    if not writer.isOpened():
        raise RuntimeError(f"Could not open MP4 writer: {args.output}")

    try:
        for index in range(frames):
            rgb_bgr = cv2.cvtColor(video[index], cv2.COLOR_RGB2BGR)
            valid = np.isfinite(depths[index]) & (depths[index] > 0.0)
            normalized = np.clip(
                (depths[index] - min_depth) / (max_depth - min_depth),
                0.0,
                1.0,
            )
            depth_u8 = np.asarray(normalized * 255.0, dtype=np.uint8)
            depth_bgr = cv2.applyColorMap(depth_u8, cv2.COLORMAP_TURBO)
            depth_bgr[~valid] = 0
            writer.write(np.concatenate((rgb_bgr, depth_bgr), axis=1))
    finally:
        writer.release()

    print(f"Saved {frames} frames to {args.output}")


if __name__ == "__main__":
    main()
