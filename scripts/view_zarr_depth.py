#!/usr/bin/env python3
"""Visualize a depth frame from a GELLO multimodal Zarr episode."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from gello.data_utils.zarr_episode_reader import (
    CameraIntrinsics,
    GelloZarrEpisode,
    depth_to_points,
)


def _cli_intrinsics(args: argparse.Namespace) -> CameraIntrinsics | None:
    values = (args.fx, args.fy, args.cx, args.cy)
    if all(value is None for value in values):
        return None
    if any(value is None for value in values):
        raise ValueError("Pass all of --fx, --fy, --cx, and --cy, or none of them")
    matrix = np.asarray(
        [[args.fx, 0.0, args.cx], [0.0, args.fy, args.cy], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    return CameraIntrinsics(matrix=matrix, source_stream="CLI")


def visualize_depth(args: argparse.Namespace) -> None:
    episode = GelloZarrEpisode(args.input)
    intrinsics = _cli_intrinsics(args) or episode.depth_intrinsics(args.camera)
    depth_m = episode.depth_m(args.camera, args.frame)
    points = depth_to_points(
        depth_m,
        intrinsics,
        max_depth_m=args.max_depth,
        stride=args.stride,
    )
    if points.size == 0:
        raise RuntimeError("Depth frame produced no valid points")

    try:
        import open3d as o3d
    except ImportError as exc:
        raise RuntimeError(
            "open3d is required for depth visualization and PLY export"
        ) from exc

    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(points)
    cloud.paint_uniform_color([0.7, 0.7, 0.7])
    print(
        f"Sample {args.frame}: {len(points)} points; "
        f"intrinsics={intrinsics.source_stream}; "
        f"fx={intrinsics.fx:.3f}, fy={intrinsics.fy:.3f}, "
        f"cx={intrinsics.cx:.3f}, cy={intrinsics.cy:.3f}"
    )

    if args.output_ply is not None:
        args.output_ply.parent.mkdir(parents=True, exist_ok=True)
        if not o3d.io.write_point_cloud(str(args.output_ply), cloud):
            raise RuntimeError(f"Could not write {args.output_ply}")
        print(f"Wrote {args.output_ply}")

    if not args.no_gui:
        frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.1)
        o3d.visualization.draw_geometries([cloud, frame])


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Visualize one GELLO Zarr depth frame as an Open3D point cloud."
    )
    parser.add_argument("input", type=Path, help="Path to a GELLO .zarr episode.")
    parser.add_argument(
        "--frame", type=int, default=0, help="Recorder sample index to visualize."
    )
    parser.add_argument(
        "--camera", choices=("agentview", "wrist"), default="agentview"
    )
    parser.add_argument(
        "--max-depth", type=float, default=3.0, help="Maximum depth in meters."
    )
    parser.add_argument(
        "--stride", type=int, default=2, help="Pixel subsampling stride."
    )
    parser.add_argument("--fx", type=float, default=None)
    parser.add_argument("--fy", type=float, default=None)
    parser.add_argument("--cx", type=float, default=None)
    parser.add_argument("--cy", type=float, default=None)
    parser.add_argument(
        "--output-ply", type=Path, default=None, help="Optional PLY output path."
    )
    parser.add_argument(
        "--no-gui", action="store_true", help="Do not open the Open3D viewer."
    )
    args = parser.parse_args()

    if args.stride < 1:
        parser.error("--stride must be >= 1")
    if args.max_depth <= 0.0:
        parser.error("--max-depth must be positive")

    try:
        visualize_depth(args)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
