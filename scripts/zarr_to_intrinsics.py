#!/usr/bin/env python3
"""Export a stereo/RGB frame bundle from a GELLO Zarr episode."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

from gello.data_utils.zarr_episode_reader import GelloZarrEpisode


def _write_png(path: Path, image: np.ndarray) -> None:
    data = np.asarray(image)
    if data.ndim == 2:
        # FoundationStereo's demo expects HxWx3 input even for monochrome IR.
        data = cv2.cvtColor(data, cv2.COLOR_GRAY2BGR)
    elif data.ndim == 3:
        data = cv2.cvtColor(data, cv2.COLOR_RGB2BGR)
    else:
        raise ValueError(f"Expected a 2-D or 3-D image, got {data.shape}")
    if not cv2.imwrite(str(path), data):
        raise RuntimeError(f"Could not write {path}")


def _write_intrinsics(
    path: Path, intrinsic_matrix: np.ndarray, baseline_m: float
) -> None:
    values = " ".join(f"{float(value):.17g}" for value in intrinsic_matrix.flat)
    path.write_text(f"{values} \n{baseline_m:.17g}\n")


def _write_camera_matrix(path: Path, intrinsic_matrix: np.ndarray) -> None:
    values = " ".join(f"{float(value):.17g}" for value in intrinsic_matrix.flat)
    path.write_text(f"{values}\n")


def _write_transform(path: Path, transform: np.ndarray) -> None:
    rows = [
        " ".join(f"{float(value):.17g}" for value in row)
        for row in np.asarray(transform)
    ]
    path.write_text("\n".join(rows) + "\n")


def export_stereo_bundle(
    input_path: Path,
    frame: int,
    output_dir: Path | None,
    camera: str,
) -> Path:
    episode = GelloZarrEpisode(input_path)
    intrinsics, baseline_m = episode.stereo_calibration(camera)
    rgb_intrinsics = episode.stream_intrinsics(camera, "color")
    output = output_dir or episode.path.parent / f"{camera}_frame_{frame:05d}"
    output.mkdir(parents=True, exist_ok=True)

    _write_png(output / "left.png", episode.infrared(camera, "left", frame))
    _write_png(output / "right.png", episode.infrared(camera, "right", frame))
    _write_png(output / "rgb.png", episode.rgb(camera, frame))
    _write_intrinsics(output / "K.txt", intrinsics.matrix, baseline_m)
    _write_camera_matrix(output / "K_rgb.txt", rgb_intrinsics.matrix)
    _write_transform(
        output / "T_color_from_left_ir.txt",
        episode.optical_transform(camera),
    )

    for filename in (
        "left.png",
        "right.png",
        "rgb.png",
        "K.txt",
        "K_rgb.txt",
        "T_color_from_left_ir.txt",
    ):
        print(f"Wrote {output / filename}")
    return output


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Export FoundationStereo inputs plus RGB projection calibration from "
            "a gello_multimodal_episode Zarr store."
        )
    )
    parser.add_argument(
        "input",
        type=Path,
        help="Path to a timestamp-named GELLO .zarr episode.",
    )
    parser.add_argument("frame", type=int, help="Recorder sample index to export.")
    parser.add_argument(
        "-o",
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory (default: beside the Zarr episode).",
    )
    parser.add_argument(
        "--camera",
        choices=("agentview", "wrist"),
        default="agentview",
        help="Camera stereo pair to export.",
    )
    args = parser.parse_args()

    try:
        export_stereo_bundle(args.input, args.frame, args.output_dir, args.camera)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
