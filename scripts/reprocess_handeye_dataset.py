"""Re-estimate ChArUco poses in an existing hand-eye capture dataset."""

from __future__ import annotations

import datetime
import json
import os
import shlex
import shutil
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import tyro

from gello.data_utils.handeye_capture import CharucoPoseDetector


@dataclass
class Args:
    data_dir: str
    board_params_path: str = (
        "/home/rohan/dev/franka-handeye/config/"
        "calibration_board_parameters.yaml"
    )
    output_dir: Optional[str] = None
    minimum_valid_poses: int = 3


def _load_record(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as stream:
        record = json.load(stream)
    if not isinstance(record, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return record


def _output_directory(source: Path, requested: Optional[str]) -> Path:
    if requested is None:
        return source.with_name(source.name + "_reprocessed")
    return Path(requested).expanduser().resolve()


def reprocess_dataset(args: Args) -> tuple[Path, int, int]:
    source = Path(args.data_dir).expanduser().resolve()
    if not source.is_dir():
        raise FileNotFoundError(f"Dataset does not exist: {source}")
    output = _output_directory(source, args.output_dir)
    if output == source:
        raise ValueError("output_dir must differ from data_dir")
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    if args.minimum_valid_poses < 3:
        raise ValueError("minimum_valid_poses must be at least 3")

    detector = CharucoPoseDetector(args.board_params_path)
    pose_directories = sorted(
        path
        for path in source.iterdir()
        if path.is_dir() and path.name.startswith("pose_")
    )
    if not pose_directories:
        raise ValueError(f"No pose directories found in {source}")

    output.parent.mkdir(parents=True, exist_ok=True)
    staging = output.parent / f".{output.name}.{uuid.uuid4().hex}.tmp"
    staging.mkdir()
    valid_count = 0
    try:
        shutil.copy2(
            Path(args.board_params_path).expanduser().resolve(),
            staging / "calibration_board_parameters.yaml",
        )
        for pose_directory in pose_directories:
            image_path = pose_directory / "image.png"
            record_path = pose_directory / "data.json"
            image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if image is None:
                raise OSError(f"Failed to read {image_path}")
            record = _load_record(record_path)
            camera_matrix = np.asarray(
                record["camera_intrinsics"], dtype=np.float64
            )
            distortion = np.asarray(record["dist_coeffs"], dtype=np.float64)
            detection = detector.detect(image, camera_matrix, distortion)
            corner_count = (
                0 if detection.corners is None else len(detection.corners)
            )

            record["charuco_detected"] = bool(detection.valid)
            if detection.valid:
                record["T_cam_target_rvec"] = detection.rvec.tolist()
                record["T_cam_target_tvec"] = detection.tvec.tolist()
                valid_count += 1
            else:
                record.pop("T_cam_target_rvec", None)
                record.pop("T_cam_target_tvec", None)

            metadata = record.setdefault("capture_metadata", {})
            metadata["pose_reprocessing"] = {
                "source_dataset": str(source),
                "reprocessed_wall_time": datetime.datetime.now(
                    datetime.timezone.utc
                ).isoformat(),
                "board_parameters": detector.parameters,
                "detected_corner_count": corner_count,
                "valid": bool(detection.valid),
            }

            destination = staging / pose_directory.name
            destination.mkdir()
            shutil.copy2(image_path, destination / "image.png")
            with (destination / "data.json").open(
                "w", encoding="utf-8"
            ) as stream:
                json.dump(record, stream, indent=4, allow_nan=False)
            status = "valid" if detection.valid else "INVALID"
            print(
                f"{pose_directory.name}: {status}, "
                f"{corner_count} ChArUco corners"
            )

        if valid_count < args.minimum_valid_poses:
            raise ValueError(
                f"Only {valid_count} valid poses; need at least "
                f"{args.minimum_valid_poses}"
            )
        os.replace(staging, output)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise

    return output, valid_count, len(pose_directories)


def main(args: Args) -> None:
    output, valid_count, total_count = reprocess_dataset(args)
    print(
        f"Wrote {valid_count}/{total_count} valid corrected poses to {output}"
    )
    compute_script = Path(
        "/home/rohan/dev/franka-handeye/scripts/compute_calibration.py"
    )
    print("Run calibration with:")
    print(
        f"  python {shlex.quote(str(compute_script))} "
        f"--data {shlex.quote(str(output))}"
    )


if __name__ == "__main__":
    main(tyro.cli(Args))
