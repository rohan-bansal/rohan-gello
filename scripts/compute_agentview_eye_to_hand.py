"""Compute a fixed-agentview eye-to-hand calibration from captured poses."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import tyro

from gello.data_utils.eye_to_hand_calibration import (
    calibrate_eye_to_hand,
    load_eye_to_hand_dataset,
    save_calibration_result,
)


@dataclass
class Args:
    data_dir: str
    output_path: str | None = None
    method: str = "DANIILIDIS"


def main(args: Args) -> None:
    data_dir = Path(args.data_dir).expanduser().resolve()
    output_path = (
        data_dir / "calibration_output" / "agentview_eye_to_hand.json"
        if args.output_path is None
        else Path(args.output_path).expanduser().resolve()
    )
    captures = load_eye_to_hand_dataset(data_dir)
    print(f"Loaded {len(captures)} valid eye-to-hand poses")
    result = calibrate_eye_to_hand(captures, method=args.method)
    saved = save_calibration_result(result, output_path)

    base_t_camera = np.asarray(result["base_T_camera"])
    camera_t_base = np.asarray(result["camera_T_base"])
    metrics = result["metrics"]
    excluded = result["excluded_near_duplicate_pose_names"]
    if excluded:
        print(
            f"Excluded {len(excluded)} near-duplicate pose(s): "
            + ", ".join(excluded)
        )
    print(f"Using {result['pose_count']} distinct poses")
    print("\nbase_T_agentview_camera")
    print(base_t_camera)
    print("\nagentview_camera_T_base")
    print(camera_t_base)
    print("\nEstimated base_T_camera quaternion [x, y, z, w]")
    print(np.asarray(result["base_T_camera_quaternion_xyzw"]))
    print("\nBoard-mount consistency")
    print(
        "  translation: "
        f"mean={metrics['board_mount_translation_error_mean_m'] * 1000:.3f} mm, "
        f"max={metrics['board_mount_translation_error_max_m'] * 1000:.3f} mm"
    )
    print(
        "  rotation: "
        f"mean={metrics['board_mount_rotation_error_mean_deg']:.3f} deg, "
        f"max={metrics['board_mount_rotation_error_max_deg']:.3f} deg"
    )
    print(
        "  robot motion span: "
        f"{metrics['robot_translation_span_m']:.3f} m, "
        f"{metrics['robot_rotation_span_deg']:.1f} deg"
    )
    observability = metrics["observability"]
    print(
        "  motion observability: "
        f"axis_score={observability['rotation_axis_diversity_score']:.3f}, "
        f"sigma_min={observability['rotational_excitation_sigma_min']:.3f}"
    )
    print(
        "  paired robot/vision rotation mismatch: "
        "median="
        f"{metrics['robot_camera_relative_rotation_angle_error_median_deg']:.3f} "
        "deg, "
        f"p95={metrics['robot_camera_relative_rotation_angle_error_p95_deg']:.3f} deg"
    )
    if result["pose_count"] < 10:
        print("WARNING: fewer than 10 distinct poses; collect more for robustness")
    print(f"\nSaved calibration to {saved}")
    print("Matrix convention: point_base = base_T_camera @ point_camera")

    # Ensure serialization remains strict and readable before returning success.
    json.dumps(result, allow_nan=False)


if __name__ == "__main__":
    main(tyro.cli(Args))
