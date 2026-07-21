#!/usr/bin/env python3
"""Export a stereo/RGB frame bundle from a GELLO Zarr episode."""

from __future__ import annotations

import argparse
import json
import os
import sys
import uuid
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


def _write_json(path: Path, value: dict) -> None:
    path.write_text(
        json.dumps(value, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _camera_export_data(
    episode: GelloZarrEpisode,
    camera: str,
    sample_index: int,
) -> dict:
    intrinsics, baseline_m = episode.stereo_calibration(camera)
    rgb_intrinsics = episode.stream_intrinsics(camera, "color")
    return {
        "left": episode.infrared(camera, "left", sample_index),
        "right": episode.infrared(camera, "right", sample_index),
        "rgb": episode.rgb(camera, sample_index),
        "intrinsic_matrix": intrinsics.matrix,
        "rgb_intrinsic_matrix": rgb_intrinsics.matrix,
        "baseline_m": baseline_m,
        "color_T_left_ir": episode.optical_transform(camera),
        "provenance": episode.camera_provenance(camera),
        "timestamps": episode.camera_timestamps(camera, sample_index),
        "source_row": episode.frame_position(camera, sample_index),
    }


def _write_prefixed_camera_bundle(
    output: Path,
    camera: str,
    data: dict,
) -> dict[str, str]:
    files = {
        "left": f"{camera}_left.png",
        "right": f"{camera}_right.png",
        "rgb": f"{camera}_rgb.png",
        "stereo_calibration": f"{camera}_K.txt",
        "rgb_intrinsics": f"{camera}_K_rgb.txt",
        "color_T_left_ir": f"{camera}_T_color_from_left_ir.txt",
    }
    _write_png(output / files["left"], data["left"])
    _write_png(output / files["right"], data["right"])
    _write_png(output / files["rgb"], data["rgb"])
    _write_intrinsics(
        output / files["stereo_calibration"],
        data["intrinsic_matrix"],
        data["baseline_m"],
    )
    _write_camera_matrix(
        output / files["rgb_intrinsics"], data["rgb_intrinsic_matrix"]
    )
    _write_transform(
        output / files["color_T_left_ir"], data["color_T_left_ir"]
    )
    return files


def _timing_metadata(
    camera_data: dict,
    time_record: dict,
    acquisition_mode: str | None = None,
) -> dict:
    agentview = camera_data["agentview"]["timestamps"]
    wrist = camera_data["wrist"]["timestamps"]
    agent_domains = agentview["timestamp_domains"]
    wrist_domains = wrist["timestamp_domains"]
    rgb_domains_match = (
        agent_domains.get("rgb_timestamp_domain")
        == wrist_domains.get("rgb_timestamp_domain")
    )
    rgb_timestamps_comparable = rgb_domains_match and (
        agent_domains.get("rgb_timestamp_domain")
        == "timestamp_domain.global_time"
    )
    rgb_timestamp_skew_ms = None
    if rgb_timestamps_comparable:
        rgb_timestamp_skew_ms = (
            float(wrist["rgb_timestamp_ms"])
            - float(agentview["rgb_timestamp_ms"])
        )
    ir_timestamps_comparable = (
        agent_domains.get("infrared_left_timestamp_domain")
        == "timestamp_domain.global_time"
        and wrist_domains.get("infrared_left_timestamp_domain")
        == "timestamp_domain.global_time"
    )
    ir_timestamp_skew_ms = None
    if ir_timestamps_comparable:
        ir_timestamp_skew_ms = (
            float(wrist["infrared_left_timestamp_ms"])
            - float(agentview["infrared_left_timestamp_ms"])
        )
    camera_rgb_minus_ir_ms = {}
    for camera_name, timestamps, domains in (
        ("agentview", agentview, agent_domains),
        ("wrist", wrist, wrist_domains),
    ):
        if (
            domains.get("rgb_timestamp_domain")
            == "timestamp_domain.global_time"
            and domains.get("infrared_left_timestamp_domain")
            == "timestamp_domain.global_time"
        ):
            camera_rgb_minus_ir_ms[camera_name] = (
                float(timestamps["rgb_timestamp_ms"])
                - float(timestamps["infrared_left_timestamp_ms"])
            )
        else:
            camera_rgb_minus_ir_ms[camera_name] = None
    robot_read_start = int(time_record["robot_read_start_monotonic_time_ns"])
    if acquisition_mode == "async_timestamped_snapshots":
        synchronization = (
            "independent asynchronous acquisition; latest cached sensor "
            "samples per recorder row; wrist robot pose aligned to the wrist "
            "left-IR timestamp; not hardware synchronized"
        )
    else:
        synchronization = (
            "same recorder observation; sequential acquisition; "
            "not hardware synchronized"
        )
    return {
        "synchronization": synchronization,
        "acquisition_mode": acquisition_mode or "legacy_sequential",
        "wrist_minus_agentview_rgb_timestamp_ms": rgb_timestamp_skew_ms,
        "rgb_timestamp_domains_match": rgb_domains_match,
        "rgb_timestamps_comparable": rgb_timestamps_comparable,
        "wrist_minus_agentview_infrared_left_timestamp_ms": (
            ir_timestamp_skew_ms
        ),
        "infrared_left_timestamps_comparable": ir_timestamps_comparable,
        "agentview_rgb_minus_infrared_left_timestamp_ms": (
            camera_rgb_minus_ir_ms["agentview"]
        ),
        "wrist_rgb_minus_infrared_left_timestamp_ms": (
            camera_rgb_minus_ir_ms["wrist"]
        ),
        "wrist_minus_agentview_read_monotonic_ns": (
            int(wrist["read_monotonic_time_ns"])
            - int(agentview["read_monotonic_time_ns"])
        ),
        "robot_read_start_minus_agentview_read_ns": (
            robot_read_start - int(agentview["read_monotonic_time_ns"])
        ),
        "robot_read_start_minus_wrist_read_ns": (
            robot_read_start - int(wrist["read_monotonic_time_ns"])
        ),
    }


def _wrist_exposure_robot_pose(
    episode: GelloZarrEpisode,
    sample_index: int,
    wrist_timestamps: dict,
) -> tuple[np.ndarray, dict]:
    """Resolve the Franka pose at the wrist left-IR exposure time."""

    domain = wrist_timestamps["timestamp_domains"].get(
        "infrared_left_timestamp_domain"
    )
    timestamp_ms = float(wrist_timestamps["infrared_left_timestamp_ms"])
    if not np.isfinite(timestamp_ms):
        raise ValueError("Wrist infrared-left timestamp is not finite")
    if domain != "timestamp_domain.global_time":
        raise ValueError(
            "Safe wrist pose alignment requires the infrared-left camera "
            "timestamp domain to be timestamp_domain.global_time; found "
            f"{domain!r}"
        )
    target_wall_time_ns = int(round(timestamp_ms * 1_000_000.0))
    if episode.root.get("robot/wrist_left_ir_alignment") is not None:
        transform, alignment = episode.wrist_left_ir_robot_alignment(
            sample_index
        )
        stored_target_ns = int(alignment["target_wall_time_ns"])
        if stored_target_ns != target_wall_time_ns:
            raise ValueError(
                "Stored wrist robot-pose alignment targets "
                f"{stored_target_ns} ns, but sample {sample_index} wrist "
                f"infrared-left exposure is {target_wall_time_ns} ns"
            )
        robot_pose_time_note = (
            "source wall times are host clock proxies paired with the "
            "recorded Franka packet frame and device time"
        )
    else:
        transform, alignment = episode.robot_base_t_gripper_at_wall_time(
            target_wall_time_ns
        )
        robot_pose_time_note = (
            "robot_read_start_wall_time_ns is a host access-time proxy; "
            "the Franka state packet itself has no recorded timestamp"
        )
    alignment.update(
        {
            "target_camera": "wrist",
            "target_stream": "infrared_left",
            "target_timestamp_ms": timestamp_ms,
            "target_timestamp_domain": domain,
            "robot_pose_time_note": robot_pose_time_note,
        }
    )
    return transform, alignment


def export_stereo_bundle(
    input_path: Path,
    frame: int,
    output_dir: Path | None,
    camera: str,
) -> Path:
    episode = GelloZarrEpisode(input_path)
    if episode.root.attrs.get("status") != "complete" or (
        episode.root.attrs.get("success") is not True
    ):
        raise ValueError("Export requires a completed, successful Zarr episode")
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


def export_dual_stereo_bundle(
    input_path: Path,
    frame: int,
    output_dir: Path | None,
) -> Path:
    """Export agentview and wrist at one exact recorder sample index."""

    episode = GelloZarrEpisode(input_path)
    if episode.root.attrs.get("status") != "complete" or (
        episode.root.attrs.get("success") is not True
    ):
        raise ValueError(
            "Dual export requires a completed, successful Zarr episode"
        )
    required_cameras = ("agentview", "wrist")
    missing = set(required_cameras) - set(episode.camera_names)
    if missing:
        raise KeyError("Episode is missing cameras: " + ", ".join(sorted(missing)))

    recorder_row = episode.sample_position(frame)
    camera_data = {
        camera: _camera_export_data(episode, camera, frame)
        for camera in required_cameras
    }
    robot_state = episode.robot_state(frame)
    time_record = episode.time_record(frame)
    wrist_base_t_gripper, wrist_pose_alignment = _wrist_exposure_robot_pose(
        episode,
        frame,
        camera_data["wrist"]["timestamps"],
    )
    final_output = output_dir or episode.path.parent / (
        f"{episode.path.stem}_sample_{frame:05d}"
    )
    final_output = final_output.expanduser().resolve()
    if final_output.exists():
        raise FileExistsError(
            f"Dual export destination already exists: {final_output}"
        )
    final_output.parent.mkdir(parents=True, exist_ok=True)
    output = final_output.with_name(
        f".{final_output.name}.{uuid.uuid4().hex}.partial"
    )
    output.mkdir()

    camera_metadata = {}
    written_files = []
    for camera in required_cameras:
        files = _write_prefixed_camera_bundle(
            output, camera, camera_data[camera]
        )
        written_files.extend(files.values())
        camera_metadata[camera] = {
            **camera_data[camera]["provenance"],
            "source_row": camera_data[camera]["source_row"],
            "files": files,
            "left_ir_intrinsic_matrix": camera_data[camera][
                "intrinsic_matrix"
            ].tolist(),
            "rgb_intrinsic_matrix": camera_data[camera][
                "rgb_intrinsic_matrix"
            ].tolist(),
            "stereo_baseline_m": camera_data[camera]["baseline_m"],
            "color_T_left_ir": camera_data[camera][
                "color_T_left_ir"
            ].tolist(),
            "transform_equation": (
                "point_color = color_T_left_ir @ point_left_ir"
            ),
            "timestamps": camera_data[camera]["timestamps"],
        }

    base_t_gripper_path = output / "T_base_from_gripper.txt"
    wrist_base_t_gripper_path = (
        output / "T_base_from_gripper_at_wrist_left_ir.txt"
    )
    robot_state_path = output / "robot_state.json"
    _write_transform(
        base_t_gripper_path,
        np.asarray(robot_state["base_T_gripper"], dtype=np.float64),
    )
    _write_transform(wrist_base_t_gripper_path, wrist_base_t_gripper)
    _write_json(robot_state_path, robot_state)
    written_files.extend(
        [
            base_t_gripper_path.name,
            wrist_base_t_gripper_path.name,
            robot_state_path.name,
        ]
    )

    manifest = {
        "schema_version": 2,
        "bundle_type": "gello_dual_camera_sample",
        "source_episode": str(episode.path),
        "source_episode_format": episode.root.attrs.get("format"),
        "source_episode_format_version": episode.root.attrs.get(
            "format_version"
        ),
        "source_episode_status": episode.root.attrs.get("status"),
        "source_episode_success": episode.root.attrs.get("success"),
        "sample_index": int(frame),
        "sample_selection": "exact_recorder_sample_index",
        "recorder_source_row": recorder_row,
        "cameras": camera_metadata,
        "robot_state_file": robot_state_path.name,
        "base_T_gripper_file": base_t_gripper_path.name,
        "wrist_base_T_gripper_file": wrist_base_t_gripper_path.name,
        "wrist_base_T_gripper": wrist_base_t_gripper.tolist(),
        "wrist_pose_alignment": wrist_pose_alignment,
        "base_T_gripper_equation": (
            "point_base = base_T_gripper @ point_gripper"
        ),
        "timing": {
            **_timing_metadata(
                camera_data,
                time_record,
                episode.root.attrs.get("acquisition_mode"),
            ),
            "recorder": time_record,
        },
    }
    manifest_path = output / "bundle_metadata.json"
    _write_json(manifest_path, manifest)
    written_files.append(manifest_path.name)
    os.replace(output, final_output)
    for filename in written_files:
        print(f"Wrote {final_output / filename}")
    return final_output


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Export FoundationStereo inputs plus RGB projection calibration "
            "from a gello_multimodal_episode Zarr store. By default both "
            "agentview and wrist are written into one prefixed bundle."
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
        choices=("both", "agentview", "wrist"),
        default="both",
        help="Camera stereo pair to export (default: both).",
    )
    args = parser.parse_args()

    try:
        if args.camera == "both":
            export_dual_stereo_bundle(args.input, args.frame, args.output_dir)
        else:
            export_stereo_bundle(
                args.input, args.frame, args.output_dir, args.camera
            )
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
