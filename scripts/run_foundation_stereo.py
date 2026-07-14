#!/usr/bin/env python3
"""Run FoundationStereo on a GELLO frame bundle in the Franka base frame."""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import shlex
import struct
import subprocess
import sys
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation


DEFAULT_FOUNDATION_STEREO_DIR = Path(
    "/home/rohan/dev/psi_franka_teleop/FoundationStereo"
)
DEFAULT_FOUNDATION_STEREO_PYTHON = Path(
    "/home/rohan/miniconda3/envs/foundation_stereo/bin/python"
)
DEFAULT_CHECKPOINT_RELATIVE_PATH = Path(
    "pretrained_models/23-51-11/model_best_bp2-001.pth"
)
AGENTVIEW_CALIBRATION_FILENAME = "agentview_eye_to_hand.json"
WRIST_CALIBRATION_FILENAME = "wrist_hand_eye.json"
EXPECTED_WRIST_SERIAL = "244222077552"
POINTCLOUD_METADATA_FILENAME = "pointcloud_metadata.json"
DUAL_POINTCLOUD_METADATA_FILENAME = "dual_pointcloud_metadata.json"
COMBINED_POINTCLOUD_FILENAME = "combined_cloud.ply"
DEFAULT_WRIST_OVERLAP_RADIUS_M = 0.01


@dataclass(frozen=True)
class PreparedRun:
    camera_name: str
    frame_dir: Path
    calibrations_dir: Path
    output_dir: Path
    calibration_path: Path
    foundation_stereo_dir: Path
    foundation_stereo_python: Path
    checkpoint_path: Path
    left_file: Path
    right_file: Path
    rgb_file: Path
    intrinsic_file: Path
    rgb_intrinsic_file: Path
    color_t_left_ir_file: Path
    base_t_color: np.ndarray
    color_t_left_ir: np.ndarray
    base_t_left_ir: np.ndarray
    camera_provenance: Mapping[str, Any]
    left_size: tuple[int, int]
    right_size: tuple[int, int]
    rgb_size: tuple[int, int]
    stereo_intrinsics: np.ndarray
    rgb_intrinsics: np.ndarray
    baseline_m: float
    transform_chain_equation: str


def _resolved_directory(path: str | Path, label: str) -> Path:
    resolved = Path(path).expanduser().resolve()
    if not resolved.is_dir():
        raise FileNotFoundError(f"{label} directory not found: {resolved}")
    return resolved


def _resolved_file(path: str | Path, label: str) -> Path:
    resolved = Path(path).expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"{label} file not found: {resolved}")
    return resolved


def _validate_transform(value: Any, label: str) -> np.ndarray:
    transform = np.asarray(value, dtype=np.float64)
    if transform.shape != (4, 4) or not np.all(np.isfinite(transform)):
        raise ValueError(f"{label} must be a finite 4x4 matrix")
    if not np.allclose(transform[3], [0.0, 0.0, 0.0, 1.0], atol=1e-8):
        raise ValueError(f"{label} has an invalid homogeneous row")
    rotation = transform[:3, :3]
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5):
        raise ValueError(f"{label} rotation is not orthonormal")
    if not np.isclose(np.linalg.det(rotation), 1.0, atol=1e-5):
        raise ValueError(f"{label} rotation is not right-handed")
    return transform.copy()


def _load_text_transform(path: Path, label: str) -> np.ndarray:
    values = np.loadtxt(path, dtype=np.float64).reshape(-1)
    if values.size == 16:
        transform = values.reshape(4, 4)
    elif values.size == 12:
        transform = np.eye(4, dtype=np.float64)
        transform[:3] = values.reshape(3, 4)
    else:
        raise ValueError(
            f"{label} must contain 12 or 16 values; found {values.size}"
        )
    return _validate_transform(transform, label)


def _load_camera_matrix(path: Path, label: str) -> np.ndarray:
    first_line = path.read_text(encoding="utf-8").splitlines()[0]
    values = np.fromstring(first_line, sep=" ", dtype=np.float64)
    if values.size != 9:
        raise ValueError(f"{label} must contain 9 values on its first line")
    matrix = values.reshape(3, 3)
    if not np.all(np.isfinite(matrix)):
        raise ValueError(f"{label} contains non-finite values")
    if matrix[0, 0] <= 0.0 or matrix[1, 1] <= 0.0:
        raise ValueError(f"{label} focal lengths must be positive")
    if not np.allclose(matrix[2], [0.0, 0.0, 1.0], atol=1e-8):
        raise ValueError(f"{label} has an invalid homogeneous row")
    return matrix


def _load_stereo_calibration(path: Path) -> tuple[np.ndarray, float]:
    lines = path.read_text(encoding="utf-8").splitlines()
    if len(lines) < 2:
        raise ValueError(f"Stereo calibration is missing its baseline: {path}")
    intrinsic = _load_camera_matrix(path, "left-IR intrinsic matrix")
    baseline_values = np.fromstring(lines[1], sep=" ", dtype=np.float64)
    if baseline_values.size != 1:
        raise ValueError("Stereo baseline line must contain exactly one value")
    baseline = float(baseline_values[0])
    if not np.isfinite(baseline) or baseline <= 0.0:
        raise ValueError("Stereo baseline must be finite and positive")
    return intrinsic, baseline


def _png_size(path: Path) -> tuple[int, int]:
    with path.open("rb") as stream:
        header = stream.read(24)
    if len(header) != 24 or header[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError(f"Expected a PNG image: {path}")
    if header[12:16] != b"IHDR":
        raise ValueError(f"PNG has no leading IHDR chunk: {path}")
    width, height = struct.unpack(">II", header[16:24])
    if width <= 0 or height <= 0:
        raise ValueError(f"PNG has an invalid size: {path}")
    return int(width), int(height)


def _load_eye_to_hand_calibration(
    path: Path,
) -> tuple[np.ndarray, Mapping[str, Any]]:
    with path.open("r", encoding="utf-8") as stream:
        result = json.load(stream)
    if not isinstance(result, Mapping):
        raise ValueError("Agentview eye-to-hand calibration must be a mapping")
    if result.get("calibration_type") != "eye_to_hand_fixed_camera":
        raise ValueError(
            f"Not a fixed-camera eye-to-hand calibration: {path}"
        )
    conventions = result.get("matrix_conventions", {})
    if conventions.get("base_T_camera") != (
        "point_base = base_T_camera @ point_camera"
    ):
        raise ValueError("Calibration has an unknown base_T_camera convention")
    base_t_color = _validate_transform(
        result.get("base_T_camera"), "base_T_camera"
    )
    if "camera_T_base" in result:
        camera_t_base = _validate_transform(
            result["camera_T_base"], "camera_T_base"
        )
        if not np.allclose(
            camera_t_base,
            np.linalg.inv(base_t_color),
            rtol=0.0,
            atol=1e-8,
        ):
            raise ValueError("camera_T_base is not the inverse of base_T_camera")

    input_dataset = result.get("input_dataset")
    if not isinstance(input_dataset, Mapping):
        raise ValueError("Calibration is missing input-dataset provenance")
    camera = input_dataset.get("camera")
    if not isinstance(camera, Mapping):
        raise ValueError("Calibration is missing camera provenance")
    expected_camera_values = {
        "logical_name": "agentview",
        "stream": "color",
        "optical_frame": "color_optical_frame",
        "optical_frame_convention": "x_right_y_down_z_forward",
    }
    for key, expected in expected_camera_values.items():
        if camera.get(key) != expected:
            raise ValueError(
                f"Calibration camera {key} is {camera.get(key)!r}; "
                f"expected {expected!r}"
            )
    if not str(camera.get("serial_number", "")):
        raise ValueError("Calibration camera serial number is missing")
    return base_t_color, dict(camera)


def _environment_path(name: str, default: Path) -> Path:
    return Path(os.environ.get(name, str(default))).expanduser().resolve()


def _validate_foundation_stereo_entrypoint(path: Path) -> None:
    source = path.read_text(encoding="utf-8")
    required_flags = (
        "--rgb_file",
        "--rgb_intrinsic_file",
        "--ir_to_rgb_extrinsic_file",
        "--pointcloud_transform_file",
        "--visualize_cloud",
    )
    missing = [flag for flag in required_flags if flag not in source]
    if missing:
        raise RuntimeError(
            "FoundationStereo run_demo.py lacks GELLO support for: "
            + ", ".join(missing)
        )


def prepare_run(
    frame_dir: str | Path,
    calibrations_dir: str | Path,
    output_dir: str | Path,
) -> PreparedRun:
    frame = _resolved_directory(frame_dir, "Frame bundle")
    calibrations = _resolved_directory(calibrations_dir, "Calibration")
    output = Path(output_dir).expanduser().resolve()
    if not frame.name.startswith("agentview_frame_"):
        raise ValueError(
            "This fixed-camera calibration requires an agentview frame "
            "bundle named agentview_frame_<index>"
        )
    if output in (frame, calibrations):
        raise ValueError("Output directory must differ from the input directories")

    required_frame_files = {
        name: _resolved_file(frame / name, name)
        for name in (
            "left.png",
            "right.png",
            "rgb.png",
            "K.txt",
            "K_rgb.txt",
            "T_color_from_left_ir.txt",
        )
    }
    left_size = _png_size(required_frame_files["left.png"])
    right_size = _png_size(required_frame_files["right.png"])
    rgb_size = _png_size(required_frame_files["rgb.png"])
    if left_size != right_size:
        raise ValueError(
            f"Stereo image sizes differ: {left_size} != {right_size}"
        )
    stereo_intrinsics, baseline_m = _load_stereo_calibration(
        required_frame_files["K.txt"]
    )
    rgb_intrinsics = _load_camera_matrix(
        required_frame_files["K_rgb.txt"], "RGB intrinsic matrix"
    )

    calibration_path = _resolved_file(
        calibrations / AGENTVIEW_CALIBRATION_FILENAME,
        "Agentview eye-to-hand calibration",
    )
    base_t_color, camera_provenance = _load_eye_to_hand_calibration(
        calibration_path
    )
    color_t_left_ir = _load_text_transform(
        required_frame_files["T_color_from_left_ir.txt"],
        "color_T_left_ir",
    )
    base_t_left_ir = _validate_transform(
        base_t_color @ color_t_left_ir,
        "base_T_left_ir",
    )

    foundation_stereo_dir = _resolved_directory(
        _environment_path(
            "FOUNDATION_STEREO_DIR", DEFAULT_FOUNDATION_STEREO_DIR
        ),
        "FoundationStereo",
    )
    foundation_stereo_python = _resolved_file(
        _environment_path(
            "FOUNDATION_STEREO_PYTHON",
            DEFAULT_FOUNDATION_STEREO_PYTHON,
        ),
        "FoundationStereo Python",
    )
    checkpoint_default = (
        foundation_stereo_dir / DEFAULT_CHECKPOINT_RELATIVE_PATH
    )
    checkpoint_path = _resolved_file(
        _environment_path("FOUNDATION_STEREO_CHECKPOINT", checkpoint_default),
        "FoundationStereo checkpoint",
    )
    run_demo_path = _resolved_file(
        foundation_stereo_dir / "scripts" / "run_demo.py",
        "FoundationStereo run_demo.py",
    )
    _validate_foundation_stereo_entrypoint(run_demo_path)
    _resolved_file(checkpoint_path.parent / "cfg.yaml", "Checkpoint config")

    return PreparedRun(
        camera_name="agentview",
        frame_dir=frame,
        calibrations_dir=calibrations,
        output_dir=output,
        calibration_path=calibration_path,
        foundation_stereo_dir=foundation_stereo_dir,
        foundation_stereo_python=foundation_stereo_python,
        checkpoint_path=checkpoint_path,
        left_file=required_frame_files["left.png"],
        right_file=required_frame_files["right.png"],
        rgb_file=required_frame_files["rgb.png"],
        intrinsic_file=required_frame_files["K.txt"],
        rgb_intrinsic_file=required_frame_files["K_rgb.txt"],
        color_t_left_ir_file=required_frame_files[
            "T_color_from_left_ir.txt"
        ],
        base_t_color=base_t_color,
        color_t_left_ir=color_t_left_ir,
        base_t_left_ir=base_t_left_ir,
        camera_provenance=camera_provenance,
        left_size=left_size,
        right_size=right_size,
        rgb_size=rgb_size,
        stereo_intrinsics=stereo_intrinsics,
        rgb_intrinsics=rgb_intrinsics,
        baseline_m=baseline_m,
        transform_chain_equation=(
            "point_base = base_T_agentview_color @ "
            "agentview_color_T_left_ir @ point_left_ir"
        ),
    )


def _load_wrist_hand_eye_calibration(path: Path) -> np.ndarray:
    with path.open("r", encoding="utf-8") as stream:
        result = json.load(stream)
    if not isinstance(result, Mapping) or "T_cam_gripper" not in result:
        raise ValueError("Wrist calibration is missing T_cam_gripper")
    # This legacy key is named ambiguously. The producer and verification
    # equations use it as camera-to-gripper: point_gripper = T @ point_camera.
    gripper_t_color = _validate_transform(
        result["T_cam_gripper"], "gripper_T_wrist_color"
    )
    if "xyz" in result and not np.allclose(
        gripper_t_color[:3, 3],
        np.asarray(result["xyz"], dtype=np.float64),
        rtol=0.0,
        atol=1e-9,
    ):
        raise ValueError("Wrist calibration xyz disagrees with T_cam_gripper")
    if "quaternion_xyzw" in result:
        quaternion = np.asarray(result["quaternion_xyzw"], dtype=np.float64)
        if quaternion.shape != (4,) or not np.all(np.isfinite(quaternion)):
            raise ValueError("Wrist calibration quaternion_xyzw is invalid")
        if not np.allclose(
            Rotation.from_quat(quaternion).as_matrix(),
            gripper_t_color[:3, :3],
            rtol=0.0,
            atol=1e-8,
        ):
            raise ValueError(
                "Wrist calibration quaternion disagrees with T_cam_gripper"
            )
    return gripper_t_color


def _bundle_file(frame_dir: Path, filename: Any, label: str) -> Path:
    if not isinstance(filename, str) or Path(filename).name != filename:
        raise ValueError(f"Dual bundle has an invalid {label} filename")
    return _resolved_file(frame_dir / filename, label)


def _foundation_runtime() -> tuple[Path, Path, Path]:
    foundation_stereo_dir = _resolved_directory(
        _environment_path(
            "FOUNDATION_STEREO_DIR", DEFAULT_FOUNDATION_STEREO_DIR
        ),
        "FoundationStereo",
    )
    foundation_stereo_python = _resolved_file(
        _environment_path(
            "FOUNDATION_STEREO_PYTHON",
            DEFAULT_FOUNDATION_STEREO_PYTHON,
        ),
        "FoundationStereo Python",
    )
    checkpoint_default = (
        foundation_stereo_dir / DEFAULT_CHECKPOINT_RELATIVE_PATH
    )
    checkpoint_path = _resolved_file(
        _environment_path("FOUNDATION_STEREO_CHECKPOINT", checkpoint_default),
        "FoundationStereo checkpoint",
    )
    run_demo_path = _resolved_file(
        foundation_stereo_dir / "scripts" / "run_demo.py",
        "FoundationStereo run_demo.py",
    )
    _validate_foundation_stereo_entrypoint(run_demo_path)
    _resolved_file(checkpoint_path.parent / "cfg.yaml", "Checkpoint config")
    return foundation_stereo_dir, foundation_stereo_python, checkpoint_path


def prepare_dual_runs(
    frame_dir: str | Path,
    calibrations_dir: str | Path,
    output_dir: str | Path,
) -> tuple[tuple[PreparedRun, PreparedRun], np.ndarray, Mapping[str, Any]]:
    """Prepare synchronized agentview and wrist FoundationStereo jobs."""

    frame = _resolved_directory(frame_dir, "Dual-camera frame bundle")
    calibrations = _resolved_directory(calibrations_dir, "Calibration")
    output_root = Path(output_dir).expanduser().resolve()
    if output_root.exists() and any(output_root.iterdir()):
        raise FileExistsError(
            f"Dual-camera output directory is not empty: {output_root}"
        )
    manifest_path = _resolved_file(
        frame / "bundle_metadata.json", "Dual-camera bundle metadata"
    )
    with manifest_path.open("r", encoding="utf-8") as stream:
        manifest = json.load(stream)
    if not isinstance(manifest, Mapping):
        raise ValueError("Dual-camera bundle metadata must be a mapping")
    if manifest.get("schema_version") != 2 or manifest.get("bundle_type") != (
        "gello_dual_camera_sample"
    ):
        raise ValueError("Unsupported dual-camera bundle schema")
    if manifest.get("source_episode_status") != "complete" or (
        manifest.get("source_episode_success") is not True
    ):
        raise ValueError("Dual bundle did not come from a successful episode")
    cameras = manifest.get("cameras")
    if not isinstance(cameras, Mapping) or set(cameras) != {
        "agentview",
        "wrist",
    }:
        raise ValueError("Dual bundle must contain agentview and wrist")

    base_t_gripper_file = _bundle_file(
        frame,
        manifest.get("base_T_gripper_file"),
        "base_T_gripper",
    )
    base_t_gripper = _load_text_transform(
        base_t_gripper_file, "base_T_gripper"
    )
    robot_state_file = _bundle_file(
        frame, manifest.get("robot_state_file"), "robot state"
    )
    with robot_state_file.open("r", encoding="utf-8") as stream:
        robot_state = json.load(stream)
    if robot_state.get("sample_index") != manifest.get("sample_index"):
        raise ValueError("Robot-state sample index disagrees with the bundle")
    robot_state_transform = _validate_transform(
        robot_state.get("base_T_gripper"), "robot-state base_T_gripper"
    )
    if not np.allclose(
        base_t_gripper, robot_state_transform, rtol=0.0, atol=1e-9
    ):
        raise ValueError("Robot-state and text base_T_gripper disagree")
    wrist_base_t_gripper = _load_text_transform(
        _bundle_file(
            frame,
            manifest.get("wrist_base_T_gripper_file"),
            "wrist-exposure base_T_gripper",
        ),
        "wrist-exposure base_T_gripper",
    )
    embedded_wrist_pose = _validate_transform(
        manifest.get("wrist_base_T_gripper"),
        "metadata wrist-exposure base_T_gripper",
    )
    if not np.allclose(
        wrist_base_t_gripper, embedded_wrist_pose, rtol=0.0, atol=1e-9
    ):
        raise ValueError("Wrist-exposure pose file and metadata disagree")
    alignment = manifest.get("wrist_pose_alignment")
    if not isinstance(alignment, Mapping) or alignment.get("available") is not True:
        raise ValueError("Dual bundle has no safe wrist pose alignment")
    if alignment.get("target_camera") != "wrist" or alignment.get(
        "target_stream"
    ) != "infrared_left":
        raise ValueError("Wrist pose alignment targets the wrong camera stream")

    agent_calibration_path = _resolved_file(
        calibrations / AGENTVIEW_CALIBRATION_FILENAME,
        "Agentview eye-to-hand calibration",
    )
    wrist_calibration_path = _resolved_file(
        calibrations / WRIST_CALIBRATION_FILENAME,
        "Wrist hand-eye calibration",
    )
    agent_base_t_color, agent_calibration_camera = (
        _load_eye_to_hand_calibration(agent_calibration_path)
    )
    gripper_t_wrist_color = _load_wrist_hand_eye_calibration(
        wrist_calibration_path
    )
    wrist_base_t_color = _validate_transform(
        wrist_base_t_gripper @ gripper_t_wrist_color,
        "base_T_wrist_color",
    )

    agent_camera = cameras["agentview"]
    wrist_camera = cameras["wrist"]
    if not isinstance(agent_camera, Mapping) or not isinstance(
        wrist_camera, Mapping
    ):
        raise ValueError("Dual bundle camera metadata must be mappings")
    for name, camera in (("agentview", agent_camera), ("wrist", wrist_camera)):
        expected = {
            "logical_name": name,
            "stream": "color",
            "optical_frame": "color_optical_frame",
            "optical_frame_convention": "x_right_y_down_z_forward",
        }
        for key, value in expected.items():
            if camera.get(key) != value:
                raise ValueError(
                    f"{name} bundle {key} is {camera.get(key)!r}; "
                    f"expected {value!r}"
                )
    wrist_timestamps = wrist_camera.get("timestamps")
    if not isinstance(wrist_timestamps, Mapping):
        raise ValueError("Wrist bundle has no timestamp metadata")
    wrist_domains = wrist_timestamps.get("timestamp_domains")
    if not isinstance(wrist_domains, Mapping):
        raise ValueError("Wrist bundle has no timestamp-domain metadata")
    wrist_ir_domain = wrist_domains.get("infrared_left_timestamp_domain")
    wrist_ir_timestamp_ms = float(
        wrist_timestamps.get("infrared_left_timestamp_ms", np.nan)
    )
    if wrist_ir_domain != "timestamp_domain.global_time" or not np.isfinite(
        wrist_ir_timestamp_ms
    ):
        raise ValueError("Wrist left-IR timestamp is not finite global time")
    if alignment.get("target_timestamp_domain") != wrist_ir_domain or not np.isclose(
        float(alignment.get("target_timestamp_ms", np.nan)),
        wrist_ir_timestamp_ms,
        rtol=0.0,
        atol=1e-6,
    ):
        raise ValueError("Wrist pose alignment timestamp disagrees with the frame")
    if agent_camera.get("serial_number") != agent_calibration_camera.get(
        "serial_number"
    ):
        raise ValueError(
            "Agentview bundle serial does not match eye-to-hand calibration"
        )
    if wrist_camera.get("serial_number") != EXPECTED_WRIST_SERIAL:
        raise ValueError(
            "Wrist bundle serial does not match the calibrated wrist camera"
        )

    runtime = _foundation_runtime()
    jobs = []
    for camera_name, calibration_path, base_t_color in (
        ("agentview", agent_calibration_path, agent_base_t_color),
        ("wrist", wrist_calibration_path, wrist_base_t_color),
    ):
        camera = cameras[camera_name]
        files = camera.get("files")
        if not isinstance(files, Mapping):
            raise ValueError(f"Dual bundle has no file map for {camera_name}")
        left_file = _bundle_file(frame, files.get("left"), "left image")
        right_file = _bundle_file(frame, files.get("right"), "right image")
        rgb_file = _bundle_file(frame, files.get("rgb"), "RGB image")
        intrinsic_file = _bundle_file(
            frame, files.get("stereo_calibration"), "stereo calibration"
        )
        rgb_intrinsic_file = _bundle_file(
            frame, files.get("rgb_intrinsics"), "RGB intrinsics"
        )
        color_t_left_ir_file = _bundle_file(
            frame, files.get("color_T_left_ir"), "color_T_left_ir"
        )
        left_size = _png_size(left_file)
        right_size = _png_size(right_file)
        rgb_size = _png_size(rgb_file)
        if left_size != right_size:
            raise ValueError(
                f"{camera_name} stereo image sizes differ: "
                f"{left_size} != {right_size}"
            )
        stereo_intrinsics, baseline_m = _load_stereo_calibration(
            intrinsic_file
        )
        rgb_intrinsics = _load_camera_matrix(
            rgb_intrinsic_file, f"{camera_name} RGB intrinsic matrix"
        )
        metadata_stereo_intrinsics = np.asarray(
            camera.get("left_ir_intrinsic_matrix"), dtype=np.float64
        )
        metadata_rgb_intrinsics = np.asarray(
            camera.get("rgb_intrinsic_matrix"), dtype=np.float64
        )
        if metadata_stereo_intrinsics.shape != (3, 3) or not np.allclose(
            stereo_intrinsics,
            metadata_stereo_intrinsics,
            rtol=0.0,
            atol=1e-9,
        ):
            raise ValueError(
                f"{camera_name} stereo intrinsics disagree with metadata"
            )
        if metadata_rgb_intrinsics.shape != (3, 3) or not np.allclose(
            rgb_intrinsics,
            metadata_rgb_intrinsics,
            rtol=0.0,
            atol=1e-9,
        ):
            raise ValueError(
                f"{camera_name} RGB intrinsics disagree with metadata"
            )
        metadata_baseline_m = float(camera.get("stereo_baseline_m", np.nan))
        if not np.isclose(
            baseline_m, metadata_baseline_m, rtol=0.0, atol=1e-12
        ):
            raise ValueError(
                f"{camera_name} stereo baseline disagrees with metadata"
            )
        metadata_rgb_size = (
            int(camera.get("color_width", 0)),
            int(camera.get("color_height", 0)),
        )
        if metadata_rgb_size != rgb_size:
            raise ValueError(
                f"{camera_name} RGB dimensions disagree with metadata"
            )
        color_t_left_ir = _load_text_transform(
            color_t_left_ir_file, f"{camera_name} color_T_left_ir"
        )
        metadata_transform = _validate_transform(
            camera.get("color_T_left_ir"),
            f"{camera_name} metadata color_T_left_ir",
        )
        if not np.allclose(
            color_t_left_ir, metadata_transform, rtol=0.0, atol=1e-9
        ):
            raise ValueError(
                f"{camera_name} text/metadata color_T_left_ir disagree"
            )
        base_t_left_ir = _validate_transform(
            base_t_color @ color_t_left_ir,
            f"base_T_{camera_name}_left_ir",
        )
        if camera_name == "agentview":
            equation = (
                "point_base = base_T_agentview_color @ "
                "agentview_color_T_left_ir @ point_left_ir"
            )
        else:
            equation = (
                "point_base = base_T_gripper @ gripper_T_wrist_color @ "
                "wrist_color_T_left_ir @ point_left_ir"
            )
        jobs.append(
            PreparedRun(
                camera_name=camera_name,
                frame_dir=frame,
                calibrations_dir=calibrations,
                output_dir=output_root / camera_name,
                calibration_path=calibration_path,
                foundation_stereo_dir=runtime[0],
                foundation_stereo_python=runtime[1],
                checkpoint_path=runtime[2],
                left_file=left_file,
                right_file=right_file,
                rgb_file=rgb_file,
                intrinsic_file=intrinsic_file,
                rgb_intrinsic_file=rgb_intrinsic_file,
                color_t_left_ir_file=color_t_left_ir_file,
                base_t_color=base_t_color,
                color_t_left_ir=color_t_left_ir,
                base_t_left_ir=base_t_left_ir,
                camera_provenance=dict(camera),
                left_size=left_size,
                right_size=right_size,
                rgb_size=rgb_size,
                stereo_intrinsics=stereo_intrinsics,
                rgb_intrinsics=rgb_intrinsics,
                baseline_m=baseline_m,
                transform_chain_equation=equation,
            )
        )
    return (jobs[0], jobs[1]), wrist_base_t_gripper, manifest


def _write_transform(path: Path, transform: np.ndarray) -> None:
    rows = [
        " ".join(f"{float(value):.17g}" for value in row)
        for row in transform
    ]
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_write_json(path: Path, value: Mapping[str, Any]) -> None:
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        temporary.write_text(
            json.dumps(value, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def build_command(
    prepared: PreparedRun,
    transform_path: Path,
    z_far_m: float,
    visualize: bool,
) -> list[str]:
    return [
        str(prepared.foundation_stereo_python),
        str(prepared.foundation_stereo_dir / "scripts" / "run_demo.py"),
        "--left_file",
        str(prepared.left_file),
        "--right_file",
        str(prepared.right_file),
        "--intrinsic_file",
        str(prepared.intrinsic_file),
        "--rgb_file",
        str(prepared.rgb_file),
        "--rgb_intrinsic_file",
        str(prepared.rgb_intrinsic_file),
        "--ir_to_rgb_extrinsic_file",
        str(prepared.color_t_left_ir_file),
        "--ckpt_dir",
        str(prepared.checkpoint_path),
        "--out_dir",
        str(prepared.output_dir),
        "--z_far",
        f"{z_far_m:.17g}",
        "--pointcloud_transform_file",
        str(transform_path),
        "--visualize_cloud",
        "1" if visualize else "0",
    ]


def _metadata(
    prepared: PreparedRun,
    command: Sequence[str],
    status: str,
    z_far_m: float,
) -> dict[str, Any]:
    run_demo_path = prepared.foundation_stereo_dir / "scripts" / "run_demo.py"
    config_path = prepared.checkpoint_path.parent / "cfg.yaml"
    checkpoint_stat = prepared.checkpoint_path.stat()
    return {
        "schema_version": 1,
        "status": status,
        "created_at_utc": datetime.datetime.now(
            datetime.timezone.utc
        ).isoformat(),
        "frame_bundle": str(prepared.frame_dir),
        "camera_name": prepared.camera_name,
        "calibration_file": str(prepared.calibration_path),
        "calibration_sha256": _sha256(prepared.calibration_path),
        "camera": dict(prepared.camera_provenance),
        "stereo": {
            "left_size": list(prepared.left_size),
            "right_size": list(prepared.right_size),
            "rgb_size": list(prepared.rgb_size),
            "left_intrinsic_matrix": prepared.stereo_intrinsics.tolist(),
            "rgb_intrinsic_matrix": prepared.rgb_intrinsics.tolist(),
            "baseline_m": prepared.baseline_m,
        },
        "pointcloud": {
            "coordinate_frame": "franka_base",
            "units": "meters",
            "source_coordinate_frame": (
                f"{prepared.camera_name}_left_ir_optical"
            ),
            "equation": prepared.transform_chain_equation,
            "z_far_m_in_left_ir_frame": z_far_m,
            "base_T_color": prepared.base_t_color.tolist(),
            "color_T_left_ir": prepared.color_t_left_ir.tolist(),
            "base_T_left_ir": prepared.base_t_left_ir.tolist(),
            "outputs": ["cloud.ply", "cloud_denoise.ply"],
        },
        "other_outputs": {
            "depth_meter.npy": "depth raster in the left-IR optical frame",
            "vis.png": "left image and disparity visualization",
        },
        "foundation_stereo": {
            "python": str(prepared.foundation_stereo_python),
            "run_demo": str(run_demo_path),
            "run_demo_sha256": _sha256(run_demo_path),
            "checkpoint": str(prepared.checkpoint_path),
            "checkpoint_size_bytes": checkpoint_stat.st_size,
            "checkpoint_mtime_ns": checkpoint_stat.st_mtime_ns,
            "config": str(config_path),
            "config_sha256": _sha256(config_path),
        },
        "foundation_stereo_command": list(command),
    }


def run_foundation_stereo(
    prepared: PreparedRun,
    z_far_m: float = 2.0,
    visualize: bool = False,
    dry_run: bool = False,
) -> list[str]:
    if not np.isfinite(z_far_m) or z_far_m <= 0.0:
        raise ValueError("z_far_m must be finite and positive")
    prepared.output_dir.mkdir(parents=True, exist_ok=True)
    transform_path = prepared.output_dir / "T_base_from_left_ir.txt"
    color_transform_path = prepared.output_dir / "T_base_from_color.txt"
    metadata_path = prepared.output_dir / POINTCLOUD_METADATA_FILENAME
    _write_transform(transform_path, prepared.base_t_left_ir)
    _write_transform(color_transform_path, prepared.base_t_color)
    command = build_command(
        prepared,
        transform_path=transform_path,
        z_far_m=z_far_m,
        visualize=visualize,
    )
    print("Running FoundationStereo:")
    print(f"  {shlex.join(command)}")
    if dry_run:
        _atomic_write_json(
            metadata_path,
            _metadata(prepared, command, "dry_run", z_far_m),
        )
        return command

    _atomic_write_json(
        metadata_path,
        _metadata(prepared, command, "running", z_far_m),
    )
    try:
        subprocess.run(
            command,
            cwd=prepared.foundation_stereo_dir,
            check=True,
        )
    except BaseException:
        _atomic_write_json(
            metadata_path,
            _metadata(prepared, command, "failed", z_far_m),
        )
        raise

    expected_outputs = (
        "vis.png",
        "depth_meter.npy",
        "cloud.ply",
        "cloud_denoise.ply",
    )
    missing = [
        name
        for name in expected_outputs
        if not (prepared.output_dir / name).is_file()
        or (prepared.output_dir / name).stat().st_size == 0
    ]
    if missing:
        _atomic_write_json(
            metadata_path,
            _metadata(prepared, command, "incomplete", z_far_m),
        )
        raise RuntimeError(
            "FoundationStereo did not create: " + ", ".join(missing)
        )
    _atomic_write_json(
        metadata_path,
        _metadata(prepared, command, "complete", z_far_m),
    )
    print(f"Saved Franka-base point clouds to {prepared.output_dir}")
    return command


def _import_open3d():
    try:
        import open3d as o3d
    except ImportError as exc:
        raise RuntimeError(
            "Open3D is required to merge and visualize the two point clouds"
        ) from exc
    return o3d


def merge_base_clouds(
    prepared_runs: Sequence[PreparedRun],
    output_path: str | Path,
    overlap_radius_m: float = DEFAULT_WRIST_OVERLAP_RADIUS_M,
) -> tuple[dict[str, int | float], Any, list[Any]]:
    """Fuse base-frame clouds while preferring wrist data in 3-D overlap."""

    if len(prepared_runs) != 2:
        raise ValueError("Exactly two prepared camera runs are required")
    camera_names = [prepared.camera_name for prepared in prepared_runs]
    if len(set(camera_names)) != len(camera_names):
        raise ValueError("Prepared camera names must be unique")
    if set(camera_names) != {"agentview", "wrist"}:
        raise ValueError("Wrist-priority fusion requires agentview and wrist")
    overlap_radius_m = float(overlap_radius_m)
    if not np.isfinite(overlap_radius_m) or overlap_radius_m <= 0.0:
        raise ValueError("overlap_radius_m must be finite and positive")

    o3d = _import_open3d()
    source_clouds: list[Any] = []
    points_by_camera: dict[str, np.ndarray] = {}
    colors_by_camera: dict[str, np.ndarray] = {}
    counts: dict[str, int | float] = {}
    for prepared in prepared_runs:
        cloud_path = prepared.output_dir / "cloud_denoise.ply"
        if not cloud_path.is_file():
            raise FileNotFoundError(
                f"{prepared.camera_name} denoised cloud not found: {cloud_path}"
            )
        cloud = o3d.io.read_point_cloud(str(cloud_path))
        points = np.asarray(cloud.points, dtype=np.float64)
        colors = np.asarray(cloud.colors, dtype=np.float64)
        if points.ndim != 2 or points.shape[1:] != (3,) or not len(points):
            raise ValueError(
                f"{prepared.camera_name} point cloud is empty or malformed"
            )
        if not np.all(np.isfinite(points)):
            raise ValueError(
                f"{prepared.camera_name} point cloud has non-finite XYZ values"
            )
        if colors.shape != points.shape or not np.all(np.isfinite(colors)):
            raise ValueError(
                f"{prepared.camera_name} point cloud is not fully RGB-painted"
            )
        points_by_camera[prepared.camera_name] = points.copy()
        colors_by_camera[prepared.camera_name] = colors.copy()
        source_clouds.append(cloud)
        counts[prepared.camera_name] = int(len(points))

    agentview_points = points_by_camera["agentview"]
    wrist_points = points_by_camera["wrist"]
    nearest_wrist_distance, _ = cKDTree(wrist_points).query(
        agentview_points,
        k=1,
        distance_upper_bound=overlap_radius_m,
        workers=-1,
    )
    agentview_overlaps_wrist = np.isfinite(nearest_wrist_distance)
    agentview_keep = ~agentview_overlaps_wrist
    retained_agentview_points = agentview_points[agentview_keep]
    retained_agentview_colors = colors_by_camera["agentview"][agentview_keep]
    counts["agentview_retained"] = int(agentview_keep.sum())
    counts["agentview_removed_by_wrist_overlap"] = int(
        agentview_overlaps_wrist.sum()
    )
    counts["wrist_retained"] = counts["wrist"]
    counts["overlap_radius_m"] = overlap_radius_m

    combined = o3d.geometry.PointCloud()
    combined.points = o3d.utility.Vector3dVector(
        np.concatenate([retained_agentview_points, wrist_points])
    )
    combined.colors = o3d.utility.Vector3dVector(
        np.concatenate(
            [retained_agentview_colors, colors_by_camera["wrist"]]
        )
    )
    counts["combined"] = int(len(combined.points))
    if counts["combined"] != (
        counts["agentview_retained"] + counts["wrist_retained"]
    ):
        raise RuntimeError("Combined point-cloud count is inconsistent")
    print(
        "Wrist-priority overlap filtering removed "
        f"{counts['agentview_removed_by_wrist_overlap']}/"
        f"{counts['agentview']} agentview points within "
        f"{overlap_radius_m * 1000.0:.3f} mm of wrist data."
    )

    destination = Path(output_path).expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(
        f".{destination.stem}.{uuid.uuid4().hex}.partial{destination.suffix}"
    )
    if not o3d.io.write_point_cloud(
        str(temporary), combined, write_ascii=False, compressed=True
    ):
        temporary.unlink(missing_ok=True)
        raise RuntimeError(f"Could not write combined point cloud: {destination}")
    os.replace(temporary, destination)
    return counts, combined, source_clouds


def _coordinate_frame(o3d: Any, transform: np.ndarray, size_m: float) -> Any:
    frame = o3d.geometry.TriangleMesh.create_coordinate_frame(
        size=size_m, origin=[0.0, 0.0, 0.0]
    )
    frame.transform(transform)
    return frame


def visualize_base_clouds(
    prepared_runs: Sequence[PreparedRun],
    base_t_gripper: np.ndarray,
    source_clouds: Sequence[Any],
) -> None:
    """Show fused base-frame geometry and the relevant coordinate axes."""

    if not source_clouds:
        raise ValueError("At least one point-cloud geometry is required")
    o3d = _import_open3d()
    geometries = list(source_clouds)
    geometries.extend(
        [
            _coordinate_frame(o3d, np.eye(4), 0.15),
            _coordinate_frame(o3d, base_t_gripper, 0.10),
        ]
    )
    for prepared in prepared_runs:
        geometries.extend(
            [
                _coordinate_frame(o3d, prepared.base_t_color, 0.075),
                _coordinate_frame(o3d, prepared.base_t_left_ir, 0.05),
            ]
        )

    print("Opening combined base-frame point-cloud viewer.")
    print("  XYZ axis colors: X=red, Y=green, Z=blue")
    print(
        "  Axis frames: Franka base (largest), gripper, both color cameras, "
        "and both left-IR cameras"
    )
    o3d.visualization.draw_geometries(
        geometries,
        window_name="Agentview + wrist point clouds in Franka base frame",
        width=1280,
        height=800,
    )


def _dual_metadata(
    prepared_runs: Sequence[PreparedRun],
    manifest: Mapping[str, Any],
    base_t_gripper: np.ndarray,
    commands: Sequence[Sequence[str]],
    status: str,
    z_far_m: float,
    overlap_radius_m: float,
    counts: Mapping[str, int | float] | None = None,
    error: str | None = None,
) -> dict[str, Any]:
    camera_metadata = {}
    for prepared in prepared_runs:
        camera_metadata[prepared.camera_name] = {
            "output_directory": prepared.camera_name,
            "calibration_file": str(prepared.calibration_path),
            "calibration_sha256": _sha256(prepared.calibration_path),
            "source_coordinate_frame": (
                f"{prepared.camera_name}_left_ir_optical"
            ),
            "transform_equation": prepared.transform_chain_equation,
            "base_T_color": prepared.base_t_color.tolist(),
            "color_T_left_ir": prepared.color_t_left_ir.tolist(),
            "base_T_left_ir": prepared.base_t_left_ir.tolist(),
            "denoised_point_count": (
                None if counts is None else counts.get(prepared.camera_name)
            ),
        }
    metadata: dict[str, Any] = {
        "schema_version": 1,
        "status": status,
        "created_at_utc": datetime.datetime.now(
            datetime.timezone.utc
        ).isoformat(),
        "frame_bundle": str(prepared_runs[0].frame_dir),
        "sample_index": manifest.get("sample_index"),
        "sample_selection": manifest.get("sample_selection"),
        "synchronization": manifest.get("timing"),
        "pointcloud": {
            "coordinate_frame": "franka_base",
            "units": "meters",
            "z_far_m_in_each_left_ir_frame": z_far_m,
            "base_T_gripper": base_t_gripper.tolist(),
            "base_T_gripper_time_reference": (
                "wrist infrared-left exposure; see wrist_pose_alignment"
            ),
            "wrist_pose_alignment": manifest.get("wrist_pose_alignment"),
            "camera_outputs": camera_metadata,
            "combined_output": COMBINED_POINTCLOUD_FILENAME,
            "combined_point_count": (
                None if counts is None else counts.get("combined")
            ),
            "merge": {
                "policy": "wrist_priority_nearest_neighbor",
                "overlap_radius_m": overlap_radius_m,
                "agentview_input_count": (
                    None if counts is None else counts.get("agentview")
                ),
                "agentview_retained_count": (
                    None
                    if counts is None
                    else counts.get("agentview_retained")
                ),
                "agentview_removed_by_wrist_overlap": (
                    None
                    if counts is None
                    else counts.get(
                        "agentview_removed_by_wrist_overlap"
                    )
                ),
                "wrist_input_count": (
                    None if counts is None else counts.get("wrist")
                ),
                "wrist_retained_count": (
                    None
                    if counts is None
                    else counts.get("wrist_retained")
                ),
            },
        },
        "visualization_axes": {
            "colors": {"x": "red", "y": "green", "z": "blue"},
            "frames": [
                "franka_base",
                "gripper",
                "agentview_color",
                "agentview_left_ir",
                "wrist_color",
                "wrist_left_ir",
            ],
        },
        "foundation_stereo_commands": [list(command) for command in commands],
    }
    if error is not None:
        metadata["error"] = error
    return metadata


def _record_visualization_status(
    metadata_path: Path,
    requested: bool,
    status: str,
    error: str | None = None,
) -> None:
    with metadata_path.open("r", encoding="utf-8") as stream:
        metadata = json.load(stream)
    metadata["visualization"] = {
        "requested": requested,
        "status": status,
    }
    if error is not None:
        metadata["visualization"]["error"] = error
    _atomic_write_json(metadata_path, metadata)


def run_dual_foundation_stereo(
    prepared_runs: Sequence[PreparedRun],
    base_t_gripper: np.ndarray,
    manifest: Mapping[str, Any],
    z_far_m: float = 2.0,
    overlap_radius_m: float = DEFAULT_WRIST_OVERLAP_RADIUS_M,
    visualize: bool = True,
    dry_run: bool = False,
) -> list[list[str]]:
    """Run both cameras and fuse them with wrist priority in the base frame."""

    if len(prepared_runs) != 2:
        raise ValueError("Exactly two prepared camera runs are required")
    if not np.isfinite(z_far_m) or z_far_m <= 0.0:
        raise ValueError("z_far_m must be finite and positive")
    overlap_radius_m = float(overlap_radius_m)
    if not np.isfinite(overlap_radius_m) or overlap_radius_m <= 0.0:
        raise ValueError("overlap_radius_m must be finite and positive")
    base_t_gripper = _validate_transform(base_t_gripper, "base_T_gripper")
    output_root = prepared_runs[0].output_dir.parent
    if any(prepared.output_dir.parent != output_root for prepared in prepared_runs):
        raise ValueError("Both camera outputs must share one output directory")
    output_root.mkdir(parents=True, exist_ok=True)
    metadata_path = output_root / DUAL_POINTCLOUD_METADATA_FILENAME
    commands: list[list[str]] = []
    timing = manifest.get("timing")
    if isinstance(timing, Mapping):
        for label, key in (
            (
                "agentview/wrist left-IR exposure skew",
                "wrist_minus_agentview_infrared_left_timestamp_ms",
            ),
            (
                "wrist RGB/left-IR exposure skew",
                "wrist_rgb_minus_infrared_left_timestamp_ms",
            ),
        ):
            value = timing.get(key)
            if value is not None and abs(float(value)) > 20.0:
                print(
                    f"WARNING: {label} is {float(value):.3f} ms; moving "
                    "surfaces may ghost or have shifted RGB colors.",
                    file=sys.stderr,
                )
    _atomic_write_json(
        metadata_path,
        _dual_metadata(
            prepared_runs,
            manifest,
            base_t_gripper,
            commands,
            "running",
            z_far_m,
            overlap_radius_m,
        ),
    )
    try:
        for prepared in prepared_runs:
            print(f"\n[{prepared.camera_name}]", flush=True)
            commands.append(
                build_command(
                    prepared,
                    transform_path=(
                        prepared.output_dir / "T_base_from_left_ir.txt"
                    ),
                    z_far_m=z_far_m,
                    visualize=False,
                )
            )
            run_foundation_stereo(
                prepared,
                z_far_m=z_far_m,
                visualize=False,
                dry_run=dry_run,
            )
        if dry_run:
            _atomic_write_json(
                metadata_path,
                _dual_metadata(
                    prepared_runs,
                    manifest,
                    base_t_gripper,
                    commands,
                    "dry_run",
                    z_far_m,
                    overlap_radius_m,
                ),
            )
            return commands

        combined_path = output_root / COMBINED_POINTCLOUD_FILENAME
        counts, combined, _source_clouds = merge_base_clouds(
            prepared_runs,
            combined_path,
            overlap_radius_m=overlap_radius_m,
        )
        _atomic_write_json(
            metadata_path,
            _dual_metadata(
                prepared_runs,
                manifest,
                base_t_gripper,
                commands,
                "complete",
                z_far_m,
                overlap_radius_m,
                counts=counts,
            ),
        )
    except BaseException as exc:
        _atomic_write_json(
            metadata_path,
            _dual_metadata(
                prepared_runs,
                manifest,
                base_t_gripper,
                commands,
                "failed",
                z_far_m,
                overlap_radius_m,
                error=f"{type(exc).__name__}: {exc}",
            ),
        )
        raise

    print(f"Saved combined Franka-base cloud to {combined_path}")
    if visualize:
        try:
            visualize_base_clouds(
                prepared_runs, base_t_gripper, [combined]
            )
        except Exception as exc:
            _record_visualization_status(
                metadata_path,
                requested=True,
                status="failed",
                error=f"{type(exc).__name__}: {exc}",
            )
            print(
                f"WARNING: point-cloud visualization failed: {exc}",
                file=sys.stderr,
            )
            return commands
        _record_visualization_status(
            metadata_path, requested=True, status="closed"
        )
    else:
        _record_visualization_status(
            metadata_path, requested=False, status="disabled"
        )
    return commands


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run FoundationStereo on an exported GELLO frame bundle and "
            "write RGB-painted point clouds in the Franka base frame. A "
            "dual bundle runs both cameras, then removes overlapping "
            "agentview points in favor of wrist data."
        )
    )
    parser.add_argument(
        "frame_dir",
        type=Path,
        help=(
            "Dual sample folder from zarr_to_intrinsics.py, or a legacy "
            "agentview_frame_<index> folder."
        ),
    )
    parser.add_argument(
        "calibrations_dir",
        type=Path,
        help=(
            f"Folder containing {AGENTVIEW_CALIBRATION_FILENAME} and, for "
            f"dual input, {WRIST_CALIBRATION_FILENAME}."
        ),
    )
    parser.add_argument("output_dir", type=Path, help="Output directory.")
    parser.add_argument(
        "--z-far",
        type=float,
        default=2.0,
        help="Maximum left-IR camera depth in metres (default: 2).",
    )
    parser.add_argument(
        "--overlap-radius",
        type=float,
        default=DEFAULT_WRIST_OVERLAP_RADIUS_M,
        help=(
            "Remove agentview points within this many metres of wrist points "
            "in the combined cloud (default: 0.01)."
        ),
    )
    parser.add_argument(
        "--visualize",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Open the combined viewer with XYZ axes (default: enabled; use "
            "--no-visualize for headless execution)."
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate inputs and write transforms without running inference.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = _parse_args(argv)
    try:
        frame_dir = Path(args.frame_dir).expanduser()
        if (frame_dir / "bundle_metadata.json").is_file():
            prepared_runs, base_t_gripper, manifest = prepare_dual_runs(
                frame_dir,
                args.calibrations_dir,
                args.output_dir,
            )
            run_dual_foundation_stereo(
                prepared_runs,
                base_t_gripper,
                manifest,
                z_far_m=args.z_far,
                overlap_radius_m=args.overlap_radius,
                visualize=args.visualize,
                dry_run=args.dry_run,
            )
        else:
            prepared = prepare_run(
                frame_dir,
                args.calibrations_dir,
                args.output_dir,
            )
            run_foundation_stereo(
                prepared,
                z_far_m=args.z_far,
                visualize=args.visualize,
                dry_run=args.dry_run,
            )
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
