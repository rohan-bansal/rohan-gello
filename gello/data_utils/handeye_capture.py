"""Helpers for collecting franka-handeye-compatible ChArUco datasets."""

from __future__ import annotations

import json
import os
import re
import shutil
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import cv2
import numpy as np
import yaml
from scipy.spatial.transform import Rotation


_POSE_DIRECTORY_PATTERN = re.compile(r"pose_(\d+)$")


@dataclass(frozen=True)
class CharucoDetection:
    """Pose of the ChArUco target in the color-camera optical frame."""

    valid: bool
    rvec: Optional[np.ndarray] = None
    tvec: Optional[np.ndarray] = None
    corners: Optional[np.ndarray] = None
    corner_ids: Optional[np.ndarray] = None


class RisingEdge:
    """Convert a level-triggered button value into one event per press."""

    def __init__(self) -> None:
        self._previous = False

    def update(self, current: Any) -> bool:
        current = bool(current)
        rising = current and not self._previous
        self._previous = current
        return rising


@dataclass(frozen=True)
class CaptureReadiness:
    """Result of checking whether a calibration pose is safe to capture."""

    ready: bool
    status: str
    rejection_reason: str
    max_joint_speed: float
    settle_remaining_seconds: float


class CaptureStabilityGate:
    """Require clutch release, a settle delay, and low measured joint speed."""

    def __init__(
        self,
        settle_seconds: float = 0.5,
        max_joint_speed: float = 0.05,
    ) -> None:
        settle_seconds = float(settle_seconds)
        max_joint_speed = float(max_joint_speed)
        if not np.isfinite(settle_seconds) or settle_seconds < 0.0:
            raise ValueError("settle_seconds must be finite and non-negative")
        if not np.isfinite(max_joint_speed) or max_joint_speed < 0.0:
            raise ValueError("max_joint_speed must be finite and non-negative")
        self.settle_seconds = settle_seconds
        self.max_joint_speed = max_joint_speed
        self._released_since: Optional[float] = None

    def update(
        self,
        engaged: bool,
        joint_velocities: Sequence[float],
        now: Optional[float] = None,
    ) -> CaptureReadiness:
        joint_velocities = np.asarray(joint_velocities, dtype=np.float64).reshape(-1)
        if joint_velocities.size == 0 or not np.all(np.isfinite(joint_velocities)):
            raise ValueError("joint_velocities must contain finite values")
        max_measured_speed = float(np.max(np.abs(joint_velocities)))
        now = time.monotonic() if now is None else float(now)
        if not np.isfinite(now):
            raise ValueError("now must be finite")

        if bool(engaged):
            self._released_since = None
            return CaptureReadiness(
                ready=False,
                status="MOVING / CLUTCH HELD",
                rejection_reason="release side grip first",
                max_joint_speed=max_measured_speed,
                settle_remaining_seconds=self.settle_seconds,
            )

        if self._released_since is None:
            self._released_since = now
        settle_remaining = max(
            0.0,
            self.settle_seconds - (now - self._released_since),
        )
        if settle_remaining > 0.0:
            return CaptureReadiness(
                ready=False,
                status=f"SETTLING {settle_remaining:.1f}s",
                rejection_reason=(
                    f"wait {settle_remaining:.1f}s for the robot to settle"
                ),
                max_joint_speed=max_measured_speed,
                settle_remaining_seconds=settle_remaining,
            )
        if max_measured_speed > self.max_joint_speed:
            return CaptureReadiness(
                ready=False,
                status=f"WAITING: JOINT SPEED {max_measured_speed:.3f} rad/s",
                rejection_reason=(
                    f"joint speed {max_measured_speed:.3f} rad/s exceeds "
                    f"{self.max_joint_speed:.3f} rad/s"
                ),
                max_joint_speed=max_measured_speed,
                settle_remaining_seconds=0.0,
            )
        return CaptureReadiness(
            ready=True,
            status="READY TO CAPTURE",
            rejection_reason="",
            max_joint_speed=max_measured_speed,
            settle_remaining_seconds=0.0,
        )


class CharucoPoseDetector:
    """Load franka-handeye board parameters and estimate board pose."""

    MINIMUM_POSE_CORNERS = 6

    def __init__(self, params_path: str | Path) -> None:
        self.params_path = Path(params_path).expanduser().resolve()
        if not self.params_path.is_file():
            raise FileNotFoundError(
                f"ChArUco board parameters not found: {self.params_path}"
            )
        with self.params_path.open("r", encoding="utf-8") as stream:
            params = yaml.safe_load(stream)
        if not isinstance(params, Mapping):
            raise ValueError("ChArUco board parameters must be a mapping")

        board_size = tuple(int(value) for value in params["board_size"])
        if len(board_size) != 2 or min(board_size) < 2:
            raise ValueError("board_size must contain two values >= 2")
        square_length = float(params["square_length"])
        marker_length = float(params["marker_length"])
        if not 0.0 < marker_length < square_length:
            raise ValueError(
                "marker_length and square_length must satisfy "
                "0 < marker_length < square_length"
            )

        if not hasattr(cv2, "aruco"):
            raise RuntimeError(
                "OpenCV was built without aruco/ChArUco support"
            )
        self.board_size = board_size
        self.square_length = square_length
        self.marker_length = marker_length
        self.minimum_pose_corners = self.MINIMUM_POSE_CORNERS
        self.dictionary = cv2.aruco.getPredefinedDictionary(
            cv2.aruco.DICT_6X6_250
        )
        self.board = cv2.aruco.CharucoBoard(
            self.board_size,
            self.square_length,
            self.marker_length,
            self.dictionary,
        )

        self._modern_detector = None
        if hasattr(cv2.aruco, "CharucoDetector"):
            self._modern_detector = cv2.aruco.CharucoDetector(self.board)
        else:
            self._legacy_detector_parameters = cv2.aruco.DetectorParameters()

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "board_size": list(self.board_size),
            "square_length": self.square_length,
            "marker_length": self.marker_length,
            "dictionary": "DICT_6X6_250",
            "minimum_pose_corners": self.minimum_pose_corners,
        }

    def detect(
        self,
        image_bgr: np.ndarray,
        camera_matrix: np.ndarray,
        distortion_coefficients: np.ndarray,
    ) -> CharucoDetection:
        image_bgr = _validate_color_image(image_bgr)
        camera_matrix = _validate_camera_matrix(camera_matrix)
        distortion_coefficients = np.asarray(
            distortion_coefficients, dtype=np.float64
        ).reshape(-1)
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

        if self._modern_detector is not None:
            corners, corner_ids, _, _ = self._modern_detector.detectBoard(gray)
            if (
                corners is None
                or corner_ids is None
                or len(corners) < self.minimum_pose_corners
            ):
                return CharucoDetection(False, corners=corners, corner_ids=corner_ids)
            object_points, image_points = self.board.matchImagePoints(
                corners, corner_ids
            )
            try:
                valid, rvec, tvec = cv2.solvePnP(
                    np.asarray(object_points, dtype=np.float32),
                    np.asarray(image_points, dtype=np.float32),
                    camera_matrix,
                    distortion_coefficients,
                    flags=cv2.SOLVEPNP_ITERATIVE,
                )
            except cv2.error:
                return CharucoDetection(
                    False,
                    corners=corners,
                    corner_ids=corner_ids,
                )
        else:
            marker_corners, marker_ids, _ = cv2.aruco.detectMarkers(
                gray,
                self.dictionary,
                parameters=self._legacy_detector_parameters,
            )
            if marker_ids is None or len(marker_ids) == 0:
                return CharucoDetection(False)
            _, corners, corner_ids = cv2.aruco.interpolateCornersCharuco(
                marker_corners, marker_ids, gray, self.board
            )
            if (
                corners is None
                or corner_ids is None
                or len(corners) < self.minimum_pose_corners
            ):
                return CharucoDetection(False, corners=corners, corner_ids=corner_ids)
            try:
                valid, rvec, tvec = cv2.aruco.estimatePoseCharucoBoard(
                    corners,
                    corner_ids,
                    self.board,
                    camera_matrix,
                    distortion_coefficients,
                    None,
                    None,
                )
            except cv2.error:
                return CharucoDetection(
                    False,
                    corners=corners,
                    corner_ids=corner_ids,
                )

        if not valid:
            return CharucoDetection(False, corners=corners, corner_ids=corner_ids)
        rvec = np.asarray(rvec, dtype=np.float64).reshape(3, 1)
        tvec = np.asarray(tvec, dtype=np.float64).reshape(3, 1)
        if not np.all(np.isfinite(rvec)) or not np.all(np.isfinite(tvec)):
            return CharucoDetection(False, corners=corners, corner_ids=corner_ids)
        return CharucoDetection(
            True,
            rvec=rvec,
            tvec=tvec,
            corners=np.asarray(corners),
            corner_ids=np.asarray(corner_ids),
        )

    def annotate(
        self,
        image_bgr: np.ndarray,
        detection: CharucoDetection,
        camera_matrix: np.ndarray,
        distortion_coefficients: np.ndarray,
        axis_length: float = 0.1,
    ) -> np.ndarray:
        output = _validate_color_image(image_bgr).copy()
        if (
            detection.corners is not None
            and detection.corner_ids is not None
            and hasattr(cv2.aruco, "drawDetectedCornersCharuco")
        ):
            cv2.aruco.drawDetectedCornersCharuco(
                output,
                np.asarray(detection.corners, dtype=np.float32).reshape(
                    -1, 1, 2
                ),
                np.asarray(detection.corner_ids, dtype=np.int32).reshape(-1, 1),
            )
        if detection.valid:
            cv2.drawFrameAxes(
                output,
                _validate_camera_matrix(camera_matrix),
                np.asarray(distortion_coefficients, dtype=np.float64).reshape(-1),
                detection.rvec,
                detection.tvec,
                float(axis_length),
            )
        return output


def rgb_to_bgr(image_rgb: np.ndarray) -> np.ndarray:
    """Convert GELLO's RGB camera output to OpenCV's BGR convention."""
    image_rgb = _validate_color_image(image_rgb)
    return np.ascontiguousarray(image_rgb[:, :, ::-1])


def eef_pose_to_matrix(
    position: Sequence[float], quaternion_xyzw: Sequence[float]
) -> np.ndarray:
    """Build row-major base-from-EE (``O_T_EE``) from a GELLO observation."""
    position = np.asarray(position, dtype=np.float64).reshape(-1)
    quaternion_xyzw = np.asarray(quaternion_xyzw, dtype=np.float64).reshape(-1)
    if position.shape != (3,) or quaternion_xyzw.shape != (4,):
        raise ValueError("EEF position/quaternion must have shapes (3,) and (4,)")
    if not np.all(np.isfinite(position)) or not np.all(
        np.isfinite(quaternion_xyzw)
    ):
        raise ValueError("EEF position/quaternion must be finite")
    norm = float(np.linalg.norm(quaternion_xyzw))
    if norm < 1e-9:
        raise ValueError("EEF quaternion must have nonzero norm")

    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = Rotation.from_quat(
        quaternion_xyzw / norm
    ).as_matrix()
    transform[:3, 3] = position
    return transform


def extract_color_calibration(
    camera_calibration: Mapping[str, Any],
    image_shape: Optional[Sequence[int]] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract OpenCV K/D for the native RealSense color image."""
    try:
        color = camera_calibration["streams"]["color"]
        camera_matrix = _validate_camera_matrix(color["intrinsic_matrix"])
        distortion = np.asarray(
            color["distortion_coefficients"], dtype=np.float64
        ).reshape(-1)
    except (KeyError, TypeError) as exc:
        raise ValueError("Missing RealSense color-stream calibration") from exc
    if not np.all(np.isfinite(distortion)):
        raise ValueError("Color distortion coefficients must be finite")

    if image_shape is not None:
        if len(image_shape) < 2:
            raise ValueError("image_shape must contain height and width")
        image_height, image_width = int(image_shape[0]), int(image_shape[1])
        calibration_size = (int(color["height"]), int(color["width"]))
        if (image_height, image_width) != calibration_size:
            raise ValueError(
                "Color calibration resolution does not match image: "
                f"{calibration_size} != {(image_height, image_width)}"
            )
    return camera_matrix.copy(), distortion.copy()


def next_pose_index(root: str | Path) -> int:
    """Return one greater than the largest existing ``pose_N`` suffix."""
    root = Path(root)
    indices = []
    if root.exists():
        for path in root.iterdir():
            match = _POSE_DIRECTORY_PATTERN.fullmatch(path.name)
            if path.is_dir() and match:
                indices.append(int(match.group(1)))
    return max(indices, default=-1) + 1


def build_capture_record(
    joint_pose: Sequence[float],
    o_t_ee: np.ndarray,
    camera_matrix: np.ndarray,
    distortion_coefficients: np.ndarray,
    detection: CharucoDetection,
    capture_metadata: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    """Build the exact JSON schema consumed by franka-handeye."""
    joint_pose = np.asarray(joint_pose, dtype=np.float64).reshape(-1)
    if joint_pose.shape != (7,) or not np.all(np.isfinite(joint_pose)):
        raise ValueError("joint_pose must contain seven finite values")
    o_t_ee = np.asarray(o_t_ee, dtype=np.float64)
    if o_t_ee.shape != (4, 4) or not np.all(np.isfinite(o_t_ee)):
        raise ValueError("O_T_EE must be a finite 4x4 matrix")
    if not np.allclose(o_t_ee[3], [0.0, 0.0, 0.0, 1.0], atol=1e-8):
        raise ValueError("O_T_EE has an invalid homogeneous row")
    rotation = o_t_ee[:3, :3]
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5) or not np.isclose(
        np.linalg.det(rotation), 1.0, atol=1e-5
    ):
        raise ValueError("O_T_EE rotation must be right-handed and orthonormal")

    camera_matrix = _validate_camera_matrix(camera_matrix)
    distortion_coefficients = np.asarray(
        distortion_coefficients, dtype=np.float64
    ).reshape(-1)
    record: dict[str, Any] = {
        "joint_pose": joint_pose.tolist(),
        "O_T_EE": o_t_ee.reshape(-1, order="C").tolist(),
        "camera_intrinsics": camera_matrix.tolist(),
        "dist_coeffs": distortion_coefficients.tolist(),
        "charuco_detected": bool(detection.valid),
    }
    if detection.valid:
        if detection.rvec is None or detection.tvec is None:
            raise ValueError("Valid ChArUco detection is missing rvec/tvec")
        record["T_cam_target_rvec"] = np.asarray(
            detection.rvec, dtype=np.float64
        ).reshape(3, 1).tolist()
        record["T_cam_target_tvec"] = np.asarray(
            detection.tvec, dtype=np.float64
        ).reshape(3, 1).tolist()
    if capture_metadata:
        record["capture_metadata"] = _json_safe(capture_metadata)
    return record


class HandEyeDatasetWriter:
    """Atomically append captures without overwriting existing pose folders."""

    def __init__(
        self,
        root: str | Path,
        board_params_path: Optional[str | Path] = None,
    ) -> None:
        self.root = Path(root).expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self._created_this_run: list[Path] = []
        if board_params_path is not None:
            source = Path(board_params_path).expanduser().resolve()
            destination = self.root / "calibration_board_parameters.yaml"
            if destination.exists():
                if destination.read_bytes() != source.read_bytes():
                    raise ValueError(
                        "Dataset already contains different board parameters"
                    )
            else:
                shutil.copy2(source, destination)

    @property
    def pose_count(self) -> int:
        return sum(
            1
            for path in self.root.iterdir()
            if path.is_dir() and _POSE_DIRECTORY_PATTERN.fullmatch(path.name)
        )

    def save(
        self,
        image_bgr: np.ndarray,
        joint_pose: Sequence[float],
        o_t_ee: np.ndarray,
        camera_matrix: np.ndarray,
        distortion_coefficients: np.ndarray,
        detection: CharucoDetection,
        capture_metadata: Optional[Mapping[str, Any]] = None,
    ) -> Path:
        if not detection.valid:
            raise ValueError("Refusing to save a capture without ChArUco detection")
        image_bgr = _validate_color_image(image_bgr)
        record = build_capture_record(
            joint_pose=joint_pose,
            o_t_ee=o_t_ee,
            camera_matrix=camera_matrix,
            distortion_coefficients=distortion_coefficients,
            detection=detection,
            capture_metadata=capture_metadata,
        )

        index = next_pose_index(self.root)
        final_path = self.root / f"pose_{index:02d}"
        temporary_path = self.root / f".{final_path.name}.{uuid.uuid4().hex}.tmp"
        temporary_path.mkdir()
        try:
            if not cv2.imwrite(str(temporary_path / "image.png"), image_bgr):
                raise OSError("cv2.imwrite failed for calibration image")
            with (temporary_path / "data.json").open(
                "w", encoding="utf-8"
            ) as stream:
                json.dump(record, stream, indent=4, allow_nan=False)
            if final_path.exists():
                raise FileExistsError(f"Capture already exists: {final_path}")
            os.replace(temporary_path, final_path)
        except BaseException:
            shutil.rmtree(temporary_path, ignore_errors=True)
            raise
        self._created_this_run.append(final_path)
        return final_path

    def undo_last_capture(self) -> Optional[Path]:
        """Delete only the newest capture created by this writer instance."""
        while self._created_this_run:
            path = self._created_this_run.pop()
            if path.exists():
                shutil.rmtree(path)
                return path
        return None


def _validate_color_image(image: np.ndarray) -> np.ndarray:
    image = np.asarray(image)
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Color image must have shape HxWx3")
    if image.dtype != np.uint8:
        raise ValueError("Color image must use uint8 pixels")
    return image


def _validate_camera_matrix(camera_matrix: Any) -> np.ndarray:
    camera_matrix = np.asarray(camera_matrix, dtype=np.float64)
    if camera_matrix.shape != (3, 3) or not np.all(np.isfinite(camera_matrix)):
        raise ValueError("Camera intrinsic matrix must be a finite 3x3 matrix")
    if camera_matrix[0, 0] <= 0.0 or camera_matrix[1, 1] <= 0.0:
        raise ValueError("Camera focal lengths must be positive")
    if not np.allclose(camera_matrix[2], [0.0, 0.0, 1.0], atol=1e-8):
        raise ValueError("Camera intrinsic matrix has an invalid bottom row")
    return camera_matrix


def _json_safe(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return value
