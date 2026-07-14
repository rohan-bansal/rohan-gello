"""ArUco GridBoard capture and fixed-camera eye-to-hand calibration."""

from __future__ import annotations

import datetime
import hashlib
import json
import os
import re
import shutil
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import cv2
import numpy as np
import yaml
from scipy.spatial.transform import Rotation


_POSE_DIRECTORY_PATTERN = re.compile(r"pose_(\d+)$")
_METHODS = {
    "TSAI": cv2.CALIB_HAND_EYE_TSAI,
    "PARK": cv2.CALIB_HAND_EYE_PARK,
    "HORAUD": cv2.CALIB_HAND_EYE_HORAUD,
    "ANDREFF": cv2.CALIB_HAND_EYE_ANDREFF,
    "DANIILIDIS": cv2.CALIB_HAND_EYE_DANIILIDIS,
}
_DUPLICATE_TRANSLATION_M = 0.005
_DUPLICATE_ROTATION_DEG = 2.0
_MIN_SIGNIFICANT_ROTATION_DEG = 5.0
_MIN_MAX_ROTATION_DEG = 15.0
_MIN_AXIS_SCORE = 0.03
_MIN_EXCITATION_SIGMA = 0.05


@dataclass(frozen=True)
class ArucoGridDetection:
    """Pose of an ArUco GridBoard in a camera optical frame."""

    valid: bool
    rvec: Optional[np.ndarray] = None
    tvec: Optional[np.ndarray] = None
    marker_corners: tuple[np.ndarray, ...] = ()
    marker_ids: Optional[np.ndarray] = None
    reprojection_error_px: Optional[float] = None
    rejection_reason: str = ""

    @property
    def marker_count(self) -> int:
        return 0 if self.marker_ids is None else int(self.marker_ids.size)


class ArucoGridPoseDetector:
    """Detect a metric OpenCV ArUco GridBoard and estimate its pose."""

    def __init__(self, params_path: str | Path) -> None:
        self.params_path = Path(params_path).expanduser().resolve()
        if not self.params_path.is_file():
            raise FileNotFoundError(
                f"ArUco GridBoard parameters not found: {self.params_path}"
            )
        with self.params_path.open("r", encoding="utf-8") as stream:
            params = yaml.safe_load(stream)
        if not isinstance(params, Mapping):
            raise ValueError("ArUco GridBoard parameters must be a mapping")
        if not hasattr(cv2, "aruco"):
            raise RuntimeError("OpenCV was built without ArUco support")

        self.dictionary_name = str(params["dictionary"])
        dictionary_id = getattr(cv2.aruco, self.dictionary_name, None)
        if not isinstance(dictionary_id, int):
            raise ValueError(
                f"Unknown OpenCV ArUco dictionary: {self.dictionary_name}"
            )
        self.markers_x = int(params["markers_x"])
        self.markers_y = int(params["markers_y"])
        self.first_marker_id = int(params.get("first_marker_id", 0))
        self.marker_length = float(params["marker_length"])
        self.marker_separation = float(params["marker_separation"])
        self.minimum_markers = int(params.get("minimum_markers", 4))
        self.max_reprojection_error_px = float(
            params.get("max_reprojection_error_px", 2.0)
        )
        self._validate_parameters()

        self.dictionary = cv2.aruco.getPredefinedDictionary(dictionary_id)
        marker_ids = np.arange(
            self.first_marker_id,
            self.first_marker_id + self.markers_x * self.markers_y,
            dtype=np.int32,
        )
        self.board = cv2.aruco.GridBoard(
            (self.markers_x, self.markers_y),
            self.marker_length,
            self.marker_separation,
            self.dictionary,
            marker_ids,
        )
        self.board_marker_ids = np.asarray(
            self.board.getIds(), dtype=np.int32
        ).reshape(-1)
        self._board_marker_id_set = set(self.board_marker_ids.tolist())

        detector_parameters = cv2.aruco.DetectorParameters()
        detector_parameters.cornerRefinementMethod = (
            cv2.aruco.CORNER_REFINE_SUBPIX
        )
        self._detector = cv2.aruco.ArucoDetector(
            self.dictionary,
            detector_parameters,
        )

    def _validate_parameters(self) -> None:
        if self.markers_x <= 0 or self.markers_y <= 0:
            raise ValueError("markers_x and markers_y must be positive")
        marker_count = self.markers_x * self.markers_y
        if self.first_marker_id < 0:
            raise ValueError("first_marker_id must be non-negative")
        if self.marker_length <= 0.0 or not np.isfinite(self.marker_length):
            raise ValueError("marker_length must be finite and positive")
        if self.marker_separation < 0.0 or not np.isfinite(
            self.marker_separation
        ):
            raise ValueError(
                "marker_separation must be finite and non-negative"
            )
        if not 1 <= self.minimum_markers <= marker_count:
            raise ValueError(
                "minimum_markers must be between one and the board marker count"
            )
        if (
            self.max_reprojection_error_px <= 0.0
            or not np.isfinite(self.max_reprojection_error_px)
        ):
            raise ValueError(
                "max_reprojection_error_px must be finite and positive"
            )

    @property
    def parameters(self) -> dict[str, Any]:
        width = (
            self.markers_x * self.marker_length
            + (self.markers_x - 1) * self.marker_separation
        )
        height = (
            self.markers_y * self.marker_length
            + (self.markers_y - 1) * self.marker_separation
        )
        return {
            "target_type": "aruco_gridboard",
            "dictionary": self.dictionary_name,
            "markers_x": self.markers_x,
            "markers_y": self.markers_y,
            "first_marker_id": self.first_marker_id,
            "marker_ids": self.board_marker_ids.tolist(),
            "marker_length": self.marker_length,
            "marker_separation": self.marker_separation,
            "minimum_markers": self.minimum_markers,
            "max_reprojection_error_px": self.max_reprojection_error_px,
            "metric_extent": {
                "width": width,
                "height": height,
                "units": "meters",
            },
        }

    def detect(
        self,
        image_bgr: np.ndarray,
        camera_matrix: np.ndarray,
        distortion_coefficients: np.ndarray,
    ) -> ArucoGridDetection:
        image_bgr = _validate_color_image(image_bgr)
        camera_matrix = _validate_camera_matrix(camera_matrix)
        distortion_coefficients = _validate_distortion(
            distortion_coefficients
        )
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        marker_corners, marker_ids, _ = self._detector.detectMarkers(gray)
        if marker_ids is None or len(marker_ids) == 0:
            return ArucoGridDetection(
                False,
                rejection_reason="no GridBoard markers detected",
            )

        filtered = [
            (corner, int(marker_id))
            for corner, marker_id in zip(
                marker_corners, marker_ids.reshape(-1)
            )
            if int(marker_id) in self._board_marker_id_set
        ]
        filtered.sort(key=lambda item: item[1])
        corners = tuple(item[0] for item in filtered)
        ids = np.asarray(
            [item[1] for item in filtered], dtype=np.int32
        ).reshape(-1, 1)
        if len(corners) < self.minimum_markers:
            return ArucoGridDetection(
                False,
                marker_corners=corners,
                marker_ids=ids,
                rejection_reason=(
                    f"detected {len(corners)} board markers; need "
                    f"{self.minimum_markers}"
                ),
            )

        object_points, image_points = self.board.matchImagePoints(corners, ids)
        object_points = np.asarray(object_points, dtype=np.float32)
        image_points = np.asarray(image_points, dtype=np.float32)
        try:
            valid, rvec, tvec = cv2.solvePnP(
                object_points,
                image_points,
                camera_matrix,
                distortion_coefficients,
                flags=cv2.SOLVEPNP_ITERATIVE,
            )
            if valid and hasattr(cv2, "solvePnPRefineLM"):
                rvec, tvec = cv2.solvePnPRefineLM(
                    object_points,
                    image_points,
                    camera_matrix,
                    distortion_coefficients,
                    rvec,
                    tvec,
                )
        except cv2.error as exc:
            return ArucoGridDetection(
                False,
                marker_corners=corners,
                marker_ids=ids,
                rejection_reason=f"solvePnP failed: {exc}",
            )
        if not valid:
            return ArucoGridDetection(
                False,
                marker_corners=corners,
                marker_ids=ids,
                rejection_reason="solvePnP did not find a board pose",
            )

        rvec = np.asarray(rvec, dtype=np.float64).reshape(3, 1)
        tvec = np.asarray(tvec, dtype=np.float64).reshape(3, 1)
        if not np.all(np.isfinite(rvec)) or not np.all(np.isfinite(tvec)):
            return ArucoGridDetection(
                False,
                marker_corners=corners,
                marker_ids=ids,
                rejection_reason="board pose contains non-finite values",
            )
        if float(tvec[2, 0]) <= 0.0:
            return ArucoGridDetection(
                False,
                marker_corners=corners,
                marker_ids=ids,
                rejection_reason="board pose is behind the camera",
            )

        projected, _ = cv2.projectPoints(
            object_points,
            rvec,
            tvec,
            camera_matrix,
            distortion_coefficients,
        )
        residuals = projected.reshape(-1, 2) - image_points.reshape(-1, 2)
        reprojection_error = float(
            np.sqrt(np.mean(np.sum(residuals * residuals, axis=1)))
        )
        if (
            not np.isfinite(reprojection_error)
            or reprojection_error > self.max_reprojection_error_px
        ):
            return ArucoGridDetection(
                False,
                rvec=rvec,
                tvec=tvec,
                marker_corners=corners,
                marker_ids=ids,
                reprojection_error_px=reprojection_error,
                rejection_reason=(
                    f"reprojection error {reprojection_error:.2f}px exceeds "
                    f"{self.max_reprojection_error_px:.2f}px"
                ),
            )
        return ArucoGridDetection(
            True,
            rvec=rvec,
            tvec=tvec,
            marker_corners=corners,
            marker_ids=ids,
            reprojection_error_px=reprojection_error,
        )

    def annotate(
        self,
        image_bgr: np.ndarray,
        detection: ArucoGridDetection,
        camera_matrix: np.ndarray,
        distortion_coefficients: np.ndarray,
    ) -> np.ndarray:
        output = _validate_color_image(image_bgr).copy()
        if detection.marker_count:
            cv2.aruco.drawDetectedMarkers(
                output,
                list(detection.marker_corners),
                np.asarray(detection.marker_ids, dtype=np.int32).reshape(-1, 1),
            )
        if detection.valid:
            cv2.drawFrameAxes(
                output,
                _validate_camera_matrix(camera_matrix),
                _validate_distortion(distortion_coefficients),
                detection.rvec,
                detection.tvec,
                self.marker_length * 2.0,
            )
        return output


class EyeToHandDatasetWriter:
    """Atomically append agentview eye-to-hand captures."""

    def __init__(
        self,
        root: str | Path,
        board_params_path: str | Path,
        detector: ArucoGridPoseDetector,
        camera_calibration: Mapping[str, Any],
        camera_fps: Optional[int] = None,
        image_shape: Optional[Sequence[int]] = None,
        expected_camera_serial: Optional[str] = None,
    ) -> None:
        self.root = Path(root).expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self._created_this_run: list[Path] = []
        target_parameters = detector.parameters
        target_parameters["identity_sha256"] = _canonical_sha256(
            target_parameters
        )
        self.target_parameters = target_parameters
        self.camera_provenance = _build_camera_provenance(
            camera_calibration,
            camera_fps=camera_fps,
            image_shape=image_shape,
            expected_camera_serial=expected_camera_serial,
        )
        source = Path(board_params_path).expanduser().resolve()
        destination = self.root / "aruco_gridboard_parameters.yaml"
        if destination.exists():
            with source.open("r", encoding="utf-8") as stream:
                source_parameters = yaml.safe_load(stream)
            with destination.open("r", encoding="utf-8") as stream:
                saved_parameters = yaml.safe_load(stream)
            if saved_parameters != source_parameters:
                raise ValueError(
                    "Dataset already contains different GridBoard parameters"
                )
        else:
            shutil.copy2(source, destination)

        metadata_path = self.root / "dataset_metadata.json"
        shared_metadata = {
            "schema_version": 2,
            "calibration_type": "eye_to_hand_fixed_camera",
            "camera_name": "agentview",
            "camera": self.camera_provenance,
            "target": self.target_parameters,
            "matrix_conventions": {
                "base_T_gripper": (
                    "point_base = base_T_gripper @ point_gripper"
                ),
                "camera_T_board": (
                    "point_camera = camera_T_board @ point_board"
                ),
                "matrix_layout": "row_major",
            },
        }
        if metadata_path.exists():
            with metadata_path.open("r", encoding="utf-8") as stream:
                existing_metadata = json.load(stream)
            _validate_dataset_metadata(existing_metadata)
            comparable_metadata = {
                key: existing_metadata.get(key) for key in shared_metadata
            }
            if comparable_metadata != shared_metadata:
                raise ValueError("Dataset metadata does not match this session")
            self.dataset_id = str(existing_metadata["dataset_id"])
        else:
            if any(
                path.is_dir()
                and _POSE_DIRECTORY_PATTERN.fullmatch(path.name)
                for path in self.root.iterdir()
            ):
                raise ValueError(
                    "Refusing to adopt pose directories without schema-v2 "
                    "dataset metadata"
                )
            self.dataset_id = str(uuid.uuid4())
            metadata = {
                **shared_metadata,
                "dataset_id": self.dataset_id,
                "created_at_utc": datetime.datetime.now(
                    datetime.timezone.utc
                ).isoformat(),
            }
            _atomic_write_json(metadata_path, metadata)

    @property
    def pose_count(self) -> int:
        return sum(
            1
            for path in self.root.iterdir()
            if (
                path.is_dir()
                and _POSE_DIRECTORY_PATTERN.fullmatch(path.name)
                and (path / "image.png").is_file()
                and (path / "data.json").is_file()
            )
        )

    def save(
        self,
        image_bgr: np.ndarray,
        joint_pose: Sequence[float],
        base_t_gripper: np.ndarray,
        camera_matrix: np.ndarray,
        distortion_coefficients: np.ndarray,
        detection: ArucoGridDetection,
        capture_metadata: Optional[Mapping[str, Any]] = None,
    ) -> Path:
        if not detection.valid or detection.rvec is None or detection.tvec is None:
            raise ValueError("Refusing to save an invalid GridBoard detection")
        marker_ids = np.asarray(detection.marker_ids, dtype=np.int32).reshape(-1)
        if (
            marker_ids.size != detection.marker_count
            or marker_ids.size < int(self.target_parameters["minimum_markers"])
            or len(set(marker_ids.tolist())) != marker_ids.size
            or not set(marker_ids.tolist()).issubset(
                set(self.target_parameters["marker_ids"])
            )
        ):
            raise ValueError("GridBoard detection has inconsistent marker IDs")
        reprojection_error = detection.reprojection_error_px
        if (
            reprojection_error is None
            or not np.isfinite(reprojection_error)
            or reprojection_error
            > float(self.target_parameters["max_reprojection_error_px"])
        ):
            raise ValueError("GridBoard detection has invalid reprojection error")
        image_bgr = _validate_color_image(image_bgr)
        joint_pose = np.asarray(joint_pose, dtype=np.float64).reshape(-1)
        if joint_pose.shape != (7,) or not np.all(np.isfinite(joint_pose)):
            raise ValueError("joint_pose must contain seven finite values")
        base_t_gripper = _validate_transform(
            base_t_gripper, "base_T_gripper"
        )
        camera_matrix = _validate_camera_matrix(camera_matrix)
        distortion_coefficients = _validate_distortion(
            distortion_coefficients
        )
        expected_width = int(self.camera_provenance["width"])
        expected_height = int(self.camera_provenance["height"])
        if image_bgr.shape[:2] != (expected_height, expected_width):
            raise ValueError(
                "Image resolution does not match the session camera "
                f"calibration: {image_bgr.shape[1]}x{image_bgr.shape[0]} != "
                f"{expected_width}x{expected_height}"
            )
        expected_camera_matrix = np.asarray(
            self.camera_provenance["intrinsic_matrix"], dtype=np.float64
        )
        if not np.allclose(
            camera_matrix, expected_camera_matrix, rtol=0.0, atol=1e-12
        ):
            raise ValueError(
                "Camera intrinsics do not match the session calibration"
            )
        expected_distortion = np.asarray(
            self.camera_provenance["distortion_coefficients"],
            dtype=np.float64,
        )
        if distortion_coefficients.shape != expected_distortion.shape or not (
            np.allclose(
                distortion_coefficients,
                expected_distortion,
                rtol=0.0,
                atol=1e-12,
            )
        ):
            raise ValueError(
                "Distortion coefficients do not match the session calibration"
            )
        camera_t_board = transform_from_rvec_tvec(
            detection.rvec,
            detection.tvec,
        )
        record = {
            "schema_version": 2,
            "dataset_id": self.dataset_id,
            "calibration_type": "eye_to_hand_fixed_camera",
            "camera_name": "agentview",
            "target_type": "aruco_gridboard",
            "camera": self.camera_provenance,
            "target_parameters": self.target_parameters,
            "camera_identity_sha256": self.camera_provenance[
                "identity_sha256"
            ],
            "target_identity_sha256": self.target_parameters[
                "identity_sha256"
            ],
            "image": {
                "file": "image.png",
                "width": int(image_bgr.shape[1]),
                "height": int(image_bgr.shape[0]),
                "encoding": "png",
                "color_order": "BGR",
            },
            "joint_pose": joint_pose.tolist(),
            "O_T_EE": base_t_gripper.reshape(-1).tolist(),
            "base_T_gripper": base_t_gripper.reshape(-1).tolist(),
            "camera_T_board": camera_t_board.reshape(-1).tolist(),
            "camera_intrinsics": camera_matrix.tolist(),
            "dist_coeffs": distortion_coefficients.tolist(),
            "target_detected": True,
            "T_cam_target_rvec": detection.rvec.tolist(),
            "T_cam_target_tvec": detection.tvec.tolist(),
            "detected_marker_ids": marker_ids.tolist(),
            "detected_marker_count": detection.marker_count,
            "reprojection_error_px": detection.reprojection_error_px,
        }
        capture_metadata_record = dict(capture_metadata or {})
        expected_board_metadata = dict(self.target_parameters)
        expected_board_metadata.pop("identity_sha256")
        supplied_serial = capture_metadata_record.get("camera_serial_number")
        if supplied_serial is not None and supplied_serial != (
            self.camera_provenance["serial_number"]
        ):
            raise ValueError("Capture metadata has a mismatched camera serial")
        supplied_board = capture_metadata_record.get("board_parameters")
        if supplied_board is not None and supplied_board != (
            expected_board_metadata
        ):
            raise ValueError("Capture metadata has mismatched board parameters")
        capture_metadata_record["camera_serial_number"] = (
            self.camera_provenance["serial_number"]
        )
        capture_metadata_record["board_parameters"] = expected_board_metadata
        record["capture_metadata"] = _json_safe(capture_metadata_record)

        index = _next_pose_index(self.root)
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
        while self._created_this_run:
            path = self._created_this_run.pop()
            if path.exists():
                shutil.rmtree(path)
                return path
        return None


@dataclass(frozen=True)
class EyeToHandCaptureSet:
    pose_names: tuple[str, ...]
    base_t_gripper: tuple[np.ndarray, ...]
    camera_t_board: tuple[np.ndarray, ...]
    provenance: Optional[Mapping[str, Any]] = None

    def __len__(self) -> int:
        return len(self.pose_names)


def load_eye_to_hand_dataset(root: str | Path) -> EyeToHandCaptureSet:
    root = Path(root).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Eye-to-hand dataset not found: {root}")
    metadata_path = root / "dataset_metadata.json"
    if not metadata_path.is_file():
        raise FileNotFoundError(
            f"Eye-to-hand dataset metadata not found: {metadata_path}"
        )
    with metadata_path.open("r", encoding="utf-8") as stream:
        metadata = json.load(stream)
    camera_metadata, target_metadata = _validate_dataset_metadata(metadata)
    expected_camera_matrix = np.asarray(
        camera_metadata["intrinsic_matrix"], dtype=np.float64
    )
    expected_distortion = np.asarray(
        camera_metadata["distortion_coefficients"], dtype=np.float64
    )
    expected_image_shape = (
        int(camera_metadata["height"]),
        int(camera_metadata["width"]),
    )
    pose_directories = sorted(
        (
            path
            for path in root.iterdir()
            if path.is_dir() and _POSE_DIRECTORY_PATTERN.fullmatch(path.name)
        ),
        key=lambda path: int(_POSE_DIRECTORY_PATTERN.fullmatch(path.name).group(1)),
    )
    pose_names = []
    base_t_gripper = []
    camera_t_board = []
    for pose_directory in pose_directories:
        record_path = pose_directory / "data.json"
        if not record_path.is_file():
            raise ValueError(f"{pose_directory} is missing data.json")
        with record_path.open("r", encoding="utf-8") as stream:
            record = json.load(stream)
        if record.get("schema_version") != 2:
            raise ValueError(
                f"{record_path} has an unsupported schema_version"
            )
        if record.get("calibration_type") != "eye_to_hand_fixed_camera":
            raise ValueError(
                f"{record_path} is not an eye-to-hand capture"
            )
        if not record.get("target_detected", False):
            raise ValueError(f"{record_path} has no valid target detection")
        if record.get("dataset_id") != metadata["dataset_id"]:
            raise ValueError(f"{record_path} belongs to another dataset")
        if record.get("camera_name") != "agentview":
            raise ValueError(f"{record_path} is not an agentview capture")
        if record.get("target_type") != "aruco_gridboard":
            raise ValueError(f"{record_path} has the wrong target type")
        if record.get("camera") != camera_metadata:
            raise ValueError(
                f"{record_path} camera identity does not match the dataset"
            )
        if record.get("target_parameters") != target_metadata:
            raise ValueError(
                f"{record_path} target parameters do not match the dataset"
            )
        if (
            record.get("camera_identity_sha256")
            != camera_metadata["identity_sha256"]
        ):
            raise ValueError(f"{record_path} has the wrong camera identity")
        if (
            record.get("target_identity_sha256")
            != target_metadata["identity_sha256"]
        ):
            raise ValueError(f"{record_path} has the wrong target identity")
        record_camera_matrix = _validate_camera_matrix(
            record.get("camera_intrinsics")
        )
        record_distortion = _validate_distortion(record.get("dist_coeffs"))
        if not np.allclose(
            record_camera_matrix,
            expected_camera_matrix,
            rtol=0.0,
            atol=1e-12,
        ):
            raise ValueError(
                f"{record_path} camera intrinsics do not match the dataset"
            )
        if record_distortion.shape != expected_distortion.shape or not (
            np.allclose(
                record_distortion,
                expected_distortion,
                rtol=0.0,
                atol=1e-12,
            )
        ):
            raise ValueError(
                f"{record_path} distortion does not match the dataset"
            )
        image_path = pose_directory / "image.png"
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Cannot read calibration image: {image_path}")
        if image.shape[:2] != expected_image_shape:
            raise ValueError(
                f"{image_path} resolution does not match the dataset"
            )
        expected_image_metadata = {
            "file": "image.png",
            "width": expected_image_shape[1],
            "height": expected_image_shape[0],
            "encoding": "png",
            "color_order": "BGR",
        }
        if record.get("image") != expected_image_metadata:
            raise ValueError(f"{record_path} has inconsistent image metadata")
        joint_pose = np.asarray(record.get("joint_pose"), dtype=np.float64)
        if joint_pose.shape != (7,) or not np.all(np.isfinite(joint_pose)):
            raise ValueError(f"{record_path} has an invalid joint pose")
        record_base_t_gripper = _validate_transform(
            np.asarray(record.get("base_T_gripper")).reshape(4, 4),
            "base_T_gripper",
        )
        legacy_o_t_ee = _validate_transform(
            np.asarray(record.get("O_T_EE")).reshape(4, 4),
            "O_T_EE",
        )
        if not np.allclose(
            record_base_t_gripper, legacy_o_t_ee, rtol=0.0, atol=1e-12
        ):
            raise ValueError(f"{record_path} has inconsistent robot transforms")
        record_camera_t_board = _validate_transform(
            np.asarray(record.get("camera_T_board")).reshape(4, 4),
            "camera_T_board",
        )
        rvec_tvec_transform = transform_from_rvec_tvec(
            record.get("T_cam_target_rvec"),
            record.get("T_cam_target_tvec"),
        )
        if not np.allclose(
            record_camera_t_board,
            rvec_tvec_transform,
            rtol=0.0,
            atol=1e-9,
        ):
            raise ValueError(f"{record_path} has inconsistent target transforms")
        if record_camera_t_board[2, 3] <= 0.0:
            raise ValueError(f"{record_path} target is behind the camera")
        detected_marker_ids = [
            int(item) for item in record.get("detected_marker_ids", [])
        ]
        if (
            len(detected_marker_ids)
            != int(record.get("detected_marker_count", -1))
            or len(set(detected_marker_ids)) != len(detected_marker_ids)
            or len(detected_marker_ids)
            < int(target_metadata["minimum_markers"])
            or not set(detected_marker_ids).issubset(
                set(target_metadata["marker_ids"])
            )
        ):
            raise ValueError(f"{record_path} has invalid detected marker IDs")
        reprojection_error = float(
            record.get("reprojection_error_px", float("nan"))
        )
        if (
            not np.isfinite(reprojection_error)
            or reprojection_error
            > float(target_metadata["max_reprojection_error_px"])
        ):
            raise ValueError(f"{record_path} has invalid reprojection error")
        capture_metadata = record.get("capture_metadata")
        if not isinstance(capture_metadata, Mapping):
            raise ValueError(f"{record_path} has no capture metadata")
        if (
            capture_metadata.get("camera_serial_number")
            != camera_metadata["serial_number"]
        ):
            raise ValueError(f"{record_path} has a mismatched camera serial")
        expected_board_metadata = dict(target_metadata)
        expected_board_metadata.pop("identity_sha256")
        if capture_metadata.get("board_parameters") != expected_board_metadata:
            raise ValueError(f"{record_path} has mismatched board metadata")
        pose_names.append(pose_directory.name)
        base_t_gripper.append(record_base_t_gripper)
        camera_t_board.append(record_camera_t_board)
    provenance = {
        "dataset_path": str(root),
        **metadata,
        "capture_manifest_sha256": _canonical_sha256(
            [
                {
                    "pose_name": name,
                    "base_T_gripper": transform.tolist(),
                    "camera_T_board": target.tolist(),
                }
                for name, transform, target in zip(
                    pose_names, base_t_gripper, camera_t_board
                )
            ]
        ),
    }
    return EyeToHandCaptureSet(
        tuple(pose_names),
        tuple(base_t_gripper),
        tuple(camera_t_board),
        provenance=provenance,
    )


def calibrate_eye_to_hand(
    captures: EyeToHandCaptureSet,
    method: str = "DANIILIDIS",
) -> dict[str, Any]:
    """Estimate ``base_T_camera`` for a static external camera."""
    method = method.upper()
    if method not in _METHODS:
        raise ValueError(
            f"Unknown hand-eye method {method!r}; choose from {sorted(_METHODS)}"
        )
    lengths = {
        len(captures.pose_names),
        len(captures.base_t_gripper),
        len(captures.camera_t_board),
    }
    if len(lengths) != 1:
        raise ValueError("Eye-to-hand capture arrays have different lengths")
    if len(captures) < 3:
        raise ValueError("Eye-to-hand calibration requires at least 3 poses")

    base_t_gripper_all = [
        _validate_transform(item, "base_T_gripper")
        for item in captures.base_t_gripper
    ]
    camera_t_board_all = [
        _validate_transform(item, "camera_T_board")
        for item in captures.camera_t_board
    ]
    unique_indices, duplicate_indices = _deduplicate_pose_indices(
        base_t_gripper_all
    )
    if len(unique_indices) < 3:
        raise ValueError(
            "Eye-to-hand calibration needs at least 3 distinct robot poses; "
            f"found {len(unique_indices)} after removing near-duplicates"
        )
    base_t_gripper = [base_t_gripper_all[index] for index in unique_indices]
    camera_t_board = [camera_t_board_all[index] for index in unique_indices]
    pose_names = [captures.pose_names[index] for index in unique_indices]
    observability = _check_eye_to_hand_observability(base_t_gripper)
    if observability["failures"]:
        raise ValueError(
            "Eye-to-hand pose motion is under-excited: "
            + "; ".join(observability["failures"])
            + ". Collect poses with larger rotations about multiple axes."
        )

    gripper_t_base = [
        invert_transform(transform) for transform in base_t_gripper
    ]
    try:
        rotation, translation = cv2.calibrateHandEye(
            R_gripper2base=[item[:3, :3] for item in gripper_t_base],
            t_gripper2base=[item[:3, 3] for item in gripper_t_base],
            R_target2cam=[
                item[:3, :3] for item in camera_t_board
            ],
            t_target2cam=[item[:3, 3] for item in camera_t_board],
            method=_METHODS[method],
        )
    except cv2.error as exc:
        raise ValueError(f"OpenCV hand-eye calibration failed: {exc}") from exc
    base_t_camera = np.eye(4, dtype=np.float64)
    base_t_camera[:3, :3] = np.asarray(rotation, dtype=np.float64)
    base_t_camera[:3, 3] = np.asarray(
        translation, dtype=np.float64
    ).reshape(3)
    base_t_camera = _validate_transform(base_t_camera, "base_T_camera")

    gripper_t_board = [
        invert_transform(base_t_gripper)
        @ base_t_camera
        @ camera_t_board
        for base_t_gripper, camera_t_board in zip(
            base_t_gripper,
            camera_t_board,
        )
    ]
    mean_gripper_t_board = _mean_transform(gripper_t_board)
    translation_errors = np.asarray(
        [
            np.linalg.norm(
                transform[:3, 3] - mean_gripper_t_board[:3, 3]
            )
            for transform in gripper_t_board
        ]
    )
    mean_rotation = Rotation.from_matrix(mean_gripper_t_board[:3, :3])
    rotation_errors_deg = np.rad2deg(
        np.asarray(
            [
                (
                    mean_rotation.inv()
                    * Rotation.from_matrix(transform[:3, :3])
                ).magnitude()
                for transform in gripper_t_board
            ]
        )
    )
    robot_rotation_span_deg = _maximum_pairwise_rotation_degrees(
        base_t_gripper
    )
    robot_positions = np.asarray(
        [transform[:3, 3] for transform in base_t_gripper]
    )
    robot_translation_span = float(
        np.linalg.norm(np.ptp(robot_positions, axis=0))
    )

    pairing_angle_errors = _pairing_rotation_angle_errors(
        base_t_gripper,
        camera_t_board,
    )

    return {
        "schema_version": 1,
        "calibration_type": "eye_to_hand_fixed_camera",
        "method": method,
        "input_pose_count": len(captures),
        "pose_count": len(unique_indices),
        "pose_names": pose_names,
        "excluded_near_duplicate_pose_names": [
            captures.pose_names[index] for index in duplicate_indices
        ],
        "base_T_camera": base_t_camera.tolist(),
        "camera_T_base": invert_transform(base_t_camera).tolist(),
        "base_T_camera_quaternion_xyzw": Rotation.from_matrix(
            base_t_camera[:3, :3]
        ).as_quat().tolist(),
        "estimated_gripper_T_board": mean_gripper_t_board.tolist(),
        "metrics": {
            "board_mount_translation_error_mean_m": float(
                np.mean(translation_errors)
            ),
            "board_mount_translation_error_std_m": float(
                np.std(translation_errors)
            ),
            "board_mount_translation_error_max_m": float(
                np.max(translation_errors)
            ),
            "board_mount_rotation_error_mean_deg": float(
                np.mean(rotation_errors_deg)
            ),
            "board_mount_rotation_error_std_deg": float(
                np.std(rotation_errors_deg)
            ),
            "board_mount_rotation_error_max_deg": float(
                np.max(rotation_errors_deg)
            ),
            "robot_translation_span_m": robot_translation_span,
            "robot_rotation_span_deg": robot_rotation_span_deg,
            "observability": observability,
            "robot_camera_relative_rotation_angle_error_median_deg": float(
                np.median(pairing_angle_errors)
            ),
            "robot_camera_relative_rotation_angle_error_p95_deg": float(
                np.percentile(pairing_angle_errors, 95.0)
            ),
        },
        "input_dataset": _json_safe(captures.provenance),
        "matrix_conventions": {
            "base_T_camera": "point_base = base_T_camera @ point_camera",
            "camera_T_base": "point_camera = camera_T_base @ point_base",
            "gripper_T_board": (
                "point_gripper = gripper_T_board @ point_board"
            ),
            "matrix_layout": "row_major",
            "opencv_eye_to_hand_note": (
                "Full base_T_gripper poses were inverted before "
                "cv2.calibrateHandEye; camera_T_board poses were not inverted."
            ),
        },
        "computed_at": datetime.datetime.now(
            datetime.timezone.utc
        ).isoformat(),
    }


def save_calibration_result(result: Mapping[str, Any], path: str | Path) -> Path:
    path = Path(path).expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("w", encoding="utf-8") as stream:
            json.dump(_json_safe(result), stream, indent=4, allow_nan=False)
        os.replace(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    return path


def transform_from_rvec_tvec(
    rvec: Sequence[float], tvec: Sequence[float]
) -> np.ndarray:
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = cv2.Rodrigues(
        np.asarray(rvec, dtype=np.float64).reshape(3, 1)
    )[0]
    transform[:3, 3] = np.asarray(tvec, dtype=np.float64).reshape(3)
    return _validate_transform(transform, "camera_T_board")


def invert_transform(transform: np.ndarray) -> np.ndarray:
    transform = _validate_transform(transform, "transform")
    inverse = np.eye(4, dtype=np.float64)
    inverse[:3, :3] = transform[:3, :3].T
    inverse[:3, 3] = -transform[:3, :3].T @ transform[:3, 3]
    return inverse


def _mean_transform(transforms: Sequence[np.ndarray]) -> np.ndarray:
    if not transforms:
        raise ValueError("Cannot average an empty transform sequence")
    result = np.eye(4, dtype=np.float64)
    result[:3, :3] = Rotation.from_matrix(
        [transform[:3, :3] for transform in transforms]
    ).mean().as_matrix()
    result[:3, 3] = np.mean(
        [transform[:3, 3] for transform in transforms], axis=0
    )
    return result


def _relative_rotation_degrees(
    first: np.ndarray,
    second: np.ndarray,
) -> float:
    relative = first[:3, :3].T @ second[:3, :3]
    return float(
        np.rad2deg(Rotation.from_matrix(relative).magnitude())
    )


def _deduplicate_pose_indices(
    poses: Sequence[np.ndarray],
) -> tuple[list[int], list[int]]:
    kept: list[int] = []
    duplicates: list[int] = []
    for index, candidate in enumerate(poses):
        duplicate = any(
            np.linalg.norm(
                candidate[:3, 3] - poses[kept_index][:3, 3]
            )
            < _DUPLICATE_TRANSLATION_M
            and _relative_rotation_degrees(candidate, poses[kept_index])
            < _DUPLICATE_ROTATION_DEG
            for kept_index in kept
        )
        if duplicate:
            duplicates.append(index)
        else:
            kept.append(index)
    return kept, duplicates


def _check_eye_to_hand_observability(
    base_t_gripper: Sequence[np.ndarray],
) -> dict[str, Any]:
    gripper_t_base = [invert_transform(item) for item in base_t_gripper]
    significant_rotations = []
    axes = []
    weights = []
    all_rotation_angles_deg = []
    for first_index, first in enumerate(gripper_t_base):
        for second in gripper_t_base[first_index + 1 :]:
            relative = invert_transform(second) @ first
            rotation = relative[:3, :3]
            rotation_vector = cv2.Rodrigues(rotation)[0].reshape(3)
            angle = float(np.linalg.norm(rotation_vector))
            angle_degrees = float(np.rad2deg(angle))
            all_rotation_angles_deg.append(angle_degrees)
            if angle_degrees + 1e-9 < _MIN_SIGNIFICANT_ROTATION_DEG:
                continue
            significant_rotations.append(rotation)
            axes.append(rotation_vector / angle)
            weights.append(4.0 * np.sin(angle / 2.0) ** 2)

    maximum_rotation_deg = max(all_rotation_angles_deg, default=0.0)
    failures = []
    if len(significant_rotations) < 2:
        failures.append(
            "need at least 2 relative rotations of 5 degrees or more"
        )
        axis_score = 0.0
        excitation_sigma = 0.0
        condition_ratio = 0.0
    else:
        axis_matrix = np.zeros((3, 3), dtype=np.float64)
        for weight, axis in zip(weights, axes):
            axis_matrix += weight * (
                np.eye(3, dtype=np.float64) - np.outer(axis, axis)
            )
        axis_matrix /= float(np.sum(weights))
        axis_score = float(np.linalg.eigvalsh(axis_matrix)[0])

        excitation = np.vstack(
            [rotation - np.eye(3) for rotation in significant_rotations]
        ) / np.sqrt(len(significant_rotations))
        singular_values = np.linalg.svd(excitation, compute_uv=False)
        excitation_sigma = float(singular_values[-1])
        condition_ratio = float(
            singular_values[-1] / max(singular_values[0], 1e-15)
        )
    if maximum_rotation_deg < _MIN_MAX_ROTATION_DEG:
        failures.append(
            f"maximum relative rotation is {maximum_rotation_deg:.1f} deg "
            f"(need at least {_MIN_MAX_ROTATION_DEG:.1f} deg)"
        )
    if len(significant_rotations) >= 2 and axis_score < _MIN_AXIS_SCORE:
        failures.append(
            f"rotation-axis diversity score is {axis_score:.4f} "
            f"(need at least {_MIN_AXIS_SCORE:.4f})"
        )
    if (
        len(significant_rotations) >= 2
        and excitation_sigma < _MIN_EXCITATION_SIGMA
    ):
        failures.append(
            f"rotational excitation sigma is {excitation_sigma:.4f} "
            f"(need at least {_MIN_EXCITATION_SIGMA:.4f})"
        )
    return {
        "unique_pose_count": len(base_t_gripper),
        "significant_relative_rotation_count": len(significant_rotations),
        "maximum_relative_rotation_deg": maximum_rotation_deg,
        "rotation_axis_diversity_score": axis_score,
        "rotational_excitation_sigma_min": excitation_sigma,
        "rotational_excitation_condition_ratio": condition_ratio,
        "thresholds": {
            "duplicate_translation_m": _DUPLICATE_TRANSLATION_M,
            "duplicate_rotation_deg": _DUPLICATE_ROTATION_DEG,
            "significant_rotation_deg": _MIN_SIGNIFICANT_ROTATION_DEG,
            "minimum_maximum_rotation_deg": _MIN_MAX_ROTATION_DEG,
            "minimum_axis_diversity_score": _MIN_AXIS_SCORE,
            "minimum_excitation_sigma": _MIN_EXCITATION_SIGMA,
        },
        "failures": failures,
    }


def _pairing_rotation_angle_errors(
    base_t_gripper: Sequence[np.ndarray],
    camera_t_board: Sequence[np.ndarray],
) -> np.ndarray:
    gripper_t_base = [invert_transform(item) for item in base_t_gripper]
    errors = []
    for first_index in range(len(gripper_t_base)):
        for second_index in range(first_index + 1, len(gripper_t_base)):
            robot_motion = (
                invert_transform(gripper_t_base[second_index])
                @ gripper_t_base[first_index]
            )
            robot_angle = float(
                np.rad2deg(
                    Rotation.from_matrix(
                        robot_motion[:3, :3]
                    ).magnitude()
                )
            )
            if robot_angle < _MIN_SIGNIFICANT_ROTATION_DEG:
                continue
            target_motion = (
                camera_t_board[second_index]
                @ invert_transform(camera_t_board[first_index])
            )
            target_angle = float(
                np.rad2deg(
                    Rotation.from_matrix(
                        target_motion[:3, :3]
                    ).magnitude()
                )
            )
            errors.append(abs(robot_angle - target_angle))
    if not errors:
        return np.asarray([float("inf")], dtype=np.float64)
    return np.asarray(errors, dtype=np.float64)


def _maximum_pairwise_rotation_degrees(
    transforms: Sequence[np.ndarray],
) -> float:
    rotations = [Rotation.from_matrix(item[:3, :3]) for item in transforms]
    maximum = 0.0
    for index, first in enumerate(rotations):
        for second in rotations[index + 1 :]:
            maximum = max(maximum, float((first.inv() * second).magnitude()))
    return float(np.rad2deg(maximum))


def _next_pose_index(root: Path) -> int:
    indices = []
    for path in root.iterdir():
        match = _POSE_DIRECTORY_PATTERN.fullmatch(path.name)
        if path.is_dir() and match:
            indices.append(int(match.group(1)))
    return max(indices, default=-1) + 1


def _validate_color_image(image: np.ndarray) -> np.ndarray:
    image = np.asarray(image)
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        raise ValueError("Color image must be uint8 with shape HxWx3")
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


def _validate_distortion(distortion: Any) -> np.ndarray:
    distortion = np.asarray(distortion, dtype=np.float64).reshape(-1)
    if not np.all(np.isfinite(distortion)):
        raise ValueError("Distortion coefficients must be finite")
    if distortion.size not in (4, 5, 8, 12, 14):
        raise ValueError(
            "OpenCV distortion coefficients must contain 4, 5, 8, 12, "
            "or 14 values"
        )
    return distortion


def _validate_transform(transform: Any, name: str) -> np.ndarray:
    transform = np.asarray(transform, dtype=np.float64)
    if transform.shape != (4, 4) or not np.all(np.isfinite(transform)):
        raise ValueError(f"{name} must be a finite 4x4 matrix")
    if not np.allclose(transform[3], [0.0, 0.0, 0.0, 1.0], atol=1e-8):
        raise ValueError(f"{name} has an invalid homogeneous row")
    rotation = transform[:3, :3]
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5):
        raise ValueError(f"{name} rotation is not orthonormal")
    if not np.isclose(np.linalg.det(rotation), 1.0, atol=1e-5):
        raise ValueError(f"{name} rotation is not right-handed")
    return transform.copy()


def _canonical_sha256(value: Any) -> str:
    payload = json.dumps(
        _json_safe(value),
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _identity_payload(value: Mapping[str, Any], label: str) -> dict[str, Any]:
    payload = dict(value)
    identity = payload.pop("identity_sha256", None)
    if not isinstance(identity, str) or len(identity) != 64:
        raise ValueError(f"{label} has no valid identity_sha256")
    if _canonical_sha256(payload) != identity:
        raise ValueError(f"{label} identity_sha256 does not match its contents")
    return payload


def _distortion_model_for_opencv(
    realsense_model: Any,
    distortion_coefficients: np.ndarray,
) -> str:
    model = str(realsense_model).strip().lower().replace(" ", "_")
    model_name = model.rsplit(".", 1)[-1]
    if model_name == "none":
        if not np.allclose(
            distortion_coefficients, 0.0, rtol=0.0, atol=1e-12
        ):
            raise ValueError(
                "RealSense distortion model 'none' has nonzero coefficients"
            )
        return "none"
    if model_name == "brown_conrady":
        if distortion_coefficients.size != 5:
            raise ValueError(
                "RealSense Brown-Conrady calibration must have 5 coefficients"
            )
        return "opencv_brown_conrady"
    if model_name in ("inverse_brown_conrady", "modified_brown_conrady"):
        if np.allclose(
            distortion_coefficients, 0.0, rtol=0.0, atol=1e-12
        ):
            return "none_zero_distortion"
        raise ValueError(
            "Nonzero RealSense inverse/modified Brown-Conrady coefficients "
            "cannot be passed directly to cv2.solvePnP"
        )
    raise ValueError(
        "The RealSense color distortion model is not directly compatible "
        f"with cv2.solvePnP: {realsense_model!r}"
    )


def _build_camera_provenance(
    camera_calibration: Mapping[str, Any],
    camera_fps: Optional[int],
    image_shape: Optional[Sequence[int]],
    expected_camera_serial: Optional[str],
) -> dict[str, Any]:
    try:
        device = camera_calibration["device"]
        color = camera_calibration["streams"]["color"]
        serial_number = str(device["serial_number"])
        width = int(color["width"])
        height = int(color["height"])
        distortion_model = str(color["distortion_model"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(
            "Incomplete RealSense device/color calibration metadata"
        ) from exc
    if not serial_number or serial_number == "None":
        raise ValueError("RealSense camera serial number is missing")
    if (
        expected_camera_serial is not None
        and serial_number != str(expected_camera_serial)
    ):
        raise ValueError(
            "Connected camera serial does not match the requested agentview "
            f"camera: {serial_number} != {expected_camera_serial}"
        )
    if width <= 0 or height <= 0:
        raise ValueError("Camera calibration resolution must be positive")
    if image_shape is None or len(image_shape) < 2:
        raise ValueError("image_shape is required for camera provenance")
    if (int(image_shape[0]), int(image_shape[1])) != (height, width):
        raise ValueError(
            "First frame resolution does not match the color calibration"
        )
    if camera_fps is None or int(camera_fps) <= 0:
        raise ValueError("camera_fps must be positive")
    pixels_flipped = bool(camera_calibration.get("pixels_flipped_180", False))
    if pixels_flipped:
        raise ValueError(
            "Eye-to-hand capture requires unflipped color pixels so the "
            "stored intrinsics remain valid"
        )

    camera_matrix = _validate_camera_matrix(color["intrinsic_matrix"])
    distortion = _validate_distortion(color["distortion_coefficients"])
    opencv_distortion_model = _distortion_model_for_opencv(
        distortion_model,
        distortion,
    )
    provenance = {
        "logical_name": "agentview",
        "serial_number": serial_number,
        "device_name": device.get("name"),
        "stream": "color",
        "optical_frame": "color_optical_frame",
        "optical_frame_convention": camera_calibration.get(
            "optical_frame_convention", "x_right_y_down_z_forward"
        ),
        "width": width,
        "height": height,
        "fps": int(camera_fps),
        "saved_color_order": "BGR",
        "pixels_flipped_180": pixels_flipped,
        "intrinsic_matrix": camera_matrix.tolist(),
        "distortion_model_realsense": distortion_model,
        "distortion_model_opencv": opencv_distortion_model,
        "distortion_coefficients": distortion.tolist(),
    }
    provenance["identity_sha256"] = _canonical_sha256(provenance)
    return provenance


def _validate_camera_provenance(camera: Any) -> dict[str, Any]:
    if not isinstance(camera, Mapping):
        raise ValueError("Dataset camera metadata must be a mapping")
    payload = _identity_payload(camera, "Dataset camera metadata")
    required_values = {
        "logical_name": "agentview",
        "stream": "color",
        "optical_frame": "color_optical_frame",
        "saved_color_order": "BGR",
        "pixels_flipped_180": False,
    }
    for key, expected in required_values.items():
        if payload.get(key) != expected:
            raise ValueError(f"Dataset camera metadata has invalid {key}")
    if not str(payload.get("serial_number", "")):
        raise ValueError("Dataset camera serial number is missing")
    if int(payload.get("width", 0)) <= 0 or int(payload.get("height", 0)) <= 0:
        raise ValueError("Dataset camera resolution is invalid")
    if int(payload.get("fps", 0)) <= 0:
        raise ValueError("Dataset camera FPS is invalid")
    camera_matrix = _validate_camera_matrix(payload.get("intrinsic_matrix"))
    distortion = _validate_distortion(
        payload.get("distortion_coefficients")
    )
    expected_model = _distortion_model_for_opencv(
        payload.get("distortion_model_realsense"),
        distortion,
    )
    if payload.get("distortion_model_opencv") != expected_model:
        raise ValueError("Dataset camera distortion-model mapping is invalid")
    validated = dict(payload)
    validated["intrinsic_matrix"] = camera_matrix.tolist()
    validated["distortion_coefficients"] = distortion.tolist()
    validated["identity_sha256"] = camera["identity_sha256"]
    return validated


def _validate_target_parameters(target: Any) -> dict[str, Any]:
    if not isinstance(target, Mapping):
        raise ValueError("Dataset target metadata must be a mapping")
    payload = _identity_payload(target, "Dataset target metadata")
    if payload.get("target_type") != "aruco_gridboard":
        raise ValueError("Dataset target is not an ArUco GridBoard")
    dictionary_name = str(payload.get("dictionary", ""))
    dictionary_id = getattr(cv2.aruco, dictionary_name, None)
    if not isinstance(dictionary_id, int):
        raise ValueError("Dataset target has an invalid ArUco dictionary")
    dictionary = cv2.aruco.getPredefinedDictionary(dictionary_id)
    markers_x = int(payload.get("markers_x", 0))
    markers_y = int(payload.get("markers_y", 0))
    marker_count = markers_x * markers_y
    marker_ids = [int(item) for item in payload.get("marker_ids", [])]
    if markers_x <= 0 or markers_y <= 0 or len(marker_ids) != marker_count:
        raise ValueError("Dataset target has inconsistent board dimensions")
    if len(set(marker_ids)) != marker_count or min(marker_ids, default=-1) < 0:
        raise ValueError("Dataset target marker IDs must be unique/non-negative")
    if max(marker_ids, default=-1) >= int(dictionary.bytesList.shape[0]):
        raise ValueError("Dataset target marker IDs exceed the dictionary")
    first_marker_id = int(payload.get("first_marker_id", -1))
    if marker_ids != list(range(first_marker_id, first_marker_id + marker_count)):
        raise ValueError("Dataset target marker IDs are not the configured range")
    marker_length = float(payload.get("marker_length", 0.0))
    marker_separation = float(payload.get("marker_separation", -1.0))
    if not np.isfinite(marker_length) or marker_length <= 0.0:
        raise ValueError("Dataset target marker length is invalid")
    if not np.isfinite(marker_separation) or marker_separation < 0.0:
        raise ValueError("Dataset target marker separation is invalid")
    minimum_markers = int(payload.get("minimum_markers", 0))
    if not 1 <= minimum_markers <= marker_count:
        raise ValueError("Dataset target minimum marker count is invalid")
    max_reprojection = float(payload.get("max_reprojection_error_px", 0.0))
    if not np.isfinite(max_reprojection) or max_reprojection <= 0.0:
        raise ValueError("Dataset target reprojection threshold is invalid")
    expected_extent = {
        "width": markers_x * marker_length
        + (markers_x - 1) * marker_separation,
        "height": markers_y * marker_length
        + (markers_y - 1) * marker_separation,
        "units": "meters",
    }
    extent = payload.get("metric_extent")
    if not isinstance(extent, Mapping) or extent.get("units") != "meters":
        raise ValueError("Dataset target metric extent is invalid")
    for key in ("width", "height"):
        if not np.isclose(
            float(extent.get(key, float("nan"))),
            expected_extent[key],
            rtol=0.0,
            atol=1e-12,
        ):
            raise ValueError("Dataset target metric extent is inconsistent")
    validated = dict(payload)
    validated["identity_sha256"] = target["identity_sha256"]
    return validated


def _validate_dataset_metadata(
    metadata: Any,
) -> tuple[dict[str, Any], dict[str, Any]]:
    if not isinstance(metadata, Mapping):
        raise ValueError("Dataset metadata must be a mapping")
    if metadata.get("schema_version") != 2:
        raise ValueError("Dataset metadata must use schema_version 2")
    if metadata.get("calibration_type") != "eye_to_hand_fixed_camera":
        raise ValueError("Dataset metadata has the wrong calibration type")
    if metadata.get("camera_name") != "agentview":
        raise ValueError("Dataset metadata has the wrong camera name")
    try:
        uuid.UUID(str(metadata["dataset_id"]))
    except (KeyError, ValueError, AttributeError) as exc:
        raise ValueError("Dataset metadata has an invalid dataset_id") from exc
    if not isinstance(metadata.get("created_at_utc"), str):
        raise ValueError("Dataset metadata has no creation timestamp")
    camera = _validate_camera_provenance(metadata.get("camera"))
    target = _validate_target_parameters(metadata.get("target"))
    return camera, target


def _atomic_write_json(path: Path, value: Mapping[str, Any]) -> None:
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("w", encoding="utf-8") as stream:
            json.dump(_json_safe(value), stream, indent=4, allow_nan=False)
        os.replace(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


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
