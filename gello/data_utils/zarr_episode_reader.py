"""Read camera streams from GELLO multimodal Zarr episodes."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import zarr
from scipy.spatial.transform import Rotation, Slerp


@dataclass(frozen=True)
class CameraIntrinsics:
    """Pinhole intrinsics and the calibration stream they came from."""

    matrix: np.ndarray
    source_stream: str

    @property
    def fx(self) -> float:
        return float(self.matrix[0, 0])

    @property
    def fy(self) -> float:
        return float(self.matrix[1, 1])

    @property
    def cx(self) -> float:
        return float(self.matrix[0, 2])

    @property
    def cy(self) -> float:
        return float(self.matrix[1, 2])


def resolve_episode_path(path: str | Path) -> Path:
    """Resolve a GELLO episode without assuming a fixed store filename."""

    episode_path = Path(path).expanduser()
    if not episode_path.exists():
        raise FileNotFoundError(f"Zarr episode does not exist: {episode_path}")
    if not episode_path.is_dir():
        raise ValueError(f"Expected a Zarr directory, got: {episode_path}")

    # Zarr v3 group stores have a zarr.json at their root.  Accept any store
    # name (including timestamp-based names) instead of requiring episode.zarr.
    if not (episode_path / "zarr.json").is_file():
        raise ValueError(
            f"{episode_path} is not a Zarr v3 group (missing zarr.json). "
            "Pass the timestamp-named .zarr directory itself."
        )
    return episode_path


class GelloZarrEpisode:
    """Typed access to the camera portion of a GELLO multimodal episode."""

    FORMAT_NAME = "gello_multimodal_episode"

    def __init__(self, path: str | Path) -> None:
        self.path = resolve_episode_path(path)
        self.root = zarr.open_group(str(self.path), mode="r")
        actual_format = self.root.attrs.get("format")
        if actual_format != self.FORMAT_NAME:
            raise ValueError(
                f"Unsupported episode format {actual_format!r}; "
                f"expected {self.FORMAT_NAME!r}"
            )
        if "cameras" not in self.root:
            raise KeyError("Episode has no cameras group")

    @property
    def camera_names(self) -> tuple[str, ...]:
        return tuple(sorted(self.root["cameras"].group_keys()))

    def sample_position(self, sample_index: int) -> int:
        """Resolve one recorder sample index to its unique storage row."""

        if "time/sample_index" not in self.root:
            raise KeyError("Episode has no canonical time/sample_index array")
        indices = np.asarray(self.root["time/sample_index"][:], dtype=np.uint64)
        matches = np.flatnonzero(indices == int(sample_index))
        if matches.size == 0:
            available = (
                f"{int(indices.min())}..{int(indices.max())}"
                if indices.size
                else "none"
            )
            raise KeyError(
                f"Recorder sample {sample_index} not found. "
                f"Available sample range: {available}"
            )
        if matches.size != 1:
            raise ValueError(
                f"Recorder sample {sample_index} occurs {matches.size} times"
            )
        return int(matches[0])

    def _camera(self, camera: str):
        cameras = self.root["cameras"]
        if camera not in cameras:
            available = ", ".join(self.camera_names) or "none"
            raise KeyError(
                f"Camera {camera!r} not found. Available cameras: {available}"
            )
        return cameras[camera]

    def frame_position(self, camera: str, sample_index: int) -> int:
        """Map the recorder-wide sample index to a camera-array row."""

        camera_group = self._camera(camera)
        if "sample_index" not in camera_group:
            raise KeyError(f"Camera {camera!r} has no sample_index array")
        indices = np.asarray(camera_group["sample_index"][:], dtype=np.uint64)
        matches = np.flatnonzero(indices == int(sample_index))
        if matches.size == 0:
            if indices.size:
                available = f"{int(indices.min())}..{int(indices.max())}"
            else:
                available = "none"
            raise KeyError(
                f"Sample {sample_index} not found for {camera!r}. "
                f"Available sample range: {available}"
            )
        if matches.size != 1:
            raise ValueError(
                f"Sample {sample_index} occurs {matches.size} times for "
                f"camera {camera!r}"
            )
        return int(matches[0])

    def rgb_jpeg(self, camera: str, sample_index: int) -> bytes:
        camera_group = self._camera(camera)
        position = self.frame_position(camera, sample_index)
        rgb_group = camera_group["rgb"]
        offsets = rgb_group["offsets"]
        if position + 1 >= offsets.shape[0]:
            raise ValueError(
                f"RGB offsets are incomplete for {camera!r} sample {sample_index}"
            )
        start = int(offsets[position])
        stop = int(offsets[position + 1])
        if stop < start:
            raise ValueError(f"Invalid RGB offsets {start}..{stop}")
        return bytes(rgb_group["data"][start:stop])

    def rgb(self, camera: str, sample_index: int) -> np.ndarray:
        """Decode one RGB frame as an HxWx3 RGB uint8 array."""

        payload = np.frombuffer(self.rgb_jpeg(camera, sample_index), np.uint8)
        bgr = cv2.imdecode(payload, cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(
                f"Could not decode RGB JPEG for {camera!r} sample {sample_index}"
            )
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    def infrared(
        self, camera: str, side: str, sample_index: int
    ) -> np.ndarray:
        if side not in ("left", "right"):
            raise ValueError("Infrared side must be 'left' or 'right'")
        camera_group = self._camera(camera)
        position = self.frame_position(camera, sample_index)
        key = f"infrared_{side}"
        if key not in camera_group:
            raise KeyError(f"Camera {camera!r} has no {key} stream")
        return np.asarray(camera_group[key][position], dtype=np.uint8)

    def depth_raw(self, camera: str, sample_index: int) -> np.ndarray:
        camera_group = self._camera(camera)
        position = self.frame_position(camera, sample_index)
        if "depth" not in camera_group:
            raise KeyError(f"Camera {camera!r} has no depth stream")
        return np.asarray(camera_group["depth"][position])

    def _calibration(self, camera: str):
        camera_group = self._camera(camera)
        if "calibration" not in camera_group:
            raise KeyError(f"Camera {camera!r} has no calibration group")
        return camera_group["calibration"]

    def camera_provenance(self, camera: str) -> dict[str, Any]:
        """Return identity and optical-frame metadata for one camera."""

        calibration = self._calibration(camera)
        if "device" not in calibration:
            raise KeyError(f"Camera {camera!r} calibration has no device metadata")
        device = dict(calibration["device"].attrs)
        serial_number = str(device.get("serial_number", ""))
        if not serial_number:
            raise ValueError(f"Camera {camera!r} has no serial number")
        convention = str(
            calibration.attrs.get("optical_frame_convention", "")
        )
        if convention != "x_right_y_down_z_forward":
            raise ValueError(
                f"Camera {camera!r} has unsupported optical convention "
                f"{convention!r}"
            )
        color = calibration["streams/color"]
        return {
            "logical_name": camera,
            "serial_number": serial_number,
            "device_name": device.get("name"),
            "stream": "color",
            "optical_frame": "color_optical_frame",
            "optical_frame_convention": convention,
            "color_width": int(color.attrs.get("width", 0)),
            "color_height": int(color.attrs.get("height", 0)),
        }

    def robot_base_t_gripper(self, sample_index: int) -> np.ndarray:
        """Load ``base_T_gripper`` for a recorder-wide sample index."""

        state = self.root.get("robot/state")
        if state is None or "eef_pos" not in state or "eef_quat" not in state:
            raise KeyError("Episode has no robot end-effector pose arrays")
        row = self.sample_position(sample_index)
        position = np.asarray(state["eef_pos"][row], dtype=np.float64)
        quaternion = np.asarray(state["eef_quat"][row], dtype=np.float64)
        if position.shape != (3,) or quaternion.shape != (4,):
            raise ValueError("Robot EEF position/quaternion have invalid shapes")
        if not np.all(np.isfinite(position)) or not np.all(
            np.isfinite(quaternion)
        ):
            raise ValueError("Robot EEF pose contains non-finite values")
        norm = float(np.linalg.norm(quaternion))
        if norm < 1e-9:
            raise ValueError("Robot EEF quaternion has zero norm")
        transform = np.eye(4, dtype=np.float64)
        transform[:3, :3] = Rotation.from_quat(
            quaternion / norm
        ).as_matrix()
        transform[:3, 3] = position
        return transform

    def robot_packet_timing(self, sample_index: int) -> dict[str, Any]:
        """Load packet identity and mapped host time for an async robot row."""

        group = self.root.get("robot/timestamps")
        if group is None:
            raise KeyError("Episode has no asynchronous robot packet timing")
        required = (
            "sample_index",
            "packet_wall_time_ns",
            "packet_monotonic_time_ns",
            "robot_frame",
            "device_time_s",
        )
        missing = [name for name in required if name not in group]
        if missing:
            raise KeyError(
                "Robot packet timing is missing: " + ", ".join(missing)
            )
        sample_indices = np.asarray(group["sample_index"][:], dtype=np.uint64)
        count = sample_indices.shape[0]
        if any(group[name].shape != (count,) for name in required[1:]):
            raise ValueError("Robot packet timing arrays have inconsistent shapes")
        matches = np.flatnonzero(sample_indices == int(sample_index))
        if matches.size == 0:
            raise KeyError(f"No robot packet timing for sample {sample_index}")
        if matches.size != 1:
            raise ValueError(
                f"Robot packet timing sample {sample_index} occurs "
                f"{matches.size} times"
            )
        row = int(matches[0])
        result = {
            "sample_index": int(sample_index),
            "source_row": row,
            "packet_wall_time_ns": int(group["packet_wall_time_ns"][row]),
            "packet_monotonic_time_ns": int(
                group["packet_monotonic_time_ns"][row]
            ),
            "robot_frame": int(group["robot_frame"][row]),
            "device_time_s": float(group["device_time_s"][row]),
            "packet_source": str(group.attrs.get("packet_source", "")),
            "device_clock": str(group.attrs.get("device_clock", "")),
            "host_time_mapping": str(
                group.attrs.get("host_time_mapping", "")
            ),
            "host_time_is_proxy": bool(
                group.attrs.get("host_time_is_proxy", False)
            ),
        }
        if (
            result["packet_wall_time_ns"] <= 0
            or result["packet_monotonic_time_ns"] <= 0
            or result["robot_frame"] < 0
            or not np.isfinite(result["device_time_s"])
            or result["device_time_s"] < 0.0
        ):
            raise ValueError("Robot packet timing contains invalid values")
        return result

    def wrist_left_ir_robot_alignment(
        self, sample_index: int
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Load the robot pose pre-aligned to one wrist left-IR exposure.

        New asynchronous episodes record this pose directly from the bounded
        robot-state history used at acquisition time. ``sample_index`` is
        resolved through the alignment group's own index array so sparse data
        remains unambiguous in legacy/partially augmented stores.
        """

        path = "robot/wrist_left_ir_alignment"
        group = self.root.get(path)
        if group is None:
            raise KeyError("Episode has no stored wrist left-IR robot alignment")
        required_attrs = {
            "target_camera": "wrist",
            "target_stream": "infrared_left",
            "timestamp_domain": "timestamp_domain.global_time",
            "host_time_proxy": True,
            "transform_equation": (
                "point_base = base_T_gripper @ point_gripper"
            ),
        }
        for name, expected in required_attrs.items():
            actual = group.attrs.get(name)
            if actual != expected:
                raise ValueError(
                    f"Invalid wrist alignment attribute {name}: "
                    f"{actual!r} != {expected!r}"
                )
        required_arrays = (
            "sample_index",
            "base_T_gripper",
            "target_wall_time_ns",
            "source_before_wall_time_ns",
            "source_after_wall_time_ns",
            "bracket_interval_ns",
            "interpolation_fraction",
            "source_before_frame",
            "source_after_frame",
            "source_before_device_time_s",
            "source_after_device_time_s",
            "method",
        )
        missing = [name for name in required_arrays if name not in group]
        if missing:
            raise KeyError(
                "Stored wrist left-IR alignment is missing: "
                + ", ".join(missing)
            )
        sample_indices = np.asarray(group["sample_index"][:], dtype=np.uint64)
        count = sample_indices.shape[0]
        for name in required_arrays[1:]:
            if group[name].shape[0] != count:
                raise ValueError(
                    f"Stored wrist alignment array {name} has "
                    f"{group[name].shape[0]} rows; expected {count}"
                )
        matches = np.flatnonzero(sample_indices == int(sample_index))
        if matches.size == 0:
            raise KeyError(
                f"No stored wrist left-IR robot alignment for sample "
                f"{sample_index}"
            )
        if matches.size != 1:
            raise ValueError(
                f"Stored wrist left-IR alignment sample {sample_index} "
                f"occurs {matches.size} times"
            )
        row = int(matches[0])
        transform = np.asarray(group["base_T_gripper"][row], dtype=np.float64)
        if transform.shape != (4, 4) or not np.all(np.isfinite(transform)):
            raise ValueError("Stored wrist base_T_gripper must be a finite 4x4")
        if not np.allclose(
            transform[3], [0.0, 0.0, 0.0, 1.0], rtol=0.0, atol=1e-8
        ):
            raise ValueError(
                "Stored wrist base_T_gripper has an invalid homogeneous row"
            )
        rotation = transform[:3, :3]
        if not np.allclose(
            rotation.T @ rotation, np.eye(3), rtol=0.0, atol=1e-6
        ) or not np.isclose(
            np.linalg.det(rotation), 1.0, rtol=0.0, atol=1e-6
        ):
            raise ValueError(
                "Stored wrist base_T_gripper has an invalid rotation matrix"
            )

        def scalar(name: str, dtype: type) -> Any:
            return dtype(np.asarray(group[name][row]).item())

        target_ns = scalar("target_wall_time_ns", int)
        before_ns = scalar("source_before_wall_time_ns", int)
        after_ns = scalar("source_after_wall_time_ns", int)
        interval_ns = scalar("bracket_interval_ns", int)
        fraction = scalar("interpolation_fraction", float)
        before_device_time = scalar("source_before_device_time_s", float)
        after_device_time = scalar("source_after_device_time_s", float)
        method = str(np.asarray(group["method"][row]).item())
        if target_ns <= 0 or not (before_ns <= target_ns <= after_ns):
            raise ValueError(
                "Stored wrist alignment target is outside its source bracket"
            )
        if interval_ns < 0 or interval_ns != after_ns - before_ns:
            raise ValueError(
                "Stored wrist alignment bracket interval is inconsistent"
            )
        if not np.isfinite(fraction) or not 0.0 <= fraction <= 1.0:
            raise ValueError(
                "Stored wrist alignment interpolation fraction is invalid"
            )
        if (
            not np.isfinite(before_device_time)
            or not np.isfinite(after_device_time)
            or after_device_time < before_device_time
        ):
            raise ValueError("Stored wrist alignment device times are invalid")
        if not method:
            raise ValueError("Stored wrist alignment method is empty")

        alignment = {
            "available": True,
            "storage": "robot/wrist_left_ir_alignment",
            "sample_index": int(sample_index),
            "source_row": row,
            "target_camera": "wrist",
            "target_stream": "infrared_left",
            "target_timestamp_domain": "timestamp_domain.global_time",
            "target_wall_time_ns": target_ns,
            "source_before_wall_time_ns": before_ns,
            "source_after_wall_time_ns": after_ns,
            "bracket_interval_ns": interval_ns,
            "interpolation_fraction": fraction,
            "source_before_frame": scalar("source_before_frame", int),
            "source_after_frame": scalar("source_after_frame", int),
            "source_before_device_time_s": before_device_time,
            "source_after_device_time_s": after_device_time,
            "method": method,
            "robot_pose_time_reference": "host_wall_time_ns",
            "time_reference_is_host_access_proxy": True,
            "matrix_layout": str(group.attrs.get("matrix_layout", "row_major")),
            "transform_equation": required_attrs["transform_equation"],
        }
        return transform, alignment

    def robot_base_t_gripper_at_wall_time(
        self,
        wall_time_ns: int,
        max_bracket_interval_ns: int = 75_000_000,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Interpolate the recorded EEF trajectory at a global wall time.

        Robot state reads do not include a device timestamp. The read-start
        timestamp is the closest recorded time reference for the cached Franka
        state, so translation is linearly interpolated and orientation uses
        quaternion SLERP between adjacent recorder samples.
        """

        target_ns = int(wall_time_ns)
        if target_ns <= 0:
            raise ValueError("Robot interpolation wall_time_ns must be positive")
        max_interval_ns = int(max_bracket_interval_ns)
        if max_interval_ns <= 0:
            raise ValueError("max_bracket_interval_ns must be positive")
        state = self.root.get("robot/state")
        timing = self.root.get("time")
        if state is None or timing is None:
            raise KeyError("Episode has no robot state/time groups")
        required_state = ("eef_pos", "eef_quat")
        required_time = (
            "robot_read_start_wall_time_ns",
            "robot_read_end_wall_time_ns",
            "sample_index",
        )
        if any(name not in state for name in required_state) or any(
            name not in timing for name in required_time
        ):
            raise KeyError("Episode lacks timestamped robot EEF poses")

        timestamps = np.asarray(
            timing["robot_read_start_wall_time_ns"][:], dtype=np.int64
        )
        read_end_timestamps = np.asarray(
            timing["robot_read_end_wall_time_ns"][:], dtype=np.int64
        )
        sample_indices = np.asarray(timing["sample_index"][:], dtype=np.uint64)
        positions = np.asarray(state["eef_pos"][:], dtype=np.float64)
        quaternions = np.asarray(state["eef_quat"][:], dtype=np.float64)
        count = len(timestamps)
        if count == 0:
            raise ValueError("Episode has no timestamped robot poses")
        if (
            read_end_timestamps.shape != (count,)
            or sample_indices.shape != (count,)
            or positions.shape != (count, 3)
            or quaternions.shape != (count, 4)
        ):
            raise ValueError("Timestamped robot pose arrays have inconsistent shapes")
        if not np.all(np.isfinite(positions)) or not np.all(
            np.isfinite(quaternions)
        ):
            raise ValueError("Timestamped robot poses contain non-finite values")
        if np.any(np.diff(timestamps) <= 0):
            raise ValueError("Robot read timestamps must be strictly increasing")
        if np.any(read_end_timestamps < timestamps):
            raise ValueError("Robot read end precedes its start timestamp")
        quaternion_norms = np.linalg.norm(quaternions, axis=1)
        if np.any(quaternion_norms < 1e-9):
            raise ValueError("Timestamped robot pose has a zero quaternion")
        quaternions = quaternions / quaternion_norms[:, None]

        upper = int(np.searchsorted(timestamps, target_ns, side="left"))
        if target_ns < timestamps[0] or target_ns > timestamps[-1]:
            raise ValueError(
                "Wrist exposure is outside the recorded robot-pose time range"
            )
        if timestamps[upper] == target_ns:
            lower = upper
        else:
            lower = upper - 1

        if lower == upper:
            interval_ns = 0
            fraction = 0.0
            position = positions[lower]
            rotation = Rotation.from_quat(quaternions[lower]).as_matrix()
            method = "exact_robot_read"
        else:
            interval_ns = int(timestamps[upper] - timestamps[lower])
            if interval_ns > max_interval_ns:
                raise ValueError(
                    "Robot-pose bracket is too wide for safe interpolation: "
                    f"{interval_ns / 1e6:.3f} ms > "
                    f"{max_interval_ns / 1e6:.3f} ms"
                )
            fraction = float(target_ns - timestamps[lower]) / interval_ns
            position = (
                (1.0 - fraction) * positions[lower]
                + fraction * positions[upper]
            )
            rotations = Rotation.from_quat(
                np.stack([quaternions[lower], quaternions[upper]])
            )
            rotation = Slerp([0.0, 1.0], rotations)([fraction]).as_matrix()[0]
            method = "linear_translation_quaternion_slerp"

        transform = np.eye(4, dtype=np.float64)
        transform[:3, :3] = rotation
        transform[:3, 3] = position
        rows = [lower] if lower == upper else [lower, upper]
        alignment = {
            "available": True,
            "method": method,
            "target_wall_time_ns": target_ns,
            "robot_pose_time_reference": "robot_read_start_wall_time_ns",
            "time_reference_is_host_access_proxy": True,
            "max_bracket_interval_ns": max_interval_ns,
            "bracket_interval_ns": interval_ns,
            "source_rows": rows,
            "source_sample_indices": [int(sample_indices[row]) for row in rows],
            "source_wall_time_ns": [int(timestamps[row]) for row in rows],
            "source_robot_read_duration_ns": [
                int(read_end_timestamps[row] - timestamps[row]) for row in rows
            ],
            "interpolation_fraction": fraction,
            "target_minus_nearest_robot_read_ns": int(
                target_ns
                - timestamps[
                    min(rows, key=lambda row: abs(int(timestamps[row]) - target_ns))
                ]
            ),
        }
        return transform, alignment

    def robot_state(self, sample_index: int) -> dict[str, Any]:
        """Return a JSON-safe robot state for an exact recorder sample."""

        row = self.sample_position(sample_index)
        state = self.root.get("robot/state")
        if state is None:
            raise KeyError("Episode has no robot/state group")
        required = (
            "joint_positions",
            "eef_pos",
            "eef_quat",
            "eef_axis_angle",
            "eef_pose",
            "gripper_position",
        )
        missing = [name for name in required if name not in state]
        if missing:
            raise KeyError("Robot state is missing: " + ", ".join(missing))
        values = {
            name: np.asarray(state[name][row], dtype=np.float64)
            for name in required
        }
        expected_shapes = {
            "joint_positions": (7,),
            "eef_pos": (3,),
            "eef_quat": (4,),
            "eef_axis_angle": (3,),
            "eef_pose": (7,),
        }
        for name, shape in expected_shapes.items():
            if values[name].shape != shape or not np.all(
                np.isfinite(values[name])
            ):
                raise ValueError(f"Robot state {name} must have shape {shape}")
        gripper = values["gripper_position"].reshape(-1)
        if gripper.size != 1 or not np.isfinite(gripper[0]):
            raise ValueError("Robot gripper_position must be one finite value")
        expected_eef_pose = np.concatenate(
            [values["eef_pos"], values["eef_quat"]]
        )
        if not np.allclose(
            values["eef_pose"], expected_eef_pose, rtol=0.0, atol=1e-8
        ):
            raise ValueError("Robot eef_pose disagrees with eef_pos/eef_quat")
        base_t_gripper = self.robot_base_t_gripper(sample_index)
        result = {
            "sample_index": int(sample_index),
            "source_row": row,
            "joint_positions_rad": values["joint_positions"].tolist(),
            "eef_position_m": values["eef_pos"].tolist(),
            "eef_quaternion_xyzw": values["eef_quat"].tolist(),
            "eef_axis_angle_rad": values["eef_axis_angle"].tolist(),
            "eef_pose_xyz_xyzw": values["eef_pose"].tolist(),
            "gripper_position": float(gripper[0]),
            "base_T_gripper": base_t_gripper.tolist(),
            "matrix_layout": "row_major",
            "transform_equation": (
                "point_base = base_T_gripper @ point_gripper"
            ),
        }
        if self.root.get("robot/timestamps") is not None:
            result["packet_timing"] = self.robot_packet_timing(sample_index)
        return result

    def camera_timestamps(
        self, camera: str, sample_index: int
    ) -> dict[str, Any]:
        """Return timestamps/frame numbers for one exact camera sample."""

        row = self.frame_position(camera, sample_index)
        timestamps = self._camera(camera)["timestamps"]
        result: dict[str, Any] = {"source_row": row}
        for name in timestamps.array_keys():
            value = np.asarray(timestamps[name][row]).item()
            result[name] = value
        result["timestamp_domains"] = dict(timestamps.attrs)
        return result

    def time_record(self, sample_index: int) -> dict[str, int]:
        """Return recorder/robot timing for one exact sample."""

        row = self.sample_position(sample_index)
        timing = self.root["time"]
        return {
            name: int(np.asarray(timing[name][row]).item())
            for name in timing.array_keys()
        }

    def stream_intrinsics(self, camera: str, stream: str) -> CameraIntrinsics:
        calibration = self._calibration(camera)
        path = f"streams/{stream}/intrinsic_matrix"
        if path not in calibration:
            raise KeyError(
                f"Camera {camera!r} calibration has no intrinsics for {stream!r}"
            )
        matrix = np.asarray(calibration[path][:], dtype=np.float64)
        if matrix.shape != (3, 3) or not np.all(np.isfinite(matrix)):
            raise ValueError(
                f"Invalid {stream!r} intrinsic matrix for {camera!r}: {matrix}"
            )
        return CameraIntrinsics(matrix=matrix, source_stream=stream)

    def stereo_calibration(
        self, camera: str
    ) -> tuple[CameraIntrinsics, float]:
        calibration = self._calibration(camera)
        intrinsics = self.stream_intrinsics(camera, "infrared_left")
        baseline = calibration.attrs.get("stereo_baseline_m")
        if baseline is None or not np.isfinite(float(baseline)):
            raise ValueError(f"Invalid stereo baseline for {camera!r}: {baseline}")
        if float(baseline) <= 0.0:
            raise ValueError(f"Stereo baseline must be positive: {baseline}")
        return intrinsics, float(baseline)

    def depth_intrinsics(self, camera: str) -> CameraIntrinsics:
        """Return intrinsics matching the coordinate grid of saved depth."""

        calibration = self._calibration(camera)
        path = "saved_depth/intrinsics/intrinsic_matrix"
        if path not in calibration:
            raise KeyError(
                f"Camera {camera!r} calibration has no saved-depth intrinsics"
            )
        matrix = np.asarray(calibration[path][:], dtype=np.float64)
        geometry = str(
            calibration["saved_depth"].attrs.get("geometry_stream", "unknown")
        )
        if matrix.shape != (3, 3) or not np.all(np.isfinite(matrix)):
            raise ValueError(
                f"Invalid saved-depth intrinsic matrix for {camera!r}: {matrix}"
            )
        return CameraIntrinsics(matrix=matrix, source_stream=geometry)

    def depth_scale_m(self, camera: str) -> float:
        calibration = self._calibration(camera)
        if "saved_depth" not in calibration:
            raise KeyError(
                f"Camera {camera!r} calibration has no saved_depth group"
            )
        scale = calibration["saved_depth"].attrs.get("depth_scale_m")
        if scale is None or not np.isfinite(float(scale)) or float(scale) <= 0.0:
            raise ValueError(f"Invalid depth scale for {camera!r}: {scale}")
        return float(scale)

    def depth_m(self, camera: str, sample_index: int) -> np.ndarray:
        depth = self.depth_raw(camera, sample_index)
        if np.issubdtype(depth.dtype, np.integer):
            return depth.astype(np.float32) * self.depth_scale_m(camera)
        if np.issubdtype(depth.dtype, np.floating):
            return depth.astype(np.float32, copy=False)
        raise ValueError(f"Unsupported depth dtype: {depth.dtype}")

    def optical_transform(
        self,
        camera: str,
        name: str = "infrared_left_optical_to_color_optical",
    ) -> np.ndarray:
        """Load a saved 4x4 optical-frame transform."""

        calibration = self._calibration(camera)
        path = f"optical_frame_transforms/{name}/transform"
        if path not in calibration:
            raise KeyError(f"Camera {camera!r} calibration has no transform {name!r}")
        transform = np.asarray(calibration[path][:], dtype=np.float64)
        if transform.shape != (4, 4) or not np.all(np.isfinite(transform)):
            raise ValueError(f"Invalid optical transform {name!r}: {transform}")
        return transform


def depth_to_points(
    depth_m: np.ndarray,
    intrinsics: CameraIntrinsics,
    max_depth_m: float = 3.0,
    stride: int = 2,
) -> np.ndarray:
    """Back-project a depth image to XYZ points in its optical frame."""

    if stride < 1:
        raise ValueError("stride must be >= 1")
    if max_depth_m <= 0.0:
        raise ValueError("max_depth_m must be positive")
    depth_image = np.asarray(depth_m, dtype=np.float32)
    if depth_image.ndim != 2:
        raise ValueError(f"Expected an HxW depth image, got {depth_image.shape}")

    depth = depth_image[::stride, ::stride]
    v, u = np.mgrid[0 : depth.shape[0], 0 : depth.shape[1]]
    u = u.astype(np.float32) * stride
    v = v.astype(np.float32) * stride
    valid = (
        np.isfinite(depth)
        & (depth > 0.0)
        & (depth <= float(max_depth_m))
    )
    z = depth[valid]
    x = (u[valid] - intrinsics.cx) * z / intrinsics.fx
    y = (v[valid] - intrinsics.cy) * z / intrinsics.fy
    return np.column_stack((x, y, z)).astype(np.float32, copy=False)
