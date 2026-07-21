"""Incremental, crash-identifiable Zarr episode recording."""

from __future__ import annotations

import datetime
import os
import queue
import shutil
import threading
import time
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

import cv2
import numpy as np
import zarr
from zarr.codecs import BloscCodec, BloscShuffle


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


class ZarrDataCollector:
    """Write multimodal episodes incrementally through one bounded writer queue.

    RGB images are JPEG encoded into a packed byte stream. Depth, infrared,
    robot, action, and tactile arrays remain typed, chunked Zarr arrays.
    """

    FORMAT_NAME = "gello_multimodal_episode"
    FORMAT_VERSION = 1
    REQUIRED_ROBOT_STATE_KEYS = (
        "joint_positions",
        "eef_pos",
        "eef_quat",
        "eef_axis_angle",
        "eef_pose",
        "gripper_position",
    )
    REQUIRED_CAMERA_DENSE_STREAMS = (
        ("depth", np.uint16),
        ("infrared_left", np.uint8),
        ("infrared_right", np.uint8),
    )
    CAMERA_TIMESTAMP_FIELDS = (
        ("read_wall_time_ns", np.int64),
        ("read_monotonic_time_ns", np.int64),
        ("rgb_timestamp_ms", np.float64),
        ("rgb_frame_number", np.uint64),
        ("depth_timestamp_ms", np.float64),
        ("depth_frame_number", np.uint64),
        ("infrared_left_timestamp_ms", np.float64),
        ("infrared_left_frame_number", np.uint64),
        ("infrared_right_timestamp_ms", np.float64),
        ("infrared_right_frame_number", np.uint64),
    )
    OBSERVATION_TIME_FIELDS = (
        "observation_start_wall_time_ns",
        "observation_start_monotonic_time_ns",
        "observation_end_wall_time_ns",
        "observation_end_monotonic_time_ns",
        "robot_read_start_wall_time_ns",
        "robot_read_start_monotonic_time_ns",
        "robot_read_end_wall_time_ns",
        "robot_read_end_monotonic_time_ns",
    )
    ROBOT_PACKET_TIMING_FIELDS = (
        ("packet_wall_time_ns", np.int64),
        ("packet_monotonic_time_ns", np.int64),
        ("robot_frame", np.uint64),
        ("device_time_s", np.float64),
    )
    WRIST_LEFT_IR_ALIGNMENT_FIELDS = (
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
    ASYNC_ACQUISITION_MODE = "async_timestamped_snapshots"

    def __init__(
        self,
        save_dir: str,
        camera_names: Iterable[str] = (),
        flush_freq: int = 16,
        queue_size: int = 4,
        jpeg_quality: int = 90,
    ) -> None:
        self.save_dir = Path(save_dir).expanduser()
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.camera_names = tuple(camera_names)
        self.flush_freq = max(1, int(flush_freq))
        self.jpeg_quality = int(np.clip(jpeg_quality, 1, 100))

        self._compressor = BloscCodec(
            cname="zstd",
            clevel=3,
            shuffle=BloscShuffle.shuffle,
        )
        self._queue: queue.Queue = queue.Queue(maxsize=max(1, int(queue_size)))
        self._stop_token = object()
        self._writer_error: Optional[BaseException] = None
        self._writer = threading.Thread(
            target=self._writer_loop,
            name="zarr-episode-writer",
            daemon=True,
        )
        self._writer.start()

        self._root = None
        self._arrays: Dict[str, Any] = {}
        self._buffer = []
        self._partial_path: Optional[Path] = None
        self._final_path: Optional[Path] = None
        self._episode_start_wall_time_ns: Optional[int] = None
        self._episode_start_monotonic_time_ns: Optional[int] = None
        self._transition_count = 0
        self._expected_tactile_sensor_ids = ()
        self._camera_timestamp_domains: Dict[tuple[str, str], str] = {}
        self._acquisition_mode: Optional[str] = None
        self._closed = False

    @property
    def current_path(self) -> Optional[Path]:
        return self._partial_path

    def start_episode(
        self,
        env_args: Dict[str, Any],
        camera_calibrations: Optional[Dict[str, Any]] = None,
        tactile_metadata: Optional[Dict[str, Any]] = None,
    ) -> Path:
        if self._root is not None:
            raise RuntimeError("An episode is already active")
        self._raise_writer_error()

        camera_calibrations = camera_calibrations or {}
        missing_calibrations = set(self.camera_names) - set(camera_calibrations)
        if missing_calibrations:
            raise ValueError(
                "Missing camera calibration for: "
                + ", ".join(sorted(missing_calibrations))
            )
        for camera_name in self.camera_names:
            calibration = camera_calibrations[camera_name]
            streams = calibration.get("streams", {})
            missing_stream_calibrations = {
                "color",
                "depth",
                "infrared_left",
                "infrared_right",
            } - set(streams)
            if missing_stream_calibrations:
                raise ValueError(
                    f"Missing {camera_name} stream calibration for: "
                    + ", ".join(sorted(missing_stream_calibrations))
                )
            if "saved_depth" not in calibration:
                raise ValueError(
                    f"Missing saved-depth calibration for camera {camera_name}"
                )
            baseline = calibration.get("stereo_baseline_m")
            if baseline is None or float(baseline) <= 0.0:
                raise ValueError(
                    f"Invalid stereo baseline for camera {camera_name}: {baseline}"
                )
            transforms = calibration.get(
                "optical_frame_transforms", {}
            )
            if "infrared_left_optical_to_color_optical" not in transforms:
                raise ValueError(
                    "Missing infrared-left-optical to color-optical transform "
                    f"for camera {camera_name}"
                )
        tactile_metadata = tactile_metadata or {}

        now = datetime.datetime.now()
        stem = now.strftime("%Y%m%d_%H%M%S_%f")
        self._final_path = self.save_dir / f"{stem}.zarr"
        self._partial_path = self.save_dir / f"{stem}.zarr.partial"
        suffix = 1
        while self._final_path.exists() or self._partial_path.exists():
            self._final_path = self.save_dir / f"{stem}_{suffix}.zarr"
            self._partial_path = self.save_dir / f"{stem}_{suffix}.zarr.partial"
            suffix += 1

        self._root = zarr.open_group(
            str(self._partial_path), mode="w", zarr_format=3
        )
        self._episode_start_wall_time_ns = time.time_ns()
        self._episode_start_monotonic_time_ns = time.monotonic_ns()
        env_kwargs = env_args.get("env_kwargs", {})
        acquisition_mode = (
            env_kwargs.get("acquisition_mode")
            if isinstance(env_kwargs, dict)
            else None
        )
        self._acquisition_mode = (
            str(acquisition_mode) if acquisition_mode is not None else None
        )
        self._root.attrs.update(
            {
                "format": self.FORMAT_NAME,
                "format_version": self.FORMAT_VERSION,
                "zarr_format": 3,
                "status": "recording",
                "success": False,
                "start_wall_time_ns": self._episode_start_wall_time_ns,
                "start_monotonic_time_ns": self._episode_start_monotonic_time_ns,
                "env_args": _json_safe(env_args),
                "camera_names": list(self.camera_names),
                "required_camera_streams": [
                    "rgb",
                    "depth",
                    "infrared_left",
                    "infrared_right",
                ],
            }
        )
        if self._acquisition_mode is not None:
            self._root.attrs["acquisition_mode"] = self._acquisition_mode
        self._arrays = {}
        self._buffer = []
        self._transition_count = 0
        self._expected_tactile_sensor_ids = tuple(sorted(tactile_metadata))
        self._camera_timestamp_domains = {}

        for camera_name, calibration in camera_calibrations.items():
            calibration_group = self._require_group(
                f"cameras/{camera_name}/calibration"
            )
            self._write_static_mapping(calibration_group, calibration)

        for sensor_id, metadata in tactile_metadata.items():
            group = self._require_group(f"tactile/{sensor_id}")
            group.attrs.update(_json_safe(metadata))
            group.attrs["units"] = "raw_counts"

        print(f"ZarrDataCollector: recording to {self._partial_path}")
        return self._partial_path

    def collect(self, data: Dict[str, Any]) -> None:
        if self._root is None:
            raise RuntimeError("start_episode() must be called before collect()")
        self._raise_writer_error()
        observation = data["obs"]
        if (
            self._acquisition_mode == self.ASYNC_ACQUISITION_MODE
            and not isinstance(
                observation.get("wrist_left_ir_robot_alignment"), dict
            )
        ):
            raise ValueError(
                "Async timestamped acquisition requires "
                "wrist_left_ir_robot_alignment for every observation"
            )
        if (
            self._acquisition_mode == self.ASYNC_ACQUISITION_MODE
            and not isinstance(observation.get("robot_state_timing"), dict)
        ):
            raise ValueError(
                "Async timestamped acquisition requires robot_state_timing "
                "for every observation"
            )
        timing = observation.get("observation_timing")
        if not isinstance(timing, dict):
            raise ValueError("Observation is missing observation_timing")
        missing_timing = set(self.OBSERVATION_TIME_FIELDS) - set(timing)
        if missing_timing:
            raise ValueError(
                "Observation timing is incomplete; missing: "
                + ", ".join(sorted(missing_timing))
            )
        sample = {
            "sample_index": self._transition_count,
            "wall_time_ns": int(timing["observation_end_wall_time_ns"]),
            "monotonic_time_ns": int(
                timing["observation_end_monotonic_time_ns"]
            ),
            "observation_timing": {
                field: int(timing[field]) for field in self.OBSERVATION_TIME_FIELDS
            },
            "action_command_wall_time_ns": int(
                data.get(
                    "action_command_wall_time_ns",
                    timing["observation_end_wall_time_ns"],
                )
            ),
            "action_command_monotonic_time_ns": int(
                data.get(
                    "action_command_monotonic_time_ns",
                    timing["observation_end_monotonic_time_ns"],
                )
            ),
            "obs": observation,
            "act_delta": np.asarray(data["act_delta"]).copy(),
            "act_abs": np.asarray(data["act_abs"]).copy(),
            "control_enabled": bool(data["control_enabled"]),
        }
        self._buffer.append(sample)
        self._transition_count += 1
        if len(self._buffer) >= self.flush_freq:
            self._enqueue_buffer()

    def end_episode(self, success: bool = True) -> Optional[Path]:
        if self._root is None:
            return None
        self._enqueue_buffer()
        self._queue.join()
        self._raise_writer_error()

        end_wall_time_ns = time.time_ns()
        end_monotonic_time_ns = time.monotonic_ns()
        partial_path = self._partial_path
        final_path = self._final_path
        sample_count = self._transition_count

        if sample_count == 0:
            self._root.attrs.update(
                {
                    "status": "empty",
                    "success": False,
                    "end_wall_time_ns": end_wall_time_ns,
                    "end_monotonic_time_ns": end_monotonic_time_ns,
                    "sample_count": 0,
                }
            )
            self._clear_active_episode()
            shutil.rmtree(partial_path)
            print("ZarrDataCollector: discarded empty episode")
            return None

        if success:
            try:
                self._validate_streams()
            except BaseException:
                self._root.attrs.update(
                    {
                        "status": "invalid",
                        "success": False,
                        "end_wall_time_ns": end_wall_time_ns,
                        "end_monotonic_time_ns": end_monotonic_time_ns,
                        "sample_count": sample_count,
                    }
                )
                raise

        self._root.attrs.update(
            {
                "status": "complete" if success else "rejected",
                "success": bool(success),
                "end_wall_time_ns": end_wall_time_ns,
                "end_monotonic_time_ns": end_monotonic_time_ns,
                "sample_count": self._transition_count,
                "duration_s": (
                    end_monotonic_time_ns - self._episode_start_monotonic_time_ns
                )
                / 1e9,
            }
        )
        self._clear_active_episode()

        if success:
            os.replace(partial_path, final_path)
            print(
                f"ZarrDataCollector: saved {sample_count} samples to {final_path}"
            )
            return final_path

        shutil.rmtree(partial_path)
        print(f"ZarrDataCollector: discarded rejected episode {partial_path}")
        return None

    def _clear_active_episode(self) -> None:
        self._root = None
        self._arrays = {}
        self._buffer = []
        self._partial_path = None
        self._final_path = None
        self._expected_tactile_sensor_ids = ()
        self._camera_timestamp_domains = {}
        self._acquisition_mode = None

    def close(self) -> None:
        if self._closed:
            return
        if self._root is not None:
            # Preserve interrupted data for inspection/recovery rather than
            # presenting it as a completed episode or deleting it.
            self._enqueue_buffer()
            self._queue.join()
            if self._writer_error is None:
                if self._root.attrs.get("status") == "recording":
                    self._root.attrs.update(
                        {
                            "status": "interrupted",
                            "success": False,
                            "end_wall_time_ns": time.time_ns(),
                            "end_monotonic_time_ns": time.monotonic_ns(),
                            "sample_count": self._transition_count,
                        }
                    )
                print(
                    "ZarrDataCollector: preserved interrupted episode at "
                    f"{self._partial_path}"
                )
            self._clear_active_episode()
        self._queue.put(self._stop_token)
        self._writer.join()
        self._closed = True
        self._raise_writer_error()

    def _enqueue_buffer(self) -> None:
        if not self._buffer:
            return
        batch = self._buffer
        self._buffer = []
        self._queue.put(batch)

    def _writer_loop(self) -> None:
        while True:
            item = self._queue.get()
            try:
                if item is self._stop_token:
                    return
                if self._writer_error is None:
                    self._write_batch(item)
            except BaseException as exc:  # preserve and surface writer failures
                self._writer_error = exc
            finally:
                self._queue.task_done()

    def _raise_writer_error(self) -> None:
        if self._writer_error is not None:
            raise RuntimeError("Zarr writer failed") from self._writer_error

    def _require_group(self, path: str):
        group = self._root
        for name in path.strip("/").split("/"):
            group = group.require_group(name)
        return group

    def _write_static_mapping(self, group: Any, values: Dict[str, Any]) -> None:
        for key, value in values.items():
            key = str(key)
            if isinstance(value, dict):
                self._write_static_mapping(group.require_group(key), value)
                continue
            if value is None or isinstance(value, (str, int, float, bool)):
                group.attrs[key] = _json_safe(value)
                continue
            array = np.asarray(value)
            if array.dtype.kind in "biuf" and array.size:
                group.create_array(
                    key,
                    data=array,
                    chunks=array.shape,
                    compressors=[self._compressor],
                    overwrite=True,
                )
            else:
                group.attrs[key] = _json_safe(value)

    def _get_or_create_array(
        self,
        path: str,
        data: np.ndarray,
        chunk_rows: int,
        compress: bool = True,
    ):
        if path in self._arrays:
            return self._arrays[path]
        parent_path, name = path.rsplit("/", 1)
        group = self._require_group(parent_path)
        chunks = (max(1, int(chunk_rows)),) + data.shape[1:]
        array = group.create_array(
            name,
            shape=(0,) + data.shape[1:],
            chunks=chunks,
            dtype=data.dtype,
            compressors=[self._compressor] if compress else None,
        )
        self._arrays[path] = array
        return array

    def _append_array(
        self,
        path: str,
        values: Any,
        chunk_rows: int = 1024,
        dtype: Optional[np.dtype] = None,
        compress: bool = True,
    ) -> None:
        data = np.asarray(values, dtype=dtype)
        if data.ndim == 0:
            data = data.reshape(1)
        array = self._get_or_create_array(path, data, chunk_rows, compress)
        if array.shape[1:] != data.shape[1:]:
            raise ValueError(
                f"Shape changed for {path}: {array.shape[1:]} != {data.shape[1:]}"
            )
        old_size = array.shape[0]
        array.resize((old_size + data.shape[0],) + array.shape[1:])
        array[old_size:] = data

    def _append_rgb(self, camera_name: str, images: Iterable[np.ndarray]) -> None:
        encoded_frames = []
        image_shape = None
        for image in images:
            rgb = np.asarray(image, dtype=np.uint8)
            if rgb.ndim != 3 or rgb.shape[2] != 3:
                raise ValueError(
                    f"Expected HxWx3 RGB data for {camera_name}, got {rgb.shape}"
                )
            image_shape = rgb.shape
            success, encoded = cv2.imencode(
                ".jpg",
                cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
                [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality],
            )
            if not success:
                raise RuntimeError(f"JPEG encoding failed for {camera_name}")
            encoded_frames.append(encoded.reshape(-1))

        rgb_group = self._require_group(f"cameras/{camera_name}/rgb")
        decoded_shape = list(image_shape)
        previous_shape = rgb_group.attrs.get("decoded_shape")
        if previous_shape is not None and list(previous_shape) != decoded_shape:
            raise ValueError(
                f"RGB shape changed for {camera_name}: "
                f"{previous_shape} != {decoded_shape}"
            )
        rgb_group.attrs.update(
            {
                "encoding": "jpeg",
                "jpeg_quality": self.jpeg_quality,
                "decoded_shape": decoded_shape,
                "color_order": "RGB",
            }
        )
        data_path = f"cameras/{camera_name}/rgb/data"
        offsets_path = f"cameras/{camera_name}/rgb/offsets"
        if offsets_path not in self._arrays:
            self._append_array(
                offsets_path,
                np.asarray([0], dtype=np.uint64),
                chunk_rows=4096,
                compress=False,
            )
        data_array = self._arrays.get(data_path)
        current_bytes = 0 if data_array is None else data_array.shape[0]
        lengths = np.asarray(
            [len(frame) for frame in encoded_frames], dtype=np.uint64
        )
        payload = np.concatenate(encoded_frames).astype(np.uint8, copy=False)
        self._append_array(
            data_path, payload, chunk_rows=1024 * 1024, compress=False
        )
        endpoints = current_bytes + np.cumsum(lengths, dtype=np.uint64)
        self._append_array(
            offsets_path, endpoints, chunk_rows=4096, compress=False
        )

    def _write_batch(self, batch: list[Dict[str, Any]]) -> None:
        sample_indices = np.asarray(
            [sample["sample_index"] for sample in batch], dtype=np.uint64
        )
        wall_times = np.asarray(
            [sample["wall_time_ns"] for sample in batch], dtype=np.int64
        )
        monotonic_times = np.asarray(
            [sample["monotonic_time_ns"] for sample in batch], dtype=np.int64
        )
        self._append_array("time/sample_index", sample_indices)
        self._append_array("time/wall_time_ns", wall_times)
        self._append_array("time/monotonic_time_ns", monotonic_times)
        for field in self.OBSERVATION_TIME_FIELDS:
            self._append_array(
                f"time/{field}",
                np.asarray(
                    [sample["observation_timing"][field] for sample in batch],
                    dtype=np.int64,
                ),
            )
        for field in (
            "action_command_wall_time_ns",
            "action_command_monotonic_time_ns",
        ):
            self._append_array(
                f"time/{field}",
                np.asarray([sample[field] for sample in batch], dtype=np.int64),
            )
        self._append_array(
            "control/action_delta",
            np.stack([sample["act_delta"] for sample in batch]),
            dtype=np.float64,
        )
        self._append_array(
            "control/action_absolute",
            np.stack([sample["act_abs"] for sample in batch]),
            dtype=np.float64,
        )
        self._append_array(
            "control/enabled",
            np.asarray([sample["control_enabled"] for sample in batch]),
            dtype=np.bool_,
        )
        self._require_group("control").attrs.update(
            {
                "action_absolute_encoding": (
                    "xyz_m_rotvec_rad_logical_gripper"
                ),
                "action_absolute_replayable": True,
                "action_delta_replayable": False,
                "transition_pairing": "pre_action_observation_then_action",
                "control_enabled_meaning": "quest_pose_clutch_engaged",
            }
        )

        observations = [sample["obs"] for sample in batch]
        self._write_robot_observations(observations)
        self._write_robot_packet_timings(observations, sample_indices)
        self._write_wrist_left_ir_alignments(observations, sample_indices)
        for camera_name in self.camera_names:
            self._write_camera_batch(camera_name, observations, sample_indices)
        self._write_tactile_batch(observations, sample_indices)

    def _write_robot_observations(self, observations: list[Dict[str, Any]]) -> None:
        for key in self.REQUIRED_ROBOT_STATE_KEYS:
            if not all(key in obs for obs in observations):
                raise ValueError(f"Missing required robot observation: {key}")
            values = [obs[key] for obs in observations]
            try:
                stacked = np.stack(values)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"Could not stack required robot observation {key}"
                ) from exc
            if stacked.dtype.kind not in "biuf":
                raise ValueError(
                    f"Robot observation {key} is not numeric: {stacked.dtype}"
                )
            if stacked.dtype.kind == "f":
                stacked = stacked.astype(np.float64, copy=False)
            self._append_array(f"robot/state/{key}", stacked)

    def _write_robot_packet_timings(
        self,
        observations: list[Dict[str, Any]],
        sample_indices: np.ndarray,
    ) -> None:
        present = [
            isinstance(obs.get("robot_state_timing"), dict)
            for obs in observations
        ]
        if not any(present):
            return
        if not all(present):
            raise ValueError("robot_state_timing is missing from part of a batch")
        timings = [obs["robot_state_timing"] for obs in observations]
        required = {name for name, _ in self.ROBOT_PACKET_TIMING_FIELDS}
        for timing in timings:
            missing = required - set(timing)
            if missing:
                raise ValueError(
                    "Robot packet timing is incomplete; missing: "
                    + ", ".join(sorted(missing))
                )

        prefix = "robot/timestamps"
        self._append_array(f"{prefix}/sample_index", sample_indices)
        for field, dtype in self.ROBOT_PACKET_TIMING_FIELDS:
            raw_values = [timing[field] for timing in timings]
            if field == "robot_frame":
                try:
                    integer_values = [int(value) for value in raw_values]
                except (TypeError, ValueError, OverflowError) as exc:
                    raise ValueError(
                        "Robot robot_frame values must be non-negative integers"
                    ) from exc
                if any(
                    frame < 0 or frame != value
                    for frame, value in zip(integer_values, raw_values)
                ):
                    raise ValueError(
                        "Robot robot_frame values must be non-negative integers"
                    )
                raw_values = integer_values
            values = np.asarray(raw_values, dtype=dtype)
            if field in ("packet_wall_time_ns", "packet_monotonic_time_ns"):
                if np.any(values <= 0):
                    raise ValueError(f"Robot {field} values must be positive")
            elif field == "device_time_s" and (
                not np.all(np.isfinite(values)) or np.any(values < 0.0)
            ):
                raise ValueError(
                    "Robot packet device_time_s values must be finite and "
                    "non-negative"
                )
            self._append_array(f"{prefix}/{field}", values, dtype=dtype)
        group = self._require_group(prefix)
        group.attrs.update(
            {
                "packet_source": "FrankaRobotStateMessage",
                "device_clock": "libfranka_duration",
                "host_time_mapping": (
                    "device_time_sliding_min_with_receipt_fallback"
                ),
                "host_time_is_proxy": True,
            }
        )

    def _write_wrist_left_ir_alignments(
        self,
        observations: list[Dict[str, Any]],
        sample_indices: np.ndarray,
    ) -> None:
        present = [
            isinstance(obs.get("wrist_left_ir_robot_alignment"), dict)
            for obs in observations
        ]
        if not any(present):
            return

        selected_indices = np.flatnonzero(present)
        alignments = [
            observations[int(index)]["wrist_left_ir_robot_alignment"]
            for index in selected_indices
        ]
        for alignment in alignments:
            missing = set(self.WRIST_LEFT_IR_ALIGNMENT_FIELDS) - set(alignment)
            if missing:
                raise ValueError(
                    "Wrist left-IR robot alignment is incomplete; missing: "
                    + ", ".join(sorted(missing))
                )

        transforms = np.stack(
            [
                np.asarray(alignment["base_T_gripper"], dtype=np.float64)
                for alignment in alignments
            ]
        )
        if transforms.shape[1:] != (4, 4) or not np.all(
            np.isfinite(transforms)
        ):
            raise ValueError(
                "Wrist left-IR base_T_gripper must contain finite 4x4 matrices"
            )
        if not np.allclose(
            transforms[:, 3, :],
            np.asarray([0.0, 0.0, 0.0, 1.0]),
            rtol=0.0,
            atol=1e-8,
        ):
            raise ValueError(
                "Wrist left-IR base_T_gripper has an invalid homogeneous row"
            )

        target_times = np.asarray(
            [alignment["target_wall_time_ns"] for alignment in alignments],
            dtype=np.int64,
        )
        before_times = np.asarray(
            [
                alignment["source_before_wall_time_ns"]
                for alignment in alignments
            ],
            dtype=np.int64,
        )
        after_times = np.asarray(
            [
                alignment["source_after_wall_time_ns"]
                for alignment in alignments
            ],
            dtype=np.int64,
        )
        intervals = np.asarray(
            [alignment["bracket_interval_ns"] for alignment in alignments],
            dtype=np.int64,
        )
        fractions = np.asarray(
            [alignment["interpolation_fraction"] for alignment in alignments],
            dtype=np.float64,
        )
        before_device_times = np.asarray(
            [
                alignment["source_before_device_time_s"]
                for alignment in alignments
            ],
            dtype=np.float64,
        )
        after_device_times = np.asarray(
            [
                alignment["source_after_device_time_s"]
                for alignment in alignments
            ],
            dtype=np.float64,
        )
        if np.any(target_times <= 0):
            raise ValueError("Wrist left-IR target wall times must be positive")
        if np.any(before_times > target_times) or np.any(
            target_times > after_times
        ):
            raise ValueError(
                "Wrist left-IR target time must lie inside its robot bracket"
            )
        if np.any(intervals < 0) or np.any(
            intervals != after_times - before_times
        ):
            raise ValueError(
                "Wrist left-IR bracket_interval_ns disagrees with source times"
            )
        if not np.all(np.isfinite(fractions)) or np.any(
            fractions < 0.0
        ) or np.any(fractions > 1.0):
            raise ValueError(
                "Wrist left-IR interpolation fractions must be finite in [0, 1]"
            )
        if not np.all(np.isfinite(before_device_times)) or not np.all(
            np.isfinite(after_device_times)
        ):
            raise ValueError("Wrist left-IR device times must be finite")
        if np.any(after_device_times < before_device_times):
            raise ValueError(
                "Wrist left-IR source device times must be nondecreasing"
            )

        prefix = "robot/wrist_left_ir_alignment"
        self._append_array(
            f"{prefix}/sample_index", sample_indices[selected_indices]
        )
        self._append_array(f"{prefix}/base_T_gripper", transforms)
        for name, values in (
            ("target_wall_time_ns", target_times),
            ("source_before_wall_time_ns", before_times),
            ("source_after_wall_time_ns", after_times),
            ("bracket_interval_ns", intervals),
            ("interpolation_fraction", fractions),
            (
                "source_before_frame",
                np.asarray(
                    [
                        alignment["source_before_frame"]
                        for alignment in alignments
                    ],
                    dtype=np.int64,
                ),
            ),
            (
                "source_after_frame",
                np.asarray(
                    [alignment["source_after_frame"] for alignment in alignments],
                    dtype=np.int64,
                ),
            ),
            ("source_before_device_time_s", before_device_times),
            ("source_after_device_time_s", after_device_times),
        ):
            self._append_array(f"{prefix}/{name}", values)
        self._append_string_array(
            f"{prefix}/method",
            [str(alignment["method"]) for alignment in alignments],
        )

        group = self._require_group(prefix)
        group.attrs.update(
            {
                "target_camera": "wrist",
                "target_stream": "infrared_left",
                "timestamp_domain": "timestamp_domain.global_time",
                "host_time_proxy": True,
                "matrix_layout": "row_major",
                "transform_equation": (
                    "point_base = base_T_gripper @ point_gripper"
                ),
            }
        )

    def _append_string_array(
        self,
        path: str,
        values: Iterable[str],
        chunk_rows: int = 1024,
    ) -> None:
        strings = np.asarray(list(values), dtype=str)
        if path not in self._arrays:
            parent_path, name = path.rsplit("/", 1)
            group = self._require_group(parent_path)
            self._arrays[path] = group.create_array(
                name,
                shape=(0,),
                chunks=(max(1, int(chunk_rows)),),
                dtype="str",
                compressors=[self._compressor],
            )
        array = self._arrays[path]
        old_size = array.shape[0]
        array.resize((old_size + strings.shape[0],))
        array[old_size:] = strings

    def _write_camera_batch(
        self,
        camera_name: str,
        observations: list[Dict[str, Any]],
        sample_indices: np.ndarray,
    ) -> None:
        prefix = f"{camera_name}_"
        required_fields = ["rgb"]
        required_fields.extend(
            stream_name
            for stream_name, _ in self.REQUIRED_CAMERA_DENSE_STREAMS
        )
        required_fields.extend(
            field for field, _ in self.CAMERA_TIMESTAMP_FIELDS
        )
        required_fields.extend(
            f"{stream_name}_timestamp_domain"
            for stream_name in (
                "rgb",
                "depth",
                "infrared_left",
                "infrared_right",
            )
        )
        for field in required_fields:
            key = prefix + field
            if not all(key in obs for obs in observations):
                raise ValueError(
                    f"Missing required {camera_name} camera field: {field}"
                )

        rgb_key = prefix + "rgb"

        self._append_array(
            f"cameras/{camera_name}/sample_index", sample_indices
        )
        self._append_rgb(camera_name, [obs[rgb_key] for obs in observations])

        for stream_name, dtype in self.REQUIRED_CAMERA_DENSE_STREAMS:
            key = prefix + stream_name
            frames = []
            for obs in observations:
                frame = np.asarray(obs[key], dtype=dtype)
                if frame.ndim == 3 and frame.shape[-1] == 1:
                    frame = frame[..., 0]
                frames.append(frame)
            self._append_array(
                f"cameras/{camera_name}/{stream_name}",
                np.stack(frames),
                chunk_rows=8,
                dtype=dtype,
            )

        for field, dtype in self.CAMERA_TIMESTAMP_FIELDS:
            key = prefix + field
            self._append_array(
                f"cameras/{camera_name}/timestamps/{field}",
                np.asarray([obs[key] for obs in observations]),
                dtype=dtype,
            )
        timestamp_group = self._require_group(
            f"cameras/{camera_name}/timestamps"
        )
        for stream_name in (
            "rgb",
            "depth",
            "infrared_left",
            "infrared_right",
        ):
            domain_key = prefix + stream_name + "_timestamp_domain"
            domains = {str(obs[domain_key]) for obs in observations}
            if len(domains) != 1:
                raise ValueError(
                    f"Timestamp domain changed within {camera_name}/{stream_name}"
                )
            domain = domains.pop()
            cache_key = (camera_name, stream_name)
            previous_domain = self._camera_timestamp_domains.get(cache_key)
            if previous_domain is not None and previous_domain != domain:
                raise ValueError(
                    f"Timestamp domain changed for {camera_name}/{stream_name}: "
                    f"{previous_domain} != {domain}"
                )
            self._camera_timestamp_domains[cache_key] = domain
            timestamp_group.attrs[f"{stream_name}_timestamp_domain"] = domain

    def _write_tactile_batch(
        self,
        observations: list[Dict[str, Any]],
        sample_indices: np.ndarray,
    ) -> None:
        if not self._expected_tactile_sensor_ids:
            return

        for observation in observations:
            tactile = observation.get("tactile") or {}
            missing = set(self._expected_tactile_sensor_ids) - set(tactile)
            if missing:
                raise ValueError(
                    "Missing required tactile sensors: "
                    + ", ".join(sorted(missing))
                )

        for sensor_id in self._expected_tactile_sensor_ids:
            payloads = [
                observation["tactile"][sensor_id]
                for observation in observations
            ]
            group = self._require_group(f"tactile/{sensor_id}")
            for attr in (
                "sensor_id",
                "slot",
                "group_index",
                "model",
                "taxel_count",
            ):
                if attr in payloads[0]:
                    group.attrs[attr] = _json_safe(payloads[0][attr])
            group.attrs["units"] = "raw_counts"

            self._append_array(
                f"tactile/{sensor_id}/sample_index",
                sample_indices,
                chunk_rows=256,
            )
            for field in ("wall_time_ns", "monotonic_time_ns", "sequence"):
                self._append_array(
                    f"tactile/{sensor_id}/{field}",
                    np.asarray(
                        [payload[field] for payload in payloads], dtype=np.int64
                    ),
                    chunk_rows=256,
                )
            self._append_array(
                f"tactile/{sensor_id}/force_xyz",
                np.stack([payload["force_xyz"] for payload in payloads]),
                chunk_rows=256,
                dtype=np.int32,
            )
            self._append_array(
                f"tactile/{sensor_id}/taxels",
                np.stack([payload["taxels"] for payload in payloads]),
                chunk_rows=256,
                dtype=np.int16,
            )

    def _validate_streams(self) -> None:
        expected = self._transition_count
        required_paths = [
            "time/sample_index",
            "time/wall_time_ns",
            "time/monotonic_time_ns",
            "control/action_delta",
            "control/action_absolute",
            "control/enabled",
        ]
        required_paths.extend(
            f"time/{field}" for field in self.OBSERVATION_TIME_FIELDS
        )
        required_paths.extend(
            (
                "time/action_command_wall_time_ns",
                "time/action_command_monotonic_time_ns",
            )
        )
        required_paths.extend(
            f"robot/state/{key}" for key in self.REQUIRED_ROBOT_STATE_KEYS
        )
        if self._acquisition_mode == self.ASYNC_ACQUISITION_MODE:
            required_paths.extend(
                f"robot/timestamps/{field}"
                for field in ("sample_index",)
                + tuple(name for name, _ in self.ROBOT_PACKET_TIMING_FIELDS)
            )
            required_paths.extend(
                f"robot/wrist_left_ir_alignment/{field}"
                for field in ("sample_index",) + self.WRIST_LEFT_IR_ALIGNMENT_FIELDS
            )
        for camera_name in self.camera_names:
            required_paths.append(f"cameras/{camera_name}/sample_index")
            required_paths.extend(
                f"cameras/{camera_name}/{stream_name}"
                for stream_name, _ in self.REQUIRED_CAMERA_DENSE_STREAMS
            )
            required_paths.extend(
                f"cameras/{camera_name}/timestamps/{field}"
                for field, _ in self.CAMERA_TIMESTAMP_FIELDS
            )
        for sensor_id in self._expected_tactile_sensor_ids:
            required_paths.extend(
                f"tactile/{sensor_id}/{field}"
                for field in (
                    "sample_index",
                    "wall_time_ns",
                    "monotonic_time_ns",
                    "sequence",
                    "force_xyz",
                    "taxels",
                )
            )

        for path in required_paths:
            array = self._arrays.get(path)
            if array is None or array.shape[0] != expected:
                actual = None if array is None else array.shape[0]
                raise RuntimeError(
                    f"Incomplete required stream {path}: {actual} != {expected}"
                )

        for camera_name in self.camera_names:
            offsets_path = f"cameras/{camera_name}/rgb/offsets"
            offsets = self._arrays.get(offsets_path)
            if offsets is None or offsets.shape[0] != expected + 1:
                actual = None if offsets is None else offsets.shape[0]
                raise RuntimeError(
                    f"Incomplete required stream {offsets_path}: "
                    f"{actual} != {expected + 1}"
                )
            data_path = f"cameras/{camera_name}/rgb/data"
            data = self._arrays.get(data_path)
            if data is None or data.shape[0] != int(offsets[-1]):
                actual = None if data is None else data.shape[0]
                raise RuntimeError(
                    f"Incomplete packed RGB data {data_path}: "
                    f"{actual} != {int(offsets[-1])}"
                )
