import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import zarr

from gello.data_utils.zarr_data_collector import ZarrDataCollector


class ZarrDataCollectorTest(unittest.TestCase):
    def _camera_calibration(self):
        transform = np.eye(4)
        transform[:3, 3] = [0.01, 0.02, 0.03]
        return {
            "depth_scale_m": 0.001,
            "stereo_baseline_m": 0.05,
            "streams": {
                stream: {"intrinsic_matrix": np.eye(3)}
                for stream in (
                    "color",
                    "depth",
                    "infrared_left",
                    "infrared_right",
                )
            },
            "saved_depth": {
                "geometry_stream": "depth",
                "intrinsics": {"intrinsic_matrix": np.eye(3)},
                "depth_scale_m": 0.001,
            },
            "optical_frame_transforms": {
                "infrared_left_optical_to_color_optical": {
                    "rotation": np.eye(3),
                    "translation_m": np.asarray([0.01, 0.02, 0.03]),
                    "transform": transform,
                    "source_frame": "infrared_left_optical_frame",
                    "target_frame": "color_optical_frame",
                }
            },
        }

    def _sample(self, index):
        rgb = np.full((12, 16, 3), index * 20, dtype=np.uint8)
        obs = {
            "joint_positions": np.arange(7, dtype=np.float64) + index,
            "eef_pos": np.ones(3) * index,
            "eef_quat": np.asarray([0.0, 0.0, 0.0, 1.0]),
            "eef_axis_angle": np.ones(3) * index,
            "eef_pose": np.eye(4),
            "gripper_position": np.asarray(0.04),
            "observation_timing": {
                "observation_start_wall_time_ns": 100 + index,
                "observation_start_monotonic_time_ns": 200 + index,
                "observation_end_wall_time_ns": 300 + index,
                "observation_end_monotonic_time_ns": 400 + index,
                "robot_read_start_wall_time_ns": 250 + index,
                "robot_read_start_monotonic_time_ns": 350 + index,
                "robot_read_end_wall_time_ns": 275 + index,
                "robot_read_end_monotonic_time_ns": 375 + index,
            },
            "agentview_rgb": rgb,
            "agentview_image": rgb,
            "agentview_depth": np.full((12, 16), index, dtype=np.uint16),
            "agentview_infrared_left": np.full((12, 16), index, dtype=np.uint8),
            "agentview_infrared_right": np.full((12, 16), index + 1, dtype=np.uint8),
            "agentview_read_wall_time_ns": 1000 + index,
            "agentview_read_monotonic_time_ns": 2000 + index,
            "agentview_rgb_timestamp_ms": float(index),
            "agentview_rgb_frame_number": index,
            "agentview_rgb_timestamp_domain": "hardware_clock",
            "agentview_depth_timestamp_ms": float(index) + 0.1,
            "agentview_depth_frame_number": index + 10,
            "agentview_depth_timestamp_domain": "hardware_clock",
            "agentview_infrared_left_timestamp_ms": float(index) + 0.2,
            "agentview_infrared_left_frame_number": index + 20,
            "agentview_infrared_left_timestamp_domain": "hardware_clock",
            "agentview_infrared_right_timestamp_ms": float(index) + 0.2,
            "agentview_infrared_right_frame_number": index + 20,
            "agentview_infrared_right_timestamp_domain": "hardware_clock",
            "tactile": {
                "m2324_0": {
                    "sensor_id": "m2324_0",
                    "slot": "Index",
                    "group_index": 0,
                    "model": "M2324-Core",
                    "taxel_count": 2,
                    "wall_time_ns": 3000 + index,
                    "monotonic_time_ns": 4000 + index,
                    "sequence": index,
                    "force_xyz": np.asarray(
                        [index, index + 1, index + 2], dtype=np.int32
                    ),
                    "taxels": np.asarray([[1, 2, 3], [4, 5, 6]], dtype=np.int16),
                }
            },
        }
        return {
            "obs": obs,
            "act_delta": np.arange(7),
            "act_abs": np.arange(7) + 1,
            "control_enabled": index % 2,
            "action_command_wall_time_ns": 500 + index,
            "action_command_monotonic_time_ns": 600 + index,
        }

    def _alignment(self, index):
        transform = np.eye(4, dtype=np.float64)
        transform[:3, 3] = [0.1 * index, 0.2, 0.3]
        target = 1_000_000_010 + 20 * index
        return {
            "base_T_gripper": transform,
            "target_wall_time_ns": target,
            "source_before_wall_time_ns": target - 10,
            "source_after_wall_time_ns": target + 10,
            "bracket_interval_ns": 20,
            "interpolation_fraction": 0.5,
            "source_before_frame": 2 * index,
            "source_after_frame": 2 * index + 1,
            "source_before_device_time_s": 4.0 + index,
            "source_after_device_time_s": 4.01 + index,
            "method": "linear_translation_quaternion_slerp",
        }

    def test_writes_multimodal_episode_incrementally(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            collector = ZarrDataCollector(
                temp_dir,
                camera_names=("agentview",),
                flush_freq=2,
                jpeg_quality=90,
            )
            collector.start_episode(
                {"task": "test"},
                camera_calibrations={"agentview": self._camera_calibration()},
                tactile_metadata={"m2324_0": {"model": "M2324-Core", "taxel_count": 2}},
            )
            for index in range(3):
                collector.collect(self._sample(index))
            episode_path = collector.end_episode(success=True)
            collector.close()

            root = zarr.open_group(str(episode_path), mode="r")
            self.assertEqual(root.attrs["status"], "complete")
            self.assertEqual(root.attrs["sample_count"], 3)
            self.assertEqual(root["control/action_delta"].shape, (3, 7))
            self.assertEqual(
                root["control"].attrs["action_absolute_encoding"],
                "xyz_m_rotvec_rad_logical_gripper",
            )
            self.assertTrue(root["control"].attrs["action_absolute_replayable"])
            self.assertFalse(root["control"].attrs["action_delta_replayable"])
            self.assertEqual(root["robot/state/joint_positions"].shape, (3, 7))
            np.testing.assert_array_equal(
                root["time/observation_end_wall_time_ns"][:], [300, 301, 302]
            )
            np.testing.assert_array_equal(
                root["time/action_command_wall_time_ns"][:], [500, 501, 502]
            )
            self.assertEqual(root["cameras/agentview/depth"].shape, (3, 12, 16))
            self.assertEqual(
                root["cameras/agentview/infrared_left"].dtype, np.dtype("uint8")
            )
            np.testing.assert_array_equal(
                root["cameras/agentview/timestamps/depth_frame_number"][:],
                [10, 11, 12],
            )
            self.assertEqual(
                root["cameras/agentview/timestamps"].attrs[
                    "infrared_left_timestamp_domain"
                ],
                "hardware_clock",
            )
            self.assertEqual(root["tactile/m2324_0/taxels"].shape, (3, 2, 3))
            self.assertEqual(
                root["cameras/agentview/calibration"].attrs["depth_scale_m"],
                0.001,
            )
            optical_transform = root[
                "cameras/agentview/calibration/optical_frame_transforms/"
                "infrared_left_optical_to_color_optical"
            ]
            np.testing.assert_allclose(
                optical_transform["translation_m"][:], [0.01, 0.02, 0.03]
            )
            self.assertEqual(
                optical_transform.attrs["source_frame"],
                "infrared_left_optical_frame",
            )
            self.assertEqual(
                optical_transform.attrs["target_frame"],
                "color_optical_frame",
            )

            offsets = root["cameras/agentview/rgb/offsets"][:]
            payload = root["cameras/agentview/rgb/data"][offsets[0] : offsets[1]]
            decoded = cv2.imdecode(payload, cv2.IMREAD_COLOR)
            self.assertEqual(decoded.shape, (12, 16, 3))

    def test_rejected_episode_is_removed(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            collector = ZarrDataCollector(temp_dir, flush_freq=1)
            collector.start_episode({"task": "reject"})
            sample = self._sample(0)
            collector.collect(sample)
            collector.end_episode(success=False)
            collector.close()
            self.assertEqual(list(Path(temp_dir).iterdir()), [])

    def test_empty_episode_is_discarded(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            collector = ZarrDataCollector(temp_dir)
            collector.start_episode({"task": "empty"})
            self.assertIsNone(collector.end_episode(success=True))
            collector.close()
            self.assertEqual(list(Path(temp_dir).iterdir()), [])

    def test_missing_camera_stream_cannot_complete(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            collector = ZarrDataCollector(
                temp_dir,
                camera_names=("agentview",),
                flush_freq=1,
            )
            collector.start_episode(
                {"task": "invalid"},
                camera_calibrations={"agentview": self._camera_calibration()},
            )
            sample = self._sample(0)
            del sample["obs"]["agentview_infrared_right"]
            collector.collect(sample)
            with self.assertRaisesRegex(RuntimeError, "Zarr writer failed"):
                collector.end_episode(success=True)
            with self.assertRaisesRegex(RuntimeError, "Zarr writer failed"):
                collector.close()
            self.assertEqual(len(list(Path(temp_dir).glob("*.zarr.partial"))), 1)

    def test_writes_async_wrist_alignment_for_every_transition(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            collector = ZarrDataCollector(temp_dir, flush_freq=1)
            collector.start_episode(
                {"env_kwargs": {"acquisition_mode": "async_timestamped_snapshots"}}
            )
            for index in range(2):
                sample = self._sample(index)
                sample["obs"]["wrist_left_ir_robot_alignment"] = self._alignment(index)
                sample["obs"]["robot_state_timing"] = {
                    "packet_wall_time_ns": 10_000 + index,
                    "packet_monotonic_time_ns": 20_000 + index,
                    "robot_frame": 100 + index,
                    "device_time_s": 30.0 + 0.01 * index,
                }
                collector.collect(sample)
            episode_path = collector.end_episode(success=True)
            collector.close()

            root = zarr.open_group(str(episode_path), mode="r")
            self.assertEqual(
                root.attrs["acquisition_mode"],
                "async_timestamped_snapshots",
            )
            alignment = root["robot/wrist_left_ir_alignment"]
            self.assertEqual(alignment["base_T_gripper"].shape, (2, 4, 4))
            np.testing.assert_array_equal(alignment["sample_index"][:], [0, 1])
            np.testing.assert_array_equal(alignment["source_before_frame"][:], [0, 2])
            self.assertEqual(
                list(alignment["method"][:]),
                [
                    "linear_translation_quaternion_slerp",
                    "linear_translation_quaternion_slerp",
                ],
            )
            self.assertEqual(alignment.attrs["target_camera"], "wrist")
            robot_timestamps = root["robot/timestamps"]
            np.testing.assert_array_equal(
                robot_timestamps["robot_frame"][:], [100, 101]
            )
            np.testing.assert_allclose(
                robot_timestamps["device_time_s"][:], [30.0, 30.01]
            )
            self.assertEqual(
                robot_timestamps.attrs["host_time_mapping"],
                "device_time_sliding_min_with_receipt_fallback",
            )
            self.assertEqual(alignment.attrs["target_stream"], "infrared_left")
            self.assertEqual(
                alignment.attrs["timestamp_domain"],
                "timestamp_domain.global_time",
            )
            self.assertTrue(alignment.attrs["host_time_proxy"])
            self.assertEqual(
                alignment.attrs["transform_equation"],
                "point_base = base_T_gripper @ point_gripper",
            )

    def test_async_episode_rejects_missing_wrist_alignment(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            collector = ZarrDataCollector(temp_dir)
            collector.start_episode(
                {"env_kwargs": {"acquisition_mode": "async_timestamped_snapshots"}}
            )
            with self.assertRaisesRegex(
                ValueError, "requires wrist_left_ir_robot_alignment"
            ):
                collector.collect(self._sample(0))
            collector.end_episode(success=False)
            collector.close()


if __name__ == "__main__":
    unittest.main()
