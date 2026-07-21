import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import zarr

from gello.data_utils.zarr_data_collector import ZarrDataCollector
from gello.data_utils.zarr_episode_reader import (
    GelloZarrEpisode,
    depth_to_points,
)
from scripts.zarr_to_intrinsics import (
    export_dual_stereo_bundle,
    export_stereo_bundle,
)


class ZarrEpisodeReaderTest(unittest.TestCase):
    def _camera_calibration(self, camera: str) -> dict:
        camera_index = {"agentview": 0, "wrist": 1}[camera]
        offset = 100.0 * camera_index
        infrared_intrinsics = np.asarray(
            [
                [100.0 + offset, 0.0, 8.0],
                [0.0, 101.0 + offset, 6.0],
                [0.0, 0.0, 1.0],
            ]
        )
        depth_intrinsics = np.asarray(
            [
                [80.0 + offset, 0.0, 7.0],
                [0.0, 81.0 + offset, 5.0],
                [0.0, 0.0, 1.0],
            ]
        )
        color_intrinsics = np.asarray(
            [
                [120.0 + offset, 0.0, 8.0],
                [0.0, 121.0 + offset, 6.0],
                [0.0, 0.0, 1.0],
            ]
        )
        transform = np.eye(4)
        transform[:3, 3] = np.asarray([0.01, 0.02, 0.03]) + 0.03 * camera_index
        stream_metadata = {"width": 16, "height": 12}
        return {
            "device": {
                "name": f"{camera}-test-camera",
                "serial_number": f"{camera.upper()}-TEST-001",
            },
            "optical_frame_convention": "x_right_y_down_z_forward",
            "depth_scale_m": 0.001,
            "depth_aligned_to_color": True,
            "stereo_baseline_m": 0.05 + 0.01 * camera_index,
            "streams": {
                "infrared_left": {
                    **stream_metadata,
                    "intrinsic_matrix": infrared_intrinsics,
                },
                "infrared_right": {
                    **stream_metadata,
                    "intrinsic_matrix": infrared_intrinsics,
                },
                "depth": {
                    **stream_metadata,
                    "intrinsic_matrix": depth_intrinsics,
                },
                "color": {
                    **stream_metadata,
                    "intrinsic_matrix": color_intrinsics,
                },
            },
            "saved_depth": {
                "source_stream": "depth",
                "geometry_stream": "color",
                "optical_frame": "color_optical_frame",
                "intrinsics": {"intrinsic_matrix": color_intrinsics},
                "depth_scale_m": 0.001,
            },
            "optical_frame_transforms": {
                "infrared_left_optical_to_color_optical": {
                    "transform": transform,
                    "source_frame": "infrared_left_optical_frame",
                    "target_frame": "color_optical_frame",
                }
            },
        }

    def _create_episode(
        self,
        directory: Path,
        camera_names: tuple[str, ...] = ("agentview",),
        stored_wrist_alignment: bool = False,
    ) -> Path:
        collector = ZarrDataCollector(
            str(directory),
            camera_names=camera_names,
            flush_freq=1,
            jpeg_quality=100,
        )
        env_args = {"task": "reader-test"}
        if stored_wrist_alignment:
            env_args["env_kwargs"] = {
                "acquisition_mode": "async_timestamped_snapshots"
            }
        collector.start_episode(
            env_args,
            camera_calibrations={
                camera: self._camera_calibration(camera)
                for camera in camera_names
            },
        )
        for sample_index in range(2):
            if sample_index == 0:
                eef_position = np.asarray([0.1, 0.2, 0.3])
                eef_quaternion = np.asarray([0.0, 0.0, 0.0, 1.0])
                eef_axis_angle = np.zeros(3)
            else:
                eef_position = np.asarray([0.4, -0.2, 0.3])
                eef_quaternion = np.asarray(
                    [0.0, 0.0, np.sqrt(0.5), np.sqrt(0.5)]
                )
                eef_axis_angle = np.asarray([0.0, 0.0, np.pi / 2.0])
            monotonic_base = 1_000_000_000 + 50_000_000 * sample_index
            wall_base = 100_000_000 + 50_000_000 * sample_index
            observation = {
                "joint_positions": np.arange(7, dtype=np.float64) + sample_index,
                "eef_pos": eef_position,
                "eef_quat": eef_quaternion,
                "eef_axis_angle": eef_axis_angle,
                "eef_pose": np.concatenate([eef_position, eef_quaternion]),
                "gripper_position": 0.04 + 0.01 * sample_index,
                "observation_timing": {
                    "observation_start_wall_time_ns": wall_base,
                    "observation_start_monotonic_time_ns": monotonic_base,
                    "observation_end_wall_time_ns": wall_base + 40_000_000,
                    "observation_end_monotonic_time_ns": (
                        monotonic_base + 40_000_000
                    ),
                    "robot_read_start_wall_time_ns": wall_base + 30_000_000,
                    "robot_read_start_monotonic_time_ns": (
                        monotonic_base + 30_000_000
                    ),
                    "robot_read_end_wall_time_ns": wall_base + 35_000_000,
                    "robot_read_end_monotonic_time_ns": (
                        monotonic_base + 35_000_000
                    ),
                },
            }
            for camera_index, camera in enumerate(camera_names):
                prefix = f"{camera}_"
                rgb = np.zeros((12, 16, 3), dtype=np.uint8)
                rgb[..., camera_index] = 150 + 25 * sample_index
                timestamp_ms = (
                    wall_base + 10_000_000 + 2_500_000 * camera_index
                ) / 1_000_000.0
                observation.update(
                    {
                        prefix + "rgb": rgb,
                        prefix + "depth": np.full(
                            (12, 16),
                            1000 + 100 * camera_index + sample_index,
                            dtype=np.uint16,
                        ),
                        prefix + "infrared_left": np.full(
                            (12, 16),
                            10 + 20 * camera_index + sample_index,
                            dtype=np.uint8,
                        ),
                        prefix + "infrared_right": np.full(
                            (12, 16),
                            20 + 20 * camera_index + sample_index,
                            dtype=np.uint8,
                        ),
                        prefix + "read_wall_time_ns": (
                            wall_base + 10_000_000 + 10_000_000 * camera_index
                        ),
                        prefix + "read_monotonic_time_ns": (
                            monotonic_base
                            + 10_000_000
                            + 10_000_000 * camera_index
                        ),
                        prefix + "rgb_timestamp_ms": timestamp_ms,
                        prefix + "rgb_frame_number": sample_index,
                        prefix
                        + "rgb_timestamp_domain": "timestamp_domain.global_time",
                        prefix + "depth_timestamp_ms": timestamp_ms + 0.1,
                        prefix + "depth_frame_number": sample_index,
                        prefix
                        + "depth_timestamp_domain": "timestamp_domain.global_time",
                        prefix + "infrared_left_timestamp_ms": timestamp_ms + 0.2,
                        prefix + "infrared_left_frame_number": sample_index,
                        f"{prefix}infrared_left_timestamp_domain": (
                            "timestamp_domain.global_time"
                        ),
                        prefix + "infrared_right_timestamp_ms": timestamp_ms + 0.2,
                        prefix + "infrared_right_frame_number": sample_index,
                        f"{prefix}infrared_right_timestamp_domain": (
                            "timestamp_domain.global_time"
                        ),
                    }
                )
            if stored_wrist_alignment:
                wrist_ir_target_ns = (
                    wall_base + 10_000_000 + 2_500_000 + 200_000
                )
                aligned_transform = np.eye(4, dtype=np.float64)
                aligned_transform[:3, 3] = [
                    1.0 + sample_index,
                    2.0,
                    3.0,
                ]
                observation["wrist_left_ir_robot_alignment"] = {
                    "base_T_gripper": aligned_transform,
                    "target_wall_time_ns": wrist_ir_target_ns,
                    "source_before_wall_time_ns": wrist_ir_target_ns - 2_000_000,
                    "source_after_wall_time_ns": wrist_ir_target_ns + 3_000_000,
                    "bracket_interval_ns": 5_000_000,
                    "interpolation_fraction": 0.4,
                    "source_before_frame": 10 + 2 * sample_index,
                    "source_after_frame": 11 + 2 * sample_index,
                    "source_before_device_time_s": 20.0 + sample_index,
                    "source_after_device_time_s": 20.005 + sample_index,
                    "method": "linear_translation_quaternion_slerp",
                }
                observation["robot_state_timing"] = {
                    "packet_wall_time_ns": wall_base + 25_000_000,
                    "packet_monotonic_time_ns": monotonic_base + 25_000_000,
                    "robot_frame": 100 + sample_index,
                    "device_time_s": 40.0 + 0.01 * sample_index,
                }
            collector.collect(
                {
                    "obs": observation,
                    "act_delta": np.zeros(7),
                    "act_abs": np.zeros(7),
                    "control_enabled": True,
                }
            )
        result = collector.end_episode(success=True)
        collector.close()
        assert result is not None
        return result

    def _create_dual_episode(self, directory: Path) -> Path:
        return self._create_episode(directory, ("agentview", "wrist"))

    def _create_async_dual_episode(self, directory: Path) -> Path:
        return self._create_episode(
            directory,
            ("agentview", "wrist"),
            stored_wrist_alignment=True,
        )

    def test_reads_new_schema_and_exports_psi_style_bundle(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            episode_path = self._create_episode(Path(temp_dir))
            episode = GelloZarrEpisode(episode_path)

            self.assertEqual(episode.camera_names, ("agentview",))
            self.assertEqual(episode.frame_position("agentview", 1), 1)
            np.testing.assert_array_equal(
                episode.infrared("agentview", "left", 1),
                np.full((12, 16), 11, dtype=np.uint8),
            )
            self.assertEqual(episode.rgb("agentview", 1).shape, (12, 16, 3))
            np.testing.assert_allclose(
                episode.optical_transform("agentview")[:3, 3],
                [0.01, 0.02, 0.03],
            )

            output = Path(temp_dir) / "export"
            export_stereo_bundle(episode_path, 1, output, "agentview")
            for filename in (
                "left.png",
                "right.png",
                "rgb.png",
                "K.txt",
                "K_rgb.txt",
                "T_color_from_left_ir.txt",
            ):
                self.assertTrue((output / filename).is_file())
            exported_left = cv2.imread(str(output / "left.png"))
            self.assertEqual(exported_left.shape, (12, 16, 3))
            np.testing.assert_array_equal(exported_left[0, 0], [11, 11, 11])
            self.assertEqual(cv2.imread(str(output / "rgb.png")).shape, (12, 16, 3))
            calibration_values = [
                float(value) for value in (output / "K.txt").read_text().split()
            ]
            np.testing.assert_allclose(
                calibration_values[:9],
                [100.0, 0.0, 8.0, 0.0, 101.0, 6.0, 0.0, 0.0, 1.0],
            )
            self.assertAlmostEqual(calibration_values[9], 0.05)
            rgb_calibration_values = [
                float(value)
                for value in (output / "K_rgb.txt").read_text().split()
            ]
            np.testing.assert_allclose(
                rgb_calibration_values,
                [120.0, 0.0, 8.0, 0.0, 121.0, 6.0, 0.0, 0.0, 1.0],
            )
            exported_transform = np.loadtxt(
                output / "T_color_from_left_ir.txt"
            )
            expected_transform = np.eye(4)
            expected_transform[:3, 3] = [0.01, 0.02, 0.03]
            np.testing.assert_allclose(exported_transform, expected_transform)

    def test_depth_uses_scale_and_aligned_color_intrinsics(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            episode = GelloZarrEpisode(self._create_episode(Path(temp_dir)))
            depth_m = episode.depth_m("agentview", 0)
            np.testing.assert_allclose(depth_m, 1.0)
            intrinsics = episode.depth_intrinsics("agentview")
            self.assertEqual(intrinsics.source_stream, "color")
            self.assertEqual(intrinsics.fx, 120.0)

            points = depth_to_points(
                depth_m,
                intrinsics,
                max_depth_m=2.0,
                stride=2,
            )
            self.assertEqual(points.shape, (48, 3))
            np.testing.assert_allclose(points[0], [-8.0 / 120.0, -6.0 / 121.0, 1.0])

    def test_dual_export_writes_prefixed_camera_files_and_metadata(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            episode_path = self._create_dual_episode(Path(temp_dir))
            output = Path(temp_dir) / "dual_export"

            self.assertEqual(
                export_dual_stereo_bundle(episode_path, 1, output), output
            )

            expected_files = {
                f"{camera}_{suffix}"
                for camera in ("agentview", "wrist")
                for suffix in (
                    "left.png",
                    "right.png",
                    "rgb.png",
                    "K.txt",
                    "K_rgb.txt",
                    "T_color_from_left_ir.txt",
                )
            }
            expected_files.update(
                {
                    "T_base_from_gripper.txt",
                    "T_base_from_gripper_at_wrist_left_ir.txt",
                    "robot_state.json",
                    "bundle_metadata.json",
                }
            )
            self.assertEqual(
                {path.name for path in output.iterdir()}, expected_files
            )
            np.testing.assert_array_equal(
                cv2.imread(str(output / "agentview_left.png"))[0, 0],
                [11, 11, 11],
            )
            np.testing.assert_array_equal(
                cv2.imread(str(output / "wrist_left.png"))[0, 0],
                [31, 31, 31],
            )

            agent_calibration = [
                float(value)
                for value in (output / "agentview_K.txt").read_text().split()
            ]
            wrist_calibration = [
                float(value)
                for value in (output / "wrist_K.txt").read_text().split()
            ]
            self.assertEqual(agent_calibration[0], 100.0)
            self.assertAlmostEqual(agent_calibration[-1], 0.05)
            self.assertEqual(wrist_calibration[0], 200.0)
            self.assertAlmostEqual(wrist_calibration[-1], 0.06)

            metadata = json.loads(
                (output / "bundle_metadata.json").read_text()
            )
            self.assertEqual(metadata["schema_version"], 2)
            self.assertEqual(
                metadata["bundle_type"], "gello_dual_camera_sample"
            )
            self.assertEqual(metadata["source_episode_format_version"], 1)
            self.assertEqual(metadata["source_episode_status"], "complete")
            self.assertEqual(metadata["sample_index"], 1)
            self.assertEqual(
                metadata["sample_selection"], "exact_recorder_sample_index"
            )
            self.assertEqual(metadata["recorder_source_row"], 1)
            self.assertEqual(
                set(metadata["cameras"]), {"agentview", "wrist"}
            )

            agent_metadata = metadata["cameras"]["agentview"]
            wrist_metadata = metadata["cameras"]["wrist"]
            self.assertEqual(
                agent_metadata["serial_number"], "AGENTVIEW-TEST-001"
            )
            self.assertEqual(wrist_metadata["serial_number"], "WRIST-TEST-001")
            self.assertEqual(agent_metadata["source_row"], 1)
            self.assertEqual(wrist_metadata["source_row"], 1)
            self.assertEqual(agent_metadata["color_width"], 16)
            self.assertEqual(agent_metadata["color_height"], 12)
            self.assertEqual(
                agent_metadata["optical_frame_convention"],
                "x_right_y_down_z_forward",
            )
            self.assertEqual(
                agent_metadata["files"]["left"], "agentview_left.png"
            )
            self.assertEqual(
                wrist_metadata["files"]["rgb"], "wrist_rgb.png"
            )
            self.assertEqual(
                agent_metadata["timestamps"]["timestamp_domains"][
                    "rgb_timestamp_domain"
                ],
                "timestamp_domain.global_time",
            )
            self.assertEqual(metadata["robot_state_file"], "robot_state.json")
            self.assertEqual(
                metadata["base_T_gripper_file"],
                "T_base_from_gripper.txt",
            )
            self.assertEqual(
                metadata["wrist_base_T_gripper_file"],
                "T_base_from_gripper_at_wrist_left_ir.txt",
            )
            self.assertTrue(metadata["wrist_pose_alignment"]["available"])
            self.assertEqual(
                metadata["base_T_gripper_equation"],
                "point_base = base_T_gripper @ point_gripper",
            )
            self.assertEqual(
                metadata["timing"]["synchronization"],
                "same recorder observation; sequential acquisition; "
                "not hardware synchronized",
            )
            self.assertAlmostEqual(
                metadata["timing"][
                    "wrist_minus_agentview_rgb_timestamp_ms"
                ],
                2.5,
            )
            self.assertAlmostEqual(
                metadata["timing"][
                    "wrist_minus_agentview_infrared_left_timestamp_ms"
                ],
                2.5,
            )
            self.assertEqual(
                metadata["timing"][
                    "wrist_minus_agentview_read_monotonic_ns"
                ],
                10_000_000,
            )
            self.assertEqual(
                metadata["timing"][
                    "robot_read_start_minus_agentview_read_ns"
                ],
                20_000_000,
            )
            self.assertEqual(
                metadata["timing"]["robot_read_start_minus_wrist_read_ns"],
                10_000_000,
            )

    def test_dual_export_selects_exact_sample_id_in_each_array(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            episode_path = self._create_dual_episode(Path(temp_dir))
            root = zarr.open_group(str(episode_path), mode="r+")
            root["time/sample_index"][:] = np.asarray([41, 73], dtype=np.uint64)
            root["cameras/agentview/sample_index"][:] = np.asarray(
                [73, 41], dtype=np.uint64
            )
            root["cameras/wrist/sample_index"][:] = np.asarray(
                [41, 73], dtype=np.uint64
            )
            del root

            episode = GelloZarrEpisode(episode_path)
            self.assertEqual(episode.sample_position(73), 1)
            self.assertEqual(episode.frame_position("agentview", 73), 0)
            self.assertEqual(episode.frame_position("wrist", 73), 1)

            output = Path(temp_dir) / "exact_sample_export"
            export_dual_stereo_bundle(episode_path, 73, output)
            np.testing.assert_array_equal(
                cv2.imread(str(output / "agentview_left.png"))[0, 0],
                [10, 10, 10],
            )
            np.testing.assert_array_equal(
                cv2.imread(str(output / "wrist_left.png"))[0, 0],
                [31, 31, 31],
            )
            metadata = json.loads(
                (output / "bundle_metadata.json").read_text()
            )
            self.assertEqual(metadata["sample_index"], 73)
            self.assertEqual(metadata["recorder_source_row"], 1)
            self.assertEqual(metadata["cameras"]["agentview"]["source_row"], 0)
            self.assertEqual(metadata["cameras"]["wrist"]["source_row"], 1)
            robot_state = json.loads((output / "robot_state.json").read_text())
            self.assertEqual(robot_state["sample_index"], 73)
            np.testing.assert_allclose(
                robot_state["eef_position_m"], [0.4, -0.2, 0.3]
            )

            with self.assertRaisesRegex(KeyError, "Recorder sample 1 not found"):
                export_dual_stereo_bundle(
                    episode_path,
                    1,
                    Path(temp_dir) / "missing_sample_export",
                )

    def test_robot_base_t_gripper_uses_xyzw_pose_and_is_exported(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            episode_path = self._create_dual_episode(Path(temp_dir))
            episode = GelloZarrEpisode(episode_path)
            expected = np.asarray(
                [
                    [0.0, -1.0, 0.0, 0.4],
                    [1.0, 0.0, 0.0, -0.2],
                    [0.0, 0.0, 1.0, 0.3],
                    [0.0, 0.0, 0.0, 1.0],
                ]
            )
            np.testing.assert_allclose(
                episode.robot_base_t_gripper(1), expected, atol=1e-12
            )
            state = episode.robot_state(1)
            self.assertEqual(
                state["eef_quaternion_xyzw"],
                [0.0, 0.0, np.sqrt(0.5), np.sqrt(0.5)],
            )
            self.assertEqual(state["matrix_layout"], "row_major")
            self.assertEqual(
                state["transform_equation"],
                "point_base = base_T_gripper @ point_gripper",
            )
            np.testing.assert_allclose(state["base_T_gripper"], expected)

            output = Path(temp_dir) / "robot_transform_export"
            export_dual_stereo_bundle(episode_path, 1, output)
            np.testing.assert_allclose(
                np.loadtxt(output / "T_base_from_gripper.txt"),
                expected,
                atol=1e-12,
            )
            exported_state = json.loads(
                (output / "robot_state.json").read_text()
            )
            np.testing.assert_allclose(
                exported_state["base_T_gripper"], expected, atol=1e-12
            )

    def test_robot_pose_interpolates_translation_and_orientation(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            episode_path = self._create_dual_episode(Path(temp_dir))
            episode = GelloZarrEpisode(episode_path)

            transform, alignment = episode.robot_base_t_gripper_at_wall_time(
                155_000_000
            )
            root_half = np.sqrt(0.5)
            expected = np.asarray(
                [
                    [root_half, -root_half, 0.0, 0.25],
                    [root_half, root_half, 0.0, 0.0],
                    [0.0, 0.0, 1.0, 0.3],
                    [0.0, 0.0, 0.0, 1.0],
                ]
            )
            np.testing.assert_allclose(transform, expected, atol=1e-12)
            self.assertEqual(
                alignment["method"],
                "linear_translation_quaternion_slerp",
            )
            self.assertEqual(alignment["source_rows"], [0, 1])
            self.assertEqual(alignment["source_sample_indices"], [0, 1])
            self.assertEqual(alignment["interpolation_fraction"], 0.5)

            with self.assertRaisesRegex(ValueError, "outside"):
                episode.robot_base_t_gripper_at_wall_time(100_000_000)
            with self.assertRaisesRegex(ValueError, "too wide"):
                episode.robot_base_t_gripper_at_wall_time(
                    155_000_000, max_bracket_interval_ns=49_000_000
                )

    def test_reads_stored_wrist_alignment_by_sample_index(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            episode_path = self._create_async_dual_episode(Path(temp_dir))
            episode = GelloZarrEpisode(episode_path)

            transform, alignment = episode.wrist_left_ir_robot_alignment(0)
            expected = np.eye(4)
            expected[:3, 3] = [1.0, 2.0, 3.0]
            np.testing.assert_allclose(transform, expected)
            self.assertEqual(alignment["sample_index"], 0)
            self.assertEqual(alignment["source_row"], 0)
            self.assertEqual(alignment["target_wall_time_ns"], 112_700_000)
            self.assertEqual(alignment["source_before_frame"], 10)
            self.assertEqual(alignment["source_after_frame"], 11)
            self.assertAlmostEqual(
                alignment["source_before_device_time_s"], 20.0
            )
            self.assertEqual(
                alignment["method"],
                "linear_translation_quaternion_slerp",
            )
            packet_timing = episode.robot_packet_timing(1)
            self.assertEqual(packet_timing["robot_frame"], 101)
            self.assertAlmostEqual(packet_timing["device_time_s"], 40.01)
            self.assertEqual(
                packet_timing["host_time_mapping"],
                "device_time_sliding_min_with_receipt_fallback",
            )
            self.assertTrue(packet_timing["host_time_is_proxy"])
            self.assertEqual(
                episode.robot_state(1)["packet_timing"]["robot_frame"],
                101,
            )

            root = zarr.open_group(str(episode_path), mode="r+")
            root["robot/wrist_left_ir_alignment/sample_index"][:] = (
                np.asarray([41, 73], dtype=np.uint64)
            )
            del root
            remapped = GelloZarrEpisode(episode_path)
            remapped_transform, remapped_alignment = (
                remapped.wrist_left_ir_robot_alignment(73)
            )
            self.assertEqual(remapped_alignment["source_row"], 1)
            np.testing.assert_allclose(
                remapped_transform[:3, 3], [2.0, 2.0, 3.0]
            )
            with self.assertRaisesRegex(KeyError, "for sample 1"):
                remapped.wrist_left_ir_robot_alignment(1)

    def test_dual_export_prefers_stored_wrist_alignment(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            episode_path = self._create_async_dual_episode(Path(temp_dir))
            output = Path(temp_dir) / "async_export"

            # Sample zero cannot be aligned from the legacy transition-rate
            # trajectory, but its acquisition-time alignment is complete.
            export_dual_stereo_bundle(episode_path, 0, output)
            expected = np.eye(4)
            expected[:3, 3] = [1.0, 2.0, 3.0]
            np.testing.assert_allclose(
                np.loadtxt(
                    output / "T_base_from_gripper_at_wrist_left_ir.txt"
                ),
                expected,
            )
            metadata = json.loads(
                (output / "bundle_metadata.json").read_text()
            )
            self.assertEqual(
                metadata["wrist_pose_alignment"]["storage"],
                "robot/wrist_left_ir_alignment",
            )
            self.assertEqual(
                metadata["timing"]["synchronization"],
                "independent asynchronous acquisition; latest cached sensor "
                "samples per recorder row; wrist robot pose aligned to the "
                "wrist left-IR timestamp; not hardware synchronized",
            )
            self.assertEqual(
                metadata["timing"]["acquisition_mode"],
                "async_timestamped_snapshots",
            )

    def test_dual_export_rejects_stored_alignment_target_mismatch(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root_path = Path(temp_dir)
            episode_path = self._create_async_dual_episode(root_path)
            root = zarr.open_group(str(episode_path), mode="r+")
            targets = root[
                "robot/wrist_left_ir_alignment/target_wall_time_ns"
            ]
            targets[1] = int(targets[1]) + 1
            del root

            with self.assertRaisesRegex(ValueError, "Stored wrist.*targets"):
                export_dual_stereo_bundle(
                    episode_path,
                    1,
                    root_path / "mismatched_alignment",
                )

    def test_dual_export_rejects_unsafe_timing_and_existing_output(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root_path = Path(temp_dir)
            episode_path = self._create_dual_episode(root_path)
            root = zarr.open_group(str(episode_path), mode="r+")
            timestamps = root["cameras/wrist/timestamps"]
            timestamps.attrs["infrared_left_timestamp_domain"] = (
                "timestamp_domain.hardware_clock"
            )
            del root

            unsafe_output = root_path / "unsafe_export"
            with self.assertRaisesRegex(ValueError, "global_time"):
                export_dual_stereo_bundle(episode_path, 1, unsafe_output)
            self.assertFalse(unsafe_output.exists())

            root = zarr.open_group(str(episode_path), mode="r+")
            root["cameras/wrist/timestamps"].attrs[
                "infrared_left_timestamp_domain"
            ] = "timestamp_domain.global_time"
            del root
            existing_output = root_path / "existing_export"
            existing_output.mkdir()
            with self.assertRaisesRegex(FileExistsError, "already exists"):
                export_dual_stereo_bundle(
                    episode_path, 1, existing_output
                )

    def test_dual_export_rejects_incomplete_episode(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root_path = Path(temp_dir)
            episode_path = self._create_dual_episode(root_path)
            root = zarr.open_group(str(episode_path), mode="r+")
            root.attrs["status"] = "partial"
            del root
            with self.assertRaisesRegex(ValueError, "completed, successful"):
                export_dual_stereo_bundle(
                    episode_path, 1, root_path / "incomplete_export"
                )

    def test_rejects_non_episode_directory(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            with self.assertRaisesRegex(ValueError, "missing zarr.json"):
                GelloZarrEpisode(temp_dir)


if __name__ == "__main__":
    unittest.main()
