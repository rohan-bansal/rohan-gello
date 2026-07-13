import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from gello.data_utils.zarr_data_collector import ZarrDataCollector
from gello.data_utils.zarr_episode_reader import (
    GelloZarrEpisode,
    depth_to_points,
)
from scripts.zarr_to_intrinsics import export_stereo_bundle


class ZarrEpisodeReaderTest(unittest.TestCase):
    def _create_episode(self, directory: Path) -> Path:
        infrared_intrinsics = np.asarray(
            [[100.0, 0.0, 8.0], [0.0, 101.0, 6.0], [0.0, 0.0, 1.0]]
        )
        depth_intrinsics = np.asarray(
            [[80.0, 0.0, 7.0], [0.0, 81.0, 5.0], [0.0, 0.0, 1.0]]
        )
        color_intrinsics = np.asarray(
            [[120.0, 0.0, 8.0], [0.0, 121.0, 6.0], [0.0, 0.0, 1.0]]
        )
        transform = np.eye(4)
        transform[:3, 3] = [0.01, 0.02, 0.03]
        calibration = {
            "depth_scale_m": 0.001,
            "depth_aligned_to_color": True,
            "stereo_baseline_m": 0.05,
            "streams": {
                "infrared_left": {"intrinsic_matrix": infrared_intrinsics},
                "infrared_right": {"intrinsic_matrix": infrared_intrinsics},
                "depth": {"intrinsic_matrix": depth_intrinsics},
                "color": {"intrinsic_matrix": color_intrinsics},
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

        collector = ZarrDataCollector(
            str(directory),
            camera_names=("agentview",),
            flush_freq=1,
            jpeg_quality=100,
        )
        collector.start_episode(
            {"task": "reader-test"},
            camera_calibrations={"agentview": calibration},
        )
        for sample_index in range(2):
            rgb = np.zeros((12, 16, 3), dtype=np.uint8)
            rgb[..., sample_index] = 200
            observation = {
                "joint_positions": np.zeros(7),
                "eef_pos": np.zeros(3),
                "eef_quat": np.asarray([0.0, 0.0, 0.0, 1.0]),
                "eef_axis_angle": np.zeros(3),
                "eef_pose": np.eye(4),
                "gripper_position": np.asarray([0.04]),
                "observation_timing": {
                    "observation_start_wall_time_ns": 100 + sample_index,
                    "observation_start_monotonic_time_ns": 200 + sample_index,
                    "observation_end_wall_time_ns": 300 + sample_index,
                    "observation_end_monotonic_time_ns": 400 + sample_index,
                    "robot_read_start_wall_time_ns": 110 + sample_index,
                    "robot_read_start_monotonic_time_ns": 210 + sample_index,
                    "robot_read_end_wall_time_ns": 120 + sample_index,
                    "robot_read_end_monotonic_time_ns": 220 + sample_index,
                },
                "agentview_rgb": rgb,
                "agentview_depth": np.full(
                    (12, 16), 1000 + sample_index, dtype=np.uint16
                ),
                "agentview_infrared_left": np.full(
                    (12, 16), 10 + sample_index, dtype=np.uint8
                ),
                "agentview_infrared_right": np.full(
                    (12, 16), 20 + sample_index, dtype=np.uint8
                ),
                "agentview_read_wall_time_ns": 500 + sample_index,
                "agentview_read_monotonic_time_ns": 600 + sample_index,
                "agentview_rgb_timestamp_ms": float(sample_index),
                "agentview_rgb_frame_number": sample_index,
                "agentview_rgb_timestamp_domain": "hardware_clock",
                "agentview_depth_timestamp_ms": float(sample_index) + 0.1,
                "agentview_depth_frame_number": sample_index,
                "agentview_depth_timestamp_domain": "hardware_clock",
                "agentview_infrared_left_timestamp_ms": float(sample_index) + 0.2,
                "agentview_infrared_left_frame_number": sample_index,
                "agentview_infrared_left_timestamp_domain": "hardware_clock",
                "agentview_infrared_right_timestamp_ms": float(sample_index) + 0.2,
                "agentview_infrared_right_frame_number": sample_index,
                "agentview_infrared_right_timestamp_domain": "hardware_clock",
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

    def test_rejects_non_episode_directory(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            with self.assertRaisesRegex(ValueError, "missing zarr.json"):
                GelloZarrEpisode(temp_dir)


if __name__ == "__main__":
    unittest.main()
