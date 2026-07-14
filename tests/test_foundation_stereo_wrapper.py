import json
import struct
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from scripts.run_foundation_stereo import (
    POINTCLOUD_METADATA_FILENAME,
    _dual_metadata,
    build_command,
    merge_base_clouds,
    prepare_dual_runs,
    prepare_run,
    run_foundation_stereo,
    visualize_base_clouds,
)


def _transform(rotation, translation):
    transform = np.eye(4)
    transform[:3, :3] = np.asarray(rotation)
    transform[:3, 3] = np.asarray(translation)
    return transform


def _write_png_header(path, width=640, height=480):
    path.write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + struct.pack(">I", 13)
        + b"IHDR"
        + struct.pack(">II", width, height)
    )


def _write_transform(path, transform):
    np.savetxt(path, transform, fmt="%.17g")


class FoundationStereoWrapperTest(unittest.TestCase):
    def _fixture(self, root):
        frame = root / "agentview_frame_00100"
        calibrations = root / "calibrations"
        output = root / "output"
        foundation = root / "FoundationStereo"
        python = root / "foundation_python"
        frame.mkdir()
        calibrations.mkdir()
        (foundation / "scripts").mkdir(parents=True)
        checkpoint_dir = foundation / "pretrained_models" / "23-51-11"
        checkpoint_dir.mkdir(parents=True)
        python.write_text("", encoding="utf-8")
        (foundation / "scripts" / "run_demo.py").write_text(
            " ".join(
                (
                    "--rgb_file",
                    "--rgb_intrinsic_file",
                    "--ir_to_rgb_extrinsic_file",
                    "--pointcloud_transform_file",
                    "--visualize_cloud",
                )
            ),
            encoding="utf-8",
        )
        (checkpoint_dir / "model_best_bp2-001.pth").write_text(
            "", encoding="utf-8"
        )
        (checkpoint_dir / "cfg.yaml").write_text("{}\n", encoding="utf-8")

        for name in ("left.png", "right.png", "rgb.png"):
            _write_png_header(frame / name)
        intrinsic = np.array(
            [[385.0, 0.0, 320.0], [0.0, 386.0, 240.0], [0.0, 0.0, 1.0]]
        )
        rgb_intrinsic = np.array(
            [[605.0, 0.0, 320.0], [0.0, 604.0, 240.0], [0.0, 0.0, 1.0]]
        )
        (frame / "K.txt").write_text(
            " ".join(str(value) for value in intrinsic.reshape(-1))
            + "\n0.05\n",
            encoding="utf-8",
        )
        (frame / "K_rgb.txt").write_text(
            " ".join(str(value) for value in rgb_intrinsic.reshape(-1))
            + "\n",
            encoding="utf-8",
        )

        rotation_z = np.array(
            [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
        )
        rotation_x = np.array(
            [[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]]
        )
        base_t_color = _transform(rotation_z, [0.6, 0.8, 0.75])
        color_t_left_ir = _transform(rotation_x, [0.015, 0.0, 0.001])
        _write_transform(
            frame / "T_color_from_left_ir.txt", color_t_left_ir
        )

        calibration = {
            "calibration_type": "eye_to_hand_fixed_camera",
            "base_T_camera": base_t_color.tolist(),
            "camera_T_base": np.linalg.inv(base_t_color).tolist(),
            "matrix_conventions": {
                "base_T_camera": (
                    "point_base = base_T_camera @ point_camera"
                )
            },
            "input_dataset": {
                "camera": {
                    "logical_name": "agentview",
                    "serial_number": "327122072658",
                    "stream": "color",
                    "optical_frame": "color_optical_frame",
                    "optical_frame_convention": (
                        "x_right_y_down_z_forward"
                    ),
                }
            },
        }
        (calibrations / "agentview_eye_to_hand.json").write_text(
            json.dumps(calibration), encoding="utf-8"
        )
        environment = {
            "FOUNDATION_STEREO_DIR": str(foundation),
            "FOUNDATION_STEREO_PYTHON": str(python),
        }
        return (
            frame,
            calibrations,
            output,
            base_t_color,
            color_t_left_ir,
            environment,
        )

    def _dual_fixture(self, root):
        single = self._fixture(root)
        single_frame, calibrations, output = single[:3]
        agent_base_t_color, agent_color_t_left_ir, environment = single[3:]
        frame = root / "sample_00100"
        single_frame.rename(frame)

        agent_files = {
            "left": "agentview_left.png",
            "right": "agentview_right.png",
            "rgb": "agentview_rgb.png",
            "stereo_calibration": "agentview_K.txt",
            "rgb_intrinsics": "agentview_K_rgb.txt",
            "color_T_left_ir": "agentview_T_color_from_left_ir.txt",
        }
        original_names = {
            "left": "left.png",
            "right": "right.png",
            "rgb": "rgb.png",
            "stereo_calibration": "K.txt",
            "rgb_intrinsics": "K_rgb.txt",
            "color_T_left_ir": "T_color_from_left_ir.txt",
        }
        for key, target_name in agent_files.items():
            (frame / original_names[key]).rename(frame / target_name)

        rotation_y = np.array(
            [[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]]
        )
        rotation_z_negative = np.array(
            [[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
        )
        rotation_x = np.array(
            [[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]]
        )
        base_t_gripper = _transform(rotation_y, [0.42, -0.17, 0.61])
        gripper_t_wrist_color = _transform(
            rotation_z_negative, [0.036, -0.023, -0.036]
        )
        wrist_color_t_left_ir = _transform(
            rotation_x, [0.0147, -0.0003, 0.0005]
        )

        wrist_files = {
            "left": "wrist_left.png",
            "right": "wrist_right.png",
            "rgb": "wrist_rgb.png",
            "stereo_calibration": "wrist_K.txt",
            "rgb_intrinsics": "wrist_K_rgb.txt",
            "color_T_left_ir": "wrist_T_color_from_left_ir.txt",
        }
        for key in ("left", "right", "rgb"):
            _write_png_header(frame / wrist_files[key])
        (frame / wrist_files["stereo_calibration"]).write_text(
            "390 0 318 0 391 239 0 0 1\n0.0498\n",
            encoding="utf-8",
        )
        (frame / wrist_files["rgb_intrinsics"]).write_text(
            "610 0 319 0 611 241 0 0 1\n",
            encoding="utf-8",
        )
        _write_transform(
            frame / wrist_files["color_T_left_ir"],
            wrist_color_t_left_ir,
        )

        wrist_calibration = {
            "T_cam_gripper": gripper_t_wrist_color.tolist(),
            "xyz": gripper_t_wrist_color[:3, 3].tolist(),
        }
        (calibrations / "wrist_hand_eye.json").write_text(
            json.dumps(wrist_calibration), encoding="utf-8"
        )
        _write_transform(frame / "T_base_from_gripper.txt", base_t_gripper)
        _write_transform(
            frame / "T_base_from_gripper_at_wrist_left_ir.txt",
            base_t_gripper,
        )
        (frame / "robot_state.json").write_text(
            json.dumps(
                {
                    "sample_index": 100,
                    "base_T_gripper": base_t_gripper.tolist(),
                }
            ),
            encoding="utf-8",
        )

        cameras = {
            "agentview": {
                "logical_name": "agentview",
                "serial_number": "327122072658",
                "stream": "color",
                "optical_frame": "color_optical_frame",
                "optical_frame_convention": "x_right_y_down_z_forward",
                "color_width": 640,
                "color_height": 480,
                "files": agent_files,
                "left_ir_intrinsic_matrix": [
                    [385.0, 0.0, 320.0],
                    [0.0, 386.0, 240.0],
                    [0.0, 0.0, 1.0],
                ],
                "rgb_intrinsic_matrix": [
                    [605.0, 0.0, 320.0],
                    [0.0, 604.0, 240.0],
                    [0.0, 0.0, 1.0],
                ],
                "stereo_baseline_m": 0.05,
                "color_T_left_ir": agent_color_t_left_ir.tolist(),
            },
            "wrist": {
                "logical_name": "wrist",
                "serial_number": "244222077552",
                "stream": "color",
                "optical_frame": "color_optical_frame",
                "optical_frame_convention": "x_right_y_down_z_forward",
                "color_width": 640,
                "color_height": 480,
                "files": wrist_files,
                "left_ir_intrinsic_matrix": [
                    [390.0, 0.0, 318.0],
                    [0.0, 391.0, 239.0],
                    [0.0, 0.0, 1.0],
                ],
                "rgb_intrinsic_matrix": [
                    [610.0, 0.0, 319.0],
                    [0.0, 611.0, 241.0],
                    [0.0, 0.0, 1.0],
                ],
                "stereo_baseline_m": 0.0498,
                "color_T_left_ir": wrist_color_t_left_ir.tolist(),
                "timestamps": {
                    "infrared_left_timestamp_ms": 1234.5,
                    "timestamp_domains": {
                        "infrared_left_timestamp_domain": (
                            "timestamp_domain.global_time"
                        )
                    },
                },
            },
        }
        manifest = {
            "schema_version": 2,
            "bundle_type": "gello_dual_camera_sample",
            "source_episode_status": "complete",
            "source_episode_success": True,
            "sample_index": 100,
            "base_T_gripper_file": "T_base_from_gripper.txt",
            "wrist_base_T_gripper_file": (
                "T_base_from_gripper_at_wrist_left_ir.txt"
            ),
            "wrist_base_T_gripper": base_t_gripper.tolist(),
            "wrist_pose_alignment": {
                "available": True,
                "target_camera": "wrist",
                "target_stream": "infrared_left",
                "target_timestamp_ms": 1234.5,
                "target_timestamp_domain": "timestamp_domain.global_time",
            },
            "robot_state_file": "robot_state.json",
            "cameras": cameras,
        }
        (frame / "bundle_metadata.json").write_text(
            json.dumps(manifest), encoding="utf-8"
        )
        return (
            frame,
            calibrations,
            output,
            agent_base_t_color,
            agent_color_t_left_ir,
            base_t_gripper,
            gripper_t_wrist_color,
            wrist_color_t_left_ir,
            environment,
        )

    def test_prepares_left_ir_to_base_transform_and_simple_command(self):
        with tempfile.TemporaryDirectory() as directory:
            fixture = self._fixture(Path(directory))
            frame, calibrations, output = fixture[:3]
            base_t_color, color_t_left_ir, environment = fixture[3:]
            with mock.patch.dict("os.environ", environment, clear=False):
                prepared = prepare_run(frame, calibrations, output)

            np.testing.assert_allclose(
                prepared.base_t_left_ir,
                base_t_color @ color_t_left_ir,
            )
            transform_path = output / "T_base_from_left_ir.txt"
            command = build_command(prepared, transform_path, 2.0, False)
            self.assertIn("--pointcloud_transform_file", command)
            self.assertEqual(command[command.index("--visualize_cloud") + 1], "0")
            self.assertIn("model_best_bp2-001.pth", " ".join(command))

            run_foundation_stereo(prepared, dry_run=True)
            np.testing.assert_allclose(
                np.loadtxt(transform_path), base_t_color @ color_t_left_ir
            )
            metadata = json.loads(
                (output / POINTCLOUD_METADATA_FILENAME).read_text()
            )
            self.assertEqual(metadata["status"], "dry_run")
            self.assertEqual(
                metadata["pointcloud"]["coordinate_frame"], "franka_base"
            )

    def test_runs_noninteractive_and_requires_all_outputs(self):
        with tempfile.TemporaryDirectory() as directory:
            fixture = self._fixture(Path(directory))
            frame, calibrations, output = fixture[:3]
            environment = fixture[-1]
            with mock.patch.dict("os.environ", environment, clear=False):
                prepared = prepare_run(frame, calibrations, output)

            def fake_run(command, cwd, check):
                self.assertTrue(check)
                self.assertEqual(cwd, prepared.foundation_stereo_dir)
                self.assertEqual(
                    command[command.index("--visualize_cloud") + 1], "0"
                )
                for name in (
                    "vis.png",
                    "depth_meter.npy",
                    "cloud.ply",
                    "cloud_denoise.ply",
                ):
                    (output / name).write_bytes(b"output")

            with mock.patch(
                "scripts.run_foundation_stereo.subprocess.run",
                side_effect=fake_run,
            ) as run:
                run_foundation_stereo(prepared)
            run.assert_called_once()
            metadata = json.loads(
                (output / POINTCLOUD_METADATA_FILENAME).read_text()
            )
            self.assertEqual(metadata["status"], "complete")

    def test_prepares_dual_noncommuting_transform_chains(self):
        with tempfile.TemporaryDirectory() as directory:
            fixture = self._dual_fixture(Path(directory))
            frame, calibrations, output = fixture[:3]
            (
                agent_base_t_color,
                agent_color_t_left_ir,
                base_t_gripper,
                gripper_t_wrist_color,
                wrist_color_t_left_ir,
                environment,
            ) = fixture[3:]
            with mock.patch.dict("os.environ", environment, clear=False):
                prepared, returned_base_t_gripper, manifest = prepare_dual_runs(
                    frame, calibrations, output
                )

            agentview, wrist = prepared
            expected_agent = agent_base_t_color @ agent_color_t_left_ir
            expected_wrist_color = base_t_gripper @ gripper_t_wrist_color
            expected_wrist = expected_wrist_color @ wrist_color_t_left_ir
            np.testing.assert_allclose(returned_base_t_gripper, base_t_gripper)
            np.testing.assert_allclose(agentview.base_t_color, agent_base_t_color)
            np.testing.assert_allclose(agentview.base_t_left_ir, expected_agent)
            np.testing.assert_allclose(wrist.base_t_color, expected_wrist_color)
            np.testing.assert_allclose(wrist.base_t_left_ir, expected_wrist)

            self.assertFalse(
                np.allclose(
                    agentview.base_t_left_ir,
                    agent_color_t_left_ir @ agent_base_t_color,
                )
            )
            self.assertFalse(
                np.allclose(
                    wrist.base_t_left_ir,
                    base_t_gripper
                    @ wrist_color_t_left_ir
                    @ gripper_t_wrist_color,
                )
            )
            self.assertFalse(
                np.allclose(
                    wrist.base_t_left_ir,
                    base_t_gripper
                    @ np.linalg.inv(gripper_t_wrist_color)
                    @ wrist_color_t_left_ir,
                )
            )
            self.assertEqual(
                [job.camera_name for job in prepared], ["agentview", "wrist"]
            )
            self.assertEqual(agentview.output_dir, output.resolve() / "agentview")
            self.assertEqual(wrist.output_dir, output.resolve() / "wrist")
            self.assertEqual(manifest["sample_index"], 100)
            self.assertIn("base_T_gripper", wrist.transform_chain_equation)
            self.assertNotIn("base_T_gripper", agentview.transform_chain_equation)

    def test_dual_commands_keep_camera_inputs_and_outputs_separate(self):
        with tempfile.TemporaryDirectory() as directory:
            fixture = self._dual_fixture(Path(directory))
            frame, calibrations, output = fixture[:3]
            environment = fixture[-1]
            with mock.patch.dict("os.environ", environment, clear=False):
                prepared, _, _ = prepare_dual_runs(
                    frame, calibrations, output
                )

            commands = [
                build_command(
                    job,
                    job.output_dir / "T_base_from_left_ir.txt",
                    1.5,
                    False,
                )
                for job in prepared
            ]
            for job, command in zip(prepared, commands):
                self.assertEqual(
                    Path(command[command.index("--left_file") + 1]),
                    job.left_file,
                )
                self.assertEqual(
                    Path(command[command.index("--right_file") + 1]),
                    job.right_file,
                )
                self.assertEqual(
                    Path(command[command.index("--out_dir") + 1]),
                    job.output_dir,
                )
                self.assertEqual(
                    command[command.index("--visualize_cloud") + 1], "0"
                )
            self.assertNotEqual(prepared[0].left_file, prepared[1].left_file)
            self.assertNotEqual(prepared[0].output_dir, prepared[1].output_dir)

    def test_merge_prefers_wrist_points_within_overlap_radius(self):
        with tempfile.TemporaryDirectory() as directory:
            fixture = self._dual_fixture(Path(directory))
            frame, calibrations, output = fixture[:3]
            environment = fixture[-1]
            with mock.patch.dict("os.environ", environment, clear=False):
                prepared, _, _ = prepare_dual_runs(
                    frame, calibrations, output
                )

            class Cloud:
                def __init__(self, points=(), colors=()):
                    self.points = np.asarray(points, dtype=np.float64).reshape(
                        -1, 3
                    )
                    self.colors = np.asarray(colors, dtype=np.float64).reshape(
                        -1, 3
                    )

            agent_points = np.array(
                [
                    [0.50, -0.10, 0.20],
                    [0.507, -0.10, 0.20],
                    [0.511, -0.10, 0.20],
                    [0.12, 0.25, 0.18],
                ],
                dtype=np.float64,
            )
            agent_colors = np.array(
                [
                    [1.0, 0.0, 0.25],
                    [0.1, 0.8, 0.3],
                    [0.7, 0.2, 0.4],
                    [0.3, 0.6, 0.9],
                ],
                dtype=np.float64,
            )
            wrist_points = np.array(
                [[0.50, -0.10, 0.20], [0.37, -0.04, 0.11]],
                dtype=np.float64,
            )
            wrist_colors = np.array(
                [[0.0, 0.2, 1.0], [0.9, 0.4, 0.1]],
                dtype=np.float64,
            )
            clouds = {
                "agentview": Cloud(agent_points, agent_colors),
                "wrist": Cloud(wrist_points, wrist_colors),
            }
            for job in prepared:
                job.output_dir.mkdir(parents=True)
                (job.output_dir / "cloud_denoise.ply").write_bytes(b"source")

            fake_o3d = mock.Mock()
            fake_o3d.geometry.PointCloud.side_effect = Cloud
            fake_o3d.utility.Vector3dVector.side_effect = (
                lambda values: np.asarray(values, dtype=np.float64)
            )
            fake_o3d.io.read_point_cloud.side_effect = lambda path: clouds[
                Path(path).parent.name
            ]
            written = {}

            def fake_write(path, cloud, write_ascii, compressed):
                written["path"] = Path(path)
                written["points"] = np.asarray(cloud.points).copy()
                written["colors"] = np.asarray(cloud.colors).copy()
                written["write_ascii"] = write_ascii
                written["compressed"] = compressed
                Path(path).write_bytes(b"combined")
                return True

            fake_o3d.io.write_point_cloud.side_effect = fake_write
            combined_path = output / "combined_base.ply"
            with mock.patch(
                "scripts.run_foundation_stereo._import_open3d",
                return_value=fake_o3d,
            ):
                counts, combined, sources = merge_base_clouds(
                    prepared, combined_path, overlap_radius_m=0.01
                )

            expected_points = np.concatenate((agent_points[2:], wrist_points))
            expected_colors = np.concatenate((agent_colors[2:], wrist_colors))
            self.assertEqual(
                counts,
                {
                    "agentview": 4,
                    "wrist": 2,
                    "agentview_retained": 2,
                    "agentview_removed_by_wrist_overlap": 2,
                    "wrist_retained": 2,
                    "combined": 4,
                    "overlap_radius_m": 0.01,
                },
            )
            np.testing.assert_array_equal(combined.points, expected_points)
            np.testing.assert_array_equal(combined.colors, expected_colors)
            np.testing.assert_array_equal(written["points"], expected_points)
            np.testing.assert_array_equal(written["colors"], expected_colors)
            self.assertEqual(sources, [clouds["agentview"], clouds["wrist"]])
            self.assertNotEqual(written["path"], combined_path.resolve())
            self.assertTrue(written["path"].name.endswith(".partial.ply"))
            self.assertEqual(combined_path.read_bytes(), b"combined")
            self.assertFalse(written["write_ascii"])
            self.assertTrue(written["compressed"])

    def test_merge_rejects_invalid_overlap_radius_before_reading_clouds(self):
        with tempfile.TemporaryDirectory() as directory:
            fixture = self._dual_fixture(Path(directory))
            frame, calibrations, output = fixture[:3]
            environment = fixture[-1]
            with mock.patch.dict("os.environ", environment, clear=False):
                prepared, _, _ = prepare_dual_runs(
                    frame, calibrations, output
                )

            with mock.patch(
                "scripts.run_foundation_stereo._import_open3d"
            ) as import_open3d:
                for invalid_radius in (0.0, -0.01, np.nan, np.inf):
                    with self.subTest(overlap_radius_m=invalid_radius):
                        with self.assertRaisesRegex(
                            ValueError, "overlap_radius_m"
                        ):
                            merge_base_clouds(
                                prepared,
                                output / "combined_base.ply",
                                overlap_radius_m=invalid_radius,
                            )
            import_open3d.assert_not_called()

    def test_dual_metadata_records_wrist_priority_merge_counts(self):
        with tempfile.TemporaryDirectory() as directory:
            fixture = self._dual_fixture(Path(directory))
            frame, calibrations, output = fixture[:3]
            environment = fixture[-1]
            with mock.patch.dict("os.environ", environment, clear=False):
                prepared, base_t_gripper, manifest = prepare_dual_runs(
                    frame, calibrations, output
                )

            counts = {
                "agentview": 120,
                "wrist": 80,
                "agentview_retained": 95,
                "agentview_removed_by_wrist_overlap": 25,
                "wrist_retained": 80,
                "combined": 175,
                "overlap_radius_m": 0.01,
            }
            metadata = _dual_metadata(
                prepared,
                manifest,
                base_t_gripper,
                commands=[[], []],
                status="complete",
                z_far_m=2.0,
                overlap_radius_m=0.01,
                counts=counts,
            )

            self.assertEqual(metadata["pointcloud"]["combined_point_count"], 175)
            self.assertEqual(
                metadata["pointcloud"]["merge"],
                {
                    "policy": "wrist_priority_nearest_neighbor",
                    "overlap_radius_m": 0.01,
                    "agentview_input_count": 120,
                    "agentview_retained_count": 95,
                    "agentview_removed_by_wrist_overlap": 25,
                    "wrist_input_count": 80,
                    "wrist_retained_count": 80,
                },
            )

    def test_merge_rejects_a_cloud_without_complete_rgb_colors(self):
        with tempfile.TemporaryDirectory() as directory:
            fixture = self._dual_fixture(Path(directory))
            frame, calibrations, output = fixture[:3]
            environment = fixture[-1]
            with mock.patch.dict("os.environ", environment, clear=False):
                prepared, _, _ = prepare_dual_runs(
                    frame, calibrations, output
                )
            for job in prepared:
                job.output_dir.mkdir(parents=True)
                (job.output_dir / "cloud_denoise.ply").write_bytes(b"source")

            cloud = mock.Mock()
            cloud.points = np.array([[0.1, 0.2, 0.3]])
            cloud.colors = np.empty((0, 3))
            fake_o3d = mock.Mock()
            fake_o3d.io.read_point_cloud.return_value = cloud
            with mock.patch(
                "scripts.run_foundation_stereo._import_open3d",
                return_value=fake_o3d,
            ):
                with self.assertRaisesRegex(ValueError, "fully RGB-painted"):
                    merge_base_clouds(prepared, output / "combined_base.ply")

    def test_combined_visualizer_adds_base_gripper_and_camera_xyz_axes(self):
        with tempfile.TemporaryDirectory() as directory:
            fixture = self._dual_fixture(Path(directory))
            frame, calibrations, output = fixture[:3]
            environment = fixture[-1]
            with mock.patch.dict("os.environ", environment, clear=False):
                prepared, base_t_gripper, _ = prepare_dual_runs(
                    frame, calibrations, output
                )

            class Axis:
                def __init__(self, size):
                    self.size = size
                    self.transform_value = None

                def transform(self, value):
                    self.transform_value = np.asarray(value).copy()

            axes = []

            def create_axis(size, origin):
                self.assertEqual(origin, [0.0, 0.0, 0.0])
                axis = Axis(size)
                axes.append(axis)
                return axis

            fake_o3d = mock.Mock()
            fake_o3d.geometry.TriangleMesh.create_coordinate_frame.side_effect = (
                create_axis
            )
            clouds = [object(), object()]
            with mock.patch(
                "scripts.run_foundation_stereo._import_open3d",
                return_value=fake_o3d,
            ):
                visualize_base_clouds(prepared, base_t_gripper, clouds)

            self.assertEqual(
                [axis.size for axis in axes],
                [0.15, 0.10, 0.075, 0.05, 0.075, 0.05],
            )
            expected_transforms = [
                np.eye(4),
                base_t_gripper,
                prepared[0].base_t_color,
                prepared[0].base_t_left_ir,
                prepared[1].base_t_color,
                prepared[1].base_t_left_ir,
            ]
            for axis, expected in zip(axes, expected_transforms):
                np.testing.assert_allclose(axis.transform_value, expected)
            shown = fake_o3d.visualization.draw_geometries.call_args.args[0]
            self.assertEqual(shown[:2], clouds)
            self.assertEqual(shown[2:], axes)

    def test_rejects_unknown_calibration_direction(self):
        with tempfile.TemporaryDirectory() as directory:
            fixture = self._fixture(Path(directory))
            frame, calibrations, output = fixture[:3]
            environment = fixture[-1]
            path = calibrations / "agentview_eye_to_hand.json"
            calibration = json.loads(path.read_text())
            calibration["matrix_conventions"]["base_T_camera"] = (
                "point_camera = base_T_camera @ point_base"
            )
            path.write_text(json.dumps(calibration), encoding="utf-8")
            with mock.patch.dict("os.environ", environment, clear=False):
                with self.assertRaisesRegex(ValueError, "unknown"):
                    prepare_run(frame, calibrations, output)


if __name__ == "__main__":
    unittest.main()
