import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from gello.data_utils.handeye_capture import (
    CaptureStabilityGate,
    CharucoDetection,
    CharucoPoseDetector,
    HandEyeDatasetWriter,
    RisingEdge,
    eef_pose_to_matrix,
    extract_color_calibration,
    next_pose_index,
    rgb_to_bgr,
)
from gello.rl2_env import RobotEnv
from scripts.reprocess_handeye_dataset import (
    Args as ReprocessArgs,
    reprocess_dataset,
)


def _write_board_params(root: Path) -> Path:
    path = root / "board.yaml"
    path.write_text(
        "board_size: [5, 7]\n"
        "square_length: 0.034\n"
        "marker_length: 0.028\n",
        encoding="utf-8",
    )
    return path


def _camera_calibration(width=640, height=480):
    return {
        "streams": {
            "color": {
                "width": width,
                "height": height,
                "intrinsic_matrix": [
                    [600.0, 0.0, width / 2],
                    [0.0, 601.0, height / 2],
                    [0.0, 0.0, 1.0],
                ],
                "distortion_coefficients": [0.1, -0.2, 0.0, 0.0, 0.03],
            }
        }
    }


class HandEyeCaptureTest(unittest.TestCase):
    def test_rising_edge_emits_once_per_press(self):
        edge = RisingEdge()
        values = [False, True, True, False, True, False]
        self.assertEqual(
            [edge.update(value) for value in values],
            [False, True, False, False, True, False],
        )

    def test_capture_gate_requires_release_settle_and_low_joint_speed(self):
        gate = CaptureStabilityGate(
            settle_seconds=0.5,
            max_joint_speed=0.05,
        )

        held = gate.update(True, np.zeros(7), now=1.0)
        self.assertFalse(held.ready)
        self.assertIn("CLUTCH HELD", held.status)

        settling = gate.update(False, np.zeros(7), now=2.0)
        self.assertFalse(settling.ready)
        self.assertAlmostEqual(settling.settle_remaining_seconds, 0.5)

        moving = gate.update(False, [0.0, 0.06, 0.0], now=2.5)
        self.assertFalse(moving.ready)
        self.assertIn("JOINT SPEED", moving.status)

        ready = gate.update(False, [0.0, 0.01, 0.0], now=2.6)
        self.assertTrue(ready.ready)
        self.assertEqual(ready.status, "READY TO CAPTURE")

        gate.update(True, np.zeros(7), now=3.0)
        released_again = gate.update(False, np.zeros(7), now=3.1)
        self.assertFalse(released_again.ready)
        self.assertAlmostEqual(
            released_again.settle_remaining_seconds,
            0.5,
        )

    def test_capture_gate_rejects_invalid_configuration(self):
        with self.assertRaisesRegex(ValueError, "settle_seconds"):
            CaptureStabilityGate(settle_seconds=-0.1)
        with self.assertRaisesRegex(ValueError, "max_joint_speed"):
            CaptureStabilityGate(max_joint_speed=float("nan"))

    def test_robot_env_preserves_joint_velocities_in_capture_observation(self):
        class FakeRobot:
            def get_observations(self):
                return {
                    "joint_positions": np.arange(7, dtype=float),
                    "joint_velocities": np.linspace(-0.03, 0.03, 7),
                    "eef_pos": np.zeros(3),
                    "eef_quat": np.array([0.0, 0.0, 0.0, 1.0]),
                    "eef_axis_angle": np.zeros(3),
                    "eef_pose": np.array(
                        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]
                    ),
                    "gripper_position": np.array(0.08),
                }

        observation = RobotEnv(FakeRobot()).get_obs()
        np.testing.assert_allclose(
            observation["joint_velocities"],
            np.linspace(-0.03, 0.03, 7),
        )

    def test_eef_pose_builds_row_major_base_from_ee_matrix(self):
        quaternion = Rotation.from_euler("z", 90, degrees=True).as_quat()
        transform = eef_pose_to_matrix([0.4, -0.2, 0.3], quaternion)
        np.testing.assert_allclose(
            transform[:3, :3],
            [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
            atol=1e-12,
        )
        np.testing.assert_allclose(transform[:3, 3], [0.4, -0.2, 0.3])
        np.testing.assert_allclose(transform[3], [0.0, 0.0, 0.0, 1.0])

    def test_color_calibration_and_rgb_conversion(self):
        calibration = _camera_calibration(width=2, height=1)
        camera_matrix, distortion = extract_color_calibration(
            calibration, image_shape=(1, 2, 3)
        )
        self.assertEqual(camera_matrix.shape, (3, 3))
        self.assertEqual(distortion.shape, (5,))
        image_rgb = np.array([[[255, 10, 20], [1, 2, 3]]], dtype=np.uint8)
        image_bgr = rgb_to_bgr(image_rgb)
        self.assertEqual(image_bgr[0, 0].tolist(), [20, 10, 255])
        self.assertTrue(image_bgr.flags.c_contiguous)
        with self.assertRaisesRegex(ValueError, "resolution"):
            extract_color_calibration(calibration, image_shape=(2, 1, 3))

    def test_detector_supports_installed_charuco_api(self):
        with tempfile.TemporaryDirectory() as directory:
            detector = CharucoPoseDetector(
                _write_board_params(Path(directory))
            )
            board_gray = detector.board.generateImage((500, 700), marginSize=30)
            image_bgr = cv2.cvtColor(board_gray, cv2.COLOR_GRAY2BGR)
            camera_matrix = np.array(
                [[600.0, 0.0, 250.0], [0.0, 600.0, 350.0], [0.0, 0.0, 1.0]]
            )
            detection = detector.detect(
                image_bgr, camera_matrix, np.zeros(5)
            )
            self.assertTrue(detection.valid)
            self.assertGreaterEqual(len(detection.corners), 4)
            annotated = detector.annotate(
                image_bgr, detection, camera_matrix, np.zeros(5)
            )
            self.assertEqual(annotated.shape, image_bgr.shape)

    def test_detector_treats_four_corner_partial_board_as_not_ready(self):
        class FourCornerDetector:
            def detectBoard(self, _gray):
                corners = np.array(
                    [
                        [[100.0, 100.0]],
                        [[150.0, 100.0]],
                        [[100.0, 150.0]],
                        [[150.0, 150.0]],
                    ],
                    dtype=np.float32,
                )
                corner_ids = np.arange(4, dtype=np.int32).reshape(-1, 1)
                return corners, corner_ids, None, None

        with tempfile.TemporaryDirectory() as directory:
            detector = CharucoPoseDetector(
                _write_board_params(Path(directory))
            )
            detector._modern_detector = FourCornerDetector()
            detection = detector.detect(
                np.zeros((240, 320, 3), dtype=np.uint8),
                np.array(
                    [
                        [300.0, 0.0, 160.0],
                        [0.0, 300.0, 120.0],
                        [0.0, 0.0, 1.0],
                    ]
                ),
                np.zeros(5),
            )

            self.assertFalse(detection.valid)
            self.assertEqual(len(detection.corners), 4)
            self.assertEqual(detector.minimum_pose_corners, 6)

    def test_writer_is_atomic_append_only_and_upstream_compatible(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "captures"
            root.mkdir()
            (root / "pose_02").mkdir()
            board_path = _write_board_params(Path(directory))
            writer = HandEyeDatasetWriter(root, board_path)
            self.assertEqual(next_pose_index(root), 3)

            camera_matrix, distortion = extract_color_calibration(
                _camera_calibration(), image_shape=(480, 640, 3)
            )
            transform = eef_pose_to_matrix(
                [0.4, -0.1, 0.25],
                Rotation.from_euler("xyz", [10, -20, 30], degrees=True).as_quat(),
            )
            detection = CharucoDetection(
                valid=True,
                rvec=np.array([[0.1], [0.2], [-0.3]]),
                tvec=np.array([[0.02], [-0.04], [0.5]]),
            )
            image_bgr = np.zeros((480, 640, 3), dtype=np.uint8)
            image_bgr[:] = [11, 22, 33]
            saved = writer.save(
                image_bgr=image_bgr,
                joint_pose=np.linspace(-0.3, 0.3, 7),
                o_t_ee=transform,
                camera_matrix=camera_matrix,
                distortion_coefficients=distortion,
                detection=detection,
                capture_metadata={"frame": np.int64(17)},
            )

            self.assertEqual(saved.name, "pose_03")
            self.assertTrue((saved / "image.png").is_file())
            self.assertTrue((saved / "data.json").is_file())
            self.assertTrue(
                (root / "calibration_board_parameters.yaml").is_file()
            )
            self.assertFalse(any(path.name.endswith(".tmp") for path in root.iterdir()))
            reloaded_image = cv2.imread(str(saved / "image.png"))
            self.assertEqual(reloaded_image[0, 0].tolist(), [11, 22, 33])
            record = json.loads((saved / "data.json").read_text())
            self.assertEqual(len(record["joint_pose"]), 7)
            self.assertEqual(len(record["O_T_EE"]), 16)
            self.assertTrue(record["charuco_detected"])
            self.assertEqual(record["capture_metadata"]["frame"], 17)
            np.testing.assert_allclose(
                np.asarray(record["O_T_EE"]).reshape(4, 4), transform
            )

            upstream_path = Path(
                "/home/rohan/dev/franka-handeye/franka_handeye/calibration.py"
            )
            if upstream_path.is_file():
                spec = importlib.util.spec_from_file_location(
                    "upstream_handeye_calibration", upstream_path
                )
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
                rotations, translations, target_rotations, target_translations = (
                    module.load_captured_data(root)
                )
                self.assertEqual(len(rotations), 1)
                np.testing.assert_allclose(rotations[0], transform[:3, :3])
                np.testing.assert_allclose(translations[0], transform[:3, 3])
                np.testing.assert_allclose(
                    target_translations[0], detection.tvec.reshape(3)
                )
                np.testing.assert_allclose(
                    target_rotations[0], cv2.Rodrigues(detection.rvec)[0]
                )

            invalid = CharucoDetection(False)
            with self.assertRaisesRegex(ValueError, "without ChArUco"):
                writer.save(
                    image_bgr,
                    np.zeros(7),
                    np.eye(4),
                    camera_matrix,
                    distortion,
                    invalid,
                )
            self.assertEqual(next_pose_index(root), 4)
            self.assertEqual(writer.undo_last_capture(), saved)
            self.assertFalse(saved.exists())
            self.assertTrue((root / "pose_02").exists())
            self.assertIsNone(writer.undo_last_capture())

    def test_reprocess_dataset_is_non_destructive_and_updates_board_pose(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source"
            output = root / "corrected"
            source.mkdir()
            board_path = _write_board_params(root)
            detector = CharucoPoseDetector(board_path)
            board_gray = detector.board.generateImage((500, 700), marginSize=30)
            board_bgr = cv2.cvtColor(board_gray, cv2.COLOR_GRAY2BGR)
            camera_matrix = [
                [600.0, 0.0, 250.0],
                [0.0, 600.0, 350.0],
                [0.0, 0.0, 1.0],
            ]
            original_record = {
                "joint_pose": [0.0] * 7,
                "O_T_EE": np.eye(4).reshape(-1).tolist(),
                "camera_intrinsics": camera_matrix,
                "dist_coeffs": [0.0] * 5,
                "charuco_detected": False,
                "capture_metadata": {},
            }
            for index in range(3):
                pose = source / f"pose_{index:02d}"
                pose.mkdir()
                self.assertTrue(cv2.imwrite(str(pose / "image.png"), board_bgr))
                (pose / "data.json").write_text(
                    json.dumps(original_record), encoding="utf-8"
                )

            destination, valid_count, total_count = reprocess_dataset(
                ReprocessArgs(
                    data_dir=str(source),
                    board_params_path=str(board_path),
                    output_dir=str(output),
                )
            )

            self.assertEqual(destination, output)
            self.assertEqual((valid_count, total_count), (3, 3))
            self.assertFalse(
                json.loads((source / "pose_00/data.json").read_text())[
                    "charuco_detected"
                ]
            )
            corrected = json.loads((output / "pose_00/data.json").read_text())
            self.assertTrue(corrected["charuco_detected"])
            self.assertIn("T_cam_target_rvec", corrected)
            self.assertIn("T_cam_target_tvec", corrected)
            self.assertEqual(
                corrected["capture_metadata"]["pose_reprocessing"][
                    "board_parameters"
                ]["square_length"],
                0.034,
            )
            with self.assertRaisesRegex(FileExistsError, "already exists"):
                reprocess_dataset(
                    ReprocessArgs(
                        data_dir=str(source),
                        board_params_path=str(board_path),
                        output_dir=str(output),
                    )
                )


if __name__ == "__main__":
    unittest.main()
