import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from gello.data_utils.eye_to_hand_calibration import (
    ArucoGridPoseDetector,
    EyeToHandCaptureSet,
    EyeToHandDatasetWriter,
    calibrate_eye_to_hand,
    invert_transform,
    load_eye_to_hand_dataset,
    save_calibration_result,
)
from experiments.run_agentview_hand_calibration import (
    Args as CaptureArgs,
    _pose_is_new,
)


_PARAMS_PATH = (
    Path(__file__).resolve().parents[1]
    / "config"
    / "agentview_aruco_gridboard.yaml"
)


def _transform(rotation, translation):
    transform = np.eye(4)
    transform[:3, :3] = np.asarray(rotation)
    transform[:3, 3] = np.asarray(translation)
    return transform


def _generated_board(detector):
    # This aspect ratio preserves the board's metric proportions inside the
    # 40-pixel margin; a stretched rendering is not a valid pinhole image.
    gray = detector.board.generateImage((600, 779), marginSize=40, borderBits=1)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def _camera_matrix():
    return np.array(
        [[900.0, 0.0, 300.0], [0.0, 900.0, 389.5], [0.0, 0.0, 1.0]]
    )


def _camera_calibration(serial="327122072658"):
    return {
        "device": {
            "serial_number": serial,
            "name": "Intel RealSense D435I",
        },
        "pixels_flipped_180": False,
        "optical_frame_convention": "x_right_y_down_z_forward",
        "streams": {
            "color": {
                "width": 600,
                "height": 779,
                "intrinsic_matrix": _camera_matrix().tolist(),
                "distortion_model": "distortion.inverse_brown_conrady",
                "distortion_coefficients": np.zeros(5).tolist(),
            }
        },
    }


class EyeToHandCalibrationTest(unittest.TestCase):
    def test_capture_defaults_to_safe_auto_capture(self):
        args = CaptureArgs()
        self.assertTrue(args.auto_capture)
        self.assertEqual(args.auto_capture_interval_seconds, 1.0)
        self.assertFalse(args.reset_robot_on_start)

        pose = np.eye(4)
        self.assertTrue(_pose_is_new(None, pose, 0.005, 2.0))
        self.assertFalse(_pose_is_new(pose, pose.copy(), 0.005, 2.0))
        translated = pose.copy()
        translated[0, 3] = 0.006
        self.assertTrue(_pose_is_new(pose, translated, 0.005, 2.0))
        rotated = _transform(
            Rotation.from_euler("z", 3.0, degrees=True).as_matrix(),
            [0.0, 0.0, 0.0],
        )
        self.assertTrue(_pose_is_new(pose, rotated, 0.005, 2.0))

    def test_gridboard_parameters_and_photo_orientation(self):
        detector = ArucoGridPoseDetector(_PARAMS_PATH)
        self.assertEqual(detector.dictionary_name, "DICT_5X5_50")
        self.assertEqual((detector.markers_x, detector.markers_y), (3, 4))
        self.assertEqual(detector.board_marker_ids.tolist(), list(range(12)))
        self.assertAlmostEqual(
            detector.parameters["metric_extent"]["width"], 0.112
        )
        self.assertAlmostEqual(
            detector.parameters["metric_extent"]["height"], 0.1505
        )

        native = cv2.cvtColor(
            _generated_board(detector), cv2.COLOR_BGR2GRAY
        )
        photographed = cv2.rotate(native, cv2.ROTATE_90_COUNTERCLOCKWISE)
        corners, ids, _ = detector._detector.detectMarkers(photographed)
        centers = [
            (
                float(np.asarray(corner).reshape(4, 2).mean(axis=0)[1]),
                float(np.asarray(corner).reshape(4, 2).mean(axis=0)[0]),
                int(marker_id),
            )
            for corner, marker_id in zip(corners, ids.reshape(-1))
        ]
        rows = []
        for item in sorted(centers):
            if not rows or abs(item[0] - rows[-1][0][0]) > 10:
                rows.append([])
            rows[-1].append(item)
        id_rows = [
            [item[2] for item in sorted(row, key=lambda value: value[1])]
            for row in rows
        ]
        self.assertEqual(
            id_rows,
            [[2, 5, 8, 11], [1, 4, 7, 10], [0, 3, 6, 9]],
        )

    def test_detector_estimates_pose_and_rejects_too_few_markers(self):
        detector = ArucoGridPoseDetector(_PARAMS_PATH)
        image = _generated_board(detector)
        detection = detector.detect(image, _camera_matrix(), np.zeros(5))
        self.assertTrue(detection.valid, detection.rejection_reason)
        self.assertEqual(detection.marker_count, 12)
        self.assertLess(detection.reprojection_error_px, 2.0)
        self.assertGreater(float(detection.tvec[2, 0]), 0.0)
        annotated = detector.annotate(
            image, detection, _camera_matrix(), np.zeros(5)
        )
        self.assertEqual(annotated.shape, image.shape)

        all_corners, all_ids, _ = detector._detector.detectMarkers(image)

        class ThreeMarkerDetector:
            def detectMarkers(self, _image):
                return all_corners[:3], all_ids[:3], ()

        detector._detector = ThreeMarkerDetector()
        rejected = detector.detect(image, _camera_matrix(), np.zeros(5))
        self.assertFalse(rejected.valid)
        self.assertEqual(rejected.marker_count, 3)
        self.assertIn("need 4", rejected.rejection_reason)

    def test_writer_round_trip_keeps_raw_image_and_transforms(self):
        detector = ArucoGridPoseDetector(_PARAMS_PATH)
        image = _generated_board(detector)
        detection = detector.detect(image, _camera_matrix(), np.zeros(5))
        self.assertTrue(detection.valid)

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "captures"
            writer = EyeToHandDatasetWriter(
                root,
                _PARAMS_PATH,
                detector,
                camera_calibration=_camera_calibration(),
                camera_fps=30,
                image_shape=image.shape,
                expected_camera_serial="327122072658",
            )
            base_t_gripper = _transform(
                Rotation.from_euler("xyz", [10, 20, -30], degrees=True).as_matrix(),
                [0.4, -0.1, 0.3],
            )
            saved = writer.save(
                image_bgr=image,
                joint_pose=np.linspace(-0.2, 0.2, 7),
                base_t_gripper=base_t_gripper,
                camera_matrix=_camera_matrix(),
                distortion_coefficients=np.zeros(5),
                detection=detection,
                capture_metadata={"camera": "agentview"},
            )
            np.testing.assert_array_equal(
                cv2.imread(str(saved / "image.png")), image
            )
            record = json.loads((saved / "data.json").read_text())
            self.assertEqual(record["schema_version"], 2)
            self.assertEqual(
                record["calibration_type"], "eye_to_hand_fixed_camera"
            )
            self.assertEqual(record["detected_marker_count"], 12)
            np.testing.assert_allclose(
                np.asarray(record["base_T_gripper"]).reshape(4, 4),
                base_t_gripper,
            )
            captures = load_eye_to_hand_dataset(root)
            self.assertEqual(len(captures), 1)
            self.assertEqual(
                captures.provenance["camera"]["serial_number"],
                "327122072658",
            )
            np.testing.assert_allclose(
                captures.base_t_gripper[0], base_t_gripper
            )

            with self.assertRaisesRegex(ValueError, "metadata does not match"):
                EyeToHandDatasetWriter(
                    root,
                    _PARAMS_PATH,
                    detector,
                    camera_calibration=_camera_calibration(serial="different"),
                    camera_fps=30,
                    image_shape=image.shape,
                )

            record["camera"]["serial_number"] = "different"
            (saved / "data.json").write_text(json.dumps(record))
            with self.assertRaisesRegex(ValueError, "camera identity"):
                load_eye_to_hand_dataset(root)
            self.assertEqual(writer.undo_last_capture(), saved)
            self.assertFalse(saved.exists())

    def test_solver_rejects_duplicate_and_single_axis_pose_sets(self):
        identity = np.eye(4)
        duplicate_captures = EyeToHandCaptureSet(
            tuple(f"pose_{index:02d}" for index in range(5)),
            tuple(identity.copy() for _ in range(5)),
            tuple(identity.copy() for _ in range(5)),
        )
        with self.assertRaisesRegex(ValueError, "distinct robot poses"):
            calibrate_eye_to_hand(duplicate_captures)

        base_t_gripper = []
        camera_t_board = []
        base_t_camera = _transform(np.eye(3), [0.7, -0.3, 1.0])
        gripper_t_board = _transform(np.eye(3), [0.0, 0.0, 0.1])
        for index, angle in enumerate((-30, -15, 0, 15, 30)):
            robot_pose = _transform(
                Rotation.from_euler("x", angle, degrees=True).as_matrix(),
                [0.02 * index, 0.0, 0.4],
            )
            base_t_gripper.append(robot_pose)
            camera_t_board.append(
                invert_transform(base_t_camera)
                @ robot_pose
                @ gripper_t_board
            )
        single_axis_captures = EyeToHandCaptureSet(
            tuple(f"pose_{index:02d}" for index in range(5)),
            tuple(base_t_gripper),
            tuple(camera_t_board),
        )
        with self.assertRaisesRegex(ValueError, "under-excited"):
            calibrate_eye_to_hand(single_axis_captures)

    def test_synthetic_eye_to_hand_recovers_base_camera_transform(self):
        rng = np.random.default_rng(7)
        base_t_camera = _transform(
            Rotation.from_euler(
                "xyz", [15, -20, 35], degrees=True
            ).as_matrix(),
            [0.7, -0.4, 1.1],
        )
        gripper_t_board = _transform(
            Rotation.from_euler(
                "xyz", [90, 0, 20], degrees=True
            ).as_matrix(),
            [0.03, 0.01, 0.12],
        )
        base_t_gripper = []
        camera_t_board = []
        for _ in range(20):
            robot_pose = _transform(
                Rotation.random(random_state=rng).as_matrix(),
                rng.uniform([-0.3, -0.3, 0.2], [0.5, 0.4, 0.8]),
            )
            base_t_gripper.append(robot_pose)
            camera_t_board.append(
                invert_transform(base_t_camera)
                @ robot_pose
                @ gripper_t_board
            )
        captures = EyeToHandCaptureSet(
            tuple(f"pose_{index:02d}" for index in range(20)),
            tuple(base_t_gripper),
            tuple(camera_t_board),
        )

        result = calibrate_eye_to_hand(captures, method="DANIILIDIS")
        estimated = np.asarray(result["base_T_camera"])
        delta = invert_transform(base_t_camera) @ estimated
        self.assertLess(np.linalg.norm(delta[:3, 3]), 1e-10)
        self.assertLess(
            Rotation.from_matrix(delta[:3, :3]).magnitude(), 1e-10
        )
        self.assertLess(
            result["metrics"]["board_mount_translation_error_max_m"],
            1e-10,
        )
        self.assertLess(
            result["metrics"]["board_mount_rotation_error_max_deg"],
            1e-8,
        )

        with tempfile.TemporaryDirectory() as directory:
            output = save_calibration_result(
                result, Path(directory) / "result.json"
            )
            reloaded = json.loads(output.read_text())
            self.assertEqual(reloaded["method"], "DANIILIDIS")


if __name__ == "__main__":
    unittest.main()
