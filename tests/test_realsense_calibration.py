import unittest

import numpy as np

from gello.cameras.realsense_camera import RealSenseCamera


class _FakeIntrinsics:
    width = 640
    height = 480
    fx = 610.0
    fy = 611.0
    ppx = 320.0
    ppy = 240.0
    model = "brown_conrady"
    coeffs = [0.1, 0.2, 0.3, 0.4, 0.5]


class _FakeExtrinsics:
    # Column-major flattening of a +90-degree rotation around Z.
    rotation = [0.0, 1.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 1.0]
    translation = [0.05, 0.0, 0.0]


class RealSenseCalibrationTest(unittest.TestCase):
    def test_intrinsic_matrix_and_distortion_are_preserved(self):
        result = RealSenseCamera._intrinsics_to_dict(_FakeIntrinsics())
        np.testing.assert_allclose(
            result["intrinsic_matrix"],
            [[610.0, 0.0, 320.0], [0.0, 611.0, 240.0], [0.0, 0.0, 1.0]],
        )
        self.assertEqual(
            result["distortion_coefficients"], [0.1, 0.2, 0.3, 0.4, 0.5]
        )

    def test_extrinsic_transform_convention(self):
        result = RealSenseCamera._extrinsics_to_dict(
            _FakeExtrinsics(),
            source_frame="infrared_left_optical_frame",
            target_frame="color_optical_frame",
        )
        expected_rotation = np.asarray(
            [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
        )
        expected_transform = np.eye(4)
        expected_transform[:3, :3] = expected_rotation
        expected_transform[:3, 3] = [0.05, 0.0, 0.0]
        np.testing.assert_allclose(result["rotation"], expected_rotation)
        np.testing.assert_allclose(result["transform"], expected_transform)
        np.testing.assert_allclose(
            expected_rotation @ np.asarray([1.0, 0.0, 0.0])
            + np.asarray(result["translation_m"]),
            [0.05, 1.0, 0.0],
        )
        self.assertEqual(
            result["source_frame"], "infrared_left_optical_frame"
        )
        self.assertEqual(result["target_frame"], "color_optical_frame")


if __name__ == "__main__":
    unittest.main()
