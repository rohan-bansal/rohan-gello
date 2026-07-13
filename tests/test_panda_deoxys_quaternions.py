import unittest

import numpy as np

from gello.robots.panda_deoxys_simple import PandaRobot


class PandaDeoxysQuaternionTest(unittest.TestCase):
    def test_quaternion_sign_does_not_change_axis_angle(self):
        quat = np.array([0.2, -0.3, 0.1, 0.9])

        axis_angle = PandaRobot._quat_to_shortest_axis_angle(quat)
        negated_axis_angle = PandaRobot._quat_to_shortest_axis_angle(-quat)

        np.testing.assert_allclose(axis_angle, negated_axis_angle, atol=1e-12)
        self.assertLessEqual(np.linalg.norm(axis_angle), np.pi + 1e-12)

    def test_pi_rotation_has_a_stable_axis_sign(self):
        quat = np.array([-1.0, 0.0, 0.0, 0.0])

        axis_angle = PandaRobot._quat_to_shortest_axis_angle(quat)
        negated_axis_angle = PandaRobot._quat_to_shortest_axis_angle(-quat)

        np.testing.assert_allclose(axis_angle, [np.pi, 0.0, 0.0], atol=1e-12)
        np.testing.assert_allclose(axis_angle, negated_axis_angle, atol=1e-12)

    def test_nonunit_quaternion_is_normalized(self):
        unit_quat = np.array([0.1, 0.2, -0.3, 0.9])

        expected = PandaRobot._quat_to_shortest_axis_angle(unit_quat)
        actual = PandaRobot._quat_to_shortest_axis_angle(5.0 * unit_quat)

        np.testing.assert_allclose(actual, expected, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
