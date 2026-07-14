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

    def test_close_is_idempotent_and_releases_both_interfaces(self):
        class FakeRobotInterface:
            def __init__(self):
                self.close_count = 0

            def close(self):
                self.close_count += 1

        class FakeGripperInterface:
            def __init__(self):
                self.shutdown_count = 0

            def shutdown(self):
                self.shutdown_count += 1

        robot = PandaRobot.__new__(PandaRobot)
        robot._closed = False
        robot.robot_interface = FakeRobotInterface()
        robot.gripper_interface = FakeGripperInterface()

        robot.close()
        robot.close()

        self.assertEqual(robot.robot_interface.close_count, 1)
        self.assertEqual(robot.gripper_interface.shutdown_count, 1)

    def test_wait_until_ready_checks_arm_and_franka_gripper(self):
        class FakeRobotInterface:
            _state_buffer = [object()]
            _gripper_state_buffer = [object()]

        robot = PandaRobot.__new__(PandaRobot)
        robot.robot_interface = FakeRobotInterface()
        robot.gripper_type = "franka"
        robot.wait_until_ready(timeout_seconds=0.01)

        robot.robot_interface._gripper_state_buffer = []
        with self.assertRaisesRegex(TimeoutError, "Franka gripper"):
            robot.wait_until_ready(timeout_seconds=0.01)


if __name__ == "__main__":
    unittest.main()
