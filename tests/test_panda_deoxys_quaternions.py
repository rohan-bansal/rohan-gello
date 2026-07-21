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

    def test_absolute_osc_accepts_numpy_action(self):
        class FakeRobotInterface:
            last_eef_pose = np.eye(4)

            def __init__(self):
                self.control_calls = []

            def control(self, *, controller_type, action, controller_cfg):
                self.control_calls.append(
                    (controller_type, np.asarray(action).copy(), controller_cfg)
                )

        robot = PandaRobot.__new__(PandaRobot)
        robot.robot_interface = FakeRobotInterface()
        robot.controller_type = "OSC_POSE"
        robot.controller_cfg = {"is_delta": False}
        robot.delta_control = False
        robot.gripper_type = "franka"

        half_sqrt_two = np.sqrt(0.5)
        numpy_action = np.array(
            [0.4, -0.1, 0.3, 0.0, 0.0, half_sqrt_two, half_sqrt_two, 0.33]
        )
        _, absolute_action = robot.step(numpy_action)

        self.assertEqual(len(robot.robot_interface.control_calls), 1)
        controller_type, control_action, controller_cfg = (
            robot.robot_interface.control_calls[0]
        )
        self.assertEqual(controller_type, "OSC_POSE")
        self.assertIs(controller_cfg, robot.controller_cfg)
        self.assertEqual(control_action.shape, (7,))
        np.testing.assert_allclose(control_action[:3], numpy_action[:3])
        np.testing.assert_allclose(
            control_action[3:6], [0.0, 0.0, np.pi / 2.0], atol=1e-12
        )
        self.assertAlmostEqual(
            control_action[-1],
            PandaRobot._normalized_gripper_to_franka_action(numpy_action[-1]),
        )
        np.testing.assert_allclose(
            absolute_action,
            np.concatenate(
                [numpy_action[:3], [0.0, 0.0, np.pi / 2.0], numpy_action[-1:]]
            ),
            atol=1e-12,
        )

    def test_no_gripper_mode_keeps_required_deoxys_placeholder(self):
        class FakeRobotInterface:
            last_eef_pose = np.eye(4)

            def __init__(self):
                self.control_calls = []

            def control(self, *, controller_type, action, controller_cfg):
                self.control_calls.append(np.asarray(action).copy())

        robot = PandaRobot.__new__(PandaRobot)
        robot.robot_interface = FakeRobotInterface()
        robot.controller_type = "OSC_POSE"
        robot.controller_cfg = {"is_delta": False}
        robot.delta_control = False
        robot.gripper_type = "none"
        logical_action = np.asarray(
            [0.4, -0.1, 0.3, 0.0, 0.0, 0.0, 1.0, -1.0]
        )

        _, recorded_action = robot.step(logical_action)

        self.assertEqual(robot.robot_interface.control_calls[0].shape, (7,))
        self.assertEqual(robot.robot_interface.control_calls[0][-1], -1.0)
        self.assertEqual(recorded_action.shape, (7,))
        self.assertEqual(recorded_action[-1], -1.0)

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
