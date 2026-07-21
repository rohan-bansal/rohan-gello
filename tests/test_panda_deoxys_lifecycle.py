import inspect
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np

from gello.robots.panda_deoxys_simple import PandaRobot


class FakeRobotInterface:
    def __init__(self, q=None):
        self._state_buffer = [] if q is None else [SimpleNamespace(q=np.array(q))]
        self.control_calls = []
        self.reset_count = 0
        self.close_count = 0

    def reset(self):
        self.reset_count += 1

    def control(
        self,
        *,
        controller_type,
        action,
        controller_cfg,
        termination=False,
    ):
        self.control_calls.append(
            {
                "controller_type": controller_type,
                "action": np.asarray(action).copy(),
                "controller_cfg": controller_cfg,
                "termination": termination,
            }
        )

    def close(self):
        self.close_count += 1


def make_robot(robot_interface):
    robot = PandaRobot.__new__(PandaRobot)
    robot._closed = False
    robot.robot_interface = robot_interface
    robot.gripper_type = "franka"
    robot.gripper_interface = None
    robot.reset_controller_type = "JOINT_POSITION"
    robot.reset_controller_cfg = {"name": "reset"}
    robot.reset_joint_positions = [0.1, -0.2, 0.3, -0.4, 0.5, -0.6, 0.7]
    return robot


class PandaDeoxysLifecycleTest(unittest.TestCase):
    def test_default_reset_pose_is_valid(self):
        joints = PandaRobot._validate_reset_joint_positions(
            PandaRobot.DEFAULT_RESET_JOINT_POSITIONS
        )
        self.assertEqual(joints.shape, (7,))

    def test_reset_pose_requires_seven_finite_values(self):
        for joints in ([0.0] * 6, [0.0] * 8, [0.0] * 6 + [np.nan]):
            with self.subTest(joints=joints):
                with self.assertRaisesRegex(ValueError, "seven finite"):
                    PandaRobot._validate_reset_joint_positions(joints)

    def test_reset_timeout_defaults_to_thirty_seconds(self):
        parameter = inspect.signature(PandaRobot.reset).parameters["timeout_seconds"]
        self.assertEqual(parameter.default, 30.0)

    def test_reset_rejects_invalid_timeout(self):
        robot = make_robot(FakeRobotInterface())

        for timeout in (0.0, -1.0, np.nan, np.inf, -np.inf):
            with self.subTest(timeout=timeout):
                with self.assertRaisesRegex(
                    ValueError, "timeout_seconds must be finite and positive"
                ):
                    robot.reset(timeout)

        self.assertEqual(robot.robot_interface.reset_count, 0)

    def test_reset_rejects_nonfinite_joint_state(self):
        q = np.zeros(7)
        q[3] = np.nan
        robot = make_robot(FakeRobotInterface(q))

        with self.assertRaisesRegex(RuntimeError, "non-finite"):
            robot.reset(timeout_seconds=1.0)

        self.assertEqual(robot.robot_interface.reset_count, 1)
        self.assertEqual(robot.robot_interface.control_calls, [])

    def test_reset_times_out_instead_of_looping_forever(self):
        robot = make_robot(FakeRobotInterface(np.zeros(7)))

        with mock.patch(
            "gello.robots.panda_deoxys_simple.time.monotonic",
            side_effect=[10.0, 10.0, 10.2],
        ):
            with self.assertRaisesRegex(TimeoutError, "Timed out resetting Panda"):
                robot.reset(timeout_seconds=0.1)

        normal_calls = [
            call
            for call in robot.robot_interface.control_calls
            if not call["termination"]
        ]
        self.assertEqual(len(normal_calls), 1)

    def test_reset_sends_the_command_that_reaches_the_target(self):
        interface = FakeRobotInterface(np.zeros(7))
        robot = make_robot(interface)
        target = np.asarray(robot.reset_joint_positions)
        original_control = interface.control

        def control_and_reach_target(**kwargs):
            original_control(**kwargs)
            interface._state_buffer[-1].q = target.copy()

        interface.control = control_and_reach_target

        with mock.patch(
            "gello.robots.panda_deoxys_simple.time.monotonic",
            side_effect=[10.0, 10.0],
        ):
            robot.reset(timeout_seconds=1.0)

        self.assertEqual(len(interface.control_calls), 1)
        call = interface.control_calls[0]
        self.assertEqual(call["controller_type"], "JOINT_POSITION")
        np.testing.assert_allclose(call["action"], np.concatenate((target, [-1.0])))
        self.assertIs(call["controller_cfg"], robot.reset_controller_cfg)

    def test_reset_keeps_required_deoxys_placeholder_without_a_gripper(self):
        interface = FakeRobotInterface(np.zeros(7))
        robot = make_robot(interface)
        robot.gripper_type = "none"
        target = np.asarray(robot.reset_joint_positions)
        original_control = interface.control

        def control_and_reach_target(**kwargs):
            original_control(**kwargs)
            interface._state_buffer[-1].q = target.copy()

        interface.control = control_and_reach_target
        with mock.patch(
            "gello.robots.panda_deoxys_simple.time.monotonic",
            side_effect=[10.0, 10.0],
        ):
            robot.reset(timeout_seconds=1.0)

        np.testing.assert_allclose(
            interface.control_calls[0]["action"],
            np.concatenate((target, [-1.0])),
        )

    def test_no_gripper_mode_disables_gripper_in_franka_interface(self):
        fake_interface = mock.Mock()
        fake_yaml = mock.Mock()
        fake_yaml.as_easydict.return_value = {"is_delta": False}

        with mock.patch(
            "deoxys.franka_interface.FrankaInterface",
            return_value=fake_interface,
        ) as interface_cls, mock.patch(
            "gello.robots.panda_deoxys_simple.YamlConfig",
            return_value=fake_yaml,
        ):
            robot = PandaRobot(
                "OSC_POSE",
                gripper_type="none",
                reset_on_init=False,
            )

        self.assertFalse(robot.has_gripper)
        self.assertIsNone(robot.gripper_interface)
        self.assertFalse(interface_cls.call_args.kwargs["has_gripper"])
        self.assertFalse(
            interface_cls.call_args.kwargs["automatic_gripper_reset"]
        )

    def test_close_does_not_terminate_the_remote_process(self):
        interface = FakeRobotInterface()
        robot = make_robot(interface)
        robot._send_control("OSC_POSE", np.zeros(7), {"is_delta": False})
        robot.close()
        robot.close()

        termination_calls = [
            call for call in interface.control_calls if call["termination"]
        ]
        self.assertEqual(termination_calls, [])
        self.assertEqual(interface.close_count, 1)


if __name__ == "__main__":
    unittest.main()
