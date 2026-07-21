import inspect
import threading
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from gello.agents.quest_rl2_agent import Quest_Agent


class QuestRL2TransformTest(unittest.TestCase):
    def setUp(self):
        self.headset_to_robot = Quest_Agent.RAIL_HEADSET_TO_PANDA
        self.ee_pos = np.array([0.45, -0.1, 0.3])
        self.ee_rot = Rotation.from_euler(
            "xyz", [20.0, -35.0, 70.0], degrees=True
        ).as_matrix()

    def retarget(
        self,
        init_pos,
        init_rot,
        curr_pos,
        curr_rot,
        translation_gain=1.0,
        orientation_gain=1.0,
    ):
        return Quest_Agent._retarget_pose(
            controller_init_pos=init_pos,
            controller_init_rot=init_rot,
            controller_curr_pos=curr_pos,
            controller_curr_rot=curr_rot,
            ee_init_pos=self.ee_pos,
            ee_init_rot=self.ee_rot,
            position_axes_to_robot=self.headset_to_robot,
            orientation_axes_to_robot=self.headset_to_robot,
            translation_gain=translation_gain,
            orientation_gain=orientation_gain,
        )

    def test_zero_controller_motion_preserves_clutch_pose(self):
        init_pos = np.array([0.2, -0.3, 0.4])
        init_rot = Rotation.from_euler(
            "xyz", [40.0, 15.0, -80.0], degrees=True
        ).as_matrix()

        target_pos, target_rot, delta_pos = self.retarget(
            init_pos, init_rot, init_pos, init_rot
        )

        np.testing.assert_allclose(target_pos, self.ee_pos, atol=1e-12)
        np.testing.assert_allclose(target_rot, self.ee_rot, atol=1e-12)
        np.testing.assert_allclose(delta_pos, np.zeros(3), atol=1e-12)

    def test_translation_basis(self):
        expected_deltas = (
            np.array([0.0, -1.0, 0.0]),
            np.array([0.0, 0.0, 1.0]),
            np.array([-1.0, 0.0, 0.0]),
        )

        for controller_axis, expected_robot_delta in zip(
            np.eye(3), expected_deltas
        ):
            with self.subTest(controller_axis=controller_axis):
                target_pos, _, _ = self.retarget(
                    np.zeros(3),
                    np.eye(3),
                    controller_axis,
                    np.eye(3),
                )
                np.testing.assert_allclose(
                    target_pos - self.ee_pos,
                    expected_robot_delta,
                    atol=1e-12,
                )

    def test_headset_translation_is_start_attitude_invariant(self):
        headset_delta = np.array([0.08, -0.03, 0.02])
        init_pos = np.array([-0.2, 0.5, 0.1])

        for euler_degrees in (
            (0.0, 0.0, 0.0),
            (20.0, -45.0, 90.0),
            (-70.0, 15.0, -135.0),
        ):
            with self.subTest(euler_degrees=euler_degrees):
                init_rot = Rotation.from_euler(
                    "xyz", euler_degrees, degrees=True
                ).as_matrix()
                curr_pos = init_pos + headset_delta
                target_pos, _, measured_headset_delta = self.retarget(
                    init_pos, init_rot, curr_pos, init_rot
                )

                np.testing.assert_allclose(
                    measured_headset_delta, headset_delta, atol=1e-12
                )
                np.testing.assert_allclose(
                    target_pos - self.ee_pos,
                    self.headset_to_robot @ headset_delta,
                    atol=1e-12,
                )

    def test_spatial_rotation_axes_match_neck_mounted_layout(self):
        angle = np.deg2rad(10.0)
        expected_robot_axes = (
            np.array([0.0, -1.0, 0.0]),
            np.array([0.0, 0.0, 1.0]),
            np.array([-1.0, 0.0, 0.0]),
        )
        init_rot = Rotation.from_euler(
            "xyz", [25.0, -10.0, 65.0], degrees=True
        ).as_matrix()

        for headset_axis, expected_robot_axis in zip(
            np.eye(3), expected_robot_axes
        ):
            with self.subTest(headset_axis=headset_axis):
                headset_delta = Rotation.from_rotvec(
                    headset_axis * angle
                ).as_matrix()
                curr_rot = headset_delta @ init_rot
                _, target_rot, _ = self.retarget(
                    np.zeros(3), init_rot, np.zeros(3), curr_rot
                )

                robot_delta = target_rot @ self.ee_rot.T
                np.testing.assert_allclose(
                    Rotation.from_matrix(robot_delta).as_rotvec(),
                    expected_robot_axis * angle,
                    atol=1e-12,
                )

    def test_orientation_gain_scales_shortest_rotation(self):
        controller_delta = Rotation.from_euler(
            "xyz", [15.0, -20.0, 35.0], degrees=True
        )
        _, full_target_rot, _ = self.retarget(
            np.zeros(3),
            np.eye(3),
            np.zeros(3),
            controller_delta.as_matrix(),
        )
        full_rotvec = Rotation.from_matrix(
            full_target_rot @ self.ee_rot.T
        ).as_rotvec()
        for gain in (0.3, 1.1):
            with self.subTest(gain=gain):
                _, scaled_target_rot, _ = self.retarget(
                    np.zeros(3),
                    np.eye(3),
                    np.zeros(3),
                    controller_delta.as_matrix(),
                    orientation_gain=gain,
                )
                scaled_rotvec = Rotation.from_matrix(
                    scaled_target_rot @ self.ee_rot.T
                ).as_rotvec()
                np.testing.assert_allclose(
                    scaled_rotvec, gain * full_rotvec, atol=1e-12
                )

    def test_translation_gain_scales_displacement(self):
        controller_delta = np.array([0.08, -0.03, 0.02])
        target_pos, _, measured_delta = self.retarget(
            np.zeros(3),
            np.eye(3),
            controller_delta,
            np.eye(3),
            translation_gain=1.1,
        )
        np.testing.assert_allclose(measured_delta, controller_delta, atol=1e-12)
        np.testing.assert_allclose(
            target_pos - self.ee_pos,
            1.1 * (self.headset_to_robot @ controller_delta),
            atol=1e-12,
        )

    def test_headset_mapping_is_a_proper_rotation(self):
        np.testing.assert_allclose(
            self.headset_to_robot.T @ self.headset_to_robot,
            np.eye(3),
            atol=1e-12,
        )
        self.assertAlmostEqual(np.linalg.det(self.headset_to_robot), 1.0)

    def test_orientation_gain_defaults_to_one(self):
        default = inspect.signature(Quest_Agent.__init__).parameters[
            "orientation_gain"
        ].default

        self.assertEqual(default, 1.0)

    def test_translation_gain_defaults_to_one(self):
        default = inspect.signature(Quest_Agent.__init__).parameters[
            "translation_gain"
        ].default
        self.assertEqual(default, 1.0)

    def test_tabletop_opposing_layout_is_180_degree_yaw(self):
        tabletop = Quest_Agent._rail_headset_to_panda(180.0)
        expected = np.array(
            [
                [0.0, 0.0, 1.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
            ]
        )
        np.testing.assert_allclose(tabletop, expected, atol=1e-12)

    def test_headset_yaw_defaults_to_neck_mounted_alignment(self):
        default = inspect.signature(Quest_Agent.__init__).parameters[
            "headset_yaw_degrees"
        ].default
        self.assertEqual(default, 0.0)

    def test_index_trigger_maps_to_binary_gripper_action(self):
        self.assertEqual(
            Quest_Agent._trigger_to_gripper_action(False), -1.0
        )
        self.assertAlmostEqual(
            Quest_Agent._trigger_to_gripper_action(True), 0.33
        )
        self.assertAlmostEqual(
            Quest_Agent._trigger_to_gripper_action(True, 0.7), 0.7
        )

    def test_gripper_close_percentage_is_validated(self):
        for value in (-0.1, 1.1, np.nan):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, r"in \[0, 1\]"):
                    Quest_Agent._trigger_to_gripper_action(True, value)

    def _make_controller_agent(self, side, controller_state):
        agent = Quest_Agent.__new__(Quest_Agent)
        agent.controller_side = side
        agent.controller_name = Quest_Agent.CONTROLLER_NAMES[side]
        agent.controller_state_lock = threading.Lock()
        agent.grip_pressed = False
        agent.trigger_pressed = False
        agent.gripper_close_percentage = 0.33
        agent.controller_offset_reset = False
        agent.engaged = False
        agent.initialize_pose = True
        agent.pos_delta = [0.0, 0.0, 0.0]
        agent.prev_controller_state = None
        agent.translation_gain = 1.0
        agent.orientation_gain = 1.0
        agent.headset_yaw_degrees = 0.0
        agent.controller_offset = np.quaternion(1.0, 0.0, 0.0, 0.0)
        agent.orientation_axes_to_robot = np.quaternion(1.0, 0.0, 0.0, 0.0)
        agent.debug = False
        agent.robot_interface = type(
            "FakeRobotInterface", (), {"last_eef_pose": np.eye(4)}
        )()
        agent._get_controller_inputs = lambda: {
            agent.controller_name: controller_state
        }
        return agent

    def test_side_grip_engages_and_index_trigger_controls_gripper(self):
        right_controller = {
            "IsTracked": 1,
            "Grip": True,
            "Trigger": True,
            "TriggerValue": 1.0,
            "PrimaryButton": False,
            "SecondaryButton": False,
            "AxisClicked": False,
            "Position": {"x": 0.0, "y": 0.0, "z": 0.0},
            "Rotation": {"x": 0.0, "y": 0.0, "z": 0.0, "w": 1.0},
        }
        agent = self._make_controller_agent("right", right_controller)

        engaged_state = agent.get_controller_state()
        self.assertTrue(engaged_state["engaged"])
        self.assertAlmostEqual(engaged_state["gripper_act"][0], 0.33)

        right_controller["Grip"] = False
        right_controller["Trigger"] = False
        # Analog travel is deliberately ignored now.
        right_controller["TriggerValue"] = 0.9
        released_state = agent.get_controller_state()
        self.assertFalse(released_state["engaged"])
        self.assertEqual(released_state["gripper_act"][0], -1.0)

    def test_left_controller_can_be_selected(self):
        left_controller = {
            "IsTracked": 1,
            "Grip": True,
            "Trigger": True,
            "TriggerValue": 1.0,
            "PrimaryButton": True,
            "SecondaryButton": False,
            "AxisClicked": False,
            "Position": {"x": 0.0, "y": 0.0, "z": 0.0},
            "Rotation": {"x": 0.0, "y": 0.0, "z": 0.0, "w": 1.0},
        }
        agent = self._make_controller_agent("left", left_controller)

        state = agent.get_controller_state()

        self.assertTrue(state["engaged"])
        self.assertTrue(state["save_demo"])
        self.assertAlmostEqual(state["gripper_act"][0], 0.33)

    def test_missing_right_controller_returns_without_blocking(self):
        agent = Quest_Agent.__new__(Quest_Agent)
        agent.controller_state_lock = threading.Lock()
        agent.grip_pressed = True
        agent.trigger_pressed = True
        agent.controller_offset_reset = True
        agent.engaged = True
        agent.initialize_pose = False
        agent._get_controller_inputs = lambda: {}

        self.assertIsNone(agent.get_controller_state())
        self.assertFalse(agent.grip_pressed)
        self.assertFalse(agent.trigger_pressed)
        self.assertFalse(agent.controller_offset_reset)
        self.assertFalse(agent.engaged)
        self.assertTrue(agent.initialize_pose)


if __name__ == "__main__":
    unittest.main()
