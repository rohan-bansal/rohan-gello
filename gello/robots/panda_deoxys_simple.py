import time
from typing import Dict
import os
import sys
import pathlib
from collections import namedtuple

import numpy as np

# import pybullet as p


from gello.robots.robot import Robot

# from gello.pymodbus_robotiq.robotiq_2f_gripper import Robotiq2FingerGripper

import deoxys
from deoxys.utils import YamlConfig, transform_utils
from deoxys import config_root
from deoxys.experimental.motion_utils import joint_interpolation_traj

# FILE_PATH = pathlib.Path(__file__).parent.absolute()

MAX_OPEN = 0.09


class PandaRobot(Robot):
    """A class representing a UR robot."""

    AISLE_ROBOT_RESET_JOINT_POSITIONS = (
        -0.097,
        0.129,
        0.307,
        -1.951,
        -0.15,
        2.034,
        0.15,
    )

    WINDOW_ROBOT_RESET_JOINT_POSITIONS = (
        -0.63, -0.302, 0.306, -2.789, 0.035, 2.487, 2.126
    )

    # Preserve the original PandaRobot() behavior for callers that do not
    # select a named reset position.
    DEFAULT_RESET_JOINT_POSITIONS = AISLE_ROBOT_RESET_JOINT_POSITIONS

    def __init__(
        self,
        controller_type,
        gripper_type="franka",
        *,
        reset_on_init=True,
        reset_joint_positions=None,
        # robot_ip: str = "100.97.47.74",
    ):
        from deoxys.franka_interface import FrankaInterface

        self.gripper_type = (
            "none" if gripper_type is None else str(gripper_type).lower()
        )
        if self.gripper_type not in ("franka", "robotiq", "none"):
            raise ValueError(
                "gripper_type must be 'franka', 'robotiq', or 'none'"
            )
        self.reset_joint_positions = self._validate_reset_joint_positions(
            self.DEFAULT_RESET_JOINT_POSITIONS
            if reset_joint_positions is None
            else reset_joint_positions
        ).tolist()

        # self.robot = RobotInterface(
        #     ip_address=robot_ip,
        # )
        # self.gripper = GripperInterface(
        #     ip_address="localhost",
        # )

        self._closed = False
        print(f"Using config at : {os.path.join(config_root)} charmander.yml")
        self.robot_interface = FrankaInterface(
            general_cfg_file=os.path.join(config_root, "charmander.yml"),  # TODO check
            control_freq=20,
            state_freq=100,
            control_timeout=1.0,
            has_gripper=self.has_gripper,
            automatic_gripper_reset=self.has_gripper,
            use_visualizer=False,
        )

        self.gripper_interface = None
        if self.gripper_type == "franka":
            pass
        elif self.gripper_type == "robotiq":
            self.gripper_interface = Robotiq2FingerGripper()

        self.controller_type = controller_type
        if controller_type == "OSC_POSE":
            # self.controller_cfg_file = os.path.join(config_root, "osc-pose-controller.yml") # TODO check
            self.controller_cfg_file = os.path.join(
                config_root, "osc-pose-controller-absolute.yml"
            )  # TODO check
        elif controller_type == "JOINT_IMPEDANCE":
            self.controller_cfg_file = os.path.join(
                config_root, "joint-impedance-controller.yml"
            )  # TODO check
        else:
            raise NotImplementedError
        self.controller_cfg = YamlConfig(self.controller_cfg_file).as_easydict()

        self.delta_control = self.controller_cfg["is_delta"]

        # Using joint position control to reset robot
        self.reset_controller_type = "JOINT_POSITION"
        self.reset_controller_cfg = YamlConfig(
            os.path.join(config_root, "joint-position-controller.yml")
        ).as_easydict()

        # Golden resetting joints
        # self.reset_joint_positions = [
        #     0.09162008114028396,
        #     -0.19826458111314524,
        #     -0.01990020486871322,
        #     -2.4732269941140346,
        #     -0.01307073642274261,
        #     2.30396583422025,
        #     0.8480939705504309,
        # ]

        # # Resetting positions in Kitchen
        # self.reset_joint_positions = [
        #     -0.0097146,
        #     -0.53030559,
        #     0.04198769,
        #     -2.29382955,
        #     0.03028904,
        #     1.73564748,
        #     0.04139311
        # ]

        if reset_on_init:
            self.reset()  # self.robot.go_home()

        # self.robot.start_joint_impedance()
        # self.gripper.goto(width=MAX_OPEN, speed=255, force=255)
        # time.sleep(1)

    @property
    def has_gripper(self) -> bool:
        return self.gripper_type != "none"

    @staticmethod
    def _validate_reset_joint_positions(reset_joint_positions) -> np.ndarray:
        joints = np.asarray(reset_joint_positions, dtype=float)
        if joints.shape != (7,) or not np.all(np.isfinite(joints)):
            raise ValueError(
                "reset_joint_positions must contain seven finite joint angles"
            )
        return joints

    def wait_until_ready(self, timeout_seconds: float = 10.0) -> None:
        """Wait for the first arm and Franka-gripper state packets."""
        timeout_seconds = float(timeout_seconds)
        if not np.isfinite(timeout_seconds) or timeout_seconds <= 0.0:
            raise ValueError("timeout_seconds must be finite and positive")
        deadline = time.monotonic() + timeout_seconds
        while True:
            arm_ready = bool(self.robot_interface._state_buffer)
            gripper_ready = self.gripper_type != "franka" or bool(
                self.robot_interface._gripper_state_buffer
            )
            if arm_ready and gripper_ready:
                return
            if time.monotonic() >= deadline:
                missing = []
                if not arm_ready:
                    missing.append("arm")
                if not gripper_ready:
                    missing.append("Franka gripper")
                raise TimeoutError(
                    "Timed out waiting for initial " + " and ".join(missing) + " state"
                )
            time.sleep(0.01)

    def _send_control(self, controller_type, action, controller_cfg) -> None:
        """Send one arm command through Deoxys."""
        control_action = np.asarray(action, dtype=float).copy()
        self.robot_interface.control(
            controller_type=controller_type,
            action=control_action,
            controller_cfg=controller_cfg,
        )

    def reset(self, timeout_seconds: float = 30.0) -> None:
        timeout_seconds = float(timeout_seconds)
        if not np.isfinite(timeout_seconds) or timeout_seconds <= 0.0:
            raise ValueError("timeout_seconds must be finite and positive")
        deadline = time.monotonic() + timeout_seconds

        # TODO move this down below later

        if self.gripper_type == "robotiq":
            self.gripper_interface.grasp(-1)
        self.robot_interface.reset()
        print("restarting the robot interface")

        target_joints = np.asarray(self.reset_joint_positions, dtype=float)
        # Deoxys always expects an eighth placeholder scalar for joint
        # controllers. FrankaInterface(has_gripper=False) prevents that value
        # from being forwarded to gripper hardware.
        action = np.concatenate((target_joints, [-1.0]))

        assert (
            self.reset_controller_type == "JOINT_POSITION"
        ), self.reset_controller_type

        while True:
            if len(self.robot_interface._state_buffer) > 0:
                current_joints = np.asarray(
                    self.robot_interface._state_buffer[-1].q, dtype=float
                )
                if current_joints.shape != target_joints.shape:
                    raise RuntimeError(
                        "Robot joint state has shape "
                        f"{current_joints.shape}; expected {target_joints.shape}"
                    )
                if not np.all(np.isfinite(current_joints)):
                    raise RuntimeError("Robot joint state contains non-finite values")
                # logger.info(f"Current Robot joint: {np.round(self.robot_interface.last_q, 3)}")
                # logger.info(f"Desired Robot joint: {np.round(self.robot_interface.last_q_d, 3)}")
                if np.max(np.abs(current_joints - target_joints)) < 1e-3:
                    break
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"Timed out resetting Panda after {timeout_seconds:.3f} seconds"
                )
            self._send_control(
                self.reset_controller_type,
                action,
                self.reset_controller_cfg,
            )
        # if self.gripper_type == "robotiq":
        #     self.gripper_interface.grasp(-1)

        print("RESET DONE")

    def num_dofs(self) -> int:
        """Get the number of joints of `the robot.

        Returns:
            int: The number of joints of the robot.
        """
        return 8

    @staticmethod
    def _normalized_gripper_to_franka_action(gripper_action: float) -> float:
        """Convert [-1, 1] closedness to Deoxys's [-1, 0] width command.

        Deoxys interprets a negative value by opening to
        ``0.08 * abs(value)`` meters and interprets zero as a force grasp.
        """
        gripper_action = float(gripper_action)
        if not np.isfinite(gripper_action):
            raise ValueError("gripper_action must be finite")
        gripper_action = float(np.clip(gripper_action, -1.0, 1.0))
        return -0.5 * (1.0 - gripper_action)

    @staticmethod
    def _quat_to_shortest_axis_angle(quaternion_xyzw: np.ndarray) -> np.ndarray:
        """Convert equivalent ``q``/``-q`` inputs to one shortest rotvec.

        Deoxys's ``quat2axisangle`` preserves the quaternion sign, so a
        negative-w representation can otherwise become a nearly 2*pi command.
        Canonicalizing the unit quaternion first keeps both the controller
        command and recorded action continuous.
        """
        quat = np.asarray(quaternion_xyzw, dtype=float).copy()
        if quat.shape != (4,) or not np.all(np.isfinite(quat)):
            raise ValueError("quaternion_xyzw must be a finite length-4 vector")

        norm = np.linalg.norm(quat)
        if norm < np.finfo(float).eps:
            raise ValueError("quaternion_xyzw must have nonzero norm")
        quat /= norm

        should_flip = quat[3] < 0.0
        if np.isclose(quat[3], 0.0, atol=1e-12):
            for component in quat[:3]:
                if not np.isclose(component, 0.0, atol=1e-12):
                    should_flip = component < 0.0
                    break
        if should_flip:
            quat = -quat

        return transform_utils.quat2axisangle(quat)

    def get_joint_state(self) -> np.ndarray:
        """Get the current state of the leader robot.

        Returns:
            T: The current state of the leader robot.
        """

        joint_positions = self.robot_interface._state_buffer[-1].q
        joint_velocities = self.robot_interface._state_buffer[-1].dq

        # if self.gripper_type == "franka":
        #     gripper_width = self.robot_interface._gripper_state_buffer[-1].width
        # elif self.gripper_type == "robotiq":
        #     gripper_width = self.gripper_interface.get_gripper_act()

        # jointpos = np.append(robot_joints, gripper_width)

        joint_state = {
            "joint_positions": np.array(joint_positions),
            "joint_velocities": np.array(joint_velocities),
        }

        return joint_state

    def get_gripper_state(self):
        if self.gripper_type == "franka":
            gripper_pos = self.robot_interface._gripper_state_buffer[-1].width
        elif self.gripper_type == "robotiq":
            # TODO: 0 is fully open, 1 is fully closed. This is to conform to the DROID convention
            # TODO: maybe change to different variables, one for gripper position and 1 to show absolute width
            gripper_pos = self.gripper_interface.get_gripper_act()
        elif self.gripper_type == "none":
            # Keep the existing observation schema stable. Metadata marks this
            # placeholder as invalid when no physical gripper is configured.
            gripper_pos = 0.0

        return np.array(gripper_pos)

    # def get_robot_state(self):

    def step(self, action: np.ndarray) -> tuple:
        """
        Step in the environment with an action

        Args:
            Action (np.ndarray): The action to take in the environment.
        """
        # import torch

        # self.robot.update_desired_joint_positions(torch.tensor(joint_state[:-1]))
        # self.gripper.goto(width=(MAX_OPEN * (1 - joint_state[-1])), speed=1, force=1)

        if self.controller_type == "JOINT_IMPEDANCE":
            # assert self.controller_type == "JOINT_IMPEDANCE", self.controller_type

            last_q = np.array(self.robot_interface.last_q)
            joint_traj = joint_interpolation_traj(start_q=last_q, end_q=action[:-1])

            print("command joint state:", action)
            # while True:
            #     if np.max(np.abs(np.array(self.robot_interface._state_buffer[-1].q) - np.array(joint_state[:-1]))) < 8e-3:
            #         break
            #     self.robot_interface.control(
            #         controller_type=self.reset_controller_type,
            #         action=list(joint_state),
            #         controller_cfg=self.reset_controller_cfg,
            #     )
            # for joint in joint_traj:
            #     action = joint.tolist() + [joint_state[-1]]
            #     self.robot_interface.control(
            #         controller_type=self.controller_type,
            #         action=action,
            #         controller_cfg=self.controller_cfg
            #     )
            if self.gripper_type == "none":
                control_action = np.asarray(action, dtype=float).copy()
                control_action[-1] = -1.0
                self._send_control(
                    self.controller_type,
                    control_action,
                    self.controller_cfg,
                )
                return (control_action,)
            if action[-1] < 0.01:  # ~0
                action = np.array(list(action[:-1]) + [-1.0])
            else:
                action = np.array(list(action[:-1]) + [0.0])
            self._send_control(
                self.controller_type,
                action,
                self.controller_cfg,
            )
            return (action,)
        elif self.controller_type == "OSC_POSE":
            ### The teleop action will always be an absolute action
            current_pose = self.robot_interface.last_eef_pose
            current_pos = current_pose[:3, 3]
            current_rot = current_pose[:3, :3]
            current_quat = transform_utils.mat2quat(current_rot)

            # Assume action is always an absolute pose
            target_pos = action[0:3]
            target_quat = np.array(action[3:-1])
            gripper_act = -1.0 if not self.has_gripper else action[-1]

            quat_diff = transform_utils.quat_distance(target_quat, current_quat)
            axis_angle_diff = self._quat_to_shortest_axis_angle(quat_diff).tolist()
            action_pos = ((np.array(target_pos) - np.array(current_pos)) * 10).tolist()

            delta_action = action_pos + axis_angle_diff + [gripper_act]

            if self.delta_control:
                action = delta_action

            else:
                # If we use absolute control, we just need to change the rotation action from quat to axis angle
                target_pos = action[0:3]
                target_quat = np.array(action[3:-1])
                target_axis_angle = self._quat_to_shortest_axis_angle(
                    target_quat
                ).tolist()
                action = np.concatenate(
                    (
                        np.asarray(target_pos, dtype=float),
                        np.asarray(target_axis_angle, dtype=float),
                        np.asarray([gripper_act], dtype=float),
                    )
                )

            # Call interface to command robot
            if self.gripper_type == "franka":
                control_action = np.asarray(action, dtype=float).copy()
                control_action[-1] = self._normalized_gripper_to_franka_action(
                    gripper_act
                )
                self._send_control(
                    self.controller_type,
                    control_action,
                    self.controller_cfg,
                )
            elif self.gripper_type == "robotiq":
                self._send_control(
                    self.controller_type,
                    action,
                    self.controller_cfg,
                )
                robotiq_grasp_act = 2 * gripper_act + 1  # [-1,1]
                self.gripper_interface.grasp(robotiq_grasp_act)
            elif self.gripper_type == "none":
                # Deoxys's OSC API requires a seventh scalar, even when its
                # has_gripper flag is false. It remains an unused placeholder:
                # FrankaInterface will not issue a physical gripper command.
                self._send_control(
                    self.controller_type,
                    np.asarray(action, dtype=float),
                    self.controller_cfg,
                )
            else:
                raise NotImplementedError

            return (delta_action, action)

        print("DONE COMMAND")

    def command_joint_state(self, joint_state: np.ndarray) -> None:
        """
        This robot will not implement this method
        Args:
            joint_state:

        Returns:

        """
        pass

    def get_observations(self) -> Dict[str, np.ndarray]:
        joint_state = self.get_joint_state()

        current_pose = self.robot_interface.last_eef_pose
        current_pos = current_pose[:3, 3:]
        current_rot = current_pose[:3, :3]

        eef_pos = np.squeeze(np.array(current_pos))
        eef_quat = np.squeeze(np.array(transform_utils.mat2quat(current_rot))[:, None])

        eef_angle = transform_utils.quat2axisangle(np.copy(eef_quat))
        gripper_pos = self.get_gripper_state()
        return {
            "joint_positions": joint_state["joint_positions"],
            "joint_velocities": joint_state["joint_velocities"],  # unused?
            "eef_pos": eef_pos,
            "eef_quat": eef_quat,
            "eef_axis_angle": eef_angle,
            "eef_pose": np.array(eef_pos.tolist() + eef_quat.tolist()),
            "gripper_position": gripper_pos,
        }

    def close(self) -> None:
        """Stop Deoxys state handling and release the optional gripper port."""
        if self._closed:
            return
        self._closed = True
        errors = []

        close_robot = getattr(self.robot_interface, "close", None)
        if callable(close_robot):
            try:
                close_robot()
            except BaseException as exc:
                errors.append(exc)

        if self.gripper_interface is not None:
            shutdown_gripper = getattr(self.gripper_interface, "shutdown", None)
            if callable(shutdown_gripper):
                try:
                    shutdown_gripper()
                except BaseException as exc:
                    errors.append(exc)

        if errors:
            raise RuntimeError(
                f"Failed to close {len(errors)} PandaRobot resource(s)"
            ) from errors[0]


def main():
    robot = PandaRobot("OSC_POSE", gripper_type="robotiq")
    while True:
        current_joints = robot.get_joint_state()
        # robot.reset()
        # robot.gripper_interface.grasp(1)
        # print(f"Current joints are : {current_joints}")
        obs = robot.get_observations()
        print(obs)
        # time.sleep(3)
        # robot.gripper_interface.grasp(-1)
        #
        # time.sleep(1)
        time.sleep(0.1)


if __name__ == "__main__":
    main()
