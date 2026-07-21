"""
Oculus Quest controller tracking developed at GTRI
"""

import time
from enum import Enum
import ctypes
import threading

import numpy as np
import quaternion
from scipy.spatial.transform import Rotation

from oculus_reader import OculusReader
from deoxys.utils import YamlConfig, transform_utils


class GraspCommand():
    def __init__(self, thumbstick_val=None):
        self.grasp = False
        self.grasp_rPR = 0  # these are default vals i.e. open by default
        self.grasp_rSP = 255  # max speed by default
        if thumbstick_val is not None:
            self.update_grasp_command(thumbstick_val)

    def update_grasp_command(self, thumbstick_val):
        if thumbstick_val is not None:
            self.grasp = False
            if (thumbstick_val["y"] > 0.1 or thumbstick_val["y"] < -0.1):
                rPR = (int)(thumbstick_val["y"] * 255 / 2 + 255 / 2)
                if rPR > 255:
                    rPR = 255
                elif rPR < 0:
                    rPR = 0
                self.grasp_rPR = rPR
                self.grasp = True
            if (thumbstick_val["x"] > 0.2 or thumbstick_val["x"] < -0.2):
                rSP = (int)(thumbstick_val["x"] * 255 / 2 + 255 / 2)
                if rSP > 255:
                    rSP = 255
                elif rSP < 0:
                    rSP = 0
                self.grasp_rSP = rSP
                self.grasp = True
            # TODO: maybe move the scaling of the gripper command into a config
            self.grasp_rSP /= 255  # we divide by 255 to get a value between 0 and 1, since this will be the output of the NN
            self.grasp_rPR /= 255
        else:
            self.grasp = False

    def get_json_grasp_command(self):
        # TODO Create actual to_JSON method for class
        grasp_command = {'grasp': self.grasp, "grasp_rPR": self.grasp_rPR}
        return grasp_command


class Quest_Agent():
    OCULUS_INPUT_TIMEOUT_S = 0.5
    OCULUS_DEBUG_INTERVAL_S = 0.5
    MAX_TELEOP_GAIN = 2.0
    DEFAULT_GRIPPER_CLOSE_PERCENTAGE = 0.33
    CONTROLLER_NAMES = {
        "left": "LeftController",
        "right": "RightController",
    }
    CONTROLLER_POSE_KEYS = {"left": "l", "right": "r"}
    CONTROLLER_BUTTON_KEYS = {
        "left": (
            "X", "Y", "LTr", "LG", "LJ", "leftTrig", "leftGrip", "leftJS"
        ),
        "right": (
            "A", "B", "RTr", "RG", "RJ", "rightTrig", "rightGrip", "rightJS"
        ),
    }
    # Class defaults preserve behavior for lightweight tests that construct an
    # instance with __new__ rather than calling __init__.
    controller_side = "right"
    controller_name = "RightController"
    # OculusReader reports poses in headset coordinates: +X headset-right,
    # +Y up, and -Z headset-forward. With a neck-mounted headset facing the
    # same direction as the operator/controllers, map those axes to Panda -Y,
    # +Z, and +X respectively.
    RAIL_HEADSET_TO_PANDA = np.array(
        [
            [0.0, 0.0, -1.0],
            [-1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
        ]
    )

    def __init__(
        self,
        robot_interface=None,
        debug=False,
        translation_gain=1.0,
        orientation_gain=1.0,
        headset_yaw_degrees=0.0,
        gripper_close_percentage=DEFAULT_GRIPPER_CLOSE_PERCENTAGE,
        controller_side="right",
    ):
        # TODO maybe find a way to not need the robot interface passed into client

        self.robot_interface = robot_interface

        self.controller_side = str(controller_side).strip().lower()
        if self.controller_side not in self.CONTROLLER_NAMES:
            raise ValueError("controller_side must be 'left' or 'right'")
        self.controller_name = self.CONTROLLER_NAMES[self.controller_side]

        self.debug = debug
        self.translation_gain = float(translation_gain)
        if (
            not np.isfinite(self.translation_gain)
            or not 0.0 <= self.translation_gain <= self.MAX_TELEOP_GAIN
        ):
            raise ValueError(
                f"translation_gain must be finite and in [0, {self.MAX_TELEOP_GAIN}]"
            )
        self.orientation_gain = float(orientation_gain)
        if (
            not np.isfinite(self.orientation_gain)
            or not 0.0 <= self.orientation_gain <= self.MAX_TELEOP_GAIN
        ):
            raise ValueError(
                f"orientation_gain must be finite and in [0, {self.MAX_TELEOP_GAIN}]"
            )
        self.headset_yaw_degrees = float(headset_yaw_degrees)
        if not np.isfinite(self.headset_yaw_degrees):
            raise ValueError("headset_yaw_degrees must be finite")
        self.gripper_close_percentage = float(gripper_close_percentage)
        if (
            not np.isfinite(self.gripper_close_percentage)
            or not 0.0 <= self.gripper_close_percentage <= 1.0
        ):
            raise ValueError(
                "gripper_close_percentage must be finite and in [0, 1]"
            )

        self.oculus_reader = OculusReader()
        # The legacy GTRI API already returned remapped controller coordinates.
        # The RAIL matrix API returns raw Oculus head coordinates and needs the
        # explicit basis conversion above.
        uses_rail_matrix_api = not callable(
            getattr(self.oculus_reader, "get_controller_inputs", None)
        )
        headset_to_panda = (
            self._rail_headset_to_panda(self.headset_yaw_degrees)
            if uses_rail_matrix_api
            else np.eye(3)
        )
        self.controller_offset = quaternion.from_rotation_matrix(
            headset_to_panda
        )
        self.orientation_axes_to_robot = quaternion.from_rotation_matrix(
            headset_to_panda
        )
        self.controller_offset_reset = False # whether we should reset the transform

        self._last_oculus_pose_data = None
        self._last_oculus_button_data = None
        self._last_oculus_frame_time = None
        self._last_oculus_debug_time = 0.0

        if self.debug:
            print(
                f"[Quest debug] controls: {self.controller_side} side "
                "grip=engage/start demo; "
                f"{self.controller_side} index trigger=binary gripper "
                f"(released=-1.0, pressed={self.gripper_close_percentage:.2f}); "
                f"{self.controller_side} joystick click="
                f"pose re-anchor; orientation=base-frame at "
                f"{self.orientation_gain:.2f} gain; translation="
                f"{self.translation_gain:.2f} gain; headset yaw correction="
                f"{self.headset_yaw_degrees:.1f} deg.",
                flush=True,
            )

        # The side grip is the pose-control/demo clutch. The index trigger is
        # a binary open/close command.
        self.grip_pressed = False
        self.trigger_pressed = False

        self.pos_delta = [0, 0, 0]
        self.last_pos = None

        # TODO these variables below can perhaps be made local variables and not class variables
        self.initialize_pose = True

        self.grasp_command = GraspCommand()

        ### Variables needed by Roboteleop:
        # state variable used to support user-commanded reset of the server
        self.reset_state = 0

        # task completion acknowledgment, we will toggle this
        self.task_completion_ack = 0
        self.task_timeout_ack = 0

        self.engaged = False

        # Locks to ensure safe access
        self.controller_state_lock = threading.Lock()

        self.trackpad_val = None

        # We have a variable to track when the reset button was last pressed to prevent multiple reads of the same click
        # TODO figure out how to track the reset state in a better way
        self.reset_time = time.time()
        self.reset_threshold = 2.0

        # set initial poses
        self.controller_init_pos = np.zeros(3)
        self.controller_init_rot = np.quaternion(1, 0, 0, 0)
        self.controller_curr_pos = np.zeros(3)
        self.controller_curr_rot = np.quaternion(1, 0, 0, 0)
        self.ee_init_pos = np.zeros(3)
        self.ee_init_rot = np.quaternion(1, 0, 0, 0)
        # self.get_ee_transform_from_tf()

        self.target_ori = quaternion.as_float_array(self.ee_init_rot)
        self.target_pos = self.ee_init_pos
        # This is the cartesian pose the robot EE needs to go to (in the robot base frame)
        self.target_pose = (self.target_pos.tolist(),
                            self.target_ori.tolist())


        # Init some variables
        self.robot_origin = None
        self.vr_origin = None
        self.vr_state = None
        self.prev_controller_state = None

        if self.robot_interface is not None:
            self.set_robot_transform()

    @classmethod
    def _rail_headset_to_panda(cls, headset_yaw_degrees):
        """Build the headset-to-Panda basis for a fixed headset yaw offset.

        ``headset_yaw_degrees`` rotates raw headset coordinates around headset
        +Y before applying the aligned neck-mounted mapping. Use 180 degrees
        for the previous tabletop layout where the headset faced the operator.
        """
        headset_yaw_degrees = float(headset_yaw_degrees)
        if not np.isfinite(headset_yaw_degrees):
            raise ValueError("headset_yaw_degrees must be finite")
        yaw_correction = Rotation.from_euler(
            "y", headset_yaw_degrees, degrees=True
        ).as_matrix()
        return cls.RAIL_HEADSET_TO_PANDA @ yaw_correction

    @staticmethod
    def _input_active(value):
        """Convert digital or single-axis Oculus inputs to a boolean."""
        if isinstance(value, (tuple, list, np.ndarray)):
            return len(value) > 0 and float(value[0]) > 0.5
        return bool(value)

    @staticmethod
    def _input_value(value):
        """Convert an Oculus analog input to a clamped scalar in [0, 1]."""
        if isinstance(value, (tuple, list, np.ndarray)):
            if len(value) == 0:
                return 0.0
            value = value[0]
        value = float(value)
        if not np.isfinite(value):
            return 0.0
        return float(np.clip(value, 0.0, 1.0))

    @staticmethod
    def _trigger_to_gripper_action(
        trigger_pressed,
        gripper_close_percentage=DEFAULT_GRIPPER_CLOSE_PERCENTAGE,
    ):
        """Map the digital index trigger to open or configured close."""
        close_percentage = float(gripper_close_percentage)
        if (
            not np.isfinite(close_percentage)
            or not 0.0 <= close_percentage <= 1.0
        ):
            raise ValueError(
                "gripper_close_percentage must be finite and in [0, 1]"
            )
        return close_percentage if bool(trigger_pressed) else -1.0

    @staticmethod
    def _retarget_pose(
        controller_init_pos,
        controller_init_rot,
        controller_curr_pos,
        controller_curr_rot,
        ee_init_pos,
        ee_init_rot,
        position_axes_to_robot,
        orientation_axes_to_robot,
        translation_gain=1.0,
        orientation_gain=1.0,
    ):
        """Map clutch-relative controller motion onto the Panda end effector.

        This preserves the working behavior from commit ec1e106: translation
        and spatial rotation deltas stay in the headset frame, are transformed
        by one headset-to-Panda basis, and are applied in the Panda base frame.
        """
        controller_init_pos = np.asarray(controller_init_pos, dtype=float)
        controller_curr_pos = np.asarray(controller_curr_pos, dtype=float)
        controller_init_rot = np.asarray(controller_init_rot, dtype=float)
        controller_curr_rot = np.asarray(controller_curr_rot, dtype=float)
        ee_init_pos = np.asarray(ee_init_pos, dtype=float)
        ee_init_rot = np.asarray(ee_init_rot, dtype=float)
        position_axes_to_robot = np.asarray(position_axes_to_robot, dtype=float)
        orientation_axes_to_robot = np.asarray(
            orientation_axes_to_robot, dtype=float
        )

        controller_delta_pos = controller_curr_pos - controller_init_pos
        controller_delta_rot = controller_curr_rot @ controller_init_rot.T

        robot_delta_rot = (
            orientation_axes_to_robot
            @ controller_delta_rot
            @ orientation_axes_to_robot.T
        )
        if orientation_gain != 1.0:
            rotvec = Rotation.from_matrix(robot_delta_rot).as_rotvec()
            robot_delta_rot = Rotation.from_rotvec(
                rotvec * orientation_gain
            ).as_matrix()

        target_pos = ee_init_pos + translation_gain * (
            position_axes_to_robot @ controller_delta_pos
        )
        target_rot = robot_delta_rot @ ee_init_rot
        return target_pos, target_rot, controller_delta_pos

    @staticmethod
    def _is_valid_pose_matrix(pose):
        """Reject untracked Oculus placeholder poses before quaternion conversion."""
        try:
            pose = np.asarray(pose, dtype=float)
        except (TypeError, ValueError):
            return False
        if pose.shape != (4, 4) or not np.all(np.isfinite(pose)):
            return False
        if not np.allclose(pose[3], [0.0, 0.0, 0.0, 1.0], atol=1e-3):
            return False

        rotation = pose[:3, :3]
        return bool(
            np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-3)
            and np.isclose(np.linalg.det(rotation), 1.0, atol=1e-3)
        )

    def _debug_oculus_inputs(
        self, pose_data=None, button_data=None, controllers=None, stale=False
    ):
        if not getattr(self, "debug", False):
            return

        now = time.monotonic()
        if now - self._last_oculus_debug_time < self.OCULUS_DEBUG_INTERVAL_S:
            return
        self._last_oculus_debug_time = now

        side = getattr(self, "controller_side", "right")
        controller_name = self.CONTROLLER_NAMES[side]
        pose_key = self.CONTROLLER_POSE_KEYS[side]
        button_keys = set(self.CONTROLLER_BUTTON_KEYS[side])
        pose_keys = sorted(pose_data) if isinstance(pose_data, dict) else None
        raw_selected = None
        if isinstance(button_data, dict):
            raw_selected = {
                key: button_data.get(key, "<missing>")
                for key in self.CONTROLLER_BUTTON_KEYS[side]
            }

        mapped_selected = None
        if isinstance(controllers, dict) and controller_name in controllers:
            selected_controller = controllers[controller_name]
            mapped_selected = {
                key: selected_controller.get(key)
                for key in (
                    "AxisClicked",
                    "Trigger",
                    "TriggerValue",
                    "Grip",
                    "GripValue",
                    "PrimaryButton",
                    "SecondaryButton",
                )
            }

        if stale:
            status = "STALE_CONTROLLER_DATA"
        elif isinstance(pose_data, dict) and isinstance(button_data, dict):
            if not pose_data and not button_data:
                status = (
                    "NO_CONTROLLER_DATA (wake/check tracking for "
                    f"{side} controller)"
                )
            elif (
                button_keys.intersection(button_data)
                and pose_key not in pose_data
            ):
                status = (
                    f"{side.upper()}_POSE_MISSING "
                    f"({side} buttons arrived without a pose)"
                )
            elif pose_key in pose_data and not self._is_valid_pose_matrix(
                pose_data[pose_key]
            ):
                status = (
                    f"{side.upper()}_POSE_INVALID "
                    f"(waiting for {side}-controller tracking)"
                )
            else:
                status = "fresh"
        else:
            status = "fresh"
        print(
            f"[Quest debug] {status} poses={pose_keys} "
            f"raw_{side}={raw_selected} mapped_{side}={mapped_selected}",
            flush=True,
        )

    def _get_controller_inputs(self):
        """Read either the GTRI or rail/jborbik OculusReader API."""
        get_controller_inputs = getattr(
            self.oculus_reader, "get_controller_inputs", None
        )
        if callable(get_controller_inputs):
            controllers = get_controller_inputs()
            self._debug_oculus_inputs(controllers=controllers)
            return controllers

        get_transforms = getattr(
            self.oculus_reader, "get_transformations_and_buttons", None
        )
        if not callable(get_transforms):
            raise AttributeError(
                "Unsupported OculusReader: expected get_controller_inputs() or "
                "get_transformations_and_buttons()."
            )

        pose_data, button_data = get_transforms()
        if not isinstance(pose_data, dict) or not isinstance(button_data, dict):
            return {}

        now = time.monotonic()
        if (
            pose_data is not getattr(self, "_last_oculus_pose_data", None)
            or button_data is not getattr(self, "_last_oculus_button_data", None)
        ):
            self._last_oculus_pose_data = pose_data
            self._last_oculus_button_data = button_data
            self._last_oculus_frame_time = now
        elif (
            self._last_oculus_frame_time is None
            or now - self._last_oculus_frame_time > self.OCULUS_INPUT_TIMEOUT_S
        ):
            self._debug_oculus_inputs(
                pose_data=pose_data, button_data=button_data, stale=True
            )
            return {}

        controllers = {}
        mappings = (
            (
                "r",
                "RightController",
                "RTr",
                "rightTrig",
                "RG",
                "rightGrip",
                "A",
                "B",
                "RJ",
                ("A", "B", "RTr", "RG", "rightTrig", "rightGrip", "rightJS"),
            ),
            (
                "l",
                "LeftController",
                "LTr",
                "leftTrig",
                "LG",
                "leftGrip",
                "X",
                "Y",
                "LJ",
                ("X", "Y", "LTr", "LG", "leftTrig", "leftGrip", "leftJS"),
            ),
        )

        for (
            pose_key,
            controller_name,
            trigger_key,
            analog_trigger_key,
            grip_key,
            analog_grip_key,
            primary_key,
            secondary_key,
            axis_clicked_key,
            availability_keys,
        ) in mappings:
            # Require side-specific inputs. Some APK versions still emit a
            # placeholder pose for an untracked hand, which is rejected below.
            if pose_key not in pose_data or not any(
                key in button_data for key in availability_keys
            ):
                continue

            raw_pose = pose_data[pose_key]
            if not self._is_valid_pose_matrix(raw_pose):
                continue
            pose = np.asarray(raw_pose, dtype=float)

            try:
                quat_xyzw = Rotation.from_matrix(pose[:3, :3]).as_quat()
            except ValueError:
                # Stay fail-safe if SciPy applies stricter validation than the
                # checks above in a future release.
                continue
            trigger_value = self._input_value(
                button_data.get(
                    analog_trigger_key,
                    button_data.get(trigger_key, False),
                )
            )
            grip_value = self._input_value(
                button_data.get(
                    analog_grip_key,
                    button_data.get(grip_key, False),
                )
            )
            controllers[controller_name] = {
                "IsTracked": 1,
                "Trigger": self._input_active(button_data.get(trigger_key, False))
                or trigger_value > 0.5,
                "TriggerValue": trigger_value,
                "Grip": self._input_active(button_data.get(grip_key, False))
                or grip_value > 0.5,
                "GripValue": grip_value,
                "PrimaryButton": self._input_active(
                    button_data.get(primary_key, False)
                ),
                "SecondaryButton": self._input_active(
                    button_data.get(secondary_key, False)
                ),
                "AxisClicked": self._input_active(
                    button_data.get(axis_clicked_key, False)
                ),
                "Position": {
                    "x": float(pose[0, 3]),
                    "y": float(pose[1, 3]),
                    "z": float(pose[2, 3]),
                },
                "Rotation": {
                    "x": float(quat_xyzw[0]),
                    "y": float(quat_xyzw[1]),
                    "z": float(quat_xyzw[2]),
                    "w": float(quat_xyzw[3]),
                },
            }

        self._debug_oculus_inputs(
            pose_data=pose_data,
            button_data=button_data,
            controllers=controllers,
        )
        return controllers

    def get_dummy_controller_state(self):
        with self.controller_state_lock:
            controllers = self._get_controller_inputs()

            while self.controller_name not in controllers:
                # Require a fresh selected-controller frame before re-engaging.
                self.grip_pressed = False
                self.trigger_pressed = False
                self.controller_offset_reset = False
                self.engaged = False
                self.initialize_pose = True
                time.sleep(0.001)
                controllers = self._get_controller_inputs()
        return controllers

    def get_controller_state(self):
        with self.controller_state_lock:
            controllers = self._get_controller_inputs()

            if self.controller_name not in controllers:
                # A disconnect or stale frame must release the teleop clutch.
                self.grip_pressed = False
                self.trigger_pressed = False
                self.controller_offset_reset = False
                self.engaged = False
                self.initialize_pose = True
                time.sleep(0.001)
                # Return so the teleop UI and other sensor streams remain
                # responsive while the selected controller is unavailable.
                return None

            for controller in controllers:
                if controller != self.controller_name:
                    continue
                controller_state = controllers[controller]
                if controller_state["IsTracked"] == 1:
                    # The side grip is the pose-control/demo clutch.
                    grip_pressed = self._input_active(
                        controller_state.get("Grip", False)
                    )
                    if grip_pressed:
                        if not self.grip_pressed:
                            self.initialize_pose = True
                        self.grip_pressed = True
                    else:
                        self.grip_pressed = False
                        self.pos_delta = [0, 0, 0]

                    # Ignore trigger travel: it is a binary gripper command.
                    self.trigger_pressed = self._input_active(
                        controller_state.get("Trigger", False)
                    )

                    # Primary button (A on right, X on left) saves the demo.
                    if controller_state["PrimaryButton"]:
                        save_demo = True
                    else:
                        save_demo = False

                    # Secondary button (B on right, Y on left) deletes the demo.
                    if controller_state["SecondaryButton"]:
                        delete_demo = True
                    else:
                        delete_demo = False

                    if save_demo and delete_demo:
                        # If both save and delete buttons are pressed, choose to save
                        delete_demo = False

                    # Re-anchor controller and robot poses without changing the
                    # fixed headset-to-Panda mapping for this physical layout.
                    axis_clicked = controller_state["AxisClicked"]
                    if axis_clicked and not self.controller_offset_reset:
                        print(
                            f"{self.controller_side.capitalize()} joystick "
                            "clicked: re-anchor controller pose"
                        )
                        print(
                            "Headset-to-Panda transform:\n"
                            f"{quaternion.as_rotation_matrix(self.controller_offset)}"
                        )
                        print(
                            "Headset yaw correction: "
                            f"{self.headset_yaw_degrees:.1f} deg"
                        )
                        print(
                            "Orientation mode: headset/base-frame, "
                            f"gain={self.orientation_gain:.2f}; translation "
                            f"gain={self.translation_gain:.2f}"
                        )
                        self.initialize_pose = True
                    self.controller_offset_reset = axis_clicked

                    if self.grip_pressed: # Teleop only works if the side grip is pressed
                        pos = controller_state["Position"]
                        ori = controller_state["Rotation"]

                        if self.initialize_pose:

                            self.controller_init_pos = np.array([pos["x"], pos["y"], pos["z"]])

                            self.controller_init_rot = np.quaternion(
                                ori["w"], ori["x"], ori["y"], ori["z"]
                            )

                            self.set_robot_transform()

                            if self.debug:
                                print("initialized pose")
                            self.initialize_pose = False

                        controller_curr_pos = np.array([pos["x"], pos["y"], pos["z"]])

                        self.controller_curr_rot = np.quaternion(
                            ori["w"], ori["x"], ori["y"], ori["z"]
                        )

                        target_pos, target_rot, _ = self._retarget_pose(
                            controller_init_pos=self.controller_init_pos,
                            controller_init_rot=quaternion.as_rotation_matrix(
                                self.controller_init_rot
                            ),
                            controller_curr_pos=controller_curr_pos,
                            controller_curr_rot=quaternion.as_rotation_matrix(
                                self.controller_curr_rot
                            ),
                            ee_init_pos=self.ee_init_pos,
                            ee_init_rot=quaternion.as_rotation_matrix(
                                self.ee_init_rot
                            ),
                            position_axes_to_robot=quaternion.as_rotation_matrix(
                                self.controller_offset
                            ),
                            orientation_axes_to_robot=quaternion.as_rotation_matrix(
                                self.orientation_axes_to_robot
                            ),
                            translation_gain=self.translation_gain,
                            orientation_gain=self.orientation_gain,
                        )
                        target_ori = (
                            Rotation.from_matrix(target_rot).as_quat().tolist()
                        )

                        target_pose = target_pos.tolist() + target_ori
                        # Retain the historical raw displacement diagnostic.
                        dpos = controller_curr_pos - self.controller_init_pos

                        gripper_act = [
                            self._trigger_to_gripper_action(
                                self.trigger_pressed,
                                self.gripper_close_percentage,
                            )
                        ]

                        self.engaged = True
                        controller_state = dict(target_pose=target_pose, target_pos=target_pos,
                                                 target_ori=target_ori, dpos=dpos, gripper_act=gripper_act,
                                                engaged = self.engaged, save_demo=save_demo, delete_demo=delete_demo)
                        self.prev_controller_state = controller_state
                        return controller_state
                    else:
                        self.engaged = False
                        self.prev_controller_state['gripper_act'] = [
                            self._trigger_to_gripper_action(
                                self.trigger_pressed,
                                self.gripper_close_percentage,
                            )
                        ]
                        self.prev_controller_state['engaged'] = self.engaged
                        self.prev_controller_state['save_demo'] = save_demo
                        self.prev_controller_state['delete_demo'] = delete_demo
                        return self.prev_controller_state


    def set_robot_transform(self):
        current_pose = self.robot_interface.last_eef_pose
        current_pos = current_pose[:3, 3]
        current_rot = current_pose[:3, :3]
        current_quat = transform_utils.mat2quat(current_rot)

        self.ee_init_pos = np.array([current_pos[0], current_pos[1], current_pos[2]])
        self.ee_init_rot = np.quaternion(current_quat[3], current_quat[0], current_quat[1], current_quat[2])

        if self.prev_controller_state is None:
            target_pose = current_pos.tolist() + current_quat.tolist()
            self.prev_controller_state = dict(target_pose=target_pose, target_pos=current_pos.tolist(),
                                    target_ori=current_quat.tolist(), dpos=[0,0,0], gripper_act=[-1])


    def reset_internal_state(self):
        self.trackpad_val = None

        self.grip_pressed = False
        self.trigger_pressed = False
        self.initialize_pose = True
        self.controller_offset_reset = False

        self.prev_controller_state = None
        self.set_robot_transform()
        self.engaged = False

    def close(self):
        stop = getattr(self.oculus_reader, "stop", None)
        if callable(stop):
            stop()



if __name__ == "__main__":
    quest_controller = Quest_Agent(debug=True)
    while True:
        state = quest_controller.get_dummy_controller_state()
        print(state)
        time.sleep(0.05)
