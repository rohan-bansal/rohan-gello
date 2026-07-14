import time
from typing import Any, Dict, Optional

import numpy as np

from gello.cameras.camera import CameraDriver
from gello.robots.robot import Robot

# TODO Cleanup this class
class Rate:
    def __init__(self, rate: float):
        self.last = time.time()
        self.rate = rate

    def sleep(self) -> None:
        while self.last + 1.0 / self.rate > time.time():
            time.sleep(0.0001)
        self.last = time.time()


class RobotEnv:
    def __init__(
        self,
        robot: Robot,
        control_rate_hz: float = 100.0,
        camera_dict: Optional[Dict[str, CameraDriver]] = None,
        save_depth_obs=False,
        tactile_reader: Optional[Any] = None,
    ) -> None:
        self._robot = robot
        self._rate = Rate(control_rate_hz)
        self._camera_dict = {} if camera_dict is None else camera_dict
        self._save_depth_obs = save_depth_obs
        self._tactile_reader = tactile_reader

    def robot(self) -> Robot:
        """Get the robot object.

        Returns:
            robot: the robot object.
        """
        return self._robot

    def __len__(self):
        return 0

    def step(self, action: np.ndarray) -> Dict[str, Any]:
        """Step the environment forward.

        Args:
            joints: joint angles command to step the environment with.

        Returns:
            obs: observation from the environment.
        """
        assert len(action) == (
            self._robot.num_dofs()
        ), f"input:{len(action)}, robot:{self._robot.num_dofs()}"
        assert self._robot.num_dofs() == len(action)
        action = self._robot.step(action)
        self._rate.sleep()
        return self.get_obs(), action

    def get_obs(self) -> Dict[str, Any]:
        """Get observation from the environment.

        Returns:
            obs: observation from the environment.
        """
        observation_start_wall_time_ns = time.time_ns()
        observation_start_monotonic_time_ns = time.monotonic_ns()
        observations = {}
        for name, camera in self._camera_dict.items():
            if camera.type == "RealSense":
                data = camera.read()
                observations[f"{name}_rgb"] = data["rgb"]
                observations[f"{name}_image"] = data["rgb"]
                if self._save_depth_obs:
                    observations[f"{name}_depth"] = data["depth"]
                for field in (
                    "infrared_left",
                    "infrared_right",
                    "read_wall_time_ns",
                    "read_monotonic_time_ns",
                    "rgb_timestamp_ms",
                    "rgb_frame_number",
                    "rgb_timestamp_domain",
                    "depth_timestamp_ms",
                    "depth_frame_number",
                    "depth_timestamp_domain",
                    "infrared_left_timestamp_ms",
                    "infrared_left_frame_number",
                    "infrared_left_timestamp_domain",
                    "infrared_right_timestamp_ms",
                    "infrared_right_frame_number",
                    "infrared_right_timestamp_domain",
                ):
                    if field in data:
                        observations[f"{name}_{field}"] = data[field]

            elif camera.type == "Zed":
                data = camera.read()
                observations[f"{name}_rgb_left"] = data["left_image"]
                # Arbitrarily pick left stereo cam image as the "image" obs for the camera
                observations[f"{name}_image"] = data["left_image"]
                observations[f"{name}_rgb_right"] = data["right_image"]
                if self._save_depth_obs:
                    observations[f"{name}_depth_left"] = data["left_depth"]
                    observations[f"{name}_depth_right"] = data["right_depth"]

            elif camera.type == "Kinect":
                data = camera.read()
                observations[f"{name}_image"] = data['rgb']
                if self._save_depth_obs:
                    observations[f"{name}_depth"] = data["depth"]
            else:
                raise Exception("Incorrect camera type set. Check camera!")

        if self._tactile_reader is not None:
            observations["tactile"] = self._tactile_reader.read()

        robot_read_start_wall_time_ns = time.time_ns()
        robot_read_start_monotonic_time_ns = time.monotonic_ns()
        robot_obs = self._robot.get_observations()
        robot_read_end_wall_time_ns = time.time_ns()
        robot_read_end_monotonic_time_ns = time.monotonic_ns()
        assert "joint_positions" in robot_obs
        # assert "joint_velocities" in robot_obs
        # assert "ee_pos_quat" in robot_obs
        observations["joint_positions"] = np.array(
            robot_obs["joint_positions"], copy=True
        )
        if "joint_velocities" in robot_obs:
            observations["joint_velocities"] = np.array(
                robot_obs["joint_velocities"], copy=True
            )
        observations["eef_pos"] = np.array(robot_obs["eef_pos"], copy=True)
        observations["eef_quat"] = np.array(robot_obs["eef_quat"], copy=True)
        observations["eef_axis_angle"] = np.array(
            robot_obs["eef_axis_angle"], copy=True
        )
        observations["eef_pose"] = np.array(robot_obs["eef_pose"], copy=True)
        # observations["ee_pos_quat"] = robot_obs["ee_pos_quat"]
        observations["gripper_position"] = np.array(
            robot_obs["gripper_position"], copy=True
        )

        observations["observation_timing"] = {
            "observation_start_wall_time_ns": observation_start_wall_time_ns,
            "observation_start_monotonic_time_ns": (
                observation_start_monotonic_time_ns
            ),
            "observation_end_wall_time_ns": time.time_ns(),
            "observation_end_monotonic_time_ns": time.monotonic_ns(),
            "robot_read_start_wall_time_ns": robot_read_start_wall_time_ns,
            "robot_read_start_monotonic_time_ns": (
                robot_read_start_monotonic_time_ns
            ),
            "robot_read_end_wall_time_ns": robot_read_end_wall_time_ns,
            "robot_read_end_monotonic_time_ns": robot_read_end_monotonic_time_ns,
        }

        # TODO Hardcoded asserts, change to based on camera dict
        # assert "shoulderview_left_image" in observations, "LEFT ZED CAMERA NOT STREAMING, RECONNECT!"
        # assert "shoulderview_right_image" in observations, "RIGHT ZED CAMERA NOT STREAMING, RECONNECT!"
        # assert "wrist_image" in observations, "WRIST CAMERA NOT STREAMING, RECONNECT!"
        # assert "left_image" in observations, "LEFT REALSENSE CAMERA NOT STREAMING, RECONNECT!"
        # assert "right_image" in observations, "RIGHT REALSENSE CAMERA NOT STREAMING, RECONNECT!"

        # TODO setting shoulderview_right as the agentview for the Campose experiments, remove later

        # observations['selected_agentview_image'] = deepcopy(observations['shoulderview_right_image'])
        return observations

    def camera_calibrations(self) -> Dict[str, Any]:
        return {
            name: camera.calibration
            for name, camera in self._camera_dict.items()
            if hasattr(camera, "calibration")
        }

    def tactile_metadata(self) -> Dict[str, Any]:
        if self._tactile_reader is None:
            return {}
        return self._tactile_reader.metadata

    def close(self):
        errors = []
        for camera in self._camera_dict.values():
            try:
                camera.close()
            except BaseException as exc:
                errors.append(exc)
        if self._tactile_reader is not None:
            try:
                self._tactile_reader.close()
            except BaseException as exc:
                errors.append(exc)
        if errors:
            raise RuntimeError(
                f"Failed to close {len(errors)} RobotEnv resource(s)"
            ) from errors[0]


def main() -> None:
    pass


if __name__ == "__main__":
    main()
