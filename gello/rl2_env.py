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
        robot_state_sampler: Optional[Any] = None,
        robot_alignment_camera: Optional[str] = None,
        robot_alignment_max_bracket_interval_ns: int = 75_000_000,
        robot_alignment_wait_timeout_s: float = 0.5,
    ) -> None:
        self._robot = robot
        self._rate = Rate(control_rate_hz)
        self._camera_dict = {} if camera_dict is None else camera_dict
        self._save_depth_obs = save_depth_obs
        self._tactile_reader = tactile_reader
        self._robot_state_sampler = robot_state_sampler
        self._robot_alignment_camera = robot_alignment_camera
        self._robot_alignment_max_bracket_interval_ns = int(
            robot_alignment_max_bracket_interval_ns
        )
        self._robot_alignment_wait_timeout_s = float(
            robot_alignment_wait_timeout_s
        )
        if self._robot_alignment_max_bracket_interval_ns <= 0:
            raise ValueError(
                "robot_alignment_max_bracket_interval_ns must be positive"
            )
        if self._robot_alignment_wait_timeout_s < 0.0:
            raise ValueError(
                "robot_alignment_wait_timeout_s must be non-negative"
            )
        if (
            self._robot_alignment_camera is not None
            and self._robot_state_sampler is None
        ):
            raise ValueError(
                "robot_alignment_camera requires robot_state_sampler"
            )
        if self._robot_alignment_camera not in (None, "wrist"):
            raise ValueError(
                "Only the wrist camera can produce the stored left-IR robot "
                "alignment"
            )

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

        if self._robot_state_sampler is None:
            robot_read_start_wall_time_ns = time.time_ns()
            robot_read_start_monotonic_time_ns = time.monotonic_ns()
            robot_obs = self._robot.get_observations()
            robot_read_end_wall_time_ns = time.time_ns()
            robot_read_end_monotonic_time_ns = time.monotonic_ns()
        else:
            timed_robot_state = self._robot_state_sampler.latest()
            robot_obs = timed_robot_state.observation
            observations["robot_state_timing"] = {
                "packet_wall_time_ns": int(timed_robot_state.wall_time_ns),
                "packet_monotonic_time_ns": int(
                    timed_robot_state.monotonic_time_ns
                ),
                "robot_frame": int(timed_robot_state.robot_frame),
                "device_time_s": float(timed_robot_state.device_time_s),
            }
            robot_read_start_wall_time_ns = int(
                timed_robot_state.read_start_wall_time_ns
            )
            robot_read_start_monotonic_time_ns = int(
                timed_robot_state.read_start_monotonic_time_ns
            )
            robot_read_end_wall_time_ns = int(
                timed_robot_state.read_end_wall_time_ns
            )
            robot_read_end_monotonic_time_ns = int(
                timed_robot_state.read_end_monotonic_time_ns
            )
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

        if self._robot_alignment_camera is not None:
            camera_name = self._robot_alignment_camera
            timestamp_key = f"{camera_name}_infrared_left_timestamp_ms"
            domain_key = f"{camera_name}_infrared_left_timestamp_domain"
            if timestamp_key not in observations or domain_key not in observations:
                raise RuntimeError(
                    f"Camera {camera_name!r} does not provide left-IR timing"
                )
            timestamp_domain = str(observations[domain_key])
            if timestamp_domain != "timestamp_domain.global_time":
                raise RuntimeError(
                    "Timestamp-aligned robot poses require RealSense global "
                    f"time; {camera_name} left IR uses {timestamp_domain!r}"
                )
            timestamp_ms = float(observations[timestamp_key])
            if not np.isfinite(timestamp_ms) or timestamp_ms <= 0.0:
                raise RuntimeError(
                    f"Camera {camera_name!r} left-IR timestamp is invalid: "
                    f"{timestamp_ms}"
                )
            target_wall_time_ns = int(round(timestamp_ms * 1_000_000.0))
            alignment = self._robot_state_sampler.interpolate_pose(
                target_wall_time_ns,
                max_bracket_interval_ns=(
                    self._robot_alignment_max_bracket_interval_ns
                ),
                wait_timeout_s=self._robot_alignment_wait_timeout_s,
            )
            observations["wrist_left_ir_robot_alignment"] = alignment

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

    def wait_until_ready(self, timeout_seconds: float = 5.0) -> None:
        """Wait until every asynchronous producer has a usable first sample."""

        timeout_seconds = float(timeout_seconds)
        if not np.isfinite(timeout_seconds) or timeout_seconds <= 0.0:
            raise ValueError("timeout_seconds must be finite and positive")
        deadline = time.monotonic() + timeout_seconds
        for name, camera in self._camera_dict.items():
            wait = getattr(camera, "wait_for_first_frame", None)
            if not callable(wait):
                continue
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                raise TimeoutError(
                    f"Timed out waiting for asynchronous camera {name!r}"
                )
            try:
                ready = wait(remaining)
                if ready is False:
                    raise TimeoutError(
                        f"Timed out waiting for asynchronous camera {name!r}"
                    )
            except Exception as exc:
                raise RuntimeError(
                    f"Asynchronous camera {name!r} did not become ready"
                ) from exc
        if self._robot_state_sampler is not None:
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                raise TimeoutError(
                    "Timed out waiting for asynchronous robot state"
                )
            self._robot_state_sampler.wait_until_ready(
                remaining, min_samples=2
            )

    def wait_for_camera_frames_after_wall_time(
        self, wall_time_ns: int, timeout_seconds: float = 5.0
    ) -> None:
        """Wait for post-boundary RealSense exposures without device I/O here."""

        wall_time_ns = int(wall_time_ns)
        timeout_seconds = float(timeout_seconds)
        if wall_time_ns <= 0:
            raise ValueError("wall_time_ns must be positive")
        if not np.isfinite(timeout_seconds) or timeout_seconds <= 0.0:
            raise ValueError("timeout_seconds must be finite and positive")
        target_timestamp_ms = wall_time_ns / 1_000_000.0
        deadline = time.monotonic() + timeout_seconds
        for name, camera in self._camera_dict.items():
            if camera.type != "RealSense":
                continue
            wait = getattr(camera, "wait_for_fresh_frame", None)
            generation = getattr(camera, "generation", None)
            if not callable(wait) or generation is None:
                raise RuntimeError(
                    f"Camera {name!r} is not an asynchronous camera"
                )
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    raise TimeoutError(
                        f"Timed out waiting for a post-boundary {name!r} frame"
                    )
                if not wait(remaining):
                    raise TimeoutError(
                        f"Timed out waiting for a fresh {name!r} frame"
                    )
                data = camera.read()
                domain = str(
                    data.get("infrared_left_timestamp_domain", "")
                )
                timestamp_ms = float(
                    data.get("infrared_left_timestamp_ms", float("nan"))
                )
                if domain != "timestamp_domain.global_time":
                    raise RuntimeError(
                        f"Camera {name!r} left IR does not use global time"
                    )
                if np.isfinite(timestamp_ms) and (
                    timestamp_ms >= target_timestamp_ms
                ):
                    break
                generation = int(camera.generation)
                remaining = deadline - time.monotonic()
                if remaining <= 0.0 or not wait(
                    remaining, after_generation=generation
                ):
                    raise TimeoutError(
                        f"Timed out waiting for a post-boundary {name!r} frame"
                    )

    def close(self):
        errors = []
        if self._robot_state_sampler is not None:
            try:
                self._robot_state_sampler.close()
            except BaseException as exc:
                errors.append(exc)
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
