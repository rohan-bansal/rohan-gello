import types
import unittest

import numpy as np

from gello.rl2_env import RobotEnv


class _FakeRobot:
    def get_observations(self):
        raise AssertionError("async RobotEnv must not synchronously read the robot")


class _FakeCamera:
    type = "RealSense"
    calibration = {"serial": "fake"}

    def __init__(self):
        self.closed = False
        self.wait_timeout = None
        self.generation = 1

    def wait_for_first_frame(self, timeout):
        self.wait_timeout = timeout

    def wait_for_fresh_frame(self, timeout, *, after_generation=None):
        self.wait_timeout = timeout
        return True

    def read(self):
        image = np.zeros((2, 3, 3), dtype=np.uint8)
        depth = np.zeros((2, 3), dtype=np.uint16)
        infrared = np.zeros((2, 3), dtype=np.uint8)
        data = {
            "rgb": image,
            "depth": depth,
            "infrared_left": infrared,
            "infrared_right": infrared,
            "read_wall_time_ns": 1_200_000_000,
            "read_monotonic_time_ns": 2_000,
        }
        for stream in (
            "rgb",
            "depth",
            "infrared_left",
            "infrared_right",
        ):
            data[f"{stream}_timestamp_ms"] = 1234.0
            data[f"{stream}_frame_number"] = 7
            data[f"{stream}_timestamp_domain"] = "timestamp_domain.global_time"
        return data

    def close(self):
        self.closed = True


class _FakeSampler:
    def __init__(self):
        self.closed = False
        self.ready_args = None
        self.interpolation_args = None
        observation = {
            "joint_positions": np.arange(7, dtype=float),
            "joint_velocities": np.ones(7, dtype=float),
            "eef_pos": np.asarray([0.1, 0.2, 0.3]),
            "eef_quat": np.asarray([0.0, 0.0, 0.0, 1.0]),
            "eef_axis_angle": np.zeros(3),
            "eef_pose": np.asarray([0.1, 0.2, 0.3, 0.0, 0.0, 0.0, 1.0]),
            "gripper_position": np.asarray(0.04),
        }
        self.sample = types.SimpleNamespace(
            observation=observation,
            wall_time_ns=1_229_900_000,
            monotonic_time_ns=2_900,
            read_start_wall_time_ns=1_230_000_000,
            read_start_monotonic_time_ns=3_000,
            read_end_wall_time_ns=1_230_100_000,
            read_end_monotonic_time_ns=3_100,
            robot_frame=12,
            device_time_s=4.2,
        )

    def wait_until_ready(self, timeout, min_samples):
        self.ready_args = (timeout, min_samples)

    def latest(self):
        return self.sample

    def interpolate_pose(
        self, target_wall_time_ns, max_bracket_interval_ns, wait_timeout_s
    ):
        self.interpolation_args = (
            target_wall_time_ns,
            max_bracket_interval_ns,
            wait_timeout_s,
        )
        return {
            "base_T_gripper": np.eye(4),
            "target_wall_time_ns": target_wall_time_ns,
            "source_before_wall_time_ns": target_wall_time_ns - 1,
            "source_after_wall_time_ns": target_wall_time_ns + 1,
            "bracket_interval_ns": 2,
            "interpolation_fraction": 0.5,
            "source_before_frame": 1,
            "source_after_frame": 2,
            "source_before_device_time_s": 1.0,
            "source_after_device_time_s": 1.01,
            "method": "linear_translation_quaternion_slerp",
        }

    def close(self):
        self.closed = True


class AsyncRobotEnvTest(unittest.TestCase):
    def test_alignment_camera_is_explicitly_wrist_only(self):
        with self.assertRaisesRegex(ValueError, "Only the wrist camera"):
            RobotEnv(
                _FakeRobot(),
                robot_state_sampler=_FakeSampler(),
                robot_alignment_camera="agentview",
            )

    def test_cached_camera_and_robot_preserve_timing_and_alignment(self):
        camera = _FakeCamera()
        sampler = _FakeSampler()
        env = RobotEnv(
            _FakeRobot(),
            camera_dict={"wrist": camera},
            save_depth_obs=True,
            robot_state_sampler=sampler,
            robot_alignment_camera="wrist",
            robot_alignment_max_bracket_interval_ns=70_000_000,
            robot_alignment_wait_timeout_s=0.02,
        )

        env.wait_until_ready(1.0)
        env.wait_for_camera_frames_after_wall_time(1_233_000_000, 1.0)
        observation = env.get_obs()

        self.assertIsNotNone(camera.wait_timeout)
        self.assertEqual(sampler.ready_args[1], 2)
        self.assertEqual(
            sampler.interpolation_args,
            (1_234_000_000, 70_000_000, 0.02),
        )
        self.assertEqual(observation["wrist_rgb_frame_number"], 7)
        self.assertEqual(
            observation["observation_timing"]["robot_read_start_wall_time_ns"],
            1_230_000_000,
        )
        self.assertEqual(
            observation["robot_state_timing"],
            {
                "packet_wall_time_ns": 1_229_900_000,
                "packet_monotonic_time_ns": 2_900,
                "robot_frame": 12,
                "device_time_s": 4.2,
            },
        )
        np.testing.assert_allclose(observation["joint_positions"], np.arange(7))
        np.testing.assert_allclose(
            observation["wrist_left_ir_robot_alignment"]["base_T_gripper"],
            np.eye(4),
        )

        env.close()
        self.assertTrue(camera.closed)
        self.assertTrue(sampler.closed)

    def test_alignment_requires_global_camera_timestamp(self):
        camera = _FakeCamera()
        original_read = camera.read

        def hardware_clock_read():
            data = original_read()
            data["infrared_left_timestamp_domain"] = "timestamp_domain.hardware_clock"
            return data

        camera.read = hardware_clock_read
        env = RobotEnv(
            _FakeRobot(),
            camera_dict={"wrist": camera},
            robot_state_sampler=_FakeSampler(),
            robot_alignment_camera="wrist",
        )
        with self.assertRaisesRegex(RuntimeError, "global time"):
            env.get_obs()
        env.close()


if __name__ == "__main__":
    unittest.main()
