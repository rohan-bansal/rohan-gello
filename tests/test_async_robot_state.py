import time
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from gello.sensors.async_robot_state import DeoxysRobotStateSampler


class _FakeDuration:
    def __init__(self, seconds: float):
        self.toSec = seconds
        self.toMSec = int(round(seconds * 1_000.0))


class _FakeRobotPacket:
    def __init__(
        self,
        frame: int,
        device_time_s: float,
        pose: np.ndarray,
        q_offset: float = 0.0,
    ) -> None:
        self.frame = frame
        self.time = _FakeDuration(device_time_s)
        self.q = (np.arange(7, dtype=np.float64) + q_offset).tolist()
        self.dq = (np.arange(7, dtype=np.float64) * 0.1 + q_offset).tolist()
        self.O_T_EE = np.asarray(pose, dtype=np.float64).T.reshape(-1).tolist()


class _FakeGripperPacket:
    def __init__(self, width: float):
        self.width = width


class _FakeInterface:
    def __init__(self, packets=()):
        self._state_buffer = list(packets)
        self._gripper_state_buffer = [_FakeGripperPacket(0.037)]


class _FakeRobot:
    gripper_type = "franka"

    def __init__(self, packets=()):
        self.robot_interface = _FakeInterface(packets)


def _pose(translation=(0.0, 0.0, 0.0), rotation_degrees: float = 0.0) -> np.ndarray:
    result = np.eye(4, dtype=np.float64)
    result[:3, :3] = Rotation.from_euler(
        "z", rotation_degrees, degrees=True
    ).as_matrix()
    result[:3, 3] = translation
    return result


class DeoxysRobotStateSamplerTest(unittest.TestCase):
    def _sampler(self, robot, **kwargs):
        sampler = DeoxysRobotStateSampler(
            robot,
            buffer_seconds=1.0,
            expected_hz=100.0,
            stale_after_s=kwargs.pop("stale_after_s", 1.0),
            poll_interval_s=0.0005,
            **kwargs,
        )
        self.addCleanup(sampler.close)
        return sampler

    def test_captures_coherent_packet_and_returns_immutable_copy(self):
        packets = [
            _FakeRobotPacket(10, 4.00, _pose((0.1, 0.2, 0.3))),
            _FakeRobotPacket(11, 4.01, _pose((0.4, 0.5, 0.6), 30.0), q_offset=1.0),
        ]
        sampler = self._sampler(_FakeRobot(packets))
        sampler.wait_until_ready(1.0, min_samples=2)

        sample = sampler.latest()
        self.assertEqual(sample.robot_frame, 11)
        self.assertAlmostEqual(sample.device_time_s, 4.01)
        self.assertLessEqual(
            sample.read_start_wall_time_ns, sample.read_end_wall_time_ns
        )
        self.assertLessEqual(
            sample.read_start_monotonic_time_ns,
            sample.read_end_monotonic_time_ns,
        )
        np.testing.assert_allclose(sample.observation["eef_pos"], [0.4, 0.5, 0.6])
        np.testing.assert_allclose(
            sample.observation["joint_positions"], np.arange(7) + 1.0
        )
        self.assertAlmostEqual(float(sample.observation["gripper_position"]), 0.037)
        np.testing.assert_allclose(
            sample.observation["base_T_gripper"],
            _pose((0.4, 0.5, 0.6), 30.0),
        )
        with self.assertRaises(ValueError):
            sample.observation["eef_pos"][0] = 99.0
        with self.assertRaises(TypeError):
            sample.observation["new"] = np.zeros(1)

        # `latest` produces another copy rather than exposing its internal ring.
        second = sampler.latest()
        self.assertIsNot(second.observation["eef_pos"], sample.observation["eef_pos"])

    def test_buffer_reassignment_reset_and_packet_deduplication(self):
        initial = _FakeRobotPacket(900, 20.0, _pose((0.1, 0.0, 0.0)))
        robot = _FakeRobot([initial])
        sampler = self._sampler(robot)
        sampler.wait_until_ready(1.0, min_samples=1)

        # Reassigning a Deoxys buffer to the same packet must not duplicate it.
        original_count = sampler.sample_count
        robot.robot_interface._state_buffer = [initial]
        time.sleep(0.01)
        self.assertEqual(sampler.sample_count, original_count)

        # A device/frame clock reset starts a new epoch and remains consumable.
        reset_packet = _FakeRobotPacket(1, 0.01, _pose((0.9, 0.0, 0.0)))
        robot.robot_interface._state_buffer = [reset_packet]
        deadline = time.monotonic() + 1.0
        while sampler.latest().robot_frame != 1 and time.monotonic() < deadline:
            time.sleep(0.001)
        latest = sampler.latest()
        self.assertEqual(latest.robot_frame, 1)
        np.testing.assert_allclose(latest.observation["eef_pos"], [0.9, 0.0, 0.0])

    def test_retries_arm_packet_until_gripper_state_is_available(self):
        packet = _FakeRobotPacket(25, 2.5, _pose((0.2, 0.3, 0.4)))
        robot = _FakeRobot([packet])
        robot.robot_interface._gripper_state_buffer = []
        sampler = self._sampler(robot)

        time.sleep(0.01)
        self.assertEqual(sampler.sample_count, 0)
        robot.robot_interface._gripper_state_buffer.append(_FakeGripperPacket(0.041))
        sampler.wait_until_ready(1.0, min_samples=1)

        sample = sampler.latest()
        self.assertEqual(sample.robot_frame, 25)
        self.assertAlmostEqual(float(sample.observation["gripper_position"]), 0.041)

    def test_opt_in_prunes_consumed_deoxys_buffers_and_survives_reset(self):
        packets = [
            _FakeRobotPacket(index, 5.0 + index * 0.01, _pose()) for index in range(20)
        ]
        robot = _FakeRobot(packets)
        robot.robot_interface._gripper_state_buffer = [
            _FakeGripperPacket(0.03 + index * 0.0001) for index in range(20)
        ]
        sampler = self._sampler(
            robot,
            trim_source_buffers=True,
            source_buffer_tail_samples=3,
        )
        sampler.wait_until_ready(1.0, min_samples=2)

        self.assertLessEqual(len(robot.robot_interface._state_buffer), 3)
        self.assertLessEqual(len(robot.robot_interface._gripper_state_buffer), 3)
        self.assertIs(robot.robot_interface._state_buffer[-1], packets[-1])

        appended = _FakeRobotPacket(20, 5.2, _pose((0.2, 0.0, 0.0)))
        robot.robot_interface._state_buffer.append(appended)
        deadline = time.monotonic() + 1.0
        while sampler.latest().robot_frame != 20 and time.monotonic() < deadline:
            time.sleep(0.001)
        self.assertEqual(sampler.latest().robot_frame, 20)
        self.assertLessEqual(len(robot.robot_interface._state_buffer), 3)

        reset_packet = _FakeRobotPacket(1, 0.01, _pose((0.8, 0.0, 0.0)))
        robot.robot_interface._state_buffer = [reset_packet]
        robot.robot_interface._gripper_state_buffer = [_FakeGripperPacket(0.04)]
        deadline = time.monotonic() + 1.0
        while sampler.latest().robot_frame != 1 and time.monotonic() < deadline:
            time.sleep(0.001)
        self.assertEqual(sampler.latest().robot_frame, 1)
        self.assertIs(robot.robot_interface._state_buffer[-1], reset_packet)

    def test_interpolates_translation_and_orientation_at_packet_time(self):
        first = _FakeRobotPacket(100, 10.00, _pose((0.0, 0.0, 0.0), 0.0))
        second = _FakeRobotPacket(102, 10.02, _pose((0.2, 0.4, 0.6), 90.0))
        sampler = self._sampler(_FakeRobot([first, second]))
        sampler.wait_until_ready(1.0, min_samples=2)
        newest = sampler.latest()

        target = newest.wall_time_ns - 10_000_000
        result = sampler.interpolate_pose(target, wait_timeout_s=0.0)
        self.assertEqual(result["method"], "linear_translation_quaternion_slerp")
        self.assertEqual(result["source_before_frame"], 100)
        self.assertEqual(result["source_after_frame"], 102)
        self.assertEqual(result["bracket_interval_ns"], 20_000_000)
        self.assertAlmostEqual(result["interpolation_fraction"], 0.5)
        np.testing.assert_allclose(
            result["base_T_gripper"][:3, 3], [0.1, 0.2, 0.3], atol=1e-12
        )
        np.testing.assert_allclose(
            result["base_T_gripper"][:3, :3],
            Rotation.from_euler("z", 45.0, degrees=True).as_matrix(),
            atol=1e-12,
        )

        exact = sampler.interpolate_pose(newest.wall_time_ns, wait_timeout_s=0.0)
        self.assertEqual(exact["method"], "exact_robot_packet")
        self.assertEqual(exact["bracket_interval_ns"], 0)

    def test_device_clock_preserves_packet_interval_across_delivery_jitter(self):
        first_packet = _FakeRobotPacket(40, 8.0, _pose())
        robot = _FakeRobot([first_packet])
        sampler = self._sampler(robot)
        sampler.wait_until_ready(1.0, min_samples=1)
        first = sampler.latest()

        # Make host delivery deliberately 30 ms late even though the Franka
        # device clock advanced by its normal 10 ms period.
        time.sleep(0.03)
        robot.robot_interface._state_buffer.append(
            _FakeRobotPacket(41, 8.01, _pose((0.1, 0.0, 0.0)))
        )
        deadline = time.monotonic() + 1.0
        while sampler.latest().robot_frame != 41 and time.monotonic() < deadline:
            time.sleep(0.001)
        second = sampler.latest()

        self.assertEqual(
            second.monotonic_time_ns - first.monotonic_time_ns,
            10_000_000,
        )

    def test_frozen_idle_device_time_uses_receipt_time_fallback(self):
        packets = [
            _FakeRobotPacket(frame, 8.0, _pose((0.01 * frame, 0.0, 0.0)))
            for frame in (40, 41, 42)
        ]
        robot = _FakeRobot(packets)
        sampler = self._sampler(robot, stale_after_s=0.02)
        sampler.wait_until_ready(1.0, min_samples=3)
        idle_latest = sampler.latest()

        # A backlog of distinct StatePublisher frames with one frozen Franka
        # time is reconstructed at the configured 100 Hz publication rate.
        exact_middle = sampler.interpolate_pose(
            idle_latest.wall_time_ns - 10_000_000,
            wait_timeout_s=0.0,
        )
        self.assertEqual(exact_middle["method"], "exact_robot_packet")
        self.assertEqual(exact_middle["source_before_frame"], 41)

        # A later idle publication must refresh host time even though its
        # device time still has not advanced.
        time.sleep(0.03)
        robot.robot_interface._state_buffer.append(
            _FakeRobotPacket(43, 8.0, _pose((0.43, 0.0, 0.0)))
        )
        deadline = time.monotonic() + 1.0
        while sampler.sample_count < 4 and time.monotonic() < deadline:
            time.sleep(0.001)
        refreshed = sampler.latest()
        self.assertEqual(refreshed.robot_frame, 43)
        self.assertGreater(
            refreshed.monotonic_time_ns - idle_latest.monotonic_time_ns,
            15_000_000,
        )

    def test_rejects_outside_range_and_too_wide_bracket(self):
        first = _FakeRobotPacket(1, 3.0, _pose((0.0, 0.0, 0.0)))
        second = _FakeRobotPacket(2, 3.1, _pose((1.0, 0.0, 0.0)))
        sampler = self._sampler(_FakeRobot([first, second]))
        sampler.wait_until_ready(1.0, min_samples=2)
        newest = sampler.latest()

        with self.assertRaisesRegex(ValueError, "outside the buffered"):
            sampler.interpolate_pose(newest.wall_time_ns + 1, wait_timeout_s=0.0)
        with self.assertRaisesRegex(ValueError, "bracket is too wide"):
            sampler.interpolate_pose(
                newest.wall_time_ns - 50_000_000,
                max_bracket_interval_ns=75_000_000,
                wait_timeout_s=0.0,
            )

    def test_stale_detection_and_idempotent_shutdown(self):
        robot = _FakeRobot([_FakeRobotPacket(1, 1.0, _pose())])
        sampler = self._sampler(robot, stale_after_s=0.01)
        sampler.wait_until_ready(1.0, min_samples=1)
        time.sleep(0.025)
        with self.assertRaisesRegex(RuntimeError, "stale"):
            sampler.latest()

        sampler.close()
        sampler.close()
        self.assertFalse(sampler.is_alive)


if __name__ == "__main__":
    unittest.main()
