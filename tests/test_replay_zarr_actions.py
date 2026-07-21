import tempfile
import unittest
from pathlib import Path

import numpy as np
import zarr
from scipy.spatial.transform import Rotation

from scripts.replay_zarr_actions import (
    _wait_until_ns,
    absolute_action_to_panda_input,
    execute_replay,
    load_replay_plan,
)


class ReplayZarrActionsTest(unittest.TestCase):
    def _episode(self, directory: Path) -> Path:
        path = directory / "episode.zarr"
        root = zarr.open_group(str(path), mode="w", zarr_format=3)
        root.attrs.update(
            {
                "format": "gello_multimodal_episode",
                "format_version": 1,
                "status": "complete",
                "success": True,
                "sample_count": 3,
                "env_args": {
                    "env_kwargs": {
                        "controller_type": "OSC_POSE",
                        "gripper_type": "franka",
                        "gripper_close_percentage": 0.5,
                    }
                },
            }
        )

        def array(path_name, data):
            parent, name = path_name.rsplit("/", 1)
            group = root
            for part in parent.split("/"):
                group = group.require_group(part)
            group.create_array(name, data=np.asarray(data))

        actions = np.asarray(
            [
                [0.40, 0.00, 0.30, 0.0, 0.0, 0.0, -1.0],
                [0.41, 0.00, 0.30, 0.0, 0.0, 0.1, 0.5],
                [0.42, 0.01, 0.30, 0.0, 0.0, 0.2, -1.0],
            ]
        )
        array("time/sample_index", [10, 11, 12])
        array(
            "time/action_command_monotonic_time_ns",
            [1_000_000_000, 1_050_000_000, 1_100_000_000],
        )
        array("control/action_absolute", actions)
        array("control/action_delta", np.full((3, 7), 999.0))
        array("control/enabled", [True, False, True])
        array("robot/state/joint_positions", np.zeros((3, 7)))
        array("robot/state/eef_pos", actions[:, :3])
        array(
            "robot/state/eef_quat",
            Rotation.from_rotvec(actions[:, 3:6]).as_quat(),
        )
        root["control"].attrs.update(
            {
                "action_absolute_encoding": ("xyz_m_rotvec_rad_logical_gripper"),
                "action_absolute_replayable": True,
                "transition_pairing": "pre_action_observation_then_action",
            }
        )
        return path

    def test_loads_absolute_actions_and_recorded_command_timing(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            plan = load_replay_plan(self._episode(Path(temp_dir)))

        self.assertEqual(plan.sample_count, 3)
        np.testing.assert_array_equal(plan.sample_indices, [10, 11, 12])
        np.testing.assert_array_equal(
            plan.command_time_offsets_ns, [0, 50_000_000, 100_000_000]
        )
        np.testing.assert_allclose(plan.absolute_actions[:, 0], [0.40, 0.41, 0.42])
        np.testing.assert_array_equal(plan.control_enabled, [True, False, True])
        self.assertTrue(plan.action_metadata_verified)

    def test_selects_inclusive_sample_range(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            plan = load_replay_plan(
                self._episode(Path(temp_dir)), start_sample=11, end_sample=12
            )

        np.testing.assert_array_equal(plan.sample_indices, [11, 12])
        np.testing.assert_array_equal(plan.command_time_offsets_ns, [0, 50_000_000])

    def test_converts_rotvec_to_xyzw_without_changing_gripper(self):
        action = np.asarray([0.1, 0.2, 0.3, 0.0, 0.0, np.pi / 2, 0.5])
        converted = absolute_action_to_panda_input(action)

        self.assertEqual(converted.shape, (8,))
        np.testing.assert_allclose(converted[:3], action[:3])
        np.testing.assert_allclose(
            converted[3:7],
            Rotation.from_euler("z", 90.0, degrees=True).as_quat(),
        )
        self.assertEqual(converted[-1], 0.5)

    def test_rejects_interrupted_and_nonmonotonic_episodes(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = self._episode(Path(temp_dir))
            root = zarr.open_group(str(path), mode="r+")
            root.attrs["status"] = "interrupted"
            with self.assertRaisesRegex(ValueError, "completed, successful"):
                load_replay_plan(path)
            root.attrs["status"] = "complete"
            root["time/action_command_monotonic_time_ns"][:] = [3, 2, 1]
            with self.assertRaisesRegex(ValueError, "timestamps"):
                load_replay_plan(path)

    def test_wait_uses_monotonic_deadline(self):
        now = [100]
        sleeps = []

        def monotonic_ns():
            return now[0]

        def sleep(seconds):
            sleeps.append(seconds)
            now[0] += int(round(seconds * 1e9))

        lag = _wait_until_ns(
            20_000_100,
            monotonic_ns=monotonic_ns,
            sleep=sleep,
        )
        self.assertEqual(lag, 0)
        self.assertEqual(sleeps, [0.01, 0.01])

    def test_rejects_unsafe_action_metadata_and_prestate_jump(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = self._episode(Path(temp_dir))
            root = zarr.open_group(str(path), mode="r+")
            root["control"].attrs["action_absolute_replayable"] = False
            with self.assertRaisesRegex(ValueError, "action_absolute_replayable"):
                load_replay_plan(path)

            root["control"].attrs["action_absolute_replayable"] = True
            actions = root["control/action_absolute"][:]
            actions[0, 0] += 0.25
            root["control/action_absolute"][:] = actions
            with self.assertRaisesRegex(ValueError, "pre-action state"):
                load_replay_plan(path)

    def test_rejects_time_normalized_command_spike_and_nonboolean_enabled(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = self._episode(Path(temp_dir))
            root = zarr.open_group(str(path), mode="r+")
            del root["control/enabled"]
            root["control"].create_array("enabled", data=np.asarray([1, 0, 1]))
            with self.assertRaisesRegex(ValueError, "boolean dtype"):
                load_replay_plan(path)

            del root["control/enabled"]
            root["control"].create_array(
                "enabled", data=np.asarray([True, False, True])
            )
            root["time/action_command_monotonic_time_ns"][:] = [
                1_000_000_000,
                1_000_000_001,
                1_100_000_000,
            ]
            with self.assertRaisesRegex(ValueError, "translation speed"):
                load_replay_plan(path)

    def test_execute_uses_relative_intervals_without_catchup_burst(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            plan = load_replay_plan(self._episode(Path(temp_dir)))

        class Clock:
            now_ns = 0

            def __init__(self):
                self.on_sleep = None

            def monotonic_ns(self):
                return self.now_ns

            def sleep(self, seconds):
                self.now_ns += int(round(seconds * 1e9))
                if self.on_sleep is not None:
                    self.on_sleep()

        class Packet:
            def __init__(self):
                self.frame = 0
                self.q = np.zeros(7)
                self.O_T_EE = np.eye(4).T.reshape(-1)

            def set_pose(self, position, rotvec):
                pose = np.eye(4)
                pose[:3, :3] = Rotation.from_rotvec(rotvec).as_matrix()
                pose[:3, 3] = position
                self.O_T_EE = pose.T.reshape(-1)

        class Interface:
            def __init__(self, packet):
                self._state_buffer = [packet]

        class Robot:
            def __init__(self, clock, plan):
                self.clock = clock
                self.plan = plan
                self.packet = Packet()
                self.packet.set_pose(
                    plan.pre_action_eef_positions[0],
                    plan.absolute_actions[0, 3:6],
                )
                self.robot_interface = Interface(self.packet)
                self.command_times = []

            def step(self, action):
                self.command_times.append(self.clock.now_ns)
                command_index = len(self.command_times) - 1
                if command_index == 0:
                    self.clock.now_ns += 120_000_000
                self.packet.frame += 1
                next_index = min(command_index + 1, self.plan.sample_count - 1)
                self.packet.set_pose(
                    self.plan.pre_action_eef_positions[next_index],
                    self.plan.absolute_actions[next_index, 3:6],
                )

        clock = Clock()
        robot = Robot(clock, plan)
        clock.on_sleep = lambda: setattr(robot.packet, "frame", robot.packet.frame + 1)

        execute_replay(
            plan,
            robot,
            monotonic_ns=clock.monotonic_ns,
            sleep=clock.sleep,
        )

        np.testing.assert_array_equal(
            np.diff(robot.command_times), [120_000_000, 50_000_000]
        )


if __name__ == "__main__":
    unittest.main()
