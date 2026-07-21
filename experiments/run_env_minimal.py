"""Run Quest-to-Panda teleoperation with timestamped multimodal Zarr recording."""

import datetime
import sys
import time
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Optional, Tuple

import tyro

from gello.rl2_env import RobotEnv
from gello.robots.panda_deoxys_simple import PandaRobot


def print_color(*args, color=None, attrs=(), **kwargs):
    import termcolor

    if args:
        args = tuple(
            termcolor.colored(arg, color=color, attrs=attrs) for arg in args
        )
    print(*args, **kwargs)


def close_if_available(obj):
    if obj is None:
        return
    close = getattr(obj, "close", None)
    if callable(close):
        close()


def close_all(objects):
    errors = []
    for obj in objects:
        if obj is None:
            continue
        try:
            close_if_available(obj)
        except BaseException as exc:
            errors.append((obj, exc))
    return errors


class ResetPosition(str, Enum):
    window = "window"
    aisle = "aisle"


RESET_JOINT_POSITIONS = {
    ResetPosition.window: PandaRobot.WINDOW_ROBOT_RESET_JOINT_POSITIONS,
    ResetPosition.aisle: PandaRobot.AISLE_ROBOT_RESET_JOINT_POSITIONS,
}


@dataclass
class Args:
    hz: int = 30

    reset_position: ResetPosition = ResetPosition.window
    disable_gripper: bool = False

    quest_translation_gain: float = 1.1
    quest_orientation_gain: float = 1.1
    quest_headset_yaw_degrees: float = 0.0
    quest_use_left_controller: bool = False
    gripper_close_percentage: float = 0.2

    # RealSense setup matching psi_franka_teleop's black_gello configuration.
    agentview_camera_sn: str = "327122072658"
    wrist_camera_sn: str = "244222077552"
    camera_width: int = 640
    camera_height: int = 480
    camera_fps: int = 30

    # Background acquisition readiness, liveness, and pose-alignment bounds.
    sensor_ready_timeout: float = 5.0
    camera_stale_after: float = 0.5
    robot_state_buffer_seconds: float = 5.0
    robot_state_stale_after: float = 0.5
    robot_alignment_max_bracket_ms: float = 75.0
    robot_alignment_wait_timeout: float = 0.5

    enable_tactile: bool = True
    tactile_driver_src_path: str = (
        "/home/rohan/dev/psi_franka_teleop/paxini-driver/src"
    )
    tactile_port: str = "/dev/ttyACM0"
    tactile_baudrate: int = 460800
    tactile_expected_sensor_counts: Tuple[int, ...] = (68, 68, 116, 116)
    tactile_recalibrate_on_start: bool = True
    tactile_first_frame_timeout: float = 3.0
    tactile_stale_after: float = 0.5

    save_zarr: bool = True
    zarr_flush_frames: int = 8
    zarr_writer_queue_size: int = 2
    rgb_jpeg_quality: int = 90
    data_dir: str = "/home/rohan/dev/data_collection/peg_screw"
    task: Optional[str] = None

    verbose: bool = True


def _create_cameras(args: Args):
    from gello.cameras.background_camera import BackgroundCamera
    from gello.cameras.realsense_camera import RealSenseCamera

    camera_serials = {
        "agentview": args.agentview_camera_sn,
        "wrist": args.wrist_camera_sn,
    }
    cameras = {}
    try:
        for name, serial_number in camera_serials.items():
            camera = None
            try:
                camera = RealSenseCamera(
                    device_id=serial_number,
                    width=args.camera_width,
                    height=args.camera_height,
                    fps=args.camera_fps,
                    enable_infrared=True,
                    # black_gello records /depth/image_rect_raw, not the aligned
                    # depth topic. Keep pixels in the raw depth optical geometry.
                    align_depth_to_color=False,
                )
                cameras[name] = BackgroundCamera(
                    camera,
                    name=name,
                    stale_after_s=args.camera_stale_after,
                    buffer_size=2,
                )
            except BaseException:
                if name not in cameras:
                    close_if_available(camera)
                raise
        deadline = time.monotonic() + args.sensor_ready_timeout
        for name, camera in cameras.items():
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                raise TimeoutError(
                    f"Timed out waiting for asynchronous camera {name}"
                )
            if not camera.wait_for_first_frame(remaining):
                raise TimeoutError(
                    f"Timed out waiting for asynchronous camera {name}"
                )
    except BaseException:
        close_all(cameras.values())
        raise
    return cameras


def _create_tactile_reader(args: Args):
    if not args.enable_tactile:
        return None

    from gello.sensors.paxini_tactile import PaxiniTactileReader

    reader = PaxiniTactileReader(
        driver_src_path=args.tactile_driver_src_path,
        port=args.tactile_port,
        baudrate=args.tactile_baudrate,
        expected_sensor_counts=args.tactile_expected_sensor_counts,
        recalibrate_on_start=args.tactile_recalibrate_on_start,
        stale_after=args.tactile_stale_after,
    )
    if not reader.wait_for_first_frame(args.tactile_first_frame_timeout):
        error = reader.last_error
        reader.close()
        detail = f": {error}" if error is not None else ""
        raise RuntimeError(
            "Timed out waiting for the first PaXini tactile frame" + detail
        )
    print(
        "PaXini tactile sensors ready: "
        + ", ".join(sorted(reader.metadata))
    )
    return reader


def _create_quest_agent(args: Args, robot_client):
    from gello.agents.quest_rl2_agent import Quest_Agent

    return Quest_Agent(
        robot_interface=robot_client.robot_interface,
        debug=args.verbose,
        translation_gain=args.quest_translation_gain,
        orientation_gain=args.quest_orientation_gain,
        headset_yaw_degrees=args.quest_headset_yaw_degrees,
        gripper_close_percentage=args.gripper_close_percentage,
        controller_side=(
            "left" if args.quest_use_left_controller else "right"
        ),
    )


def _episode_frequency_summary(frequencies):
    if not frequencies:
        return
    print(
        "Episode frequency: "
        f"avg={sum(frequencies) / len(frequencies):.2f} Hz, "
        f"max={max(frequencies):.2f} Hz, min={min(frequencies):.2f} Hz"
    )


def main(args: Args):
    if not args.task:
        args.task = str(datetime.date.today())

    data_save_dir = Path(args.data_dir).expanduser() / args.task
    if args.save_zarr:
        data_save_dir.mkdir(parents=True, exist_ok=True)

    camera_config = {
        "agentview": {
            "sn": args.agentview_camera_sn,
            "type": "RealSense",
            "profile": [args.camera_width, args.camera_height, args.camera_fps],
            "streams": ["rgb", "depth", "infrared_left", "infrared_right"],
            "depth_geometry": "depth_optical_frame",
        },
        "wrist": {
            "sn": args.wrist_camera_sn,
            "type": "RealSense",
            "profile": [args.camera_width, args.camera_height, args.camera_fps],
            "streams": ["rgb", "depth", "infrared_left", "infrared_right"],
            "depth_geometry": "depth_optical_frame",
        },
    }

    cameras = {}
    tactile_reader = None
    robot_client = None
    robot_state_sampler = None
    env = None
    agent = None
    data_collector = None
    screen = None

    try:
        cameras = _create_cameras(args)
        tactile_reader = _create_tactile_reader(args)

        robot_client = PandaRobot(
            "OSC_POSE",
            gripper_type="none" if args.disable_gripper else "franka",
            reset_joint_positions=RESET_JOINT_POSITIONS[args.reset_position],
        )
        if args.disable_gripper:
            print("No-gripper mode: Quest trigger input will be ignored")

        agent = _create_quest_agent(args, robot_client)

        print("Going to start position")
        robot_client.reset()

        from gello.sensors.async_robot_state import DeoxysRobotStateSampler

        robot_state_sampler = DeoxysRobotStateSampler(
            robot_client,
            buffer_seconds=args.robot_state_buffer_seconds,
            expected_hz=100.0,
            stale_after_s=args.robot_state_stale_after,
            trim_source_buffers=True,
            source_buffer_tail_samples=10,
        )
        env = RobotEnv(
            robot_client,
            control_rate_hz=args.hz,
            camera_dict=cameras,
            save_depth_obs=True,
            tactile_reader=tactile_reader,
            robot_state_sampler=robot_state_sampler,
            robot_alignment_camera="wrist" if args.save_zarr else None,
            robot_alignment_max_bracket_interval_ns=int(
                round(args.robot_alignment_max_bracket_ms * 1_000_000.0)
            ),
            robot_alignment_wait_timeout_s=(
                args.robot_alignment_wait_timeout
            ),
        )
        # RobotEnv owns the sampler after successful construction.
        robot_state_sampler = None
        env.wait_until_ready(args.sensor_ready_timeout)
        if args.save_zarr:
            # The cameras may have been streaming while the robot was resetting.
            # Advance them past robot-sampler readiness so the first idle
            # observation is guaranteed to lie inside the pose history.
            env.wait_for_camera_frames_after_wall_time(
                time.time_ns(), args.sensor_ready_timeout
            )

        env_args = {
            "env_name": "EnvRealPandaDeoxys",
            "type": 4,
            "lang": "",
            "env_kwargs": {
                "camera_dict": camera_config,
                "control_freq": 20,
                "deoxys_control_freq_hz": 20,
                "teleop_loop_target_hz": args.hz,
                "recorder_row_policy": "one_row_per_completed_control_command",
                "controller_type": "OSC_POSE",
                "quest_controller_side": (
                    "left" if args.quest_use_left_controller else "right"
                ),
                "use_depth_obs": True,
                "state_freq": 100.0,
                "control_timeout": 1.0,
                "has_gripper": robot_client.has_gripper,
                "gripper_type": robot_client.gripper_type,
                "gripper_position_valid": robot_client.has_gripper,
                "logical_gripper_command_used": robot_client.has_gripper,
                "gripper_close_percentage": args.gripper_close_percentage,
                "reset_position": args.reset_position.value,
                "reset_joint_positions": env.robot().reset_joint_positions,
                "tactile_enabled": args.enable_tactile,
                "tactile_sensor_metadata": env.tactile_metadata(),
                "acquisition_mode": "async_timestamped_snapshots",
                "camera_sampling_policy": "latest_cached",
                "episode_first_frame_policy": (
                    "left_ir_exposure_after_episode_start"
                ),
                "camera_stale_after_s": args.camera_stale_after,
                "robot_state_buffer_seconds": args.robot_state_buffer_seconds,
                "robot_state_stale_after_s": args.robot_state_stale_after,
                "robot_host_time_mapping": (
                    "device_time_sliding_min_with_receipt_fallback"
                ),
                "deoxys_source_buffers_pruned": True,
                "deoxys_source_buffer_tail_samples": 10,
                "robot_alignment_max_bracket_ms": (
                    args.robot_alignment_max_bracket_ms
                ),
                "robot_alignment_wait_timeout_s": (
                    args.robot_alignment_wait_timeout
                ),
            },
        }

        if args.save_zarr:
            from gello.data_utils.demo_collection_screen import Screen
            from gello.data_utils.zarr_data_collector import ZarrDataCollector

            screen = Screen(
                tactile_metadata=env.tactile_metadata(),
                target_fps=min(args.hz, 30),
            )
            data_collector = ZarrDataCollector(
                str(data_save_dir),
                camera_names=cameras.keys(),
                flush_freq=args.zarr_flush_frames,
                queue_size=args.zarr_writer_queue_size,
                jpeg_quality=args.rgb_jpeg_quality,
            )

        print_color("\nStart 🚀🚀🚀", color="green", attrs=("bold",))
        obs = env.get_obs()
        state = "idle"
        frequencies = []
        previous_sample_time = time.monotonic()
        if screen is not None:
            if not screen.update_state(state):
                raise KeyboardInterrupt
            if not screen.update_tactile(obs.get("tactile")):
                raise KeyboardInterrupt

        while True:
            if screen is not None:
                if tactile_reader is not None:
                    try:
                        tactile_display = (
                            obs.get("tactile")
                            if state == "recording"
                            else tactile_reader.read()
                        )
                        screen_running = screen.update_tactile(tactile_display)
                    except RuntimeError as exc:
                        screen_running = screen.update_tactile(
                            None, error=str(exc)
                        )
                else:
                    screen_running = screen.update_tactile(None)
                if not screen_running:
                    raise KeyboardInterrupt

            controller_state = agent.get_controller_state()
            if controller_state is None:
                continue
            gripper_act = (
                controller_state["gripper_act"]
                if robot_client.has_gripper
                else [-1.0]
            )
            action = controller_state["target_pose"] + gripper_act

            if not args.save_zarr:
                obs, _ = env.step(action)
                continue

            just_started = False
            if state == "idle":
                if not controller_state["engaged"]:
                    time.sleep(0.001)
                    continue
                state = "recording"
                if not screen.update_state(state):
                    raise KeyboardInterrupt
                data_collector.start_episode(
                    env_args,
                    camera_calibrations=env.camera_calibrations(),
                    tactile_metadata=env.tactile_metadata(),
                )
                episode_camera_floor_wall_time_ns = time.time_ns()
                env.wait_for_camera_frames_after_wall_time(
                    episode_camera_floor_wall_time_ns,
                    args.sensor_ready_timeout,
                )
                obs = env.get_obs()
                frequencies = []
                previous_sample_time = time.monotonic()
                just_started = True

            if (
                not just_started
                and state == "recording"
                and controller_state["save_demo"]
            ):
                if not screen.update_state("stop"):
                    raise KeyboardInterrupt
                data_collector.end_episode(success=True)
                env.robot().reset()
                env.wait_until_ready(args.sensor_ready_timeout)
                agent.reset_internal_state()
                state = "idle"
                if not screen.update_state(state):
                    raise KeyboardInterrupt
                _episode_frequency_summary(frequencies)
                obs = env.get_obs()
                continue

            if (
                not just_started
                and state == "recording"
                and controller_state["delete_demo"]
            ):
                if not screen.update_state("delete"):
                    raise KeyboardInterrupt
                data_collector.end_episode(success=False)
                env.robot().reset()
                env.wait_until_ready(args.sensor_ready_timeout)
                agent.reset_internal_state()
                state = "idle"
                if not screen.update_state(state):
                    raise KeyboardInterrupt
                obs = env.get_obs()
                continue

            data = {"obs": obs}
            data["action_command_wall_time_ns"] = time.time_ns()
            data["action_command_monotonic_time_ns"] = time.monotonic_ns()
            obs, (act_delta, act_abs) = env.step(action)
            data["act_delta"] = act_delta
            data["act_abs"] = act_abs
            data["control_enabled"] = controller_state["engaged"]
            data_collector.collect(data)

            now = time.monotonic()
            elapsed = now - previous_sample_time
            if elapsed > 0:
                frequencies.append(1.0 / elapsed)
            previous_sample_time = now

    except KeyboardInterrupt:
        print("Caught Ctrl+C; closing teleoperation and recorder")
    finally:
        # The collector is closed before sensors so a partial active episode can
        # flush its final already-captured samples.
        resources = [data_collector, screen, agent]
        if env is not None:
            resources.append(env)
        else:
            resources.append(robot_state_sampler)
            resources.extend(cameras.values())
            resources.append(tactile_reader)
        resources.append(robot_client)
        cleanup_errors = close_all(resources)
        for obj, error in cleanup_errors:
            print(
                f"Cleanup failed for {type(obj).__name__}: {error}",
                file=sys.stderr,
            )
        if cleanup_errors and sys.exc_info()[0] is None:
            raise RuntimeError(
                f"Failed to close {len(cleanup_errors)} resource(s)"
            ) from cleanup_errors[0][1]


if __name__ == "__main__":
    main(tyro.cli(Args))
