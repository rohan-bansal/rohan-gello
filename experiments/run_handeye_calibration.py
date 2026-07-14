"""Quest teleoperation with A-button ChArUco hand-eye captures."""

from __future__ import annotations

import datetime
import shlex
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Optional

import cv2
import numpy as np
import tyro

from gello.data_utils.handeye_capture import (
    CaptureReadiness,
    CaptureStabilityGate,
    CharucoPoseDetector,
    HandEyeDatasetWriter,
    RisingEdge,
    eef_pose_to_matrix,
    extract_color_calibration,
    rgb_to_bgr,
)
from gello.rl2_env import RobotEnv
from gello.robots.panda_deoxys_simple import PandaRobot


@dataclass
class Args:
    hz: int = 30

    quest_translation_gain: float = 1.1
    quest_orientation_gain: float = 1.1
    quest_headset_yaw_degrees: float = 0.0
    gripper_close_percentage: float = 0.33

    # This eye-in-hand pipeline must use the camera mounted on the gripper.
    wrist_camera_sn: str = "244222077552"
    camera_width: int = 1280
    camera_height: int = 720
    camera_fps: int = 30

    board_params_path: str = (
        "/home/rohan/dev/franka-handeye/config/"
        "calibration_board_parameters.yaml"
    )
    data_dir: str = "/home/rohan/dev/data_collection/handeye_calibration"
    session_name: Optional[str] = None
    recommended_capture_count: int = 12

    require_stationary_capture: bool = True
    capture_settle_seconds: float = 0.5
    max_capture_joint_speed: float = 0.05
    reset_robot_on_start: bool = True
    robot_ready_timeout_seconds: float = 10.0
    show_preview: bool = True
    verbose: bool = True


def _close_all(objects):
    errors = []
    for obj in objects:
        if obj is None:
            continue
        close = getattr(obj, "close", None)
        if not callable(close):
            continue
        try:
            close()
        except BaseException as exc:
            errors.append((obj, exc))
    return errors


def _session_directory(args: Args) -> Path:
    session_name = args.session_name
    if session_name is None:
        session_name = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    if Path(session_name).name != session_name or session_name in ("", ".", ".."):
        raise ValueError("session_name must be a single directory name")
    return Path(args.data_dir).expanduser().resolve() / session_name


def _create_quest_agent(args: Args, robot_client: PandaRobot):
    from gello.agents.quest_rl2_agent import Quest_Agent

    return Quest_Agent(
        robot_interface=robot_client.robot_interface,
        debug=args.verbose,
        translation_gain=args.quest_translation_gain,
        orientation_gain=args.quest_orientation_gain,
        headset_yaw_degrees=args.quest_headset_yaw_degrees,
        gripper_close_percentage=args.gripper_close_percentage,
    )


def _capture_metadata(
    observation: Mapping[str, Any],
    camera_calibration: Mapping[str, Any],
    detector: CharucoPoseDetector,
    controller_state: Mapping[str, Any],
    readiness: CaptureReadiness,
) -> dict[str, Any]:
    timing = dict(observation.get("observation_timing", {}))
    camera_read_time = observation.get("wrist_read_monotonic_time_ns")
    robot_read_time = timing.get("robot_read_start_monotonic_time_ns")
    camera_to_robot_read_ns = None
    if camera_read_time is not None and robot_read_time is not None:
        camera_to_robot_read_ns = int(robot_read_time) - int(camera_read_time)
    return {
        "capture_wall_time_ns": time.time_ns(),
        "capture_monotonic_time_ns": time.monotonic_ns(),
        "camera_serial_number": camera_calibration.get("device", {}).get(
            "serial_number"
        ),
        "camera_stream": "color",
        "saved_image_color_order": "BGR",
        "camera_frame_number": observation.get("wrist_rgb_frame_number"),
        "camera_timestamp_ms": observation.get("wrist_rgb_timestamp_ms"),
        "camera_timestamp_domain": observation.get(
            "wrist_rgb_timestamp_domain"
        ),
        "camera_read_wall_time_ns": observation.get(
            "wrist_read_wall_time_ns"
        ),
        "camera_read_monotonic_time_ns": camera_read_time,
        "camera_to_robot_read_ns": camera_to_robot_read_ns,
        "observation_timing": timing,
        "control_enabled": bool(controller_state.get("engaged", False)),
        "capture_stability": {
            "status": readiness.status,
            "max_joint_speed_rad_s": readiness.max_joint_speed,
            "settle_remaining_seconds": (
                readiness.settle_remaining_seconds
            ),
        },
        "board_parameters": detector.parameters,
        "matrix_conventions": {
            "O_T_EE": "point_base = O_T_EE @ point_EE",
            "T_cam_target": "point_camera = T_cam_target @ point_target",
            "matrix_layout": "row_major",
        },
    }


def _preview_image(
    image_bgr: np.ndarray,
    detected: bool,
    detected_corner_count: int,
    minimum_pose_corners: int,
    pose_count: int,
    recommended_count: int,
    motion_status: str,
    capture_ready: bool,
    status_message: str,
) -> np.ndarray:
    output = image_bgr.copy()
    overlay_height = 142
    cv2.rectangle(output, (0, 0), (output.shape[1], overlay_height), (10, 18, 25), -1)
    detected_text = (
        "CHARUCO DETECTED"
        if detected
        else "CHARUCO NOT DETECTED"
    )
    detected_text += (
        f" ({detected_corner_count} corners; "
        f"need {minimum_pose_corners}+)"
    )
    detected_color = (80, 220, 80) if detected else (70, 70, 245)
    cv2.putText(
        output,
        detected_text,
        (18, 33),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        detected_color,
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        output,
        f"Valid captures: {pose_count} / {recommended_count}",
        (18, 65),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (235, 235, 235),
        2,
        cv2.LINE_AA,
    )
    controls = (
        "Release grip and tap A: capture   B: undo this run   "
        "Grip: teleoperate   Q/Esc: quit"
    )
    cv2.putText(
        output,
        controls,
        (18, 96),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (210, 210, 210),
        1,
        cv2.LINE_AA,
    )
    motion_color = (80, 220, 80) if capture_ready else (60, 180, 255)
    cv2.putText(
        output,
        motion_status,
        (18, 126),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        motion_color,
        2,
        cv2.LINE_AA,
    )
    if status_message:
        text_size = cv2.getTextSize(
            status_message, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2
        )[0]
        x = max(output.shape[1] - text_size[0] - 18, 18)
        cv2.putText(
            output,
            status_message,
            (x, 126),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (80, 220, 255),
            2,
            cv2.LINE_AA,
        )
    return output


def _show_preview(window_name: str, image_bgr: np.ndarray) -> bool:
    cv2.imshow(window_name, image_bgr)
    key = cv2.waitKey(1) & 0xFF
    visible = cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE)
    return visible >= 1.0 and key not in (27, ord("q"), ord("Q"))


def main(args: Args) -> None:
    if args.recommended_capture_count < 3:
        raise ValueError("recommended_capture_count must be at least 3")
    if args.hz <= 0:
        raise ValueError("hz must be positive")
    if (
        not np.isfinite(args.robot_ready_timeout_seconds)
        or args.robot_ready_timeout_seconds <= 0.0
    ):
        raise ValueError("robot_ready_timeout_seconds must be positive")

    session_directory = _session_directory(args)
    detector = CharucoPoseDetector(args.board_params_path)
    stability_gate = CaptureStabilityGate(
        settle_seconds=args.capture_settle_seconds,
        max_joint_speed=args.max_capture_joint_speed,
    )
    writer = HandEyeDatasetWriter(
        session_directory,
        board_params_path=args.board_params_path,
    )

    camera = None
    robot_client = None
    env = None
    agent = None
    preview_enabled = args.show_preview
    window_name = "GELLO Franka hand-eye calibration"
    status_message = ""
    status_message_until = 0.0

    try:
        from gello.cameras.realsense_camera import RealSenseCamera

        camera = RealSenseCamera(
            device_id=args.wrist_camera_sn,
            width=args.camera_width,
            height=args.camera_height,
            fps=args.camera_fps,
            enable_infrared=False,
            align_depth_to_color=False,
        )
        robot_client = PandaRobot(
            "OSC_POSE",
            gripper_type="franka",
            reset_on_init=args.reset_robot_on_start,
        )
        robot_client.wait_until_ready(args.robot_ready_timeout_seconds)
        env = RobotEnv(
            robot_client,
            control_rate_hz=args.hz,
            camera_dict={"wrist": camera},
            save_depth_obs=False,
        )
        agent = _create_quest_agent(args, robot_client)

        observation = env.get_obs()
        camera_matrix, distortion = extract_color_calibration(
            camera.calibration,
            image_shape=observation["wrist_rgb"].shape,
        )
        save_edge = RisingEdge()
        undo_edge = RisingEdge()

        if preview_enabled:
            try:
                cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
                cv2.resizeWindow(
                    window_name,
                    min(args.camera_width, 1280),
                    min(args.camera_height, 800),
                )
            except cv2.error as exc:
                print(f"OpenCV preview unavailable; continuing without it: {exc}")
                preview_enabled = False

        print(f"\nHand-eye dataset: {session_directory}")
        print(
            "Hold the side grip to teleoperate. Release it and tap A to save "
            "a valid ChArUco pose. B undoes the newest pose from this run."
        )
        if args.require_stationary_capture:
            print(
                f"A capture requires {args.capture_settle_seconds:.2f}s after "
                "grip release and joint speed <= "
                f"{args.max_capture_joint_speed:.3f} rad/s."
            )
        print(
            f"Capture at least {args.recommended_capture_count} poses with "
            "varied position and orientation."
        )

        while True:
            controller_state = agent.get_controller_state()
            if controller_state is None:
                save_requested = save_edge.update(False)
                undo_requested = undo_edge.update(False)
                observation = env.get_obs()
                engaged = False
            else:
                save_requested = save_edge.update(
                    controller_state.get("save_demo", False)
                )
                undo_requested = undo_edge.update(
                    controller_state.get("delete_demo", False)
                )
                action = (
                    controller_state["target_pose"]
                    + controller_state["gripper_act"]
                )
                observation, _ = env.step(action)
                engaged = bool(controller_state.get("engaged", False))

            readiness = stability_gate.update(
                engaged=engaged,
                joint_velocities=observation["joint_velocities"],
            )

            image_bgr = rgb_to_bgr(observation["wrist_rgb"])
            detection = detector.detect(image_bgr, camera_matrix, distortion)
            annotated = detector.annotate(
                image_bgr, detection, camera_matrix, distortion
            )

            if save_requested:
                if args.require_stationary_capture and not readiness.ready:
                    status_message = (
                        f"NOT SAVED: {readiness.rejection_reason}"
                    )
                    print(status_message)
                elif not detection.valid:
                    status_message = "NOT SAVED: ChArUco board not detected"
                    print(status_message)
                else:
                    try:
                        o_t_ee = eef_pose_to_matrix(
                            observation["eef_pos"], observation["eef_quat"]
                        )
                        path = writer.save(
                            # Keep the saved frame unannotated so board poses can
                            # be recomputed if its physical dimensions change.
                            image_bgr=image_bgr,
                            joint_pose=observation["joint_positions"],
                            o_t_ee=o_t_ee,
                            camera_matrix=camera_matrix,
                            distortion_coefficients=distortion,
                            detection=detection,
                            capture_metadata=_capture_metadata(
                                observation,
                                camera.calibration,
                                detector,
                                controller_state,
                                readiness,
                            ),
                        )
                        status_message = f"SAVED {path.name}"
                        print(
                            f"Saved {path} ({writer.pose_count}/"
                            f"{args.recommended_capture_count})"
                        )
                    except (OSError, ValueError) as exc:
                        status_message = f"SAVE FAILED: {exc}"
                        print(status_message, file=sys.stderr)
                status_message_until = time.monotonic() + 2.5
            elif undo_requested:
                removed = writer.undo_last_capture()
                if removed is None:
                    status_message = "NOTHING FROM THIS RUN TO UNDO"
                else:
                    status_message = f"REMOVED {removed.name}"
                    print(f"Removed {removed}")
                status_message_until = time.monotonic() + 2.5

            if time.monotonic() >= status_message_until:
                status_message = ""
            preview = _preview_image(
                annotated,
                detected=detection.valid,
                detected_corner_count=(
                    0 if detection.corners is None else len(detection.corners)
                ),
                minimum_pose_corners=detector.minimum_pose_corners,
                pose_count=writer.pose_count,
                recommended_count=args.recommended_capture_count,
                motion_status=(
                    readiness.status
                    if args.require_stationary_capture
                    else "CAPTURE MOTION GATE DISABLED"
                ),
                capture_ready=(
                    readiness.ready or not args.require_stationary_capture
                ),
                status_message=status_message,
            )
            if preview_enabled:
                try:
                    if not _show_preview(window_name, preview):
                        break
                except cv2.error as exc:
                    print(
                        f"OpenCV preview failed; continuing without it: {exc}"
                    )
                    preview_enabled = False

    except KeyboardInterrupt:
        print("Caught Ctrl+C; closing hand-eye capture")
    finally:
        try:
            cv2.destroyAllWindows()
        except cv2.error:
            pass
        resources = [agent]
        if env is not None:
            resources.append(env)
        else:
            resources.append(camera)
        resources.append(robot_client)
        cleanup_errors = _close_all(resources)
        for obj, error in cleanup_errors:
            print(
                f"Cleanup failed for {type(obj).__name__}: {error}",
                file=sys.stderr,
            )
        if cleanup_errors and sys.exc_info()[0] is None:
            raise RuntimeError(
                f"Failed to close {len(cleanup_errors)} resource(s)"
            ) from cleanup_errors[0][1]

    print(f"Captured {writer.pose_count} valid poses in {session_directory}")
    handeye_root = Path(args.board_params_path).expanduser().resolve().parents[1]
    compute_script = handeye_root / "scripts" / "compute_calibration.py"
    print("Run calibration with:")
    print(
        f"  python {shlex.quote(str(compute_script))} "
        f"--data {shlex.quote(str(session_directory))}"
    )


if __name__ == "__main__":
    main(tyro.cli(Args))
