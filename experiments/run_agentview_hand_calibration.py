"""Quest teleoperation with A-button agentview eye-to-hand captures."""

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

from gello.data_utils.eye_to_hand_calibration import (
    ArucoGridDetection,
    ArucoGridPoseDetector,
    EyeToHandDatasetWriter,
)
from gello.data_utils.handeye_capture import (
    CaptureReadiness,
    CaptureStabilityGate,
    RisingEdge,
    eef_pose_to_matrix,
    extract_color_calibration,
    rgb_to_bgr,
)
from gello.rl2_env import RobotEnv
from gello.robots.panda_deoxys_simple import PandaRobot


_REPOSITORY_ROOT = Path(__file__).resolve().parents[1]


@dataclass
class Args:
    hz: int = 30

    quest_translation_gain: float = 1.1
    quest_orientation_gain: float = 1.1
    quest_headset_yaw_degrees: float = 0.0
    gripper_close_percentage: float = 0.33

    agentview_camera_sn: str = "327122072658"
    camera_width: int = 1280
    camera_height: int = 720
    camera_fps: int = 30

    board_params_path: str = str(
        _REPOSITORY_ROOT / "config" / "agentview_aruco_gridboard.yaml"
    )
    data_dir: str = (
        "/home/rohan/dev/data_collection/agentview_hand_calibration"
    )
    session_name: Optional[str] = None
    recommended_capture_count: int = 20
    auto_capture: bool = True
    auto_capture_interval_seconds: float = 1.0
    auto_capture_min_translation_m: float = 0.005
    auto_capture_min_rotation_degrees: float = 2.0

    require_stationary_capture: bool = True
    capture_settle_seconds: float = 0.5
    max_capture_joint_speed: float = 0.05
    reset_robot_on_start: bool = False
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
    detector: ArucoGridPoseDetector,
    detection: ArucoGridDetection,
    controller_state: Optional[Mapping[str, Any]],
    readiness: CaptureReadiness,
    capture_source: str,
) -> dict[str, Any]:
    timing = dict(observation.get("observation_timing", {}))
    camera_read_time = observation.get("agentview_read_monotonic_time_ns")
    robot_read_time = timing.get("robot_read_start_monotonic_time_ns")
    camera_to_robot_read_ns = None
    if camera_read_time is not None and robot_read_time is not None:
        camera_to_robot_read_ns = int(robot_read_time) - int(camera_read_time)
    return {
        "capture_wall_time_ns": time.time_ns(),
        "capture_monotonic_time_ns": time.monotonic_ns(),
        "capture_source": capture_source,
        "camera_serial_number": camera_calibration.get("device", {}).get(
            "serial_number"
        ),
        "camera_stream": "color",
        "saved_image_color_order": "BGR",
        "camera_frame_number": observation.get(
            "agentview_rgb_frame_number"
        ),
        "camera_timestamp_ms": observation.get(
            "agentview_rgb_timestamp_ms"
        ),
        "camera_timestamp_domain": observation.get(
            "agentview_rgb_timestamp_domain"
        ),
        "camera_read_wall_time_ns": observation.get(
            "agentview_read_wall_time_ns"
        ),
        "camera_read_monotonic_time_ns": camera_read_time,
        "camera_to_robot_read_ns": camera_to_robot_read_ns,
        "observation_timing": timing,
        "control_enabled": bool(
            (controller_state or {}).get("engaged", False)
        ),
        "capture_stability": {
            "status": readiness.status,
            "max_joint_speed_rad_s": readiness.max_joint_speed,
            "settle_remaining_seconds": readiness.settle_remaining_seconds,
        },
        "board_parameters": detector.parameters,
        "board_detection": {
            "marker_ids": detection.marker_ids.reshape(-1).tolist(),
            "marker_count": detection.marker_count,
            "reprojection_error_px": detection.reprojection_error_px,
        },
        "matrix_conventions": {
            "base_T_gripper": (
                "point_base = base_T_gripper @ point_gripper"
            ),
            "camera_T_board": (
                "point_camera = camera_T_board @ point_board"
            ),
            "matrix_layout": "row_major",
        },
    }


def _preview_image(
    image_bgr: np.ndarray,
    detection: ArucoGridDetection,
    detector: ArucoGridPoseDetector,
    pose_count: int,
    recommended_count: int,
    motion_status: str,
    capture_ready: bool,
    controller_available: bool,
    status_message: str,
    auto_capture_interval_seconds: Optional[float],
) -> np.ndarray:
    output = image_bgr.copy()
    overlay_height = 170
    cv2.rectangle(
        output,
        (0, 0),
        (output.shape[1], overlay_height),
        (10, 18, 25),
        -1,
    )
    target_status = (
        "ARUCO GRIDBOARD DETECTED"
        if detection.valid
        else "ARUCO GRIDBOARD NOT READY"
    )
    target_status += (
        f" ({detection.marker_count}/{len(detector.board_marker_ids)} markers; "
        f"need {detector.minimum_markers}+)"
    )
    cv2.putText(
        output,
        target_status,
        (18, 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (80, 220, 80) if detection.valid else (70, 70, 245),
        2,
        cv2.LINE_AA,
    )
    reprojection = (
        "n/a"
        if detection.reprojection_error_px is None
        else f"{detection.reprojection_error_px:.2f}px"
    )
    cv2.putText(
        output,
        f"Reprojection RMS: {reprojection}   "
        f"Valid captures: {pose_count}/{recommended_count}",
        (18, 62),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        (235, 235, 235),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        output,
        (
            f"Auto: every {auto_capture_interval_seconds:.1f}s at each new "
            "settled pose   A: manual capture   B: undo"
            if auto_capture_interval_seconds is not None
            else "Release grip and tap A: capture   B: undo this run"
        ),
        (18, 92),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (210, 210, 210),
        1,
        cv2.LINE_AA,
    )
    if not controller_available:
        motion_status = "WAITING FOR RIGHT CONTROLLER"
        capture_ready = False
    cv2.putText(
        output,
        motion_status,
        (18, 122),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (80, 220, 80) if capture_ready else (60, 180, 255),
        2,
        cv2.LINE_AA,
    )
    detail = status_message
    if not detail and not detection.valid and detection.rejection_reason:
        detail = detection.rejection_reason
    if detail:
        cv2.putText(
            output,
            detail[:110],
            (18, 153),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (80, 220, 255),
            1,
            cv2.LINE_AA,
        )
    return output


def _show_preview(window_name: str, image_bgr: np.ndarray) -> bool:
    cv2.imshow(window_name, image_bgr)
    key = cv2.waitKey(1) & 0xFF
    visible = cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE)
    return visible >= 1.0 and key not in (27, ord("q"), ord("Q"))


def _pose_is_new(
    previous: Optional[np.ndarray],
    current: np.ndarray,
    minimum_translation_m: float,
    minimum_rotation_degrees: float,
) -> bool:
    if previous is None:
        return True
    translation = float(np.linalg.norm(current[:3, 3] - previous[:3, 3]))
    relative_rotation = previous[:3, :3].T @ current[:3, :3]
    rotation_degrees = float(
        np.rad2deg(np.linalg.norm(cv2.Rodrigues(relative_rotation)[0]))
    )
    return (
        translation >= minimum_translation_m
        or rotation_degrees >= minimum_rotation_degrees
    )


def main(args: Args) -> None:
    if args.recommended_capture_count < 3:
        raise ValueError("recommended_capture_count must be at least 3")
    if args.hz <= 0:
        raise ValueError("hz must be positive")
    if min(args.camera_width, args.camera_height, args.camera_fps) <= 0:
        raise ValueError("camera dimensions and FPS must be positive")
    if (
        not np.isfinite(args.robot_ready_timeout_seconds)
        or args.robot_ready_timeout_seconds <= 0.0
    ):
        raise ValueError("robot_ready_timeout_seconds must be positive")
    if args.auto_capture and (
        not np.isfinite(args.auto_capture_interval_seconds)
        or args.auto_capture_interval_seconds <= 0.0
    ):
        raise ValueError("auto_capture_interval_seconds must be positive")
    if (
        not np.isfinite(args.auto_capture_min_translation_m)
        or args.auto_capture_min_translation_m < 0.0
    ):
        raise ValueError("auto_capture_min_translation_m must be non-negative")
    if (
        not np.isfinite(args.auto_capture_min_rotation_degrees)
        or args.auto_capture_min_rotation_degrees < 0.0
    ):
        raise ValueError(
            "auto_capture_min_rotation_degrees must be non-negative"
        )

    session_directory = _session_directory(args)
    detector = ArucoGridPoseDetector(args.board_params_path)
    stability_gate = CaptureStabilityGate(
        settle_seconds=args.capture_settle_seconds,
        max_joint_speed=args.max_capture_joint_speed,
    )
    writer = None

    camera = None
    robot_client = None
    env = None
    agent = None
    preview_enabled = args.show_preview
    window_name = "GELLO agentview eye-to-hand calibration"
    status_message = ""
    status_message_until = 0.0

    try:
        from gello.cameras.realsense_camera import RealSenseCamera

        camera = RealSenseCamera(
            device_id=args.agentview_camera_sn,
            width=args.camera_width,
            height=args.camera_height,
            fps=args.camera_fps,
            enable_infrared=False,
            align_depth_to_color=False,
        )
        first_camera_frame = camera.read()
        camera_matrix, distortion = extract_color_calibration(
            camera.calibration,
            image_shape=first_camera_frame["rgb"].shape,
        )
        writer = EyeToHandDatasetWriter(
            session_directory,
            board_params_path=args.board_params_path,
            detector=detector,
            camera_calibration=camera.calibration,
            camera_fps=args.camera_fps,
            image_shape=first_camera_frame["rgb"].shape,
            expected_camera_serial=args.agentview_camera_sn,
        )
        if args.reset_robot_on_start:
            print(
                "Explicit reset requested: the Franka will move to its reset "
                "configuration before teleoperation."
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
            camera_dict={"agentview": camera},
            save_depth_obs=False,
        )
        agent = _create_quest_agent(args, robot_client)

        observation = env.get_obs()
        if observation["agentview_rgb"].shape != first_camera_frame["rgb"].shape:
            raise ValueError("Agentview frame resolution changed after startup")
        save_edge = RisingEdge()
        undo_edge = RisingEdge()
        last_saved_pose = None
        last_capture_time = float("-inf")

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

        print(f"\nAgentview eye-to-hand dataset: {session_directory}")
        print(
            "Keep the agentview camera and hand-mounted GridBoard rigid. "
            "Hold side grip to teleoperate, then release and let the arm settle."
        )
        if args.auto_capture:
            print(
                f"Auto-capture is enabled every "
                f"{args.auto_capture_interval_seconds:.1f}s for each valid, "
                "meaningfully new settled pose. A also captures manually."
            )
        else:
            print("Tap A to capture a valid settled pose.")
        print("B undoes the newest capture created during this run.")
        print(
            f"Capture at least {args.recommended_capture_count} poses with "
            "varied position, depth, roll, pitch, and yaw."
        )
        if args.require_stationary_capture:
            print(
                f"Capture gate: {args.capture_settle_seconds:.2f}s settle, "
                f"joint speed <= {args.max_capture_joint_speed:.3f} rad/s."
            )

        while True:
            controller_state = agent.get_controller_state()
            controller_available = controller_state is not None
            if controller_state is None:
                manual_save_requested = save_edge.update(False)
                undo_requested = undo_edge.update(False)
                observation = env.get_obs()
                engaged = False
            else:
                manual_save_requested = save_edge.update(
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
            image_bgr = rgb_to_bgr(observation["agentview_rgb"])
            detection = detector.detect(image_bgr, camera_matrix, distortion)
            annotated = detector.annotate(
                image_bgr,
                detection,
                camera_matrix,
                distortion,
            )

            base_t_gripper = eef_pose_to_matrix(
                observation["eef_pos"], observation["eef_quat"]
            )
            capture_ready = (
                readiness.ready or not args.require_stationary_capture
            )
            now = time.monotonic()
            auto_save_requested = (
                args.auto_capture
                and detection.valid
                and capture_ready
                and now - last_capture_time
                >= args.auto_capture_interval_seconds
                and _pose_is_new(
                    last_saved_pose,
                    base_t_gripper,
                    args.auto_capture_min_translation_m,
                    args.auto_capture_min_rotation_degrees,
                )
            )
            save_requested = manual_save_requested or auto_save_requested
            capture_source = "A_button" if manual_save_requested else "auto"

            if save_requested:
                if args.require_stationary_capture and not readiness.ready:
                    status_message = (
                        f"NOT SAVED: {readiness.rejection_reason}"
                    )
                    print(status_message)
                elif not detection.valid:
                    status_message = (
                        f"NOT SAVED: {detection.rejection_reason}"
                    )
                    print(status_message)
                else:
                    try:
                        path = writer.save(
                            image_bgr=image_bgr,
                            joint_pose=observation["joint_positions"],
                            base_t_gripper=base_t_gripper,
                            camera_matrix=camera_matrix,
                            distortion_coefficients=distortion,
                            detection=detection,
                            capture_metadata=_capture_metadata(
                                observation,
                                camera.calibration,
                                detector,
                                detection,
                                controller_state,
                                readiness,
                                capture_source,
                            ),
                        )
                        last_saved_pose = base_t_gripper.copy()
                        last_capture_time = now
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
                    last_saved_pose = base_t_gripper.copy()
                    last_capture_time = now
                status_message_until = time.monotonic() + 2.5

            if time.monotonic() >= status_message_until:
                status_message = ""
            preview = _preview_image(
                annotated,
                detection=detection,
                detector=detector,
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
                controller_available=controller_available,
                status_message=status_message,
                auto_capture_interval_seconds=(
                    args.auto_capture_interval_seconds
                    if args.auto_capture
                    else None
                ),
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
        print("Caught Ctrl+C; closing eye-to-hand capture")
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

    pose_count = 0 if writer is None else writer.pose_count
    print(f"Captured {pose_count} valid poses in {session_directory}")
    compute_script = _REPOSITORY_ROOT / "scripts" / (
        "compute_agentview_eye_to_hand.py"
    )
    print("Run eye-to-hand calibration with:")
    print(
        f"  python {shlex.quote(str(compute_script))} "
        f"--data-dir {shlex.quote(str(session_directory))}"
    )


if __name__ == "__main__":
    main(tyro.cli(Args))
