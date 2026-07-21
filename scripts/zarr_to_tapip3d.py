#!/usr/bin/env python3
"""Convert a GELLO Zarr episode to a 15 Hz TAPIP3D input NPZ."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np


DEFAULT_FOUNDATION_STEREO_DIR = Path(
    "/home/rohan/dev/psi_franka_teleop/FoundationStereo"
)
DEFAULT_FOUNDATION_STEREO_PYTHON = Path(
    "/home/rohan/miniconda3/envs/foundation_stereo/bin/python"
)
DEFAULT_CHECKPOINT_RELATIVE_PATH = Path(
    "pretrained_models/23-51-11/model_best_bp2-001.pth"
)
DEFAULT_SAM3_DIR = Path("/home/rohan/dev/sam3")
DEFAULT_SAM3_PYTHON = Path(
    "/home/rohan/miniconda3/envs/tapip3d/bin/python"
)


def _foundation_runtime() -> tuple[Path, Path, Path]:
    foundation_dir = Path(
        os.environ.get("FOUNDATION_STEREO_DIR", DEFAULT_FOUNDATION_STEREO_DIR)
    ).expanduser().resolve()
    foundation_python = Path(
        os.environ.get(
            "FOUNDATION_STEREO_PYTHON", DEFAULT_FOUNDATION_STEREO_PYTHON
        )
    ).expanduser().resolve()
    checkpoint = Path(
        os.environ.get(
            "FOUNDATION_STEREO_CHECKPOINT",
            foundation_dir / DEFAULT_CHECKPOINT_RELATIVE_PATH,
        )
    ).expanduser().resolve()
    for path, label in (
        (foundation_dir, "FoundationStereo directory"),
        (foundation_python, "FoundationStereo Python"),
        (checkpoint, "FoundationStereo checkpoint"),
        (checkpoint.parent / "cfg.yaml", "FoundationStereo config"),
    ):
        if not path.exists():
            raise FileNotFoundError(f"{label} not found: {path}")
    return foundation_dir, foundation_python, checkpoint


def _sam3_runtime() -> tuple[Path, Path, Path | None]:
    sam3_dir = Path(
        os.environ.get("SAM3_DIR", DEFAULT_SAM3_DIR)
    ).expanduser().resolve()
    sam3_python = Path(
        os.environ.get("SAM3_PYTHON", DEFAULT_SAM3_PYTHON)
    ).expanduser().resolve()
    checkpoint_value = os.environ.get("SAM3_CHECKPOINT")
    checkpoint = (
        Path(checkpoint_value).expanduser().resolve()
        if checkpoint_value
        else None
    )
    for path, label in (
        (sam3_dir, "SAM3 directory"),
        (sam3_python, "SAM3 Python"),
    ):
        if not path.exists():
            raise FileNotFoundError(f"{label} not found: {path}")
    if checkpoint is not None and not checkpoint.is_file():
        raise FileNotFoundError(f"SAM3 checkpoint not found: {checkpoint}")
    return sam3_dir, sam3_python, checkpoint


def _select_sam3_boxes(video_path: Path) -> np.ndarray:
    if (
        sys.platform.startswith("linux")
        and not os.environ.get("DISPLAY")
        and not os.environ.get("WAYLAND_DISPLAY")
    ):
        raise RuntimeError("Cannot draw SAM3 boxes without a graphical display")

    video = np.load(video_path, mmap_mode="r")
    if video.ndim != 4 or video.shape[-1] != 3 or len(video) == 0:
        raise ValueError(f"Invalid video array for SAM3 box selection: {video.shape}")
    frame = cv2.cvtColor(np.asarray(video[0]), cv2.COLOR_RGB2BGR)
    title = "SAM3 exemplars: draw box, Enter/Space; Esc when finished"
    print(
        "Draw a positive exemplar box around each target object. "
        "Press Enter/Space after each box, then Esc when finished."
    )
    try:
        selected = cv2.selectROIs(
            title,
            frame,
            showCrosshair=True,
            fromCenter=False,
        )
    finally:
        cv2.destroyAllWindows()

    boxes = np.asarray(selected, dtype=np.float32).reshape(-1, 4)
    boxes = boxes[(boxes[:, 2] > 0.0) & (boxes[:, 3] > 0.0)]
    if not len(boxes):
        raise RuntimeError("SAM3 box selection was cancelled or empty")
    height, width = frame.shape[:2]
    boxes[:, 0] = np.clip(boxes[:, 0] / width, 0.0, 1.0)
    boxes[:, 1] = np.clip(boxes[:, 1] / height, 0.0, 1.0)
    boxes[:, 2] = np.clip(boxes[:, 2] / width, 0.0, 1.0 - boxes[:, 0])
    boxes[:, 3] = np.clip(boxes[:, 3] / height, 0.0, 1.0 - boxes[:, 1])
    if np.any(boxes[:, 2:] <= 0.0):
        raise ValueError("A selected SAM3 box lies outside the first frame")
    return boxes


def _run_sam3(work_dir: Path, args: argparse.Namespace) -> dict[str, np.ndarray]:
    sam3_dir, sam3_python, sam3_checkpoint = _sam3_runtime()
    command = [
        str(sam3_python),
        str(Path(__file__).with_name("sam3_query_points.py")),
        str(work_dir),
        str(sam3_dir),
        "--queries-per-instance",
        str(args.queries_per_instance),
        "--confidence",
        f"{args.sam3_confidence:.17g}",
    ]
    for prompt in args.sam_prompt:
        command.extend(("--prompt", prompt))
    for prompt in args.dense_sam_prompt:
        command.extend(("--dense-prompt", prompt))
    command.extend(
        (
            "--dense-queries-per-instance",
            str(args.dense_queries_per_instance),
            "--dense-bottom-fraction",
            f"{args.dense_bottom_fraction:.17g}",
        )
    )
    if args.draw_sam_boxes:
        boxes_path = work_dir / "sam3_exemplar_boxes.npy"
        np.save(boxes_path, _select_sam3_boxes(work_dir / "video.npy"))
        command.extend(("--boxes", str(boxes_path)))
    if sam3_checkpoint is not None:
        command.extend(("--checkpoint", str(sam3_checkpoint)))
    subprocess.run(command, check=True, cwd=sam3_dir)
    arrays = {
        "query_points": np.load(
            work_dir / "query_points.npy", mmap_mode="r"
        ),
        "sam3_masks": np.load(work_dir / "sam3_masks.npy", mmap_mode="r"),
        "sam3_instance_labels": np.load(
            work_dir / "sam3_instance_labels.npy", mmap_mode="r"
        ),
        "sam3_instance_counts": np.load(
            work_dir / "sam3_instance_counts.npy", mmap_mode="r"
        ),
    }
    if args.draw_sam_boxes:
        arrays["sam3_exemplar_boxes"] = np.load(
            work_dir / "sam3_exemplar_boxes.npy", mmap_mode="r"
        )
    return arrays


def _save_npz(output: Path, arrays: dict[str, np.ndarray]) -> None:
    with tempfile.NamedTemporaryFile(
        dir=output.parent, suffix=".npz", delete=False
    ) as temporary:
        temporary_path = Path(temporary.name)
    try:
        np.savez_compressed(temporary_path, **arrays)
        os.replace(temporary_path, output)
    except BaseException:
        temporary_path.unlink(missing_ok=True)
        raise


def _reuse_existing_output(
    output: Path, args: argparse.Namespace
) -> bool:
    if not output.is_file():
        return False
    required = {"video", "depths", "intrinsics", "extrinsics"}
    with np.load(output, allow_pickle=False) as existing:
        if not required.issubset(existing.files):
            return False
        existing_keys = [
            key
            for key in existing.files
            if key
            not in {
                "query_points",
                "sam3_masks",
                "sam3_instance_labels",
                "sam3_instance_counts",
                "sam3_exemplar_boxes",
            }
        ]
        if not args.sam_prompt:
            print(f"Reusing complete output; nothing to regenerate: {output}")
            return True

        print(f"Reusing RGB/depth data from {output}; skipping FoundationStereo")
        with tempfile.TemporaryDirectory(
            prefix="gello_tapip3d_reuse_"
        ) as temporary:
            work_dir = Path(temporary)
            arrays: dict[str, np.ndarray] = {}
            for index, key in enumerate(existing_keys):
                filename = f"existing_{index}.npy"
                if key in required:
                    filename = f"{key}.npy"
                path = work_dir / filename
                np.save(path, existing[key])
                arrays[key] = np.load(path, mmap_mode="r")

            arrays.update(_run_sam3(work_dir, args))
            _save_npz(output, arrays)

    print(f"Updated SAM3 masks and query points in {output}")
    return True


def _sample_rows(timestamps_ms: np.ndarray, fps: float) -> np.ndarray:
    timestamps = np.asarray(timestamps_ms, dtype=np.float64)
    if timestamps.ndim != 1 or timestamps.size == 0:
        raise ValueError("Agentview has no left-IR timestamps")
    if not np.all(np.isfinite(timestamps)):
        raise ValueError("Agentview left-IR timestamps contain non-finite values")
    if np.any(np.diff(timestamps) < 0.0):
        raise ValueError("Agentview left-IR timestamps are not monotonic")

    period_ms = 1000.0 / fps
    row_offset = 0
    # Recorded episodes contain one camera-startup frame followed by a roughly
    # one-second gap. Do not turn that isolated frame into repeated video.
    if timestamps.size > 1 and timestamps[1] - timestamps[0] > 2.0 * period_ms:
        timestamps = timestamps[1:]
        row_offset = 1
    count = int(np.floor((timestamps[-1] - timestamps[0]) / period_ms)) + 1
    targets = timestamps[0] + period_ms * np.arange(count, dtype=np.float64)
    right = np.searchsorted(timestamps, targets, side="left")
    right = np.clip(right, 0, timestamps.size - 1)
    left = np.maximum(right - 1, 0)
    use_right = np.abs(timestamps[right] - targets) < np.abs(
        timestamps[left] - targets
    )
    return np.where(use_right, right, left).astype(np.int64) + row_offset


def _load_agentview_calibration(
    calibrations_dir: Path,
) -> tuple[np.ndarray, str | None]:
    path = calibrations_dir / "agentview_eye_to_hand.json"
    with path.open("r", encoding="utf-8") as stream:
        calibration = json.load(stream)
    base_t_color = np.asarray(calibration["base_T_camera"], dtype=np.float64)
    if base_t_color.shape != (4, 4) or not np.all(np.isfinite(base_t_color)):
        raise ValueError(f"Invalid base_T_camera in {path}")
    camera = calibration.get("input_dataset", {}).get("camera", {})
    serial = camera.get("serial_number")
    return base_t_color, str(serial) if serial is not None else None


def _align_rgb_to_left_ir(
    rgb: np.ndarray,
    depth: np.ndarray,
    normalized_x: np.ndarray,
    normalized_y: np.ndarray,
    color_t_left_ir: np.ndarray,
    color_intrinsics: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    depth = np.asarray(depth, dtype=np.float32).copy()
    valid = np.isfinite(depth) & (depth > 0.0)

    x_ir = normalized_x * depth
    y_ir = normalized_y * depth
    rotation = color_t_left_ir[:3, :3].astype(np.float32)
    translation = color_t_left_ir[:3, 3].astype(np.float32)
    x_color = (
        rotation[0, 0] * x_ir
        + rotation[0, 1] * y_ir
        + rotation[0, 2] * depth
        + translation[0]
    )
    y_color = (
        rotation[1, 0] * x_ir
        + rotation[1, 1] * y_ir
        + rotation[1, 2] * depth
        + translation[1]
    )
    z_color = (
        rotation[2, 0] * x_ir
        + rotation[2, 1] * y_ir
        + rotation[2, 2] * depth
        + translation[2]
    )
    valid &= np.isfinite(z_color) & (z_color > 0.0)

    safe_z = np.where(valid, z_color, 1.0)
    color_intrinsics = color_intrinsics.astype(np.float32)
    map_x = (
        color_intrinsics[0, 0] * x_color / safe_z
        + color_intrinsics[0, 2]
    ).astype(np.float32)
    map_y = (
        color_intrinsics[1, 1] * y_color / safe_z
        + color_intrinsics[1, 2]
    ).astype(np.float32)
    height, width = rgb.shape[:2]
    valid &= (
        np.isfinite(map_x)
        & np.isfinite(map_y)
        & (map_x >= 0.0)
        & (map_x <= width - 1)
        & (map_y >= 0.0)
        & (map_y <= height - 1)
    )
    map_x[~valid] = -1.0
    map_y[~valid] = -1.0

    aligned_rgb = cv2.remap(
        np.ascontiguousarray(rgb),
        map_x,
        map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
    )
    aligned_rgb[~valid] = 0
    depth[~valid] = 0.0
    return aligned_rgb.astype(np.uint8, copy=False), depth


def _run_foundation_worker(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("work_dir", type=Path)
    parser.add_argument("foundation_dir", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("fx", type=float)
    parser.add_argument("baseline", type=float)
    parser.add_argument("z_far", type=float)
    parser.add_argument("valid_iters", type=int)
    args = parser.parse_args(argv)

    sys.path.insert(0, str(args.foundation_dir))
    import torch
    from omegaconf import OmegaConf

    from core.foundation_stereo import FoundationStereo
    from core.utils.utils import InputPadder

    if not torch.cuda.is_available():
        raise RuntimeError("FoundationStereo requires a CUDA GPU")
    config = OmegaConf.load(str(args.checkpoint.parent / "cfg.yaml"))
    if "vit_size" not in config:
        config["vit_size"] = "vitl"
    config["valid_iters"] = args.valid_iters

    torch.manual_seed(0)
    torch.autograd.set_grad_enabled(False)
    model = FoundationStereo(config)
    checkpoint = torch.load(args.checkpoint)
    model.load_state_dict(checkpoint["model"])
    model.cuda().eval()

    left_files = sorted(args.work_dir.glob("*_left.npy"))
    if not left_files:
        raise ValueError("No stereo frames were prepared")
    for index, left_file in enumerate(left_files):
        prefix = left_file.name.removesuffix("_left.npy")
        right_file = args.work_dir / f"{prefix}_right.npy"
        left = np.load(left_file)
        right = np.load(right_file)
        if left.shape != right.shape or left.ndim != 2:
            raise ValueError(f"Invalid stereo pair {left_file}, {right_file}")
        height, width = left.shape
        left_rgb = np.repeat(left[:, :, None], 3, axis=2)
        right_rgb = np.repeat(right[:, :, None], 3, axis=2)
        image0 = (
            torch.as_tensor(left_rgb).cuda().float()[None].permute(0, 3, 1, 2)
        )
        image1 = (
            torch.as_tensor(right_rgb).cuda().float()[None].permute(0, 3, 1, 2)
        )
        padder = InputPadder(image0.shape, divis_by=32, force_square=False)
        image0, image1 = padder.pad(image0, image1)
        with torch.inference_mode(), torch.cuda.amp.autocast(True):
            disparity = model.forward(
                image0, image1, iters=args.valid_iters, test_mode=True
            )
        disparity = padder.unpad(disparity.float())
        disparity = disparity.cpu().numpy().reshape(height, width)

        _, xx = np.meshgrid(
            np.arange(height), np.arange(width), indexing="ij"
        )
        disparity[xx - disparity < 0] = np.inf
        depth = (args.fx * args.baseline / disparity).astype(np.float32)
        depth[
            ~np.isfinite(depth) | (depth <= 0.0) | (depth > args.z_far)
        ] = 0.0
        np.save(args.work_dir / f"{prefix}_depth.npy", depth)
        print(
            f"FoundationStereo {index + 1}/{len(left_files)}",
            flush=True,
        )


def _run_parent(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Sample agentview at 15 Hz, run FoundationStereo, and write a "
            "TAPIP3D NPZ."
        )
    )
    parser.add_argument("zarr", type=Path)
    parser.add_argument("calibrations", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--fps", type=float, default=15.0)
    parser.add_argument("--z-far", type=float, default=2.0)
    parser.add_argument("--valid-iters", type=int, default=32)
    parser.add_argument(
        "--sam-prompt",
        action="append",
        default=[],
        help="SAM3 text prompt; repeat for multiple prompts",
    )
    parser.add_argument(
        "--draw-sam-boxes",
        action="store_true",
        help=(
            "draw positive exemplar boxes on the first aligned RGB frame; "
            "SAM3 combines them with --sam-prompt"
        ),
    )
    parser.add_argument(
        "--queries-per-instance",
        "--queries-per-frame",
        dest="queries_per_instance",
        type=int,
        default=4,
        help="3D query points sampled once per persistent SAM3 instance",
    )
    parser.add_argument(
        "--dense-sam-prompt",
        action="append",
        default=[],
        help=(
            "exact --sam-prompt whose instance should receive denser queries "
            "in the bottom of its mask"
        ),
    )
    parser.add_argument("--dense-queries-per-instance", type=int, default=16)
    parser.add_argument("--dense-bottom-fraction", type=float, default=0.5)
    parser.add_argument("--sam3-confidence", type=float, default=0.5)
    args = parser.parse_args(argv)
    if not np.isfinite(args.fps) or args.fps <= 0.0:
        parser.error("--fps must be positive")
    if not np.isfinite(args.z_far) or args.z_far <= 0.0:
        parser.error("--z-far must be positive")
    if args.valid_iters <= 0:
        parser.error("--valid-iters must be positive")
    if args.queries_per_instance <= 0:
        parser.error("--queries-per-instance must be positive")
    if args.dense_queries_per_instance <= 0:
        parser.error("--dense-queries-per-instance must be positive")
    if not 0.0 < args.dense_bottom_fraction <= 1.0:
        parser.error("--dense-bottom-fraction must be in (0, 1]")
    if not 0.0 < args.sam3_confidence < 1.0:
        parser.error("--sam3-confidence must be between zero and one")
    if any(not prompt.strip() for prompt in args.sam_prompt):
        parser.error("--sam-prompt cannot be empty")
    if args.draw_sam_boxes and not args.sam_prompt:
        parser.error("--draw-sam-boxes requires at least one --sam-prompt")
    if args.dense_sam_prompt and not args.draw_sam_boxes:
        parser.error("--dense-sam-prompt requires --draw-sam-boxes")
    unknown_dense_prompts = set(args.dense_sam_prompt).difference(args.sam_prompt)
    if unknown_dense_prompts:
        parser.error(
            "--dense-sam-prompt must exactly match a --sam-prompt: "
            + ", ".join(sorted(unknown_dense_prompts))
        )

    output = args.output.expanduser().resolve()
    if output.suffix.lower() != ".npz":
        output = Path(f"{output}.npz")
    output.parent.mkdir(parents=True, exist_ok=True)
    if _reuse_existing_output(output, args):
        return

    from gello.data_utils.zarr_episode_reader import GelloZarrEpisode

    episode = GelloZarrEpisode(args.zarr)
    camera = episode.root["cameras/agentview"]
    timestamps = camera["timestamps"]
    timestamp_domain = timestamps.attrs.get(
        "infrared_left_timestamp_domain"
    )
    if timestamp_domain != "timestamp_domain.global_time":
        raise ValueError(
            "Agentview left-IR timestamps must use global_time; found "
            f"{timestamp_domain!r}"
        )
    rows = _sample_rows(timestamps["infrared_left_timestamp_ms"][:], args.fps)
    sample_indices = np.asarray(camera["sample_index"][:], dtype=np.uint64)

    left_numbers = np.asarray(timestamps["infrared_left_frame_number"][:])
    right_numbers = np.asarray(timestamps["infrared_right_frame_number"][:])
    unique_by_frame: dict[tuple[int, int], int] = {}
    representative_rows: list[int] = []
    depth_slots = np.empty(rows.size, dtype=np.int64)
    for output_index, row in enumerate(rows):
        key = (int(left_numbers[row]), int(right_numbers[row]))
        slot = unique_by_frame.get(key)
        if slot is None:
            slot = len(representative_rows)
            unique_by_frame[key] = slot
            representative_rows.append(int(row))
        depth_slots[output_index] = slot

    stereo_intrinsics, baseline = episode.stereo_calibration("agentview")
    left_intrinsics = stereo_intrinsics.matrix.astype(np.float32)
    color_intrinsics = episode.stream_intrinsics(
        "agentview", "color"
    ).matrix.astype(np.float32)
    color_t_left_ir = episode.optical_transform("agentview")
    base_t_color, calibration_serial = _load_agentview_calibration(
        args.calibrations.expanduser().resolve()
    )
    episode_serial = episode.camera_provenance("agentview")["serial_number"]
    if calibration_serial is not None and calibration_serial != episode_serial:
        raise ValueError(
            "Agentview calibration serial does not match the Zarr episode: "
            f"{calibration_serial} != {episode_serial}"
        )
    base_t_left_ir = base_t_color @ color_t_left_ir
    # TAPIP3D uses world-to-camera extrinsics. Franka base is the world frame.
    left_ir_t_base = np.linalg.inv(base_t_left_ir).astype(np.float32)

    foundation_dir, foundation_python, checkpoint = _foundation_runtime()

    print(
        f"Selected {rows.size} frames at {args.fps:g} Hz "
        f"({len(representative_rows)} unique stereo frames)."
    )
    with tempfile.TemporaryDirectory(prefix="gello_tapip3d_") as temporary:
        work_dir = Path(temporary)
        for slot, row in enumerate(representative_rows):
            left = np.asarray(camera["infrared_left"][row], dtype=np.uint8)
            right = np.asarray(camera["infrared_right"][row], dtype=np.uint8)
            np.save(work_dir / f"{slot:06d}_left.npy", left)
            np.save(work_dir / f"{slot:06d}_right.npy", right)

        command = [
            str(foundation_python),
            str(Path(__file__).resolve()),
            "_foundation_worker",
            str(work_dir),
            str(foundation_dir),
            str(checkpoint),
            f"{left_intrinsics[0, 0]:.17g}",
            f"{baseline:.17g}",
            f"{args.z_far:.17g}",
            str(args.valid_iters),
        ]
        subprocess.run(command, check=True, cwd=foundation_dir)

        first_depth = np.load(work_dir / "000000_depth.npy", mmap_mode="r")
        height, width = first_depth.shape
        grid_x, grid_y = np.meshgrid(
            np.arange(width, dtype=np.float32),
            np.arange(height, dtype=np.float32),
        )
        normalized_x = (grid_x - left_intrinsics[0, 2]) / left_intrinsics[0, 0]
        normalized_y = (grid_y - left_intrinsics[1, 2]) / left_intrinsics[1, 1]

        video = np.lib.format.open_memmap(
            work_dir / "video.npy",
            mode="w+",
            dtype=np.uint8,
            shape=(rows.size, height, width, 3),
        )
        depths = np.lib.format.open_memmap(
            work_dir / "depths.npy",
            mode="w+",
            dtype=np.float32,
            shape=(rows.size, height, width),
        )
        intrinsics = np.lib.format.open_memmap(
            work_dir / "intrinsics.npy",
            mode="w+",
            dtype=np.float32,
            shape=(rows.size, 3, 3),
        )
        extrinsics = np.lib.format.open_memmap(
            work_dir / "extrinsics.npy",
            mode="w+",
            dtype=np.float32,
            shape=(rows.size, 4, 4),
        )
        intrinsics[:] = left_intrinsics
        extrinsics[:] = left_ir_t_base

        for output_index, (row, slot) in enumerate(zip(rows, depth_slots)):
            sample_index = int(sample_indices[row])
            rgb = episode.rgb("agentview", sample_index)
            depth = np.load(
                work_dir / f"{slot:06d}_depth.npy", mmap_mode="r"
            )
            aligned_rgb, aligned_depth = _align_rgb_to_left_ir(
                rgb,
                depth,
                normalized_x,
                normalized_y,
                color_t_left_ir,
                color_intrinsics,
            )
            video[output_index] = aligned_rgb
            depths[output_index] = aligned_depth
            if (output_index + 1) % 15 == 0 or output_index + 1 == rows.size:
                print(f"Aligned {output_index + 1}/{rows.size}", flush=True)

        video.flush()
        depths.flush()
        intrinsics.flush()
        extrinsics.flush()

        base_arrays = {
            "video": video,
            "depths": depths,
            "intrinsics": intrinsics,
            "extrinsics": extrinsics,
        }
        extra_arrays = {}
        if args.sam_prompt:
            # Preserve the expensive FoundationStereo/alignment result before
            # launching SAM. A failed SAM run can then resume from this NPZ.
            _save_npz(output, base_arrays)
            print(
                f"Saved pre-SAM FoundationStereo checkpoint to {output}",
                flush=True,
            )
            extra_arrays = _run_sam3(work_dir, args)

        _save_npz(
            output,
            {
                **base_arrays,
                **extra_arrays,
            },
        )

    print(f"Saved {output}")
    print(f"video: {video.shape} uint8")
    print(f"depths: {depths.shape} float32")
    print(f"intrinsics: {intrinsics.shape} float32")
    print(f"extrinsics: {extrinsics.shape} float32")
    if args.sam_prompt:
        print(f"query_points: {extra_arrays['query_points'].shape} float32")
        print(f"sam3_masks: {extra_arrays['sam3_masks'].shape} uint8")
        print(
            "sam3_instance_labels: "
            f"{extra_arrays['sam3_instance_labels'].shape} uint16"
        )


def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] == "_foundation_worker":
        _run_foundation_worker(sys.argv[2:])
    else:
        _run_parent(sys.argv[1:])


if __name__ == "__main__":
    main()
