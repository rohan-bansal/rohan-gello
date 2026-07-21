#!/usr/bin/env python3
"""Resumable batch pipeline: Zarr -> FoundationStereo -> SAM3 -> TAPIP3D.

Results are written in place under ``processed/tapip3d`` in each source Zarr.
Run the three stages separately with ``--stage stereo``, ``--stage sam``, and
``--stage tapip``, or run them in order with the default ``--stage all``.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import zarr
from zarr.codecs import BloscCodec, BloscShuffle

from zarr_to_tapip3d import (
    DEFAULT_SAM3_DIR,
    DEFAULT_SAM3_PYTHON,
    _align_rgb_to_left_ir,
    _foundation_runtime,
    _load_agentview_calibration,
    _sample_rows,
    _sam3_runtime,
)


SENTINEL = "__GELLO_BATCH__ "
DEFAULT_INPUT = Path("/home/rohan/dev/data_collection/peg_sweep/2026-07-15")
DEFAULT_CALIBRATIONS = Path(
    "/home/rohan/dev/gello_software/experiments/calibrations"
)
DEFAULT_TAPIP_DIR = Path("/home/rohan/dev/TAPIP3D")
DEFAULT_TAPIP_PYTHON = Path(
    "/home/rohan/miniconda3/envs/tapip3d/bin/python"
)
DEFAULT_TAPIP_CHECKPOINT = DEFAULT_TAPIP_DIR / "checkpoints/tapip3d_final.pth"
DEFAULT_PROMPTS = (
    "white brush with green handle",
    "vertical white rectangular prism",
    "gray pot",
    "robot end effector",
)

COMPRESSOR = BloscCodec(
    cname="zstd", clevel=3, shuffle=BloscShuffle.shuffle
)
STEREO_KEYS = (
    "video",
    "clean_depth",
    "intrinsics",
    "extrinsics",
    "source_camera_row",
    "source_sample_index",
    "source_timestamp_ms",
)
SAM_KEYS = (
    "sam3_masks",
    "sam3_instance_labels",
    "sam3_instance_counts",
    "sam3_exemplar_boxes",
    "query_points",
    "query_instance_labels",
)
TRACK_KEYS = ("tracks_3d", "track_visibilities")
SCHEMA = "gello_tapip3d_batch_v1"
OUTPUT_GROUP = "processed/tapip3d"
SHARED_STATE_DIR = ".tapip3d_batch"


class Worker:
    def __init__(self, command: list[str], cwd: Path):
        self.process = subprocess.Popen(
            command,
            cwd=cwd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        message = self._next_message()
        if self._status(message) != "ready":
            raise RuntimeError(f"Worker failed to start: {message}")

    @staticmethod
    def _status(message: dict[str, Any]) -> str | None:
        return message.get("status", message.get("event"))

    def _next_message(self) -> dict[str, Any]:
        assert self.process.stdout is not None
        for line in self.process.stdout:
            if line.startswith(SENTINEL):
                return json.loads(line[len(SENTINEL) :])
            print(line, end="", flush=True)
        code = self.process.poll()
        raise RuntimeError(f"Worker exited unexpectedly with code {code}")

    def run(self, job: dict[str, Any]) -> dict[str, Any]:
        assert self.process.stdin is not None
        self.process.stdin.write(json.dumps(job) + "\n")
        self.process.stdin.flush()
        while True:
            message = self._next_message()
            status = self._status(message)
            if status == "done" and str(message.get("id")) == str(job["id"]):
                return message
            if status == "error" and str(message.get("id")) == str(job["id"]):
                detail = message.get("message", message.get("error", "worker error"))
                raise RuntimeError(str(detail))

    def close(self) -> None:
        if self.process.stdin is not None and not self.process.stdin.closed:
            self.process.stdin.close()
        code = self.process.wait()
        if code:
            raise RuntimeError(f"Worker exited with code {code}")

    def __enter__(self) -> "Worker":
        return self

    def __exit__(self, exc_type: object, *_: object) -> None:
        if exc_type is None:
            self.close()
            return
        if self.process.poll() is not None:
            return
        self.process.terminate()
        try:
            self.process.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()


def _replace_array(group: Any, name: str, values: Any) -> None:
    array = np.asarray(values)
    if name in group:
        del group[name]
    if array.ndim == 0:
        chunks = ()
    elif array.shape[0] == 0:
        chunks = array.shape
    elif array.ndim >= 3:
        chunks = (min(4, array.shape[0]),) + array.shape[1:]
    else:
        chunks = (min(1024, array.shape[0]),) + array.shape[1:]
    group.create_array(
        name,
        data=array,
        chunks=chunks,
        compressors=[COMPRESSOR],
        overwrite=True,
    )


def _remove_keys(group: Any, keys: tuple[str, ...]) -> None:
    for key in keys:
        if key in group:
            del group[key]


def _stage_complete(
    group: Any,
    stage: str,
    keys: tuple[str, ...],
    expected_config: dict[str, Any] | None = None,
) -> bool:
    complete = bool(group.attrs.get(f"{stage}_complete", False)) and all(
        key in group for key in keys
    )
    if expected_config is not None:
        complete = complete and group.attrs.get(f"{stage}_config") == expected_config
    return complete


def _output_group(episode: Path, mode: str) -> Any:
    root = zarr.open_group(str(episode), mode=mode)
    if mode == "r":
        return root[OUTPUT_GROUP]
    return root.require_group(OUTPUT_GROUP)


def _output_stage_complete(
    episode: Path,
    stage: str,
    keys: tuple[str, ...],
    expected_config: dict[str, Any] | None = None,
) -> bool:
    try:
        group = _output_group(episode, "r")
    except KeyError:
        return False
    return _stage_complete(group, stage, keys, expected_config)


def _file_identity(path: Path) -> dict[str, Any]:
    resolved = path.expanduser().resolve()
    stat = resolved.stat()
    return {
        "path": str(resolved),
        "size": int(stat.st_size),
        "mtime_ns": int(stat.st_mtime_ns),
    }


def _mark_stage_pending(output: Path, stage: str) -> None:
    root = _output_group(output, "a")
    root.attrs[f"{stage}_complete"] = False
    if stage == "stereo":
        root.attrs["sam_complete"] = False
        root.attrs["tapip_complete"] = False
    elif stage == "sam":
        root.attrs["tapip_complete"] = False


def _copy_zarr_to_npy(array: Any, path: Path) -> None:
    output = np.lib.format.open_memmap(
        path, mode="w+", dtype=array.dtype, shape=array.shape
    )
    if array.ndim == 0:
        output[...] = array[...]
    else:
        for start in range(0, array.shape[0], 8):
            stop = min(start + 8, array.shape[0])
            output[start:stop] = array[start:stop]
    output.flush()
    del output


def _prepare_and_store_stereo(
    source: Path,
    output: Path,
    calibrations: Path,
    fps: float,
    z_far: float,
    worker: Worker,
    config: dict[str, Any],
) -> None:
    from gello.data_utils.zarr_episode_reader import GelloZarrEpisode

    episode = GelloZarrEpisode(source)
    camera = episode.root["cameras/agentview"]
    timestamps = camera["timestamps"]
    domain = timestamps.attrs.get("infrared_left_timestamp_domain")
    if domain != "timestamp_domain.global_time":
        raise ValueError(
            f"{source.name}: expected global_time left-IR timestamps, got {domain!r}"
        )
    all_timestamps = np.asarray(
        timestamps["infrared_left_timestamp_ms"][:], dtype=np.float64
    )
    rows = _sample_rows(all_timestamps, fps)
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
    base_t_color, calibration_serial = _load_agentview_calibration(calibrations)
    episode_serial = episode.camera_provenance("agentview")["serial_number"]
    if calibration_serial is not None and calibration_serial != episode_serial:
        raise ValueError(
            f"{source.name}: calibration serial {calibration_serial} != {episode_serial}"
        )
    left_ir_t_base = np.linalg.inv(base_t_color @ color_t_left_ir).astype(
        np.float32
    )

    with tempfile.TemporaryDirectory(
        prefix=f"gello_stereo_{source.stem}_"
    ) as temporary:
        work_dir = Path(temporary)
        for slot, row in enumerate(representative_rows):
            np.save(
                work_dir / f"{slot:06d}_left.npy",
                np.asarray(camera["infrared_left"][row], dtype=np.uint8),
            )
            np.save(
                work_dir / f"{slot:06d}_right.npy",
                np.asarray(camera["infrared_right"][row], dtype=np.uint8),
            )
        worker.run(
            {
                "id": source.stem,
                "work_dir": str(work_dir),
                "fx": float(left_intrinsics[0, 0]),
                "baseline": float(baseline),
                "z_far": z_far,
            }
        )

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
            shape=(len(rows), height, width, 3),
        )
        clean_depth = np.lib.format.open_memmap(
            work_dir / "clean_depth.npy",
            mode="w+",
            dtype=np.float32,
            shape=(len(rows), height, width),
        )
        intrinsics = np.lib.format.open_memmap(
            work_dir / "intrinsics.npy",
            mode="w+",
            dtype=np.float32,
            shape=(len(rows), 3, 3),
        )
        extrinsics = np.lib.format.open_memmap(
            work_dir / "extrinsics.npy",
            mode="w+",
            dtype=np.float32,
            shape=(len(rows), 4, 4),
        )
        intrinsics[:] = left_intrinsics
        extrinsics[:] = left_ir_t_base

        for output_index, (row, slot) in enumerate(zip(rows, depth_slots)):
            rgb = episode.rgb("agentview", int(sample_indices[row]))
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
            clean_depth[output_index] = aligned_depth
        for array in (video, clean_depth, intrinsics, extrinsics):
            array.flush()

        root = _output_group(output, "a")
        root.attrs["stereo_complete"] = False
        root.attrs["sam_complete"] = False
        root.attrs["tapip_complete"] = False
        _remove_keys(root, SAM_KEYS + TRACK_KEYS)
        _replace_array(root, "video", video)
        _replace_array(root, "clean_depth", clean_depth)
        _replace_array(root, "intrinsics", intrinsics)
        _replace_array(root, "extrinsics", extrinsics)
        _replace_array(root, "source_camera_row", rows.astype(np.int64))
        _replace_array(
            root, "source_sample_index", sample_indices[rows].astype(np.uint64)
        )
        _replace_array(root, "source_timestamp_ms", all_timestamps[rows])
        root.attrs.update(
            {
                "schema": SCHEMA,
                "source_zarr": str(source.resolve()),
                "fps": float(fps),
                "depth_units": "meters",
                "clean_depth_frame": "agentview_left_ir_optical",
                "extrinsics_convention": "robot_base_to_agentview_left_ir",
                "stereo_config": config,
                "stereo_complete": True,
            }
        )


def _select_shared_boxes(
    shared_dir: Path,
    outputs: list[Path],
    prompts: list[str],
    overwrite: bool,
) -> tuple[Path, np.ndarray]:
    shared_dir.mkdir(parents=True, exist_ok=True)
    config = shared_dir / "sam3_shared_exemplars.npz"
    boxes_path = shared_dir / "sam3_shared_boxes.npy"
    if config.exists() and not overwrite:
        with np.load(config, allow_pickle=False) as saved:
            saved_prompts = [str(x) for x in saved["prompts"]]
            boxes = np.asarray(saved["boxes"], dtype=np.float32)
        if saved_prompts != prompts:
            raise ValueError(
                "Saved SAM prompts differ; pass --overwrite-boxes to redraw"
            )
        np.save(boxes_path, boxes)
        return boxes_path, boxes

    if (
        sys.platform.startswith("linux")
        and not os.environ.get("DISPLAY")
        and not os.environ.get("WAYLAND_DISPLAY")
    ):
        raise RuntimeError("Cannot draw SAM3 boxes without a graphical display")

    first_output = next(
        (
            path
            for path in outputs
            if _output_stage_complete(path, "stereo", STEREO_KEYS)
        ),
        None,
    )
    if first_output is None:
        raise RuntimeError("No completed stereo dataset is available for box selection")
    root = _output_group(first_output, "r")
    frame_rgb = np.asarray(root["video"][0])
    frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
    height, width = frame_bgr.shape[:2]
    boxes = []
    print("Draw one box per prompt. Enter/Space accepts; Esc cancels.")
    try:
        for index, prompt in enumerate(prompts, start=1):
            selected = cv2.selectROI(
                f"SAM3 {index}/{len(prompts)}: {prompt}",
                frame_bgr,
                showCrosshair=True,
                fromCenter=False,
            )
            x, y, box_width, box_height = map(float, selected)
            if box_width <= 0.0 or box_height <= 0.0:
                raise RuntimeError(f"Box selection cancelled for prompt {prompt!r}")
            boxes.append(
                [x / width, y / height, box_width / width, box_height / height]
            )
    finally:
        cv2.destroyAllWindows()
    array = np.asarray(boxes, dtype=np.float32)
    np.save(boxes_path, array)
    np.savez_compressed(
        config,
        boxes=array,
        prompts=np.asarray(prompts, dtype=np.str_),
        frame_shape=np.asarray((height, width), dtype=np.int32),
        source=np.asarray(str(first_output), dtype=np.str_),
    )
    return boxes_path, array


def _write_sam_workdir(root: Any, work_dir: Path) -> None:
    _copy_zarr_to_npy(root["video"], work_dir / "video.npy")
    _copy_zarr_to_npy(root["clean_depth"], work_dir / "depths.npy")
    _copy_zarr_to_npy(root["intrinsics"], work_dir / "intrinsics.npy")
    _copy_zarr_to_npy(root["extrinsics"], work_dir / "extrinsics.npy")


def _store_sam_outputs(
    output: Path,
    work_dir: Path,
    boxes: np.ndarray,
    prompts: list[str],
    args: argparse.Namespace,
    config: dict[str, Any],
) -> None:
    root = _output_group(output, "a")
    root.attrs["sam_complete"] = False
    root.attrs["tapip_complete"] = False
    _remove_keys(root, TRACK_KEYS)
    for key in (
        "sam3_masks",
        "sam3_instance_labels",
        "sam3_instance_counts",
        "query_points",
        "query_instance_labels",
    ):
        _replace_array(root, key, np.load(work_dir / f"{key}.npy", mmap_mode="r"))
    _replace_array(root, "sam3_exemplar_boxes", boxes)
    root.attrs.update(
        {
            "sam3_prompts": prompts,
            "queries_per_instance": args.queries_per_instance,
            "dense_sam_prompts": args.dense_sam_prompt,
            "dense_queries_per_instance": args.dense_queries_per_instance,
            "dense_bottom_fraction": args.dense_bottom_fraction,
            "sam_config": config,
            "sam_complete": True,
        }
    )


def _write_tapip_workdir(root: Any, work_dir: Path) -> None:
    _copy_zarr_to_npy(root["video"], work_dir / "video.npy")
    _copy_zarr_to_npy(root["clean_depth"], work_dir / "clean_depth.npy")
    _copy_zarr_to_npy(root["intrinsics"], work_dir / "intrinsics.npy")
    _copy_zarr_to_npy(root["extrinsics"], work_dir / "extrinsics.npy")
    _copy_zarr_to_npy(root["query_points"], work_dir / "query_points.npy")


def _store_tapip_outputs(
    output: Path, work_dir: Path, config: dict[str, Any]
) -> None:
    root = _output_group(output, "a")
    root.attrs["tapip_complete"] = False
    _replace_array(
        root,
        "tracks_3d",
        np.load(work_dir / "tracks_3d.npy", mmap_mode="r"),
    )
    _replace_array(
        root,
        "track_visibilities",
        np.load(work_dir / "track_visibilities.npy", mmap_mode="r"),
    )
    root.attrs.update(
        {
            "tracks_frame": "robot_base",
            "tapip_config": config,
            "tapip_complete": True,
        }
    )


def _run_stereo_stage(
    sources: list[Path], outputs: list[Path], args: argparse.Namespace
) -> list[str]:
    foundation_dir, foundation_python, checkpoint = _foundation_runtime()
    shared_config = {
        "schema": SCHEMA,
        "fps": float(args.fps),
        "z_far": float(args.z_far),
        "valid_iters": int(args.valid_iters),
        "calibration": _file_identity(
            args.calibrations / "agentview_eye_to_hand.json"
        ),
        "foundation_checkpoint": _file_identity(checkpoint),
        "foundation_config": _file_identity(checkpoint.parent / "cfg.yaml"),
    }
    pending = []
    for source, output in zip(sources, outputs):
        config = {**shared_config, "source_zarr": str(source.resolve())}
        complete = _output_stage_complete(
            output,
            "stereo",
            STEREO_KEYS,
            config,
        )
        if args.overwrite_stereo or not complete:
            pending.append((source, output, config))
    if not pending:
        print("Stereo stage already complete for all episodes")
        return []

    command = [
        str(foundation_python),
        str(Path(__file__).with_name("foundation_stereo_batch_worker.py")),
        str(foundation_dir),
        str(checkpoint),
        "--valid-iters",
        str(args.valid_iters),
    ]
    failures = []
    with Worker(command, foundation_dir) as worker:
        for index, (source, output, config) in enumerate(pending, start=1):
            print(f"[stereo {index}/{len(pending)}] {source.name}")
            try:
                _mark_stage_pending(output, "stereo")
                _prepare_and_store_stereo(
                    source,
                    output,
                    args.calibrations,
                    args.fps,
                    args.z_far,
                    worker,
                    config,
                )
            except Exception as error:
                failures.append(f"{source.name}: {error}")
                print(f"ERROR: {failures[-1]}", file=sys.stderr)
                if args.fail_fast:
                    raise
    return failures


def _run_sam_stage(
    sources: list[Path], outputs: list[Path], args: argparse.Namespace
) -> list[str]:
    failures = []
    eligible = []
    for source, output in zip(sources, outputs):
        if not _output_stage_complete(output, "stereo", STEREO_KEYS):
            failures.append(f"{source.name}: stereo stage is incomplete")
            continue
        eligible.append((source, output))
    if not eligible:
        return failures

    boxes_path, boxes = _select_shared_boxes(
        args.shared_state_dir,
        outputs,
        args.sam_prompt,
        args.overwrite_boxes,
    )
    sam3_dir, sam3_python, checkpoint = _sam3_runtime()
    config = {
        "schema": SCHEMA,
        "sam3_dir": str(sam3_dir),
        "sam3_checkpoint": (
            _file_identity(checkpoint) if checkpoint is not None else None
        ),
        "prompts": list(args.sam_prompt),
        "exemplar_boxes_xywh": boxes.astype(float).tolist(),
        "confidence": float(args.sam3_confidence),
        "queries_per_instance": int(args.queries_per_instance),
        "dense_prompts": list(args.dense_sam_prompt),
        "dense_queries_per_instance": int(args.dense_queries_per_instance),
        "dense_bottom_fraction": float(args.dense_bottom_fraction),
    }
    pending = []
    for source, output in eligible:
        complete = _output_stage_complete(
            output,
            "sam",
            SAM_KEYS,
            config,
        )
        if args.overwrite_sam or args.overwrite_boxes or not complete:
            pending.append((source, output))
    if not pending:
        print("SAM stage already complete for all eligible episodes")
        return failures

    command = [
        str(sam3_python),
        str(Path(__file__).with_name("sam3_query_points.py")),
        "--server",
        "--sam3-dir",
        str(sam3_dir),
        "--boxes",
        str(boxes_path),
        "--queries-per-instance",
        str(args.queries_per_instance),
        "--dense-queries-per-instance",
        str(args.dense_queries_per_instance),
        "--dense-bottom-fraction",
        str(args.dense_bottom_fraction),
        "--confidence",
        str(args.sam3_confidence),
    ]
    for prompt in args.sam_prompt:
        command.extend(("--prompt", prompt))
    for prompt in args.dense_sam_prompt:
        command.extend(("--dense-prompt", prompt))
    if checkpoint is not None:
        command.extend(("--checkpoint", str(checkpoint)))

    with Worker(command, sam3_dir) as worker:
        for index, (source, output) in enumerate(pending, start=1):
            print(f"[sam {index}/{len(pending)}] {source.name}")
            try:
                _mark_stage_pending(output, "sam")
                root = _output_group(output, "r")
                with tempfile.TemporaryDirectory(
                    prefix=f"gello_sam_{source.stem}_"
                ) as temporary:
                    work_dir = Path(temporary)
                    _write_sam_workdir(root, work_dir)
                    worker.run({"id": source.stem, "work_dir": str(work_dir)})
                    _store_sam_outputs(
                        output,
                        work_dir,
                        boxes,
                        args.sam_prompt,
                        args,
                        config,
                    )
            except Exception as error:
                failures.append(f"{source.name}: {error}")
                print(f"ERROR: {failures[-1]}", file=sys.stderr)
                if args.fail_fast:
                    raise
    return failures


def _run_tapip_stage(
    sources: list[Path], outputs: list[Path], args: argparse.Namespace
) -> list[str]:
    config = {
        "schema": SCHEMA,
        "tapip_dir": str(args.tapip_dir),
        "checkpoint": _file_identity(args.tapip_checkpoint),
        "resolution_factor": int(args.resolution_factor),
        "num_iters": int(args.num_iters),
        "vis_threshold": float(args.vis_threshold),
    }
    pending = []
    failures = []
    for source, output in zip(sources, outputs):
        if not _output_stage_complete(output, "sam", SAM_KEYS):
            failures.append(f"{source.name}: SAM stage is incomplete")
            continue
        complete = _output_stage_complete(
            output,
            "tapip",
            TRACK_KEYS,
            config,
        )
        if args.overwrite_tapip or not complete:
            pending.append((source, output))
    if not pending:
        print("TAPIP stage already complete for all eligible episodes")
        return failures

    command = [
        str(args.tapip_python),
        str(Path(__file__).with_name("tapip3d_batch_worker.py")),
        str(args.tapip_dir),
        str(args.tapip_checkpoint),
        "--resolution-factor",
        str(args.resolution_factor),
        "--num-iters",
        str(args.num_iters),
        "--vis-threshold",
        str(args.vis_threshold),
    ]
    with Worker(command, args.tapip_dir) as worker:
        for index, (source, output) in enumerate(pending, start=1):
            print(f"[tapip {index}/{len(pending)}] {source.name}")
            try:
                _mark_stage_pending(output, "tapip")
                root = _output_group(output, "r")
                with tempfile.TemporaryDirectory(
                    prefix=f"gello_tapip_{source.stem}_"
                ) as temporary:
                    work_dir = Path(temporary)
                    _write_tapip_workdir(root, work_dir)
                    worker.run({"id": source.stem, "work_dir": str(work_dir)})
                    _store_tapip_outputs(output, work_dir, config)
            except Exception as error:
                failures.append(f"{source.name}: {error}")
                print(f"ERROR: {failures[-1]}", file=sys.stderr)
                if args.fail_fast:
                    raise
    return failures


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_dir", nargs="?", type=Path, default=DEFAULT_INPUT)
    parser.add_argument(
        "--calibrations", type=Path, default=DEFAULT_CALIBRATIONS
    )
    parser.add_argument(
        "--stage", choices=("all", "stereo", "sam", "tapip"), default="all"
    )
    parser.add_argument("--fps", type=float, default=15.0)
    parser.add_argument("--z-far", type=float, default=2.0)
    parser.add_argument("--valid-iters", type=int, default=32)
    parser.add_argument(
        "--sam-prompt",
        action="append",
        default=None,
        help=(
            "SAM object prompt; repeat to override the default set: "
            + "; ".join(DEFAULT_PROMPTS)
        ),
    )
    parser.add_argument("--sam3-confidence", type=float, default=0.5)
    parser.add_argument("--queries-per-instance", type=int, default=64)
    parser.add_argument(
        "--dense-sam-prompt",
        action="append",
        default=None,
        help=(
            "prompt receiving dense bottom-mask queries; defaults to "
            "'robot end effector' when that prompt is present"
        ),
    )
    parser.add_argument("--dense-queries-per-instance", type=int, default=128)
    parser.add_argument("--dense-bottom-fraction", type=float, default=0.5)
    parser.add_argument("--tapip-dir", type=Path, default=DEFAULT_TAPIP_DIR)
    parser.add_argument("--tapip-python", type=Path, default=DEFAULT_TAPIP_PYTHON)
    parser.add_argument(
        "--tapip-checkpoint", type=Path, default=DEFAULT_TAPIP_CHECKPOINT
    )
    parser.add_argument("--resolution-factor", type=int, default=1)
    parser.add_argument("--num-iters", type=int, default=6)
    parser.add_argument("--vis-threshold", type=float, default=0.9)
    parser.add_argument("--overwrite-stereo", action="store_true")
    parser.add_argument("--overwrite-sam", action="store_true")
    parser.add_argument("--overwrite-tapip", action="store_true")
    parser.add_argument("--overwrite-boxes", action="store_true")
    parser.add_argument("--fail-fast", action="store_true")
    args = parser.parse_args()

    args.input_dir = args.input_dir.expanduser().resolve()
    args.calibrations = args.calibrations.expanduser().resolve()
    args.shared_state_dir = args.input_dir / SHARED_STATE_DIR
    args.tapip_dir = args.tapip_dir.expanduser().resolve()
    args.tapip_python = args.tapip_python.expanduser().resolve()
    args.tapip_checkpoint = args.tapip_checkpoint.expanduser().resolve()
    args.sam_prompt = list(
        DEFAULT_PROMPTS if args.sam_prompt is None else args.sam_prompt
    )
    if args.dense_sam_prompt is None:
        args.dense_sam_prompt = (
            ["robot end effector"]
            if "robot end effector" in args.sam_prompt
            else []
        )
    else:
        args.dense_sam_prompt = list(args.dense_sam_prompt)
    if not args.input_dir.is_dir():
        parser.error(f"Input directory not found: {args.input_dir}")
    if args.stage in ("all", "stereo") and not args.calibrations.is_dir():
        parser.error(f"Calibrations directory not found: {args.calibrations}")
    if args.fps <= 0 or args.z_far <= 0 or args.valid_iters <= 0:
        parser.error("FPS, z-far, and valid-iters must be positive")
    if not 0.0 < args.sam3_confidence < 1.0:
        parser.error("--sam3-confidence must be between zero and one")
    if args.queries_per_instance <= 0 or args.dense_queries_per_instance <= 0:
        parser.error("Query counts must be positive")
    if not 0.0 < args.dense_bottom_fraction <= 1.0:
        parser.error("--dense-bottom-fraction must be in (0, 1]")
    unknown_dense = set(args.dense_sam_prompt).difference(args.sam_prompt)
    if unknown_dense:
        parser.error(
            "Dense prompts must exactly match SAM prompts: "
            + ", ".join(sorted(unknown_dense))
        )
    if not args.sam_prompt or any(not prompt.strip() for prompt in args.sam_prompt):
        parser.error("At least one non-empty --sam-prompt is required")
    if len(set(args.sam_prompt)) != len(args.sam_prompt):
        parser.error("--sam-prompt values must be unique")
    if args.resolution_factor <= 0 or args.num_iters <= 0:
        parser.error("Resolution factor and TAPIP iteration count must be positive")
    if not 0.0 <= args.vis_threshold <= 1.0:
        parser.error("--vis-threshold must be in [0, 1]")

    sources = sorted(args.input_dir.glob("*.zarr"))
    if not sources:
        parser.error(f"No .zarr episodes found in {args.input_dir}")
    outputs = sources
    print(
        f"Found {len(sources)} episodes; writing each in place under "
        f"{OUTPUT_GROUP}/"
    )

    failures = []
    if args.stage in ("all", "stereo"):
        failures.extend(_run_stereo_stage(sources, outputs, args))
    if args.stage in ("all", "sam"):
        failures.extend(_run_sam_stage(sources, outputs, args))
    if args.stage in ("all", "tapip"):
        failures.extend(_run_tapip_stage(sources, outputs, args))

    if failures:
        print(f"Completed with {len(failures)} failure(s):", file=sys.stderr)
        for failure in failures:
            print(f"  - {failure}", file=sys.stderr)
        raise SystemExit(1)
    print("Batch pipeline complete")


if __name__ == "__main__":
    main()
