#!/usr/bin/env python3
"""Track text/box-prompted SAM3 instances and create TAPIP3D queries."""

from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
import types
from pathlib import Path
from typing import Any

import numpy as np


SENTINEL = "__GELLO_BATCH__ "


def _emit(event: str, **payload: Any) -> None:
    print(
        SENTINEL + json.dumps({"event": event, **payload}, sort_keys=True),
        flush=True,
    )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    # Keep the original two-positionals interface for one-shot use. Server mode
    # has no initial work directory and uses the explicit --sam3-dir instead.
    parser.add_argument("work_dir", type=Path, nargs="?")
    parser.add_argument("sam3_dir_pos", metavar="sam3_dir", type=Path, nargs="?")
    parser.add_argument("--server", action="store_true")
    parser.add_argument("--sam3-dir", dest="sam3_dir_option", type=Path)
    parser.add_argument("--prompt", action="append", required=True)
    parser.add_argument("--dense-prompt", action="append", default=[])
    parser.add_argument("--boxes", type=Path, default=None)
    parser.add_argument(
        "--queries-per-instance",
        "--queries-per-frame",
        dest="queries_per_instance",
        type=int,
        default=4,
    )
    parser.add_argument("--confidence", type=float, default=0.5)
    parser.add_argument("--dense-queries-per-instance", type=int, default=16)
    parser.add_argument("--dense-bottom-fraction", type=float, default=0.5)
    parser.add_argument("--checkpoint", type=Path, default=None)
    args = parser.parse_args()

    if args.queries_per_instance <= 0:
        parser.error("--queries-per-instance must be positive")
    if args.dense_queries_per_instance <= 0:
        parser.error("--dense-queries-per-instance must be positive")
    if not 0.0 < args.dense_bottom_fraction <= 1.0:
        parser.error("--dense-bottom-fraction must be in (0, 1]")
    unknown_dense_prompts = set(args.dense_prompt).difference(args.prompt)
    if unknown_dense_prompts:
        parser.error(
            "--dense-prompt must match --prompt: "
            + ", ".join(sorted(unknown_dense_prompts))
        )

    args.sam3_dir = args.sam3_dir_option or args.sam3_dir_pos
    if args.sam3_dir is None:
        if args.server:
            parser.error("server mode requires --sam3-dir")
        parser.error("sam3_dir is required")
    if args.server:
        if args.work_dir is not None or args.sam3_dir_pos is not None:
            parser.error(
                "server mode takes no positional paths; pass SAM3 with --sam3-dir"
            )
    elif args.work_dir is None:
        parser.error("work_dir is required outside server mode")
    return args


def _load_boxes(args: argparse.Namespace) -> np.ndarray | None:
    if args.boxes is None:
        return None
    boxes = np.asarray(np.load(args.boxes), dtype=np.float32)
    if boxes.ndim != 2 or boxes.shape[1] != 4 or not len(boxes):
        raise ValueError("SAM3 boxes must have shape (N, 4)")
    if len(boxes) != len(args.prompt):
        raise ValueError(
            "Draw exactly one SAM3 box per --prompt, in the same order: "
            f"got {len(boxes)} boxes and {len(args.prompt)} prompts"
        )
    if not np.all(np.isfinite(boxes)) or np.any(boxes < 0.0):
        raise ValueError("SAM3 boxes contain invalid coordinates")
    if np.any(boxes[:, :2] + boxes[:, 2:] > 1.0 + 1e-6):
        raise ValueError("SAM3 normalized xywh boxes extend outside the frame")
    return boxes


def _build_predictor(args: argparse.Namespace, boxes: np.ndarray | None):
    # SAM3 still imports this legacy setuptools module. The explicit BPE path
    # below means an import-compatible shim is sufficient when it is absent.
    try:
        import pkg_resources  # noqa: F401
    except ModuleNotFoundError:
        sys.modules["pkg_resources"] = types.ModuleType("pkg_resources")

    # Reduce allocator fragmentation during long video propagation.
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    sys.path.insert(0, str(args.sam3_dir))
    import cv2
    import torch
    from sam3 import build_sam3_predictor

    if not torch.cuda.is_available():
        raise RuntimeError("SAM3 requires a CUDA GPU")

    predictor_kwargs = {
        "version": "sam3.1",
        "bpe_path": str(args.sam3_dir / "sam3/assets/bpe_simple_vocab_16e6.txt.gz"),
        "compile": False,
        "warm_up": False,
        "use_fa3": False,
        "async_loading_frames": True,
        "max_num_objects": 16 if boxes is None else max(1, len(boxes)),
    }
    if args.checkpoint is not None:
        predictor_kwargs["checkpoint_path"] = str(args.checkpoint)
    predictor = build_sam3_predictor(**predictor_kwargs)
    # The SAM3.1 builder defaults to grounding and postprocessing 16 frames at
    # once, which exceeds a 24 GB GPU at 1008px. Frame-at-a-time propagation
    # produces the same outputs with a much lower peak allocation.
    predictor.model.batched_grounding_batch_size = 1
    predictor.model.postprocess_batch_size = 1
    return predictor, cv2, torch


def _process_work_dir(
    work_dir: Path,
    args: argparse.Namespace,
    boxes: np.ndarray | None,
    predictor,
    cv2,
) -> int:
    work_dir = work_dir.expanduser().resolve()
    video = np.load(work_dir / "video.npy", mmap_mode="r")
    depths = np.load(work_dir / "depths.npy", mmap_mode="r")
    intrinsics = np.load(work_dir / "intrinsics.npy", mmap_mode="r")
    extrinsics = np.load(work_dir / "extrinsics.npy", mmap_mode="r")
    if video.ndim != 4 or video.shape[-1] != 3:
        raise ValueError(f"Invalid video shape: {video.shape}")
    if video.shape[:3] != depths.shape:
        raise ValueError("Video and depth arrays are not aligned")
    if intrinsics.shape != (len(video), 3, 3):
        raise ValueError("Intrinsics must have shape (T, 3, 3)")
    if extrinsics.shape != (len(video), 4, 4):
        raise ValueError("Extrinsics must have shape (T, 4, 4)")

    frames_dir = work_dir / "sam3_frames"
    frames_dir.mkdir(exist_ok=True)
    # Avoid stale frames if the same work directory is regenerated shorter.
    for old_frame in frames_dir.glob("*.png"):
        old_frame.unlink()
    for frame_index in range(len(video)):
        frame_bgr = cv2.cvtColor(np.asarray(video[frame_index]), cv2.COLOR_RGB2BGR)
        if not cv2.imwrite(str(frames_dir / f"{frame_index:06d}.png"), frame_bgr):
            raise RuntimeError(f"Failed to write SAM3 frame {frame_index}")

    masks_out = np.lib.format.open_memmap(
        work_dir / "sam3_masks.npy",
        mode="w+",
        dtype=np.uint8,
        shape=depths.shape,
    )
    instance_labels_out = np.lib.format.open_memmap(
        work_dir / "sam3_instance_labels.npy",
        mode="w+",
        dtype=np.uint16,
        shape=depths.shape,
    )
    masks_out[:] = 0
    instance_labels_out[:] = 0
    instance_counts = np.zeros(len(video), dtype=np.int32)
    rng = np.random.default_rng(0)
    kernel = np.ones((5, 5), dtype=np.uint8)
    queries: list[np.ndarray] = []
    query_labels: list[np.ndarray] = []
    object_labels: dict[int, int] = {}
    queried_object_ids: set[int] = set()
    dense_prompts = set(args.dense_prompt)
    dense_object_ids = {
        index + 1
        for index, prompt in enumerate(args.prompt)
        if prompt in dense_prompts
    }

    def label_for(object_id: int) -> int:
        if boxes is not None:
            # Boxed tracker objects are explicitly initialized as 1..N in prompt
            # order. Preserve those IDs so labels are stable across every demo.
            if not 1 <= object_id <= len(args.prompt):
                raise ValueError(
                    f"Unexpected boxed SAM3 object ID {object_id}; expected 1.."
                    f"{len(args.prompt)}"
                )
            return object_id
        if object_id not in object_labels:
            object_labels[object_id] = len(object_labels) + 1
        return object_labels[object_id]

    def consume(response: dict) -> None:
        frame_index = int(response["frame_index"])
        if not 0 <= frame_index < len(video):
            raise ValueError(f"SAM3 returned invalid frame index {frame_index}")
        outputs = response["outputs"]
        object_ids = np.asarray(outputs["out_obj_ids"], dtype=np.int64).reshape(-1)
        instance_masks = np.asarray(outputs["out_binary_masks"], dtype=bool)
        if instance_masks.ndim == 4 and instance_masks.shape[1] == 1:
            instance_masks = instance_masks[:, 0]
        if instance_masks.shape != (len(object_ids), *depths.shape[1:]):
            raise ValueError(
                "Unexpected SAM3 mask shape: "
                f"{instance_masks.shape} for {len(object_ids)} objects"
            )

        union_mask = np.zeros(depths.shape[1:], dtype=bool)
        instance_labels = np.zeros(depths.shape[1:], dtype=np.uint16)
        depth = np.asarray(depths[frame_index])
        inverse_intrinsics = np.linalg.inv(intrinsics[frame_index])
        camera_to_world = np.linalg.inv(extrinsics[frame_index])

        for object_id, instance_mask in zip(object_ids, instance_masks):
            object_id = int(object_id)
            label = label_for(object_id)
            if label > np.iinfo(np.uint16).max:
                raise RuntimeError("Too many SAM3 instances for uint16 labels")
            union_mask |= instance_mask
            instance_labels[(instance_labels == 0) & instance_mask] = label

            # TAPIP3D needs a fixed set of seed queries, not a new set on every
            # video frame. Seed each persistent SAM object only once, using its
            # earliest mask with valid depth.
            if object_id in queried_object_ids:
                continue
            valid = instance_mask & np.isfinite(depth) & (depth > 0.0)
            interior = cv2.erode(valid.astype(np.uint8), kernel).astype(bool)
            is_dense = object_id in dense_object_ids
            query_count = (
                args.dense_queries_per_instance
                if is_dense
                else args.queries_per_instance
            )
            candidate_mask = interior if interior.any() else valid
            if is_dense and valid.any():
                rows = np.flatnonzero(valid.any(axis=1))
                cutoff = int(
                    np.floor(
                        rows[0]
                        + (1.0 - args.dense_bottom_fraction)
                        * (rows[-1] - rows[0] + 1)
                    )
                )
                bottom = np.zeros_like(valid)
                bottom[cutoff:] = True
                focused_interior = interior & bottom
                focused_valid = valid & bottom
                candidate_mask = (
                    focused_interior
                    if focused_interior.sum() >= query_count
                    else focused_valid
                )
            candidates = np.flatnonzero(candidate_mask)
            if not candidates.size:
                continue
            selected = rng.choice(
                candidates,
                size=query_count,
                replace=candidates.size < query_count,
            )
            v, u = np.unravel_index(selected, valid.shape)
            pixels = np.stack((u, v, np.ones_like(u)), axis=1).astype(np.float32)
            rays = (inverse_intrinsics @ pixels.T).T
            camera_xyz = rays * depth[v, u, None]
            camera_h = np.concatenate(
                (camera_xyz, np.ones((len(selected), 1), dtype=np.float32)),
                axis=1,
            )
            world_xyz = (camera_to_world @ camera_h.T).T[:, :3]
            times = np.full((len(selected), 1), frame_index, dtype=np.float32)
            queries.append(
                np.concatenate((times, world_xyz), axis=1).astype(np.float32)
            )
            query_labels.append(np.full(len(selected), label, dtype=np.int32))
            queried_object_ids.add(object_id)

        masks_out[frame_index] = union_mask
        instance_labels_out[frame_index] = instance_labels
        instance_counts[frame_index] = len(object_ids)
        print(
            f"SAM3 {frame_index + 1}/{len(video)}: {len(object_ids)} instances",
            flush=True,
        )

    session_id = None
    try:
        started = predictor.handle_request(
            {
                "type": "start_session",
                "resource_path": str(frames_dir),
                "offload_video_to_cpu": True,
            }
        )
        session_id = started["session_id"]
        if boxes is None:
            predictor.handle_request(
                {
                    "type": "add_prompt",
                    "session_id": session_id,
                    "frame_index": 0,
                    "text": " or ".join(args.prompt),
                    "output_prob_thresh": args.confidence,
                }
            )
        else:
            # Run each language+box pair only on frame zero and retain its best
            # mask. Semantic propagation can delete objects after detector misses,
            # so it must not remain in the session used for video tracking.
            seed_masks = []
            height, width = depths.shape[1:]
            for pair_index, (prompt, box) in enumerate(zip(args.prompt, boxes)):
                response = predictor.handle_request(
                    {
                        "type": "add_prompt",
                        "session_id": session_id,
                        "frame_index": 0,
                        "text": prompt,
                        "bounding_boxes": [box.tolist()],
                        "bounding_box_labels": [1],
                        "output_prob_thresh": args.confidence,
                    }
                )
                outputs = response["outputs"]
                masks = np.asarray(outputs["out_binary_masks"], dtype=bool)
                if masks.ndim == 4 and masks.shape[1] == 1:
                    masks = masks[:, 0]
                if masks.ndim != 3 or masks.shape[1:] != (height, width):
                    raise ValueError(f"Unexpected initial SAM3 mask shape {masks.shape}")
                if not len(masks):
                    raise RuntimeError(
                        f"SAM3 found no first-frame instance for prompt {prompt!r}"
                    )

                x, y, w, h = box
                x0 = int(np.clip(np.floor(x * width), 0, width))
                y0 = int(np.clip(np.floor(y * height), 0, height))
                x1 = int(np.clip(np.ceil((x + w) * width), 0, width))
                y1 = int(np.clip(np.ceil((y + h) * height), 0, height))
                box_area = max(1, (x1 - x0) * (y1 - y0))
                scores = []
                for mask in masks:
                    intersection = int(mask[y0:y1, x0:x1].sum())
                    union = box_area + int(mask.sum()) - intersection
                    scores.append(intersection / max(1, union))
                best_index = int(np.argmax(scores))
                if scores[best_index] <= 0.0:
                    raise RuntimeError(
                        f"SAM3 prompt {prompt!r} produced no mask overlapping "
                        f"its drawn box"
                    )
                seed_masks.append(masks[best_index].copy())
                print(
                    f"Seeded object {pair_index + 1}/{len(boxes)} from {prompt!r}",
                    flush=True,
                )

            # Clear semantic grounding and initialize persistent SAM2-style
            # tracker objects from deep interior points of the selected masks.
            predictor.handle_request({"type": "reset_session", "session_id": session_id})
            for object_index, mask in enumerate(seed_masks, start=1):
                distance = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
                point_y, point_x = np.unravel_index(
                    int(np.argmax(distance)), distance.shape
                )
                if distance[point_y, point_x] <= 0.0:
                    raise RuntimeError(
                        f"SAM3 seed mask {object_index} has no interior pixel"
                    )
                initialized = predictor.handle_request(
                    {
                        "type": "add_prompt",
                        "session_id": session_id,
                        "frame_index": 0,
                        "points": [[point_x / width, point_y / height]],
                        "point_labels": [1],
                        "obj_id": object_index,
                        "rel_coordinates": True,
                    }
                )
                if initialized["outputs"] is None:
                    raise RuntimeError(
                        f"SAM3 could not initialize tracked object {object_index}"
                    )
            print(
                f"Initialized {len(seed_masks)} persistent tracker instances",
                flush=True,
            )

        for response in predictor.handle_stream_request(
            {
                "type": "propagate_in_video",
                "session_id": session_id,
                "propagation_direction": "forward",
                "start_frame_index": 0,
                "output_prob_thresh": args.confidence,
            }
        ):
            consume(response)
    finally:
        if session_id is not None:
            predictor.handle_request({"type": "close_session", "session_id": session_id})

    masks_out.flush()
    instance_labels_out.flush()
    np.save(work_dir / "sam3_instance_counts.npy", instance_counts)
    if not queries:
        raise RuntimeError("SAM3 produced no prompt-mask pixels with valid depth")
    query_points = np.concatenate(queries, axis=0).astype(np.float32)
    query_instance_labels = np.concatenate(query_labels).astype(np.int32)
    if len(query_points) != len(query_instance_labels):
        raise RuntimeError("Internal query-point/instance-label length mismatch")
    np.save(work_dir / "query_points.npy", query_points)
    np.save(work_dir / "query_instance_labels.npy", query_instance_labels)
    prompt_width = max(1, max(len(prompt) for prompt in args.prompt))
    np.save(
        work_dir / "sam3_prompts.npy",
        np.asarray(args.prompt, dtype=f"<U{prompt_width}"),
    )
    print(f"Saved {len(query_points)} object query points", flush=True)
    return len(query_points)


def _run_server(args, boxes, predictor, cv2, torch) -> None:
    _emit("ready")
    for line in sys.stdin:
        if not line.strip():
            continue
        job_id = None
        work_dir = None
        try:
            job = json.loads(line)
            if not isinstance(job, dict):
                raise ValueError("job must be a JSON object")
            if "id" not in job:
                raise ValueError("job is missing 'id'")
            if "work_dir" not in job:
                raise ValueError("job is missing 'work_dir'")
            job_id = job["id"]
            work_dir = Path(job["work_dir"])
            query_count = _process_work_dir(
                work_dir, args, boxes, predictor, cv2
            )
            _emit(
                "done",
                id=job_id,
                work_dir=str(work_dir),
                query_count=query_count,
            )
        except Exception as exc:
            traceback.print_exc()
            _emit(
                "error",
                id=job_id,
                work_dir=None if work_dir is None else str(work_dir),
                error=str(exc),
                error_type=type(exc).__name__,
            )
        finally:
            torch.cuda.empty_cache()


def main() -> None:
    args = _parse_args()
    boxes = _load_boxes(args)
    predictor = None
    try:
        predictor, cv2, torch = _build_predictor(args, boxes)
        if args.server:
            _run_server(args, boxes, predictor, cv2, torch)
        else:
            _process_work_dir(args.work_dir, args, boxes, predictor, cv2)
    except Exception as exc:
        if args.server and predictor is None:
            traceback.print_exc()
            _emit(
                "error",
                id=None,
                work_dir=None,
                error=str(exc),
                error_type=type(exc).__name__,
            )
        raise
    finally:
        if predictor is not None and hasattr(predictor, "shutdown"):
            predictor.shutdown()


if __name__ == "__main__":
    main()
