"""Timestamped asynchronous sampling of Deoxys Franka state packets.

Deoxys already receives Franka protobuf messages on a background thread, but
its public observation helper reads only the last entries of several mutable
buffers.  This module consumes each unseen arm packet into a bounded,
thread-safe history and copies the arm pose, joints, and latest gripper width
as one observation.  The history can then bracket a camera exposure without
blocking the control loop on a robot read.

The implementation intentionally depends only on the small duck-typed surface
of a Deoxys-backed robot (``robot.robot_interface._state_buffer`` and the
corresponding gripper buffer).  Importing this module therefore does not import
or construct a concrete Panda robot.
"""

from __future__ import annotations

import math
import threading
import time
from collections import deque
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Deque, Mapping, Optional

import numpy as np
from scipy.spatial.transform import Rotation, Slerp


@dataclass(frozen=True)
class RobotStateSample:
    """One copied Franka packet with host and device timing metadata.

    ``wall_time_ns`` and ``monotonic_time_ns`` are packet-time host proxies.
    They use the Franka device clock while it advances. If Deoxys republishes
    an unchanged idle state with a frozen device time, receipt time and the
    configured state-publication rate keep those proxies advancing. The four
    ``read_*`` values describe when this sampler accessed and copied the batch.

    ``observation`` is a read-only mapping containing read-only NumPy arrays.
    Calling :meth:`DeoxysRobotStateSampler.latest` returns a fresh immutable
    copy, so callers cannot mutate the sampler's history.
    """

    observation: Mapping[str, np.ndarray]
    wall_time_ns: int
    monotonic_time_ns: int
    read_start_wall_time_ns: int
    read_end_wall_time_ns: int
    read_start_monotonic_time_ns: int
    read_end_monotonic_time_ns: int
    robot_frame: int
    device_time_s: float


@dataclass(frozen=True)
class _PacketCopy:
    observation: Mapping[str, np.ndarray]
    robot_frame: int
    device_time_s: float
    signature: tuple[Any, ...]


def _readonly_array(value: Any, *, dtype: Any = np.float64) -> np.ndarray:
    array = np.array(value, dtype=dtype, copy=True)
    array.setflags(write=False)
    return array


def _readonly_observation(
    observation: Mapping[str, Any],
) -> Mapping[str, np.ndarray]:
    return MappingProxyType(
        {key: _readonly_array(value) for key, value in observation.items()}
    )


def _copy_sample(sample: RobotStateSample) -> RobotStateSample:
    return RobotStateSample(
        observation=_readonly_observation(sample.observation),
        wall_time_ns=sample.wall_time_ns,
        monotonic_time_ns=sample.monotonic_time_ns,
        read_start_wall_time_ns=sample.read_start_wall_time_ns,
        read_end_wall_time_ns=sample.read_end_wall_time_ns,
        read_start_monotonic_time_ns=sample.read_start_monotonic_time_ns,
        read_end_monotonic_time_ns=sample.read_end_monotonic_time_ns,
        robot_frame=sample.robot_frame,
        device_time_s=sample.device_time_s,
    )


def _numeric_attribute(value: Any, name: str) -> Optional[float]:
    try:
        result = getattr(value, name)
    except (AttributeError, TypeError):
        return None
    if callable(result):
        try:
            result = result()
        except BaseException:
            return None
    try:
        number = float(result)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def _device_time_seconds(packet: Any) -> Optional[float]:
    duration = getattr(packet, "time", None)
    if duration is None:
        return None
    seconds = _numeric_attribute(duration, "toSec")
    milliseconds = _numeric_attribute(duration, "toMSec")
    # Some protobuf producers populate only toMSec and leave toSec at its
    # proto3 default of zero.  Prefer the higher-resolution seconds value when
    # it is nonzero, otherwise recover the millisecond representation.
    if seconds is not None and (seconds != 0.0 or not milliseconds):
        return seconds
    if milliseconds is not None:
        return milliseconds / 1_000.0
    return seconds


def _robot_frame(packet: Any) -> Optional[int]:
    try:
        frame = int(getattr(packet, "frame"))
    except (AttributeError, TypeError, ValueError, OverflowError):
        return None
    return frame if frame >= 0 else None


class DeoxysRobotStateSampler:
    """Continuously copy unseen coherent Deoxys robot state packets.

    Args:
        robot: A duck-typed Deoxys-backed robot with ``robot_interface``.
        buffer_seconds: Duration of state history retained in memory.
        expected_hz: Expected arm packet rate, used to size the bounded deque.
        stale_after_s: Maximum age accepted by :meth:`latest`, or ``None`` to
            disable the freshness check.
        poll_interval_s: Interval between scans of Deoxys's mutable buffer.
        trim_source_buffers: Whether to prune already-consumed entries from
            Deoxys's otherwise-unbounded private arm and gripper lists. This
            should be enabled only when all other consumers need latest state.
        source_buffer_tail_samples: Processed source entries retained for
            Deoxys consumers outside this sampler when pruning is enabled.
    """

    def __init__(
        self,
        robot: Any,
        buffer_seconds: float = 5.0,
        expected_hz: float = 100.0,
        stale_after_s: Optional[float] = 0.5,
        poll_interval_s: float = 0.001,
        trim_source_buffers: bool = False,
        source_buffer_tail_samples: int = 10,
    ) -> None:
        if not math.isfinite(float(buffer_seconds)) or buffer_seconds <= 0:
            raise ValueError("buffer_seconds must be finite and positive")
        if not math.isfinite(float(expected_hz)) or expected_hz <= 0:
            raise ValueError("expected_hz must be finite and positive")
        if stale_after_s is not None and (
            not math.isfinite(float(stale_after_s)) or stale_after_s <= 0
        ):
            raise ValueError("stale_after_s must be finite and positive or None")
        if not math.isfinite(float(poll_interval_s)) or poll_interval_s <= 0:
            raise ValueError("poll_interval_s must be finite and positive")
        source_buffer_tail_samples = int(source_buffer_tail_samples)
        if source_buffer_tail_samples < 1:
            raise ValueError("source_buffer_tail_samples must be positive")
        if getattr(robot, "robot_interface", None) is None:
            raise TypeError("robot must expose a robot_interface")

        self._robot = robot
        self._max_samples = max(
            2, int(math.ceil(float(buffer_seconds) * float(expected_hz))) + 1
        )
        self._stale_after_ns = (
            None
            if stale_after_s is None
            else int(round(float(stale_after_s) * 1_000_000_000))
        )
        self._poll_interval_s = float(poll_interval_s)
        self._expected_period_ns = max(
            1, int(round(1_000_000_000.0 / float(expected_hz)))
        )
        self._trim_source_buffers = bool(trim_source_buffers)
        self._source_buffer_tail_samples = source_buffer_tail_samples

        self._condition = threading.Condition()
        self._samples: Deque[RobotStateSample] = deque(maxlen=self._max_samples)
        self._stop_event = threading.Event()
        self._closed = False
        self._last_error: Optional[BaseException] = None

        # These fields are touched only by the worker thread.
        self._source_interface: Any = None
        self._source_buffer: Any = None
        self._source_index = 0
        self._source_last_packet: Any = None
        self._seen_order: Deque[tuple[Any, ...]] = deque()
        self._seen_signatures: set[tuple[Any, ...]] = set()
        self._dedup_capacity = max(32, 4 * self._max_samples)
        self._last_frame: Optional[int] = None
        self._last_device_time_s: Optional[float] = None
        self._last_proxy_wall_time_ns: Optional[int] = None
        self._last_proxy_monotonic_time_ns: Optional[int] = None
        self._device_to_monotonic_offsets_ns: Deque[int] = deque(
            maxlen=max(8, min(self._max_samples, 500))
        )

        self._thread = threading.Thread(
            target=self._run,
            name="deoxys-robot-state-sampler",
            daemon=True,
        )
        self._thread.start()

    @property
    def sample_count(self) -> int:
        """Number of packet samples currently retained in the ring."""

        with self._condition:
            return len(self._samples)

    @property
    def is_alive(self) -> bool:
        return self._thread.is_alive()

    @property
    def last_error(self) -> Optional[BaseException]:
        with self._condition:
            return self._last_error

    def _reset_source_cursor(self, interface: Any, state_buffer: Any) -> None:
        self._source_interface = interface
        self._source_buffer = state_buffer
        self._source_index = 0
        self._source_last_packet = None

    def _new_packet_references(self) -> list[Any]:
        interface = getattr(self._robot, "robot_interface", None)
        if interface is None:
            raise RuntimeError("robot.robot_interface disappeared")
        state_buffer = getattr(interface, "_state_buffer", None)
        if state_buffer is None:
            raise RuntimeError("robot interface has no _state_buffer")

        source_changed = False
        if (
            interface is not self._source_interface
            or state_buffer is not self._source_buffer
        ):
            self._reset_source_cursor(interface, state_buffer)
            source_changed = True

        # Do not copy the complete Deoxys buffer here: that list grows without
        # bound.  Snapshot only its current length and then copy the unseen
        # slice.  Appends after ``stop`` are intentionally picked up next poll.
        stop = len(state_buffer)
        if source_changed:
            # Only a bounded history can survive in our ring, so an existing
            # multi-minute Deoxys history need not be copied on attachment.
            self._source_index = max(0, stop - self._max_samples)
        elif self._source_index > stop:
            self._source_index = max(0, stop - self._max_samples)
            self._source_last_packet = None
        elif self._source_index and self._source_last_packet is not None:
            try:
                previous = state_buffer[self._source_index - 1]
            except (IndexError, TypeError):
                previous = None
            if previous is not self._source_last_packet:
                # Also handles an in-place clear/refill between polls.
                self._source_index = max(0, stop - self._max_samples)
                self._source_last_packet = None

        if stop - self._source_index > self._max_samples:
            # A stalled worker cannot retain more history than its own ring.
            self._source_index = stop - self._max_samples
            try:
                self._source_last_packet = state_buffer[self._source_index - 1]
            except (IndexError, TypeError):
                self._source_last_packet = None

        start = self._source_index
        try:
            packets = list(state_buffer[start:stop])
        except (IndexError, TypeError):
            # A non-list test double or a concurrent in-place reset can still
            # be consumed without ever copying the already-seen prefix.
            packets = []
            for index in range(start, stop):
                try:
                    packets.append(state_buffer[index])
                except IndexError:
                    break
        self._source_index = start + len(packets)
        self._source_last_packet = packets[-1] if packets else self._source_last_packet
        return packets

    def _latest_gripper_width(self, interface: Any) -> float:
        gripper_buffer = getattr(interface, "_gripper_state_buffer", None)
        if gripper_buffer is not None:
            try:
                gripper_packet = gripper_buffer[-1]
            except (IndexError, TypeError):
                gripper_packet = None
            if gripper_packet is not None:
                width = _numeric_attribute(gripper_packet, "width")
                if width is not None:
                    return width

        # Non-Franka grippers do not necessarily publish into Deoxys's gripper
        # buffer.  Their existing getter remains off the control thread because
        # this fallback runs in the sampler worker.
        if getattr(self._robot, "gripper_type", None) != "franka":
            getter = getattr(self._robot, "get_gripper_state", None)
            if callable(getter):
                value = np.asarray(getter(), dtype=np.float64)
                if value.size == 1 and np.all(np.isfinite(value)):
                    return float(value.reshape(-1)[0])
        raise RuntimeError("No valid gripper state is available")

    def _rewind_source_cursor(self, packet_count: int) -> None:
        """Retry unseen arm packets if their gripper snapshot was unavailable."""

        if packet_count <= 0:
            return
        interface = getattr(self._robot, "robot_interface", None)
        state_buffer = (
            None if interface is None else getattr(interface, "_state_buffer", None)
        )
        if (
            interface is not self._source_interface
            or state_buffer is not self._source_buffer
        ):
            # The next poll will attach to the replacement buffer from scratch.
            return
        self._source_index = max(0, self._source_index - int(packet_count))
        if self._source_index == 0:
            self._source_last_packet = None
            return
        try:
            self._source_last_packet = state_buffer[self._source_index - 1]
        except (IndexError, TypeError):
            self._source_index = 0
            self._source_last_packet = None

    def _prune_consumed_source_buffers(self, interface: Any) -> None:
        """Bound Deoxys histories without deleting an unseen arm packet."""

        if not self._trim_source_buffers:
            return
        state_buffer = getattr(interface, "_state_buffer", None)
        if state_buffer is self._source_buffer:
            removable = max(0, self._source_index - self._source_buffer_tail_samples)
            if removable:
                try:
                    del state_buffer[:removable]
                except (AttributeError, TypeError) as exc:
                    raise RuntimeError(
                        "Could not prune consumed Deoxys arm-state history"
                    ) from exc
                self._source_index -= removable
                self._source_last_packet = (
                    state_buffer[self._source_index - 1] if self._source_index else None
                )

        gripper_buffer = getattr(interface, "_gripper_state_buffer", None)
        if gripper_buffer is None:
            return
        removable = len(gripper_buffer) - self._source_buffer_tail_samples
        if removable > 0:
            try:
                del gripper_buffer[:removable]
            except (AttributeError, TypeError) as exc:
                raise RuntimeError(
                    "Could not prune consumed Deoxys gripper-state history"
                ) from exc

    def _copy_packet(self, packet: Any, gripper_width: float) -> _PacketCopy:
        q = np.asarray(getattr(packet, "q"), dtype=np.float64)
        dq = np.asarray(getattr(packet, "dq"), dtype=np.float64)
        flat_transform = np.asarray(getattr(packet, "O_T_EE"), dtype=np.float64)
        if q.shape != (7,) or dq.shape != (7,):
            raise ValueError("Franka q and dq must each contain seven values")
        if flat_transform.shape != (16,):
            raise ValueError("Franka O_T_EE must contain sixteen values")
        if not (
            np.all(np.isfinite(q))
            and np.all(np.isfinite(dq))
            and np.all(np.isfinite(flat_transform))
            and math.isfinite(gripper_width)
        ):
            raise ValueError("Franka packet contains non-finite values")

        # Franka's serialized affine matrix is column-major.
        base_t_gripper = flat_transform.reshape(4, 4).T
        if not np.allclose(base_t_gripper[3], [0.0, 0.0, 0.0, 1.0], atol=1e-6):
            raise ValueError("Franka O_T_EE has an invalid homogeneous row")
        rotation_matrix = base_t_gripper[:3, :3]
        if not np.allclose(
            rotation_matrix.T @ rotation_matrix, np.eye(3), atol=1e-4
        ) or not np.isclose(np.linalg.det(rotation_matrix), 1.0, atol=1e-4):
            raise ValueError("Franka O_T_EE rotation is not right-handed orthonormal")

        rotation = Rotation.from_matrix(rotation_matrix)
        eef_pos = base_t_gripper[:3, 3]
        eef_quat = rotation.as_quat()
        eef_axis_angle = rotation.as_rotvec()
        observation = _readonly_observation(
            {
                "joint_positions": q,
                "joint_velocities": dq,
                "eef_pos": eef_pos,
                "eef_quat": eef_quat,
                "eef_axis_angle": eef_axis_angle,
                "eef_pose": np.concatenate([eef_pos, eef_quat]),
                "gripper_position": np.asarray(gripper_width),
                "base_T_gripper": base_t_gripper,
            }
        )
        frame = _robot_frame(packet)
        device_time_s = _device_time_seconds(packet)
        if frame is None:
            raise ValueError("Franka packet has no valid numeric frame")
        if device_time_s is None or device_time_s < 0:
            raise ValueError("Franka packet has no valid numeric device time")

        # A zero frame and zero device time can also be proto3 defaults.  In
        # that ambiguous case object identity avoids dropping every packet from
        # a producer that does not populate either metadata field.
        if frame != 0 or device_time_s != 0.0:
            signature = (
                "franka-clock",
                frame,
                int(round(device_time_s * 1_000_000_000)),
            )
        else:
            signature = ("packet-object", id(packet))
        return _PacketCopy(
            observation=observation,
            robot_frame=frame,
            device_time_s=device_time_s,
            signature=signature,
        )

    def _remember_signature(self, signature: tuple[Any, ...]) -> bool:
        if signature in self._seen_signatures:
            return False
        self._seen_signatures.add(signature)
        self._seen_order.append(signature)
        while len(self._seen_order) > self._dedup_capacity:
            expired = self._seen_order.popleft()
            self._seen_signatures.discard(expired)
        return True

    def _clock_reset_before(self, packets: list[_PacketCopy]) -> bool:
        first = next(
            (packet for packet in packets if packet.device_time_s is not None),
            None,
        )
        if first is None:
            return False
        device_reset = (
            self._last_device_time_s is not None
            and first.device_time_s is not None
            and first.device_time_s + 1e-6 < self._last_device_time_s
        )
        frame_reset = (
            self._last_frame is not None
            and first.robot_frame is not None
            and first.robot_frame + self._max_samples < self._last_frame
        )
        return device_reset or frame_reset

    def _append_batch(
        self,
        packets: list[_PacketCopy],
        *,
        read_start_wall_time_ns: int,
        read_start_monotonic_time_ns: int,
        read_end_wall_time_ns: int,
        read_end_monotonic_time_ns: int,
    ) -> None:
        if not packets:
            return
        if self._clock_reset_before(packets):
            self._seen_order.clear()
            self._seen_signatures.clear()
            self._last_device_time_s = None
            self._last_frame = None
            self._device_to_monotonic_offsets_ns.clear()

        packets = [
            packet for packet in packets if self._remember_signature(packet.signature)
        ]
        if not packets:
            return

        anchor_device_time_ns = int(round(packets[-1].device_time_s * 1e9))
        self._device_to_monotonic_offsets_ns.append(
            read_end_monotonic_time_ns - anchor_device_time_ns
        )
        # Packet delivery and the 1 ms polling loop only add nonnegative
        # latency. The minimum recent offset is therefore the least-delayed
        # device-clock-to-host-clock observation. Keeping it across batches
        # preserves the Franka's nominal 100 Hz timing instead of replacing it
        # with Python/ZMQ arrival jitter on every packet.
        device_to_monotonic_offset_ns = min(self._device_to_monotonic_offsets_ns)
        wall_minus_monotonic_ns = read_end_wall_time_ns - read_end_monotonic_time_ns
        appended: list[RobotStateSample] = []
        previous_batch_device_time_s = self._last_device_time_s
        frames = [packet.robot_frame for packet in packets]
        frames_are_ordered = all(
            current >= previous for previous, current in zip(frames, frames[1:])
        )
        newest_frame = frames[-1]
        for index, packet in enumerate(packets):
            device_time_ns = int(round(packet.device_time_s * 1e9))
            device_proxy_monotonic_ns = device_time_ns + device_to_monotonic_offset_ns

            previous_device_time_s = (
                previous_batch_device_time_s
                if index == 0
                else packets[index - 1].device_time_s
            )
            next_device_time_s = (
                None if index + 1 == len(packets) else packets[index + 1].device_time_s
            )
            # The C++ StatePublisher can publish a new `frame` while holding an
            # unchanged RobotState during idle/no-control periods. A repeated
            # device timestamp is therefore a valid packet, but not a usable
            # clock sample. Mark a timestamp trustworthy only when it is
            # strictly ordered on both sides of this packet.
            device_time_is_ordered = (
                previous_device_time_s is None
                or packet.device_time_s > previous_device_time_s + 0.5e-9
            ) and (
                next_device_time_s is None
                or next_device_time_s > packet.device_time_s + 0.5e-9
            )
            device_proxy_is_ordered = (
                self._last_proxy_monotonic_time_ns is None
                or device_proxy_monotonic_ns > self._last_proxy_monotonic_time_ns
            )

            if device_time_is_ordered and device_proxy_is_ordered:
                proxy_monotonic_ns = device_proxy_monotonic_ns
            else:
                if frames_are_ordered:
                    periods_before_newest = newest_frame - packet.robot_frame
                else:
                    periods_before_newest = len(packets) - index - 1
                receipt_proxy_monotonic_ns = read_end_monotonic_time_ns - (
                    periods_before_newest * self._expected_period_ns
                )
                proxy_monotonic_ns = receipt_proxy_monotonic_ns

            proxy_wall_ns = proxy_monotonic_ns + wall_minus_monotonic_ns
            # Transport jitter, skipped frames, or a wall-clock adjustment can
            # still make a candidate overlap the previous proxy. Shift both
            # clocks together by the minimum amount needed to preserve order.
            shift_ns = 0
            if self._last_proxy_monotonic_time_ns is not None:
                shift_ns = max(
                    shift_ns,
                    self._last_proxy_monotonic_time_ns - proxy_monotonic_ns + 1,
                )
            if self._last_proxy_wall_time_ns is not None:
                shift_ns = max(
                    shift_ns,
                    self._last_proxy_wall_time_ns - proxy_wall_ns + 1,
                )
            proxy_monotonic_ns += shift_ns
            proxy_wall_ns += shift_ns
            self._last_proxy_wall_time_ns = proxy_wall_ns
            self._last_proxy_monotonic_time_ns = proxy_monotonic_ns
            self._last_frame = packet.robot_frame
            self._last_device_time_s = packet.device_time_s
            appended.append(
                RobotStateSample(
                    observation=packet.observation,
                    wall_time_ns=proxy_wall_ns,
                    monotonic_time_ns=proxy_monotonic_ns,
                    read_start_wall_time_ns=read_start_wall_time_ns,
                    read_end_wall_time_ns=read_end_wall_time_ns,
                    read_start_monotonic_time_ns=read_start_monotonic_time_ns,
                    read_end_monotonic_time_ns=read_end_monotonic_time_ns,
                    robot_frame=packet.robot_frame,
                    device_time_s=packet.device_time_s,
                )
            )

        with self._condition:
            self._samples.extend(appended)
            self._last_error = None
            self._condition.notify_all()

    def _poll_once(self) -> None:
        read_start_wall_time_ns = time.time_ns()
        read_start_monotonic_time_ns = time.monotonic_ns()
        packet_references = self._new_packet_references()
        if not packet_references:
            return
        interface = getattr(self._robot, "robot_interface")
        try:
            gripper_width = self._latest_gripper_width(interface)
        except Exception:
            self._rewind_source_cursor(len(packet_references))
            raise
        packets: list[_PacketCopy] = []
        for packet in packet_references:
            try:
                packets.append(self._copy_packet(packet, gripper_width))
            except (AttributeError, TypeError, ValueError):
                # Deoxys can transiently expose an empty/all-zero packet during
                # startup.  Consuming (rather than retrying) it prevents one bad
                # entry from blocking later valid states.
                continue
        read_end_wall_time_ns = time.time_ns()
        read_end_monotonic_time_ns = time.monotonic_ns()
        self._append_batch(
            packets,
            read_start_wall_time_ns=read_start_wall_time_ns,
            read_start_monotonic_time_ns=read_start_monotonic_time_ns,
            read_end_wall_time_ns=read_end_wall_time_ns,
            read_end_monotonic_time_ns=read_end_monotonic_time_ns,
        )
        self._prune_consumed_source_buffers(interface)

    def _run(self) -> None:
        while not self._stop_event.is_set():
            try:
                self._poll_once()
            except BaseException as exc:
                with self._condition:
                    self._last_error = exc
                    self._condition.notify_all()
            self._stop_event.wait(self._poll_interval_s)

    def wait_until_ready(self, timeout_s: float, min_samples: int = 2) -> None:
        """Wait for a fresh minimum-length state history.

        Raises:
            TimeoutError: If enough valid samples do not arrive by the timeout.
        """

        timeout_s = float(timeout_s)
        if not math.isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError("timeout_s must be finite and positive")
        min_samples = int(min_samples)
        if min_samples <= 0 or min_samples > self._max_samples:
            raise ValueError(f"min_samples must be between 1 and {self._max_samples}")
        deadline = time.monotonic() + timeout_s
        with self._condition:
            while True:
                enough = len(self._samples) >= min_samples
                fresh = False
                if enough:
                    age_ns = time.monotonic_ns() - self._samples[-1].monotonic_time_ns
                    fresh = (
                        self._stale_after_ns is None or age_ns <= self._stale_after_ns
                    )
                if enough and fresh:
                    return
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    detail = (
                        f"received {len(self._samples)}/{min_samples} valid samples"
                    )
                    if self._last_error is not None:
                        detail += f"; last sampler error: {self._last_error}"
                    raise TimeoutError(
                        "Timed out waiting for asynchronous Franka state: " + detail
                    )
                self._condition.wait(remaining)

    def latest(self) -> RobotStateSample:
        """Return a fresh immutable copy of the newest sampled robot packet."""

        with self._condition:
            if not self._samples:
                raise RuntimeError("No asynchronous Franka state is available")
            sample = self._samples[-1]
            age_ns = time.monotonic_ns() - sample.monotonic_time_ns
            if self._stale_after_ns is not None and age_ns > self._stale_after_ns:
                raise RuntimeError(
                    "Latest asynchronous Franka state is stale: "
                    f"{age_ns / 1e6:.3f} ms > "
                    f"{self._stale_after_ns / 1e6:.3f} ms"
                )
            return _copy_sample(sample)

    def interpolate_pose(
        self,
        target_wall_time_ns: int,
        max_bracket_interval_ns: int = 75_000_000,
        wait_timeout_s: float = 0.5,
    ) -> dict[str, Any]:
        """Interpolate ``base_T_gripper`` at a host wall-clock timestamp.

        A target slightly newer than the current buffer waits briefly for the
        next packet.  Translation is linear and orientation uses quaternion
        SLERP.  Extrapolation is never performed.
        """

        target_ns = int(target_wall_time_ns)
        max_interval_ns = int(max_bracket_interval_ns)
        wait_timeout_s = float(wait_timeout_s)
        if target_ns <= 0:
            raise ValueError("target_wall_time_ns must be positive")
        if max_interval_ns <= 0:
            raise ValueError("max_bracket_interval_ns must be positive")
        if not math.isfinite(wait_timeout_s) or wait_timeout_s < 0:
            raise ValueError("wait_timeout_s must be finite and non-negative")

        deadline = time.monotonic() + wait_timeout_s
        with self._condition:
            while not self._samples or target_ns > self._samples[-1].wall_time_ns:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                self._condition.wait(remaining)
            samples = tuple(self._samples)
            last_error = self._last_error

        if not samples:
            raise ValueError("No robot states are available for interpolation")
        oldest_ns = samples[0].wall_time_ns
        newest_ns = samples[-1].wall_time_ns
        if target_ns < oldest_ns or target_ns > newest_ns:
            direction = "before" if target_ns < oldest_ns else "after"
            nearest_ns = oldest_ns if direction == "before" else newest_ns
            detail = (
                f"target={target_ns}, oldest={oldest_ns}, newest={newest_ns}, "
                f"target_is_{direction}_range_by_ms="
                f"{abs(target_ns - nearest_ns) / 1e6:.3f}"
            )
            if last_error is not None:
                detail += (
                    f"; last sampler error: {type(last_error).__name__}: "
                    f"{last_error}"
                )
            raise ValueError(
                "Target wall time is outside the buffered robot-state range; " + detail
            )

        timestamps = np.fromiter(
            (sample.wall_time_ns for sample in samples), dtype=np.int64
        )
        upper = int(np.searchsorted(timestamps, target_ns, side="left"))
        if int(timestamps[upper]) == target_ns:
            lower = upper
        else:
            lower = upper - 1
        before = samples[lower]
        after = samples[upper]
        before_pose = np.asarray(before.observation["base_T_gripper"], dtype=np.float64)
        after_pose = np.asarray(after.observation["base_T_gripper"], dtype=np.float64)

        if lower == upper:
            bracket_ns = 0
            fraction = 0.0
            transform = np.array(before_pose, copy=True)
            method = "exact_robot_packet"
        else:
            bracket_ns = after.wall_time_ns - before.wall_time_ns
            if bracket_ns > max_interval_ns:
                raise ValueError(
                    "Robot-pose bracket is too wide for safe interpolation: "
                    f"{bracket_ns / 1e6:.3f} ms > "
                    f"{max_interval_ns / 1e6:.3f} ms"
                )
            fraction = (target_ns - before.wall_time_ns) / bracket_ns
            position = (1.0 - fraction) * before_pose[:3, 3] + fraction * after_pose[
                :3, 3
            ]
            rotations = Rotation.from_matrix(
                np.stack([before_pose[:3, :3], after_pose[:3, :3]])
            )
            rotation = Slerp([0.0, 1.0], rotations)([fraction]).as_matrix()[0]
            transform = np.eye(4, dtype=np.float64)
            transform[:3, :3] = rotation
            transform[:3, 3] = position
            method = "linear_translation_quaternion_slerp"

        return {
            "base_T_gripper": transform,
            "target_wall_time_ns": target_ns,
            "source_before_wall_time_ns": before.wall_time_ns,
            "source_after_wall_time_ns": after.wall_time_ns,
            "bracket_interval_ns": bracket_ns,
            "interpolation_fraction": float(fraction),
            "source_before_frame": before.robot_frame,
            "source_after_frame": after.robot_frame,
            "source_before_device_time_s": before.device_time_s,
            "source_after_device_time_s": after.device_time_s,
            "method": method,
        }

    def close(self) -> None:
        """Stop the sampler worker without closing the underlying robot."""

        with self._condition:
            if self._closed:
                return
            self._closed = True
            self._stop_event.set()
            self._condition.notify_all()
        self._thread.join(timeout=max(1.0, 4.0 * self._poll_interval_s))
        if self._thread.is_alive():
            raise RuntimeError("Timed out stopping Deoxys robot state sampler")

    def __enter__(self) -> "DeoxysRobotStateSampler":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()


__all__ = ["DeoxysRobotStateSampler", "RobotStateSample"]
