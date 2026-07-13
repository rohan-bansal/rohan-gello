"""Direct PaXini PX-6AX HAND-board tactile acquisition."""

from __future__ import annotations

import copy
import importlib
import sys
import threading
import time
import warnings
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Sequence

import numpy as np


class PaxiniTactileReader:
    """Continuously read all tactile arrays and expose the latest full frame."""

    def __init__(
        self,
        driver_src_path: str,
        port: str = "/dev/ttyACM0",
        baudrate: int = 460800,
        expected_sensor_counts: Sequence[int] = (68, 68, 116, 116),
        recalibrate_on_start: bool = True,
        initialize_timeout: float = 1.0,
        stale_after: float = 0.5,
        session_factory: Optional[Callable[..., Any]] = None,
        sensor_template_resolver: Optional[Callable[..., Any]] = None,
    ) -> None:
        if session_factory is None:
            source_path = Path(driver_src_path).expanduser().resolve()
            if not source_path.exists():
                raise FileNotFoundError(
                    f"PaXini driver source path does not exist: {source_path}"
                )
            if str(source_path) not in sys.path:
                sys.path.insert(0, str(source_path))
            hand_protocol = importlib.import_module("paxini_host.hand_protocol")
            session_factory = hand_protocol.HandBoardSession
            if sensor_template_resolver is None:
                paxini_config = importlib.import_module("paxini_host.config")
                sensor_template_resolver = paxini_config.resolve_sensor_template

        self._session = session_factory(port=port, baudrate=int(baudrate))
        self._closed = False
        self._stale_after_ns = max(1, int(float(stale_after) * 1e9))
        try:
            info = self._session.initialize(timeout=float(initialize_timeout))
            if recalibrate_on_start:
                self._session.recalibrate(timeout=float(initialize_timeout))
        except BaseException:
            try:
                self._session.stop_stream(timeout=0.3)
            except BaseException:
                pass
            try:
                self._session.close()
            except BaseException:
                pass
            self._closed = True
            raise

        discovered_counts = sorted(
            int(descriptor.taxel_count) for descriptor in info.sensor_descriptors
        )
        expected_counts = sorted(int(value) for value in expected_sensor_counts)
        if discovered_counts != expected_counts:
            warnings.warn(
                "Discovered PaXini tactile counts do not match configuration: "
                f"{discovered_counts} != {expected_counts}",
                RuntimeWarning,
            )

        self._descriptor_to_sensor_id = self._name_descriptors(
            info.sensor_descriptors
        )
        self._metadata = {}
        for descriptor in info.sensor_descriptors:
            sensor_id = self._descriptor_to_sensor_id[descriptor.key]
            taxel_positions = self._resolve_taxel_positions(
                descriptor, sensor_template_resolver
            )
            self._metadata[sensor_id] = {
                "sensor_id": sensor_id,
                "slot": descriptor.slot_name,
                "group_index": int(descriptor.group_index),
                "model": descriptor.model_hint,
                "taxel_count": int(descriptor.taxel_count),
                "units": "raw_counts",
                "board_version": str(info.board_version),
                "taxel_positions_normalized_xy": taxel_positions,
            }

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._latest: Dict[str, Dict[str, Any]] = {}
        self._latest_receive_monotonic_time_ns: Optional[int] = None
        self._sequence = 0
        self._last_error: Optional[BaseException] = None
        self._reader_thread = threading.Thread(
            target=self._read_loop,
            name="paxini-tactile-reader",
            daemon=True,
        )
        self._reader_thread.start()

    @staticmethod
    def _model_slug(model_hint: str) -> str:
        if model_hint.startswith("M2324"):
            return "m2324"
        if model_hint.startswith("M2716"):
            return "m2716"
        return (
            model_hint.lower()
            .replace("-core", "")
            .replace("-", "_")
            .replace(" ", "_")
        )

    @classmethod
    def _name_descriptors(cls, descriptors: Sequence[Any]) -> Dict[str, str]:
        model_counts: Dict[str, int] = {}
        names = {}
        for descriptor in descriptors:
            model_slug = cls._model_slug(descriptor.model_hint)
            model_index = model_counts.get(model_slug, 0)
            model_counts[model_slug] = model_index + 1
            names[descriptor.key] = f"{model_slug}_{model_index}"
        return names

    @staticmethod
    def _resolve_taxel_positions(
        descriptor: Any,
        resolver: Optional[Callable[..., Any]],
    ) -> list[list[float]]:
        """Resolve physical taxel locations without coupling injected test sessions."""
        if resolver is None:
            return []

        try:
            positions, _, _, _ = resolver(
                model=descriptor.model_hint,
                taxel_count=int(descriptor.taxel_count),
                slot_name=descriptor.slot_name,
            )
            if positions is None or len(positions) != int(descriptor.taxel_count):
                return []

            normalized = [[float(x), float(y)] for x, y in positions]
            if any(
                not (0.0 <= coordinate <= 1.0)
                for position in normalized
                for coordinate in position
            ):
                return []
            return normalized
        except Exception as exc:  # noqa: BLE001
            warnings.warn(
                "Could not resolve PaXini taxel display positions for "
                f"{descriptor.model_hint}: {exc}",
                RuntimeWarning,
            )
            return []

    @property
    def metadata(self) -> Dict[str, Dict[str, Any]]:
        return copy.deepcopy(self._metadata)

    @property
    def last_error(self) -> Optional[BaseException]:
        with self._lock:
            return self._last_error

    def _read_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                stream = self._session.read_stream_frame(timeout=0.5)
            except TimeoutError:
                continue
            except BaseException as exc:
                with self._lock:
                    self._last_error = exc
                if not self._stop_event.is_set():
                    time.sleep(0.01)
                continue

            wall_time_ns = time.time_ns()
            monotonic_time_ns = time.monotonic_ns()
            self._sequence += 1
            latest = {}
            for sample in stream.sensors:
                sensor_id = self._descriptor_to_sensor_id.get(
                    sample.descriptor.key
                )
                if sensor_id is None:
                    continue
                metadata = self._metadata[sensor_id]
                latest[sensor_id] = {
                    **metadata,
                    "wall_time_ns": wall_time_ns,
                    "monotonic_time_ns": monotonic_time_ns,
                    "sequence": self._sequence,
                    "force_xyz": np.asarray(
                        [sample.fx, sample.fy, sample.fz], dtype=np.int32
                    ),
                    "taxels": np.asarray(sample.taxels, dtype=np.int16),
                }
            with self._lock:
                self._latest = latest
                self._latest_receive_monotonic_time_ns = monotonic_time_ns
                self._last_error = None

    def read(self) -> Dict[str, Dict[str, Any]]:
        now_ns = time.monotonic_ns()
        with self._lock:
            if not self._latest or self._latest_receive_monotonic_time_ns is None:
                raise RuntimeError("No PaXini tactile frame is available")
            age_ns = now_ns - self._latest_receive_monotonic_time_ns
            if age_ns > self._stale_after_ns:
                detail = (
                    f"; last reader error: {self._last_error}"
                    if self._last_error is not None
                    else ""
                )
                raise RuntimeError(
                    "PaXini tactile data is stale "
                    f"({age_ns / 1e9:.3f}s old, limit "
                    f"{self._stale_after_ns / 1e9:.3f}s){detail}"
                )
            missing = set(self._metadata) - set(self._latest)
            if missing:
                raise RuntimeError(
                    "Incomplete PaXini tactile frame; missing sensors: "
                    + ", ".join(sorted(missing))
                )
            return {
                sensor_id: {
                    **payload,
                    "taxel_positions_normalized_xy": copy.deepcopy(
                        payload["taxel_positions_normalized_xy"]
                    ),
                    "force_xyz": payload["force_xyz"].copy(),
                    "taxels": payload["taxels"].copy(),
                }
                for sensor_id, payload in self._latest.items()
            }

    def wait_for_first_frame(self, timeout: float = 3.0) -> bool:
        deadline = time.monotonic() + float(timeout)
        while time.monotonic() < deadline:
            try:
                self.read()
                return True
            except RuntimeError:
                pass
            time.sleep(0.01)
        return False

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._stop_event.set()
        if hasattr(self, "_reader_thread"):
            self._reader_thread.join(timeout=1.0)
        first_error = None
        try:
            self._session.stop_stream(timeout=0.3)
        except BaseException as exc:
            first_error = exc
        try:
            self._session.close()
        except BaseException as exc:
            if first_error is None:
                first_error = exc
        if first_error is not None:
            raise first_error
