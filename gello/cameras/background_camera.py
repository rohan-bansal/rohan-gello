"""Non-blocking access to a camera that is read on a background thread."""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Any, Deque, Optional, Tuple

from gello.cameras.camera import CameraDriver


@dataclass(frozen=True)
class _Frame:
    payload: Any
    received_monotonic_ns: int
    generation: int


class BackgroundCamera(CameraDriver):
    """Continuously read a blocking camera and expose its latest frame.

    ``read`` never performs device I/O.  It returns the exact payload object
    produced by the wrapped driver, so this wrapper neither copies image arrays
    nor changes driver-provided timestamps.  The wrapped driver must therefore
    return buffers that it owns and will not mutate after returning them.

    Read failures are treated as transient: the worker keeps retrying and a
    recent successful frame remains available.  Once that frame exceeds
    ``stale_after_s``, ``read`` reports the failure instead of silently serving
    old sensor data.
    """

    def __init__(
        self,
        camera: CameraDriver,
        *,
        name: Optional[str] = None,
        stale_after_s: Optional[float] = 1.0,
        buffer_size: int = 2,
        retry_delay_s: float = 0.01,
        close_join_timeout_s: float = 2.0,
        img_size: Optional[Tuple[int, int]] = None,
    ) -> None:
        if stale_after_s is not None and stale_after_s <= 0:
            raise ValueError("stale_after_s must be positive or None")
        if buffer_size < 1:
            raise ValueError("buffer_size must be at least 1")
        if retry_delay_s < 0:
            raise ValueError("retry_delay_s cannot be negative")
        if close_join_timeout_s < 0:
            raise ValueError("close_join_timeout_s cannot be negative")

        self._camera = camera
        self._name = name or repr(camera)
        self._stale_after_ns = (
            None if stale_after_s is None else int(stale_after_s * 1_000_000_000)
        )
        self._retry_delay_s = float(retry_delay_s)
        self._close_join_timeout_s = float(close_join_timeout_s)
        self._img_size = img_size

        self._frames: Deque[_Frame] = deque(maxlen=int(buffer_size))
        self._generation = 0
        self._condition = threading.Condition()
        self._stop_event = threading.Event()
        self._closed = False
        self._last_error: Optional[BaseException] = None
        self._last_error_monotonic_ns: Optional[int] = None

        self._thread = threading.Thread(
            target=self._run,
            name=f"BackgroundCamera[{self._name}]",
            daemon=True,
        )
        self._thread.start()

    def __repr__(self) -> str:
        return f"BackgroundCamera(name={self._name!r}, camera={self._camera!r})"

    @property
    def type(self) -> Any:
        """Forward the camera type without caching it."""

        return self._camera.type

    @property
    def calibration(self) -> Any:
        """Forward calibration metadata without copying it."""

        return self._camera.calibration

    @property
    def is_alive(self) -> bool:
        """Whether the acquisition worker is still running."""

        return self._thread.is_alive()

    @property
    def generation(self) -> int:
        """Monotonic count of successfully published physical frames."""

        with self._condition:
            return self._generation

    def _run(self) -> None:
        while not self._stop_event.is_set():
            try:
                if self._img_size is None:
                    payload = self._camera.read()
                else:
                    payload = self._camera.read(img_size=self._img_size)
                received_monotonic_ns = time.monotonic_ns()
            except Exception as error:
                if self._stop_event.is_set():
                    break
                with self._condition:
                    self._last_error = error
                    self._last_error_monotonic_ns = time.monotonic_ns()
                    self._condition.notify_all()
                self._stop_event.wait(self._retry_delay_s)
                continue

            if self._stop_event.is_set():
                break
            with self._condition:
                self._generation += 1
                self._frames.append(
                    _Frame(
                        payload=payload,
                        received_monotonic_ns=received_monotonic_ns,
                        generation=self._generation,
                    )
                )
                self._last_error = None
                self._last_error_monotonic_ns = None
                self._condition.notify_all()

    def wait_for_first_frame(self, timeout: Optional[float]) -> bool:
        """Wait until one successful frame is available.

        A previously published but stale frame is not considered ready.
        """

        return self.wait_for_fresh_frame(timeout)

    def wait_for_fresh_frame(
        self,
        timeout: Optional[float],
        *,
        after_generation: Optional[int] = None,
    ) -> bool:
        """Wait for a live frame, optionally newer than a known generation."""

        if timeout is not None and timeout < 0:
            raise ValueError("timeout cannot be negative")
        if after_generation is not None and after_generation < 0:
            raise ValueError("after_generation cannot be negative")
        minimum_generation = (
            1 if after_generation is None else int(after_generation) + 1
        )
        deadline = None if timeout is None else time.monotonic() + timeout
        with self._condition:
            while not self._closed:
                if self._frames:
                    frame = self._frames[-1]
                    age_ns = time.monotonic_ns() - frame.received_monotonic_ns
                    fresh = (
                        self._stale_after_ns is None or age_ns <= self._stale_after_ns
                    )
                    if frame.generation >= minimum_generation and fresh:
                        return True
                remaining = None if deadline is None else deadline - time.monotonic()
                if remaining is not None and remaining <= 0:
                    return False
                self._condition.wait(remaining)
            return False

    @staticmethod
    def _error_description(error: Optional[BaseException]) -> str:
        if error is None:
            return "no device error was reported (the camera may be blocked)"
        return f"{type(error).__name__}: {error}"

    def read(
        self,
        img_size: Optional[Tuple[int, int]] = None,
    ) -> Any:
        """Return the latest frame immediately, rejecting stale sensor data."""

        if img_size is not None and img_size != self._img_size:
            raise ValueError(
                "BackgroundCamera image size is fixed when constructed; "
                f"configured={self._img_size!r}, requested={img_size!r}"
            )

        with self._condition:
            if self._closed:
                raise RuntimeError(f"Background camera {self._name} is closed")
            if not self._frames:
                detail = self._error_description(self._last_error)
                raise RuntimeError(
                    f"Background camera {self._name} has not produced a frame; "
                    f"most recent acquisition status: {detail}. Call "
                    "wait_for_first_frame(timeout) before read()."
                ) from self._last_error

            frame = self._frames[-1]
            age_ns = time.monotonic_ns() - frame.received_monotonic_ns
            if self._stale_after_ns is not None and age_ns > self._stale_after_ns:
                detail = self._error_description(self._last_error)
                raise RuntimeError(
                    f"Background camera {self._name} frame is stale "
                    f"({age_ns / 1e9:.3f} s old; limit "
                    f"{self._stale_after_ns / 1e9:.3f} s); most recent "
                    f"acquisition status: {detail}"
                ) from self._last_error
            return frame.payload

    def close(self) -> None:
        """Stop acquisition, closing the driver first to unblock its read."""

        with self._condition:
            if self._closed:
                return
            self._closed = True
            self._stop_event.set()
            self._condition.notify_all()

        close_error: Optional[BaseException] = None
        close = getattr(self._camera, "close", None)
        if close is not None:
            try:
                close()
            except BaseException as error:
                close_error = error

        if threading.current_thread() is not self._thread:
            self._thread.join(timeout=self._close_join_timeout_s)

        if close_error is not None:
            raise RuntimeError(
                f"Failed to close background camera {self._name}"
            ) from close_error
        if self._thread.is_alive():
            raise RuntimeError(
                f"Background camera {self._name} worker did not stop within "
                f"{self._close_join_timeout_s:.3f} s"
            )
