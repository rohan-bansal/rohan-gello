import queue
import threading
import time
import unittest

import numpy as np

from gello.cameras.background_camera import BackgroundCamera


class _QueuedCamera:
    type = "TestCamera"

    def __init__(self):
        self.calibration = {"serial": "test-123"}
        self._items = queue.Queue()
        self._closed = False
        self.close_count = 0
        self.read_count = 0
        self.read_event = threading.Event()

    def put(self, item):
        self._items.put(item)

    def read(self, img_size=None):
        self.read_count += 1
        self.read_event.set()
        item = self._items.get()
        if isinstance(item, BaseException):
            raise item
        return item

    def close(self):
        self.close_count += 1
        self._closed = True
        self._items.put(RuntimeError("camera closed"))


def _wait_until(predicate, timeout=1.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.001)
    return predicate()


class BackgroundCameraTest(unittest.TestCase):
    def test_returns_exact_latest_payload_and_forwards_metadata(self):
        camera = _QueuedCamera()
        background = BackgroundCamera(camera, name="agentview")
        self.addCleanup(background.close)

        image = np.arange(12, dtype=np.uint8).reshape(2, 2, 3)
        payload = {
            "rgb": image,
            "read_wall_time_ns": 123,
            "rgb_timestamp_ms": 4.5,
        }
        camera.put(payload)

        self.assertTrue(background.wait_for_first_frame(1.0))
        first_generation = background.generation
        self.assertIs(background.read(), payload)
        self.assertIs(background.read()["rgb"], image)
        self.assertEqual(background.type, "TestCamera")
        self.assertIs(background.calibration, camera.calibration)

        second = {"rgb": np.zeros((1, 1, 3), dtype=np.uint8)}
        camera.put(second)
        self.assertTrue(
            background.wait_for_fresh_frame(1.0, after_generation=first_generation)
        )
        self.assertIs(background.read(), second)

    def test_read_is_nonblocking_and_stale_frame_is_rejected(self):
        camera = _QueuedCamera()
        background = BackgroundCamera(
            camera,
            name="wrist",
            stale_after_s=0.02,
        )
        self.addCleanup(background.close)
        camera.put({"frame": 1})
        self.assertTrue(background.wait_for_first_frame(1.0))

        start = time.monotonic()
        self.assertEqual(background.read(), {"frame": 1})
        self.assertLess(time.monotonic() - start, 0.01)

        time.sleep(0.04)
        self.assertFalse(background.wait_for_first_frame(0.005))
        with self.assertRaisesRegex(RuntimeError, "wrist frame is stale"):
            background.read()

    def test_transient_error_keeps_recent_frame_then_recovers(self):
        camera = _QueuedCamera()
        background = BackgroundCamera(
            camera,
            stale_after_s=0.5,
            retry_delay_s=0.001,
        )
        self.addCleanup(background.close)

        first = {"frame": 1}
        camera.put(first)
        self.assertTrue(background.wait_for_first_frame(1.0))
        camera.put(OSError("temporary USB error"))
        self.assertTrue(_wait_until(lambda: camera.read_count >= 3))
        self.assertIs(background.read(), first)

        second = {"frame": 2}
        camera.put(second)
        self.assertTrue(_wait_until(lambda: background.read() is second))

    def test_error_before_first_frame_is_clear_and_wait_times_out(self):
        camera = _QueuedCamera()
        background = BackgroundCamera(camera, retry_delay_s=0.001)
        self.addCleanup(background.close)
        camera.put(OSError("device unavailable"))
        self.assertTrue(_wait_until(lambda: camera.read_count >= 2))

        self.assertFalse(background.wait_for_first_frame(0.01))
        with self.assertRaisesRegex(
            RuntimeError,
            "has not produced a frame.*OSError: device unavailable",
        ):
            background.read()

    def test_close_unblocks_worker_and_is_idempotent(self):
        camera = _QueuedCamera()
        background = BackgroundCamera(camera, close_join_timeout_s=0.5)
        self.assertTrue(camera.read_event.wait(1.0))

        background.close()
        background.close()

        self.assertFalse(background.is_alive)
        self.assertEqual(camera.close_count, 1)


if __name__ == "__main__":
    unittest.main()
