import json
import time
import unittest
from dataclasses import dataclass

from gello.sensors.paxini_tactile import PaxiniTactileReader


@dataclass(frozen=True)
class _Descriptor:
    key: str
    slot_name: str
    group_index: int
    model_hint: str
    taxel_count: int


@dataclass(frozen=True)
class _Info:
    board_version: str
    sensor_descriptors: tuple


@dataclass(frozen=True)
class _Sample:
    descriptor: _Descriptor
    fx: int
    fy: int
    fz: int
    taxels: tuple


@dataclass(frozen=True)
class _Stream:
    sensors: tuple


class _FakeSession:
    def __init__(self, port, baudrate):
        self.port = port
        self.baudrate = baudrate
        self.recalibrated = False
        self.stopped = False
        self.closed = False
        self.descriptors = (
            _Descriptor("index-0", "Index", 0, "M2324-Core", 2),
            _Descriptor("thumb-0", "Thumb", 0, "M2716-Core", 3),
        )

    def initialize(self, timeout):
        return _Info("test-board", self.descriptors)

    def recalibrate(self, timeout):
        self.recalibrated = True

    def read_stream_frame(self, timeout):
        time.sleep(0.005)
        return _Stream(
            tuple(
                _Sample(
                    descriptor,
                    1,
                    -2,
                    3,
                    tuple((4, -5, 6) for _ in range(descriptor.taxel_count)),
                )
                for descriptor in self.descriptors
            )
        )

    def stop_stream(self, timeout):
        self.stopped = True

    def close(self):
        self.closed = True


class _OneShotSession(_FakeSession):
    def __init__(self, port, baudrate):
        super().__init__(port, baudrate)
        self.read_count = 0

    def read_stream_frame(self, timeout):
        if self.read_count == 0:
            self.read_count += 1
            return super().read_stream_frame(timeout)
        time.sleep(timeout)
        raise TimeoutError


class _InitializationFailureSession(_FakeSession):
    def initialize(self, timeout):
        raise RuntimeError("initialization failed")


class PaxiniTactileReaderTest(unittest.TestCase):
    def test_reads_and_names_all_sensor_arrays(self):
        sessions = []

        def factory(**kwargs):
            session = _FakeSession(**kwargs)
            sessions.append(session)
            return session

        reader = PaxiniTactileReader(
            driver_src_path="unused-with-injected-session",
            port="fake",
            expected_sensor_counts=(2, 3),
            recalibrate_on_start=True,
            session_factory=factory,
        )
        self.assertTrue(reader.wait_for_first_frame(1.0))
        data = reader.read()
        self.assertEqual(set(data), {"m2324_0", "m2716_0"})
        self.assertEqual(data["m2324_0"]["force_xyz"].tolist(), [1, -2, 3])
        self.assertEqual(data["m2324_0"]["taxels"].shape, (2, 3))
        self.assertEqual(data["m2716_0"]["taxels"].shape, (3, 3))
        self.assertEqual(data["m2324_0"]["units"], "raw_counts")
        self.assertEqual(
            data["m2324_0"]["taxel_positions_normalized_xy"], []
        )
        self.assertTrue(sessions[0].recalibrated)

        reader.close()
        reader.close()
        self.assertTrue(sessions[0].stopped)
        self.assertTrue(sessions[0].closed)

    def test_resolves_json_safe_taxel_positions_when_resolver_is_supplied(self):
        calls = []

        def resolve_template(*, model, taxel_count, slot_name):
            calls.append((model, taxel_count, slot_name))
            denominator = max(taxel_count - 1, 1)
            positions = tuple(
                (index / denominator, 1.0 - index / denominator)
                for index in range(taxel_count)
            )
            return positions, None, (), None

        reader = PaxiniTactileReader(
            driver_src_path="unused-with-injected-session",
            port="fake",
            expected_sensor_counts=(2, 3),
            recalibrate_on_start=False,
            session_factory=_FakeSession,
            sensor_template_resolver=resolve_template,
        )
        self.assertTrue(reader.wait_for_first_frame(1.0))

        metadata = reader.metadata
        self.assertEqual(
            metadata["m2324_0"]["taxel_positions_normalized_xy"],
            [[0.0, 1.0], [1.0, 0.0]],
        )
        self.assertEqual(
            metadata["m2716_0"]["taxel_positions_normalized_xy"],
            [[0.0, 1.0], [0.5, 0.5], [1.0, 0.0]],
        )
        self.assertEqual(
            calls,
            [("M2324-Core", 2, "Index"), ("M2716-Core", 3, "Thumb")],
        )
        json.dumps(metadata)

        metadata["m2324_0"]["taxel_positions_normalized_xy"][0][0] = 0.25
        self.assertEqual(
            reader.metadata["m2324_0"]["taxel_positions_normalized_xy"][0][0],
            0.0,
        )
        reader.close()

    def test_stale_frame_is_rejected(self):
        reader = PaxiniTactileReader(
            driver_src_path="unused-with-injected-session",
            port="fake",
            expected_sensor_counts=(2, 3),
            recalibrate_on_start=False,
            stale_after=0.01,
            session_factory=_OneShotSession,
        )
        self.assertTrue(reader.wait_for_first_frame(1.0))
        time.sleep(0.03)
        with self.assertRaisesRegex(RuntimeError, "stale"):
            reader.read()
        reader.close()

    def test_initialization_failure_closes_session(self):
        sessions = []

        def factory(**kwargs):
            session = _InitializationFailureSession(**kwargs)
            sessions.append(session)
            return session

        with self.assertRaisesRegex(RuntimeError, "initialization failed"):
            PaxiniTactileReader(
                driver_src_path="unused-with-injected-session",
                port="fake",
                expected_sensor_counts=(2, 3),
                session_factory=factory,
            )
        self.assertTrue(sessions[0].stopped)
        self.assertTrue(sessions[0].closed)


if __name__ == "__main__":
    unittest.main()
