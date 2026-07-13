import os
import unittest

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import numpy as np
import pygame

from gello.data_utils.demo_collection_screen import (
    Screen,
    fallback_taxel_positions,
    force_color,
)


def _metadata():
    sensors = (
        ("m2324_0", "Middle", 1, "M2324-Core", 68),
        ("m2324_1", "Little", 1, "M2324-Core", 68),
        ("m2716_0", "Middle", 0, "M2716-Core", 116),
        ("m2716_1", "Little", 0, "M2716-Core", 116),
    )
    return {
        sensor_id: {
            "sensor_id": sensor_id,
            "slot": slot,
            "group_index": group,
            "model": model,
            "taxel_count": count,
            "taxel_positions_normalized_xy": [
                list(point) for point in fallback_taxel_positions(count)
            ],
        }
        for sensor_id, slot, group, model, count in sensors
    }


def _snapshot(metadata, sequence=1):
    result = {}
    for sensor_index, (sensor_id, sensor) in enumerate(metadata.items()):
        count = sensor["taxel_count"]
        taxels = np.zeros((count, 3), dtype=np.int16)
        taxels[:, 0] = np.arange(count) % 15
        taxels[:, 1] = -(np.arange(count) % 11)
        taxels[:, 2] = np.linspace(0, 255, count, dtype=np.int16)
        result[sensor_id] = {
            **sensor,
            "sequence": sequence,
            "force_xyz": np.array(
                [20 + sensor_index, -30 - sensor_index, 120],
                dtype=np.int32,
            ),
            "taxels": taxels,
        }
    return result


class DemoCollectionScreenTest(unittest.TestCase):
    def tearDown(self):
        pygame.quit()

    def test_palette_and_fallback_layout_are_bounded(self):
        self.assertEqual(force_color(-1), force_color(0))
        self.assertEqual(force_color(256), force_color(255))
        self.assertNotEqual(force_color(0), force_color(255))
        positions = fallback_taxel_positions(116, aspect_ratio=17 / 27)
        self.assertEqual(len(positions), 116)
        self.assertTrue(
            all(0.0 <= value <= 1.0 for point in positions for value in point)
        )

    def test_renders_four_live_sensor_panels_and_handles_close(self):
        metadata = _metadata()
        screen = Screen(tactile_metadata=metadata, target_fps=1000)
        try:
            self.assertTrue(screen.update_tactile(_snapshot(metadata)))
            self.assertTrue(screen.update_state("recording"))
            surface = pygame.display.get_surface()
            self.assertEqual(surface.get_size(), (1540, 900))
            pixels = pygame.surfarray.array3d(surface)
            self.assertGreater(len(np.unique(pixels.reshape(-1, 3), axis=0)), 10)

            self.assertTrue(
                screen.update_tactile(None, error="tactile data is stale")
            )
            pygame.event.post(pygame.event.Event(pygame.QUIT))
            self.assertFalse(screen.update_tactile(_snapshot(metadata, 2)))
            self.assertTrue(screen.close_requested)
        finally:
            screen.close()
            screen.close()

    def test_legacy_status_only_mode_is_preserved(self):
        screen = Screen()
        try:
            self.assertEqual(pygame.display.get_surface().get_size(), (800, 800))
            self.assertTrue(screen.update_state("delete"))
            with self.assertRaisesRegex(ValueError, "Invalid state"):
                screen.update_state("bad-state")
        finally:
            screen.close()


if __name__ == "__main__":
    unittest.main()
