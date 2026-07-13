"""Pygame status screen with an optional live PaXini tactile dashboard."""

from __future__ import annotations

import math
import time
from collections import deque
from typing import Any, Mapping, Optional, Sequence

import pygame


NORMAL = (128, 128, 128)
RED = (255, 0, 0)
GREEN = (0, 255, 0)
PURPLE = (160, 32, 240)

_STATE_COLORS = {
    "idle": NORMAL,
    "recording": GREEN,
    "stop": PURPLE,
    "delete": RED,
}
_STATE_LABELS = {
    "idle": "IDLE",
    "recording": "RECORDING",
    "stop": "SAVED",
    "delete": "DISCARDED",
}

_BACKGROUND = (8, 15, 22)
_CARD_BACKGROUND = (17, 27, 37)
_CARD_BORDER = (50, 67, 80)
_MAP_BACKGROUND = (6, 19, 26)
_MAP_BORDER = (21, 49, 61)
_TEXT = (235, 241, 245)
_MUTED_TEXT = (151, 165, 178)
_ONLINE = (42, 157, 143)
_OFFLINE = (214, 40, 40)
_INACTIVE_TAXEL = (68, 153, 153)
_TREND_COLORS = ((230, 57, 70), (42, 157, 143), (69, 123, 157))


def _lerp_color(
    start: Sequence[int], end: Sequence[int], ratio: float
) -> tuple[int, int, int]:
    ratio = min(max(float(ratio), 0.0), 1.0)
    return tuple(
        int(start[index] + (end[index] - start[index]) * ratio)
        for index in range(3)
    )


def force_color(value: float) -> tuple[int, int, int]:
    """Match paxini-host's fixed 0..255 green-to-red taxel-Fz palette."""
    base = _INACTIVE_TAXEL
    stops = (
        (0, 255, 0),
        (127, 255, 0),
        (255, 215, 0),
        (255, 165, 0),
        (255, 127, 0),
        (255, 114, 86),
        (255, 99, 71),
        (255, 69, 0),
        (238, 0, 0),
        (205, 0, 0),
    )
    ratio = min(max(float(value), 0.0), 255.0) / 255.0
    if ratio <= 0.1:
        return _lerp_color(base, stops[1], ratio * 10.0)
    segment = min(int(ratio * 10.0), 9)
    if segment >= 8:
        return _lerp_color(stops[8], stops[9], (ratio - 0.8) * 5.0)
    return _lerp_color(
        stops[segment],
        stops[segment + 1],
        ratio * 10.0 - segment,
    )


def fallback_taxel_positions(
    count: int, aspect_ratio: float = 1.0
) -> tuple[tuple[float, float], ...]:
    """Generate a deterministic grid when the driver has no sensor template."""
    count = max(int(count), 0)
    if count == 0:
        return ()
    columns = max(1, math.ceil(math.sqrt(count * max(aspect_ratio, 0.2))))
    rows = max(1, math.ceil(count / columns))
    return tuple(
        (
            (index % columns + 0.5) / columns,
            (index // columns + 0.5) / rows,
        )
        for index in range(count)
    )


def _vector3(value: Any) -> tuple[float, float, float]:
    try:
        if len(value) >= 3:
            return float(value[0]), float(value[1]), float(value[2])
    except (TypeError, ValueError, IndexError):
        pass
    return 0.0, 0.0, 0.0


class Screen:
    """Render demo state and live tactile data in one responsive window."""

    def __init__(
        self,
        tactile_metadata: Optional[Mapping[str, Mapping[str, Any]]] = None,
        target_fps: float = 30.0,
    ) -> None:
        pygame.init()
        self._metadata = {
            sensor_id: dict(metadata)
            for sensor_id, metadata in (tactile_metadata or {}).items()
        }
        self._show_tactile = bool(self._metadata)
        size = (1540, 900) if self._show_tactile else (800, 800)
        self._screen = pygame.display.set_mode(size, pygame.RESIZABLE)
        pygame.display.set_caption(
            "GELLO Teleop - PaXini tactile" if self._show_tactile else "GELLO Teleop"
        )

        self._font_large = pygame.font.SysFont("DejaVu Sans", 54, bold=True)
        self._font_heading = pygame.font.SysFont("DejaVu Sans", 24, bold=True)
        self._font_body = pygame.font.SysFont("DejaVu Sans", 17)
        self._font_small = pygame.font.SysFont("DejaVu Sans", 14)
        self._font_mono = pygame.font.SysFont("DejaVu Sans Mono", 17, bold=True)

        self._state = "idle"
        self._state_changed_at = time.monotonic()
        self._tactile: dict[str, Mapping[str, Any]] = {}
        self._tactile_error: Optional[str] = None
        self._history: dict[str, deque[tuple[float, float, float]]] = {}
        self._last_history_sequence: dict[str, Any] = {}
        self._position_cache: dict[tuple[str, int], tuple[tuple[float, float], ...]] = {}
        self._minimum_draw_interval = 1.0 / max(float(target_fps), 1.0)
        self._last_draw_time = 0.0
        self._closed = False
        self._close_requested = False
        self._draw(force=True)

    @property
    def close_requested(self) -> bool:
        return self._close_requested

    def update_state(self, state: str) -> bool:
        if state not in _STATE_COLORS:
            raise ValueError("Invalid state sent to Demo Collection Screen")
        if state != self._state:
            self._state = state
            self._state_changed_at = time.monotonic()
        return self._draw(force=True)

    def update_tactile(
        self,
        tactile: Optional[Mapping[str, Mapping[str, Any]]],
        error: Optional[str] = None,
    ) -> bool:
        if tactile is not None:
            self._tactile = dict(tactile)
            self._append_history(self._tactile)
        self._tactile_error = str(error) if error else None
        return self._draw(force=False)

    def _append_history(self, tactile: Mapping[str, Mapping[str, Any]]) -> None:
        for sensor_id, payload in tactile.items():
            sequence = payload.get("sequence")
            if (
                sequence is not None
                and self._last_history_sequence.get(sensor_id) == sequence
            ):
                continue
            self._last_history_sequence[sensor_id] = sequence
            history = self._history.setdefault(sensor_id, deque(maxlen=180))
            history.append(_vector3(payload.get("force_xyz")))

    def _pump_events(self) -> bool:
        if self._closed:
            return False
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self._close_requested = True
            elif event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                self._close_requested = True
            elif event.type == pygame.VIDEORESIZE:
                minimum = (1000, 620) if self._show_tactile else (480, 480)
                size = (max(event.w, minimum[0]), max(event.h, minimum[1]))
                self._screen = pygame.display.set_mode(size, pygame.RESIZABLE)
        return not self._close_requested

    def _draw(self, force: bool) -> bool:
        if not self._pump_events():
            return False
        now = time.monotonic()
        if not force and now - self._last_draw_time < self._minimum_draw_interval:
            return True

        if self._show_tactile:
            self._draw_dashboard(now)
        else:
            self._screen.fill(_STATE_COLORS[self._state])
        pygame.display.flip()
        self._last_draw_time = now
        return True

    def _draw_dashboard(self, now: float) -> None:
        self._screen.fill(_BACKGROUND)
        width, height = self._screen.get_size()
        status_width = min(330, max(260, int(width * 0.22)))
        status_rect = pygame.Rect(0, 0, status_width, height)
        self._draw_status_panel(status_rect, now)

        content = pygame.Rect(status_width, 0, width - status_width, height)
        self._draw_text("PAXINI TACTILE ARRAYS", self._font_heading, _TEXT, (content.x + 20, 17))
        online = bool(self._tactile) and self._tactile_error is None
        status_text = "LIVE" if online else "OFFLINE"
        status_color = _ONLINE if online else _OFFLINE
        status_surface = self._font_body.render(status_text, True, status_color)
        self._screen.blit(status_surface, (content.right - status_surface.get_width() - 22, 20))

        if self._tactile_error:
            message = self._tactile_error.replace("\n", " ")
            self._draw_text(message[:150], self._font_small, _OFFLINE, (content.x + 22, 49))

        sensor_ids = list(self._metadata)
        sensor_ids.extend(sorted(set(self._tactile) - set(sensor_ids)))
        if not sensor_ids:
            self._draw_text(
                "Waiting for tactile sensor metadata",
                self._font_heading,
                _MUTED_TEXT,
                content.center,
            )
            return

        margin = 16
        top = 76
        gap = 14
        columns = 2 if len(sensor_ids) > 1 else 1
        rows = math.ceil(len(sensor_ids) / columns)
        card_width = (content.width - margin * 2 - gap * (columns - 1)) // columns
        card_height = (height - top - margin - gap * (rows - 1)) // rows
        for index, sensor_id in enumerate(sensor_ids):
            row, column = divmod(index, columns)
            card = pygame.Rect(
                content.x + margin + column * (card_width + gap),
                top + row * (card_height + gap),
                card_width,
                card_height,
            )
            metadata = dict(self._metadata.get(sensor_id, {}))
            payload = self._tactile.get(sensor_id)
            if payload:
                metadata.update(
                    {
                        key: payload[key]
                        for key in (
                            "slot",
                            "group_index",
                            "model",
                            "taxel_count",
                            "taxel_positions_normalized_xy",
                        )
                        if key in payload
                    }
                )
            self._draw_sensor_card(card, sensor_id, metadata, payload)

    def _draw_status_panel(self, rect: pygame.Rect, now: float) -> None:
        color = _STATE_COLORS[self._state]
        pygame.draw.rect(self._screen, color, rect)
        foreground = (8, 18, 12) if self._state in ("idle", "recording") else (255, 255, 255)
        self._draw_text("GELLO TELEOP", self._font_heading, foreground, (rect.x + 24, 28))
        label = self._font_large.render(_STATE_LABELS[self._state], True, foreground)
        self._screen.blit(label, (rect.centerx - label.get_width() // 2, rect.centery - 80))
        if self._state == "recording":
            elapsed = self._font_heading.render(
                f"{now - self._state_changed_at:6.1f} s", True, foreground
            )
            self._screen.blit(elapsed, (rect.centerx - elapsed.get_width() // 2, rect.centery))

        instructions = (
            "Grip: hold to move",
            "Trigger: binary gripper",
            "A: save    B: discard",
            "Joystick click: re-anchor",
            "Esc: close teleop",
        )
        y = rect.bottom - 142
        for line in instructions:
            self._draw_text(line, self._font_body, foreground, (rect.x + 24, y))
            y += 25

    def _draw_sensor_card(
        self,
        rect: pygame.Rect,
        sensor_id: str,
        metadata: Mapping[str, Any],
        payload: Optional[Mapping[str, Any]],
    ) -> None:
        pygame.draw.rect(self._screen, _CARD_BACKGROUND, rect, border_radius=10)
        pygame.draw.rect(self._screen, _CARD_BORDER, rect, width=1, border_radius=10)

        slot = str(metadata.get("slot", "Sensor"))
        group = metadata.get("group_index")
        title = (
            f"{slot} G{group}  ·  {sensor_id}"
            if group is not None
            else f"{slot}  ·  {sensor_id}"
        )
        self._draw_text(title, self._font_heading, _TEXT, (rect.x + 15, rect.y + 12))
        model = str(metadata.get("model", "unknown"))
        self._draw_text(model, self._font_small, _MUTED_TEXT, (rect.x + 17, rect.y + 42))

        online = payload is not None and self._tactile_error is None
        state_surface = self._font_small.render(
            "ONLINE" if online else "OFFLINE", True, _ONLINE if online else _OFFLINE
        )
        self._screen.blit(
            state_surface,
            (rect.right - state_surface.get_width() - 15, rect.y + 16),
        )

        force = _vector3(payload.get("force_xyz") if payload else None)
        force_text = f"Fx {force[0]:+6.0f}   Fy {force[1]:+6.0f}   Fz {force[2]:+6.0f}  raw"
        self._draw_text(force_text, self._font_mono, _TEXT, (rect.x + 15, rect.y + 66))

        content_top = rect.y + 98
        content_bottom = rect.bottom - 18
        content_height = max(content_bottom - content_top, 20)
        map_width = max(int(rect.width * 0.49), 120)
        map_outer = pygame.Rect(rect.x + 14, content_top, map_width, content_height)
        right = pygame.Rect(
            map_outer.right + 14,
            content_top,
            max(rect.right - map_outer.right - 28, 80),
            content_height,
        )
        taxels = payload.get("taxels") if payload else None
        self._draw_taxel_map(map_outer, sensor_id, metadata, taxels)
        trend_height = max(int(right.height * 0.57), 70)
        trend_rect = pygame.Rect(right.x, right.y, right.width, trend_height)
        self._draw_trend(trend_rect, sensor_id)
        arrow_rect = pygame.Rect(
            right.x,
            trend_rect.bottom + 8,
            right.width,
            max(right.bottom - trend_rect.bottom - 8, 35),
        )
        self._draw_force_arrow(arrow_rect, force)

    def _positions_for(
        self,
        sensor_id: str,
        metadata: Mapping[str, Any],
        count: int,
    ) -> tuple[tuple[float, float], ...]:
        key = (sensor_id, count)
        cached = self._position_cache.get(key)
        if cached is not None:
            return cached
        raw = metadata.get("taxel_positions_normalized_xy", ())
        positions: tuple[tuple[float, float], ...] = ()
        try:
            candidate = tuple((float(point[0]), float(point[1])) for point in raw)
            if len(candidate) == count and all(
                math.isfinite(value) and 0.0 <= value <= 1.0
                for point in candidate
                for value in point
            ):
                positions = candidate
        except (TypeError, ValueError, IndexError):
            positions = ()
        if not positions:
            positions = fallback_taxel_positions(count, self._sensor_aspect(metadata))
        self._position_cache[key] = positions
        return positions

    @staticmethod
    def _sensor_aspect(metadata: Mapping[str, Any]) -> float:
        model = str(metadata.get("model", ""))
        if model.startswith("M2716"):
            return 17.0 / 27.0
        if model.startswith("M2324"):
            return 23.0 / 24.0
        return 1.0

    def _draw_taxel_map(
        self,
        outer: pygame.Rect,
        sensor_id: str,
        metadata: Mapping[str, Any],
        taxels: Any,
    ) -> None:
        pygame.draw.rect(self._screen, _MAP_BACKGROUND, outer, border_radius=8)
        pygame.draw.rect(self._screen, _MAP_BORDER, outer, width=1, border_radius=8)
        try:
            count = len(taxels) if taxels is not None else int(metadata.get("taxel_count", 0))
        except (TypeError, ValueError):
            count = 0
        positions = self._positions_for(sensor_id, metadata, count)

        inner = outer.inflate(-22, -24)
        aspect = self._sensor_aspect(metadata)
        if inner.width / max(inner.height, 1) > aspect:
            sensor_height = inner.height
            sensor_width = int(sensor_height * aspect)
        else:
            sensor_width = inner.width
            sensor_height = int(sensor_width / max(aspect, 0.1))
        sensor_rect = pygame.Rect(0, 0, max(sensor_width, 1), max(sensor_height, 1))
        sensor_rect.center = inner.center
        base_radius = max(
            2,
            min(
                5,
                int(
                    min(sensor_rect.width, sensor_rect.height)
                    / max(math.sqrt(max(count, 1)) * 4.7, 1)
                ),
            ),
        )

        fz_values = []
        for index, (x_norm, y_norm) in enumerate(positions):
            sample = (
                _vector3(taxels[index])
                if taxels is not None and index < len(taxels)
                else (0.0, 0.0, 0.0)
            )
            fz = max(sample[2], 0.0)
            fz_values.append(fz)
            point = (
                int(sensor_rect.left + x_norm * sensor_rect.width),
                int(sensor_rect.top + y_norm * sensor_rect.height),
            )
            radius = base_radius + int(min(fz, 255.0) / 255.0 * 2.0)
            pygame.draw.circle(
                self._screen,
                force_color(fz) if fz > 0 else _INACTIVE_TAXEL,
                point,
                radius,
            )
            if abs(sample[0]) + abs(sample[1]) >= 8.0:
                vector_scale = max(base_radius * 1.7, 4.0)
                endpoint = (
                    int(
                        point[0]
                        + max(min(sample[0] / 127.0, 1.0), -1.0)
                        * vector_scale
                    ),
                    int(
                        point[1]
                        - max(min(sample[1] / 127.0, 1.0), -1.0)
                        * vector_scale
                    ),
                )
                pygame.draw.line(
                    self._screen,
                    (224, 238, 244),
                    point,
                    endpoint,
                    1,
                )

        if fz_values:
            summary = (
                f"taxel Fz  max {max(fz_values):.0f}  "
                f"mean {sum(fz_values) / len(fz_values):.1f}"
            )
            surface = self._font_small.render(summary, True, _MUTED_TEXT)
            self._screen.blit(
                surface,
                (outer.centerx - surface.get_width() // 2, outer.bottom - 19),
            )

    def _draw_trend(self, rect: pygame.Rect, sensor_id: str) -> None:
        pygame.draw.rect(self._screen, (12, 20, 29), rect, border_radius=6)
        pygame.draw.rect(self._screen, _CARD_BORDER, rect, width=1, border_radius=6)
        self._draw_text(
            "aggregate force trend",
            self._font_small,
            _MUTED_TEXT,
            (rect.x + 7, rect.y + 5),
        )
        graph = pygame.Rect(
            rect.x + 7,
            rect.y + 25,
            max(rect.width - 14, 1),
            max(rect.height - 33, 1),
        )
        pygame.draw.line(
            self._screen,
            (54, 67, 78),
            (graph.left, graph.centery),
            (graph.right, graph.centery),
            1,
        )
        history = list(self._history.get(sensor_id, ()))
        if len(history) < 2:
            return
        maximum = max(32.0, max(abs(value) for sample in history for value in sample))
        for axis, color in enumerate(_TREND_COLORS):
            points = []
            for index, sample in enumerate(history):
                x = graph.left + index * graph.width / max(len(history) - 1, 1)
                if axis == 2:
                    y = graph.bottom - max(sample[axis], 0.0) / maximum * graph.height
                else:
                    y = graph.centery - sample[axis] / maximum * graph.height * 0.48
                points.append((int(x), int(y)))
            pygame.draw.lines(self._screen, color, False, points, 2)

    def _draw_force_arrow(self, rect: pygame.Rect, force: tuple[float, float, float]) -> None:
        self._draw_text("aggregate Fx / Fy", self._font_small, _MUTED_TEXT, (rect.x + 5, rect.y))
        center = (rect.centerx, rect.y + max((rect.height + 16) // 2, 20))
        radius = max(min(rect.width, rect.height - 18) // 2 - 4, 4)
        pygame.draw.circle(self._screen, (55, 70, 82), center, radius, 1)
        planar_max = max(abs(force[0]), abs(force[1]), 32.0)
        endpoint = (
            int(center[0] + force[0] / planar_max * radius),
            int(center[1] - force[1] / planar_max * radius),
        )
        pygame.draw.line(self._screen, (250, 190, 70), center, endpoint, 3)
        pygame.draw.circle(self._screen, (250, 190, 70), endpoint, 3)

    def _draw_text(
        self,
        text: str,
        font: pygame.font.Font,
        color: tuple[int, int, int],
        position: Sequence[int],
    ) -> None:
        surface = font.render(str(text), True, color)
        self._screen.blit(surface, (int(position[0]), int(position[1])))

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        pygame.display.quit()
        pygame.quit()
