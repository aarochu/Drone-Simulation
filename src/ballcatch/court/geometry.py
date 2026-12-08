"""Court geometry and simulation timing constants."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

GRAVITY = np.array([0.0, 0.0, -9.81])

TICKS_PER_SECOND = 100  # ball integration rate
BALL_DT = 1.0 / TICKS_PER_SECOND
DECISION_PERIOD_TICKS = 5  # 20 Hz policy decisions
CAPTURE_PERIOD_TICKS = 5  # 20 Hz observation capture


def tick_to_time(tick: int) -> float:
    return tick / TICKS_PER_SECOND


def seconds_to_ticks(seconds: float) -> int:
    return round(seconds * TICKS_PER_SECOND)


@dataclass(frozen=True)
class Court:
    east_min: float = 0.0
    east_max: float = 12.0
    north_min: float = -4.0
    north_max: float = 4.0
    spawn_east: float = 8.0
    spawn_north: float = 0.0
    hold_altitude: float = 1.6
    net_offset: float = 0.2  # net center above vehicle center
    net_radius: float = 0.45
    launch_position: tuple[float, float, float] = (0.5, 0.0, 1.1)

    @property
    def net_height(self) -> float:
        return self.hold_altitude + self.net_offset

    @property
    def spawn_net_center(self) -> np.ndarray:
        return np.array([self.spawn_east, self.spawn_north, self.net_height])

    def contains_en(self, east: float, north: float) -> bool:
        return self.east_min <= east <= self.east_max and self.north_min <= north <= self.north_max


COURT = Court()
