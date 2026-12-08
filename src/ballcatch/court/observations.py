"""Observation schedule, delivery queue and the fixed-size policy history.

All corruption (noise, delay, dropout) is decided up front from the scenario's sensor seed, so
every controller and both backends see the identical measurement schedule for a scenario.
Scheduling uses integer ball ticks.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ballcatch.contracts import Observation, ObservationProfile
from ballcatch.court.geometry import CAPTURE_PERIOD_TICKS, seconds_to_ticks, tick_to_time

HISTORY_SLOTS = 12
STALE_AFTER_S = 0.35


@dataclass(frozen=True)
class ScheduledCapture:
    seq: int
    capture_tick: int
    delivery_tick: int
    noise: tuple[float, float, float]
    dropped: bool


def build_sensor_schedule(
    profile: ObservationProfile, sensor_seed: int, max_duration: float
) -> list[ScheduledCapture]:
    rng = np.random.default_rng(sensor_seed)
    delay_ticks = seconds_to_ticks(profile.delay_s)
    n_captures = seconds_to_ticks(max_duration) // CAPTURE_PERIOD_TICKS + 1
    noise = rng.normal(0.0, profile.noise_std, size=(n_captures, 3))
    dropped = rng.random(n_captures) < profile.dropout_prob
    return [
        ScheduledCapture(
            seq=i,
            capture_tick=i * CAPTURE_PERIOD_TICKS,
            delivery_tick=i * CAPTURE_PERIOD_TICKS + delay_ticks,
            noise=(float(noise[i, 0]), float(noise[i, 1]), float(noise[i, 2])),
            dropped=bool(dropped[i]),
        )
        for i in range(n_captures)
    ]


class ObservationQueue:
    """Captures ball truth on schedule and releases observations when they are due."""

    def __init__(self, schedule: list[ScheduledCapture]):
        self._by_capture_tick = {c.capture_tick: c for c in schedule}
        self._pending: list[Observation] = []
        self.captured: list[Observation] = []  # every capture, dropped ones marked unavailable

    def on_tick(self, tick: int, ball_position: np.ndarray) -> list[Observation]:
        """Capture (if scheduled) then deliver everything due at ``tick``, ordered by
        (delivery time, sequence)."""
        capture = self._by_capture_tick.get(tick)
        if capture is not None:
            pos = np.asarray(ball_position, dtype=float) + np.asarray(capture.noise)
            obs = Observation(
                seq=capture.seq,
                capture_time=tick_to_time(capture.capture_tick),
                delivery_time=tick_to_time(capture.delivery_tick),
                position=(float(pos[0]), float(pos[1]), float(pos[2])),
                available=not capture.dropped,
            )
            self.captured.append(obs)
            if obs.available:
                self._pending.append(obs)

        now = tick_to_time(tick)
        due = [o for o in self._pending if o.delivery_time <= now + 1e-9]
        if due:
            self._pending = [o for o in self._pending if o.delivery_time > now + 1e-9]
            due.sort(key=lambda o: (o.delivery_time, o.seq))
        return due


@dataclass(frozen=True)
class HistoryArrays:
    """Zero-filled policy view; slot 0 is the most recent capture."""

    positions: np.ndarray  # (HISTORY_SLOTS, 3)
    ages: np.ndarray  # (HISTORY_SLOTS,) seconds since capture
    mask: np.ndarray  # (HISTORY_SLOTS,) 1.0 where filled


class ObservationHistory:
    """Read-only window of the most recent delivered observations, retained by capture time."""

    def __init__(self, slots: int = HISTORY_SLOTS):
        self.slots = slots
        self._items: list[Observation] = []

    def extend(self, observations: list[Observation]) -> None:
        for obs in observations:
            self._items.append(obs)
        self._items.sort(key=lambda o: (o.capture_time, o.seq), reverse=True)
        del self._items[self.slots :]

    @property
    def observations(self) -> tuple[Observation, ...]:
        return tuple(self._items)

    @property
    def latest(self) -> Observation | None:
        return self._items[0] if self._items else None

    def is_stale(self, now: float, stale_after: float = STALE_AFTER_S) -> bool:
        latest = self.latest
        return latest is None or (now - latest.capture_time) > stale_after + 1e-9

    def as_arrays(self, now: float) -> HistoryArrays:
        positions = np.zeros((self.slots, 3))
        ages = np.zeros(self.slots)
        mask = np.zeros(self.slots)
        for i, obs in enumerate(self._items):
            positions[i] = obs.position
            ages[i] = now - obs.capture_time
            mask[i] = 1.0
        return HistoryArrays(positions, ages, mask)
