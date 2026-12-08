"""Lightweight training aircraft: horizontal first-order velocity lag with a command delay.

Altitude is held exactly at the nominal height (a disclosed approximation). Defaults are the
pre-calibration smoke values; Ticket 4 replaces them with fitted parameters.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

import numpy as np

from ballcatch.contracts import AircraftState, Scenario
from ballcatch.court.geometry import BALL_DT, COURT, Court, seconds_to_ticks


@dataclass(frozen=True)
class PlantParams:
    time_constant: float = 0.25  # s
    delay_s: float = 0.05  # s


class LightweightBackend:
    name = "lightweight"

    def __init__(self, params: PlantParams = PlantParams(), court: Court = COURT):
        self.params = params
        self.court = court
        self._alpha = 1.0 - math.exp(-BALL_DT / params.time_constant)
        self._delay_ticks = seconds_to_ticks(params.delay_s)

    def start_episode(self, scenario: Scenario) -> None:
        self.tick = 0
        self.position = np.array([self.court.spawn_east, self.court.spawn_north, 0.0])
        self.position[2] = self.court.hold_altitude
        self.velocity = np.zeros(3)
        self._active_cmd = np.zeros(2)
        self._pending: deque[tuple[int, np.ndarray]] = deque()
        self._samples = [self.position.copy()]

    def command(self, horizontal_en, vertical_up: float = 0.0) -> None:
        self._pending.append(
            (self.tick + self._delay_ticks, np.asarray(horizontal_en, float).copy())
        )

    def _step(self) -> None:
        while self._pending and self._pending[0][0] <= self.tick:
            self._active_cmd = self._pending.popleft()[1]
        self.velocity[:2] += self._alpha * (self._active_cmd - self.velocity[:2])
        self.position[:2] += self.velocity[:2] * BALL_DT
        self.tick += 1
        self._samples.append(self.position.copy())

    def advance_to(self, t: float) -> None:
        target = seconds_to_ticks(t)
        while self.tick < target:
            self._step()

    def truth_at(self, t: float) -> np.ndarray:
        x = t / BALL_DT
        i = min(int(math.floor(x + 1e-9)), len(self._samples) - 1)
        if i + 1 >= len(self._samples) or abs(x - i) < 1e-9:
            return self._samples[i].copy()
        s = x - i
        return (1 - s) * self._samples[i] + s * self._samples[i + 1]

    def estimate(self) -> AircraftState:
        p, v = self.position, self.velocity
        return AircraftState(
            timestamp=self.tick * BALL_DT,
            position=(float(p[0]), float(p[1]), float(p[2])),
            velocity=(float(v[0]), float(v[1]), float(v[2])),
        )

    def end_episode(self) -> None:
        self.command(np.zeros(2))

    def close(self) -> None:
        pass
