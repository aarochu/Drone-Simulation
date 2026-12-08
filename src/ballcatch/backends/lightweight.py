"""Lightweight training aircraft: horizontal first-order velocity lag with a command delay.

Altitude is held exactly at the nominal height (a disclosed approximation). Defaults are the
pre-calibration smoke values; Ticket 4 replaces them with fitted parameters.
"""

from __future__ import annotations

import json
import math
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ballcatch.contracts import AircraftState, Scenario
from ballcatch.court.geometry import BALL_DT, COURT, Court, seconds_to_ticks

PLANT_FIT_PATH = Path(__file__).resolve().parents[3] / "configs" / "plant" / "plant_fit.json"
TAU_RANGE = (0.05, 1.0)
DELAY_RANGE = (0.0, 0.5)  # matches the calibration delay grid (plan v1.3)
POLICY_TICK_S = 0.05


@dataclass(frozen=True)
class PlantParams:
    time_constant: float = 0.25  # s; pre-calibration smoke default
    delay_s: float = 0.05  # s; pre-calibration smoke default

    @classmethod
    def fitted(cls, path: Path = PLANT_FIT_PATH) -> PlantParams:
        """Calibrated parameters from ``ballcatch calibrate``; smoke defaults if absent."""
        if not path.exists():
            return cls()
        return cls(**json.loads(path.read_text())["plant"])

    def randomized(self, rng: np.random.Generator) -> PlantParams:
        """Training randomization: tau x U(0.8, 1.2), delay +/- one policy tick, clamped."""
        tau = float(np.clip(self.time_constant * rng.uniform(0.8, 1.2), *TAU_RANGE))
        delay = self.delay_s + POLICY_TICK_S * int(rng.integers(-1, 2))
        return PlantParams(tau, float(np.clip(delay, *DELAY_RANGE)))


class LightweightBackend:
    name = "lightweight"

    def __init__(self, params: PlantParams | None = None, court: Court = COURT):
        self.params = params = PlantParams.fitted() if params is None else params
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
