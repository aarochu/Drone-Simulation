"""Ballistic baseline.

Least-squares fit of ball position and velocity from the latest delivered observations after
removing known gravity from the vertical axis (drag is not modeled). Predicts the first future
descending crossing of net height and steers toward it with ``1.5 * displacement``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ballcatch.controllers.base import ZERO_OUTPUT, ControllerOutput, PolicyInput
from ballcatch.court.geometry import COURT, GRAVITY, Court
from ballcatch.training.features import FORECAST_HORIZONS_S

MIN_SAMPLES = 4
GAIN = 1.5
HALF_G = 0.5 * -GRAVITY[2]


@dataclass(frozen=True)
class BallisticFit:
    t_ref: float  # capture time of the newest sample
    position: np.ndarray  # fitted position at t_ref
    velocity: np.ndarray  # fitted velocity at t_ref

    def position_at(self, t: float) -> np.ndarray:
        tau = t - self.t_ref
        return self.position + self.velocity * tau + GRAVITY * 0.5 * tau**2

    def descending_crossing_time(self, height: float, after: float) -> float | None:
        """First time > ``after`` at which z falls through ``height``, or None."""
        p, v = self.position[2] - height, self.velocity[2]
        disc = v * v + 4.0 * HALF_G * p
        if disc < 0.0:
            return None
        tau = (v + np.sqrt(disc)) / (2.0 * HALF_G)  # later root is the descending one
        t = self.t_ref + tau
        return float(t) if t > after else None


def fit_ballistic(observations, min_samples: int = MIN_SAMPLES) -> BallisticFit | None:
    obs = [o for o in observations if o.available]
    if len(obs) < min_samples:
        return None
    t_ref = max(o.capture_time for o in obs)
    tau = np.array([o.capture_time - t_ref for o in obs])
    pos = np.array([o.position for o in obs], dtype=float)
    pos[:, 2] += HALF_G * tau**2  # remove known gravity
    design = np.column_stack([np.ones_like(tau), tau])
    if np.ptp(tau) <= 0.0:
        return None
    coef, *_ = np.linalg.lstsq(design, pos, rcond=None)
    return BallisticFit(t_ref, coef[0], coef[1])


class BallisticController:
    controller_id = "ballistic"

    def __init__(self, court: Court = COURT, gain: float = GAIN):
        self.court = court
        self.gain = gain

    def reset(self) -> None:
        pass

    def act(self, inp: PolicyInput) -> ControllerOutput:
        fit = fit_ballistic(inp.observations)
        if fit is None:
            return ZERO_OUTPUT
        forecast = np.array([fit.position_at(inp.time + h) for h in FORECAST_HORIZONS_S])
        net_height = inp.aircraft.position[2] + self.court.net_offset
        t_cross = fit.descending_crossing_time(net_height, after=inp.time)
        if t_cross is None:
            return ControllerOutput(command=np.zeros(2), forecast=forecast)
        target = fit.position_at(t_cross)
        displacement = target[:2] - np.asarray(inp.aircraft.position[:2])
        return ControllerOutput(
            command=self.gain * displacement, prediction=target, forecast=forecast
        )


class StationaryController:
    """Holds position; reference for scoring tests."""

    controller_id = "stationary"

    def reset(self) -> None:
        pass

    def act(self, inp: PolicyInput) -> ControllerOutput:
        return ZERO_OUTPUT


CONTROLLERS = {"ballistic": BallisticController, "stationary": StationaryController}
