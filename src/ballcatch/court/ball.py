"""Ball integrator shared by the lightweight and SITL backends.

Gravity plus quadratic drag ``-k * |v| * v``, semi-implicit Euler at 100 Hz.
"""

from __future__ import annotations

import numpy as np

from ballcatch.court.geometry import BALL_DT, GRAVITY, tick_to_time


def ball_acceleration(velocity: np.ndarray, drag_k: float) -> np.ndarray:
    return GRAVITY - drag_k * np.linalg.norm(velocity) * velocity


def step_ball(
    position: np.ndarray, velocity: np.ndarray, drag_k: float, dt: float = BALL_DT
) -> tuple[np.ndarray, np.ndarray]:
    """One semi-implicit Euler step: update velocity first, then position with the new velocity."""
    new_velocity = velocity + ball_acceleration(velocity, drag_k) * dt
    new_position = position + new_velocity * dt
    return new_position, new_velocity


class BallIntegrator:
    """Stateful ball advanced in integer ticks from launch (tick 0)."""

    def __init__(self, position, velocity, drag_k: float):
        self.position = np.array(position, dtype=float)
        self.velocity = np.array(velocity, dtype=float)
        self.drag_k = float(drag_k)
        self.tick = 0

    @property
    def time(self) -> float:
        return tick_to_time(self.tick)

    def step(self) -> None:
        self.position, self.velocity = step_ball(self.position, self.velocity, self.drag_k)
        self.tick += 1

    def advance_to(self, tick: int) -> None:
        if tick < self.tick:
            raise ValueError(f"cannot rewind ball from tick {self.tick} to {tick}")
        while self.tick < tick:
            self.step()
