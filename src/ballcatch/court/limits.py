"""Command limits and altitude hold, applied identically in both backends."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ballcatch.court.geometry import COURT, DECISION_PERIOD_TICKS, TICKS_PER_SECOND, Court


@dataclass(frozen=True)
class CommandLimits:
    max_speed: float = 3.0  # m/s, horizontal magnitude
    max_accel: float = 2.0  # m/s^2, change between decisions
    boundary_buffer: float = 0.5  # m
    decision_dt: float = DECISION_PERIOD_TICKS / TICKS_PER_SECOND


LIMITS = CommandLimits()


def limit_command(
    desired_en,
    previous_en,
    position_en,
    limits: CommandLimits = LIMITS,
    court: Court = COURT,
) -> np.ndarray:
    """Clip magnitude, then rate-limit against the previous applied command, then suppress
    outward components inside the boundary buffer. Suppression runs last so it is never undone."""
    cmd = np.asarray(desired_en, dtype=float).copy()
    previous = np.asarray(previous_en, dtype=float)

    speed = np.linalg.norm(cmd)
    if speed > limits.max_speed:
        cmd *= limits.max_speed / speed

    delta = cmd - previous
    max_delta = limits.max_accel * limits.decision_dt
    delta_norm = np.linalg.norm(delta)
    if delta_norm > max_delta:
        cmd = previous + delta * (max_delta / delta_norm)

    east, north = position_en[0], position_en[1]
    buf = limits.boundary_buffer
    if east <= court.east_min + buf and cmd[0] < 0.0:
        cmd[0] = 0.0
    if east >= court.east_max - buf and cmd[0] > 0.0:
        cmd[0] = 0.0
    if north <= court.north_min + buf and cmd[1] < 0.0:
        cmd[1] = 0.0
    if north >= court.north_max - buf and cmd[1] > 0.0:
        cmd[1] = 0.0
    return cmd


def altitude_hold_velocity(estimated_z: float, court: Court = COURT) -> float:
    """ENU vertical velocity command holding the vehicle center at the nominal altitude."""
    return float(np.clip(1.5 * (court.hold_altitude - estimated_z), -0.5, 0.5))
