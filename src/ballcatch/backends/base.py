"""Aircraft backend interface shared by the lightweight plant and PX4 SITL.

Times are seconds since ball launch on the backend's simulation clock. In SITL the Gazebo world
clock is authoritative and ``advance_to`` blocks until world time reaches the target.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np

from ballcatch.contracts import AircraftState, Scenario


class InfrastructureError(RuntimeError):
    """Backend failure unrelated to the controller; the attempt is retried in a fresh instance."""

    def __init__(self, code: str, message: str = ""):
        super().__init__(f"{code}: {message}" if message else code)
        self.code = code


class AircraftBackend(Protocol):
    name: str

    def start_episode(self, scenario: Scenario) -> None:
        """Bring the aircraft to stable hover at spawn; time 0 is the launch instant."""

    def advance_to(self, t: float) -> None:
        """Advance (lightweight) or wait (SITL) until simulation time >= t."""

    def truth_at(self, t: float) -> np.ndarray:
        """Aircraft center truth (ENU) at time t, interpolated between bracketing samples."""

    def estimate(self) -> AircraftState:
        """Latest estimator state as seen by the policy."""

    def command(self, horizontal_en: np.ndarray, vertical_up: float) -> None:
        """Apply a velocity setpoint (ENU)."""

    def end_episode(self) -> None:
        """Command zero horizontal velocity and release episode resources."""

    def close(self) -> None: ...
