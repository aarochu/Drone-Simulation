"""Policy interface. Controllers see only delivered observations and the aircraft estimate;
ball and aircraft truth never cross this boundary."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from ballcatch.contracts import AircraftState, Observation
from ballcatch.court.observations import HistoryArrays


@dataclass(frozen=True)
class PolicyInput:
    time: float  # simulation time since launch [s]
    observations: tuple[Observation, ...]  # delivered history, newest capture first, <= 12
    history: HistoryArrays  # zero-filled fixed-shape view of the same history
    aircraft: AircraftState  # estimator state (truth in the lightweight backend)
    previous_command: np.ndarray  # last applied (limited) horizontal command, ENU (east, north)


@dataclass(frozen=True)
class ControllerOutput:
    command: np.ndarray  # desired horizontal velocity, ENU (east, north) [m/s]
    prediction: np.ndarray | None = None  # predicted ball crossing (east, north, up), if any
    forecast: np.ndarray | None = None  # (k, 3) predicted ball positions ahead, for replays


class Controller(Protocol):
    controller_id: str

    def reset(self) -> None: ...

    def act(self, inp: PolicyInput) -> ControllerOutput: ...


ZERO_OUTPUT = ControllerOutput(command=np.zeros(2))
