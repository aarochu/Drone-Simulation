"""Fixed-shape policy features shared by PPO training and inference.

Layout (80 floats):
  12 history slots x [east, north, up relative to the aircraft estimate, age, mask]   60
  aircraft estimate [east, north, up relative to spawn/hold altitude, ve, vn, vu]      6
  previous applied horizontal command [east, north]                                     2
  3 forecast horizons x [east, north, up relative to the aircraft estimate, mask]     12

Plain PPO passes zero forecast slots and masks so both variants share one network shape.
"""

from __future__ import annotations

import numpy as np

from ballcatch.controllers.base import PolicyInput
from ballcatch.court.geometry import COURT, Court
from ballcatch.court.observations import HISTORY_SLOTS

FORECAST_HORIZONS_S = (0.25, 0.50, 0.75)
HISTORY_DIM = HISTORY_SLOTS * 5
AIRCRAFT_DIM = 6
COMMAND_DIM = 2
FORECAST_DIM = len(FORECAST_HORIZONS_S) * 4
OBS_DIM = HISTORY_DIM + AIRCRAFT_DIM + COMMAND_DIM + FORECAST_DIM


def policy_features(
    inp: PolicyInput,
    forecast_positions: np.ndarray | None = None,
    forecast_mask: np.ndarray | None = None,
    court: Court = COURT,
) -> np.ndarray:
    """Build the observation vector. ``forecast_positions`` is (3, 3) absolute ENU ball
    positions at the forecast horizons with a (3,) validity mask; None means no forecast."""
    aircraft = np.asarray(inp.aircraft.position, dtype=float)
    h = inp.history
    rel = (h.positions - aircraft) * h.mask[:, None]
    history = np.concatenate([rel, h.ages[:, None] * h.mask[:, None], h.mask[:, None]], axis=1)

    state = np.array(
        [
            aircraft[0] - court.spawn_east,
            aircraft[1] - court.spawn_north,
            aircraft[2] - court.hold_altitude,
            *inp.aircraft.velocity,
        ]
    )

    forecast = np.zeros((len(FORECAST_HORIZONS_S), 4))
    if forecast_positions is not None:
        mask = np.ones(len(FORECAST_HORIZONS_S)) if forecast_mask is None else forecast_mask
        forecast[:, :3] = (np.asarray(forecast_positions) - aircraft) * mask[:, None]
        forecast[:, 3] = mask

    return np.concatenate(
        [history.ravel(), state, np.asarray(inp.previous_command, float), forecast.ravel()]
    ).astype(np.float32)
