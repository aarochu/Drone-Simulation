"""Frame conversions at the MAVSDK boundary. The rest of the project is ENU."""

from __future__ import annotations

import numpy as np


def enu_to_ned(v: np.ndarray) -> np.ndarray:
    """(east, north, up) -> (north, east, -up)."""
    v = np.asarray(v, dtype=float)
    return np.array([v[1], v[0], -v[2]])


def ned_to_enu(v: np.ndarray) -> np.ndarray:
    """(north, east, down) -> (east, north, -down)."""
    v = np.asarray(v, dtype=float)
    return np.array([v[1], v[0], -v[2]])
