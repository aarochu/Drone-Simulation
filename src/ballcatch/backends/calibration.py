"""Lightweight-plant calibration: fit a horizontal first-order lag with a command delay.

Each maneuver records the horizontal commands exactly as issued to the aircraft (after the common
limits, at their issue tick) and the true horizontal velocity on the 100 Hz grid. The plant is
re-simulated on the recorded command timeline for every grid point; the fit minimizes velocity
RMSE over all fitting maneuvers. Ties break toward the smaller delay, then the smaller time
constant. One held-out diagonal maneuver reports RMS velocity error and 90% rise-time error.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass

import numpy as np

from ballcatch.backends.lightweight import PlantParams
from ballcatch.court.geometry import BALL_DT

# Plan v1.3: delay grid widened from 0-200 ms to 0-500 ms. PX4's tilt-then-accelerate response
# appears to a first-order lag as ~330 ms of dead time; on 0-200 ms the fit sat at the edge.
DELAY_GRID_S = np.round(np.arange(0.0, 0.5001, 0.010), 3)
TAU_GRID_S = np.round(np.arange(0.05, 1.0001, 0.025), 3)


@dataclass
class Maneuver:
    name: str
    holdout: bool
    cmd_ticks: list[int]  # issue tick of each command, relative to maneuver start
    cmds: list[list[float]]  # (east, north) applied command [m/s]
    velocity: list[list[float]]  # true (east, north) velocity at ticks 0..n [m/s]

    @property
    def n_ticks(self) -> int:
        return len(self.velocity) - 1


def simulate_plant(
    cmd_ticks, cmds, n_ticks: int, taus, delay_ticks: int, v0=(0.0, 0.0)
) -> np.ndarray:
    """Velocity at ticks 0..n for each time constant in ``taus`` -> shape (len(taus), n+1, 2).

    Mirrors LightweightBackend: a command issued at tick k becomes active at k + delay; at each
    tick the active command is updated before the velocity step.
    """
    taus = np.atleast_1d(np.asarray(taus, dtype=float))
    alpha = (1.0 - np.exp(-BALL_DT / taus))[:, None]
    active = np.zeros((n_ticks + 1, 2))
    current = np.zeros(2)
    due = {}
    for k, c in zip(cmd_ticks, cmds, strict=True):
        due.setdefault(k + delay_ticks, []).append(np.asarray(c, float))
    for n in range(n_ticks + 1):
        if n in due:
            current = due[n][-1]
        active[n] = current
    v = np.empty((len(taus), n_ticks + 1, 2))
    v[:, 0] = v0
    for n in range(n_ticks):
        v[:, n + 1] = v[:, n] + alpha * (active[n] - v[:, n])
    return v


def _rmse_grid(maneuvers: list[Maneuver]) -> np.ndarray:
    """RMSE for every (delay, tau) grid point over the given maneuvers."""
    sq = np.zeros((len(DELAY_GRID_S), len(TAU_GRID_S)))
    count = 0
    for m in maneuvers:
        actual = np.asarray(m.velocity)
        for i, delay in enumerate(DELAY_GRID_S):
            sim = simulate_plant(
                m.cmd_ticks, m.cmds, m.n_ticks, TAU_GRID_S, round(delay / BALL_DT), actual[0]
            )
            sq[i] += ((sim - actual[None]) ** 2).sum(axis=(1, 2))
        count += actual.size
    return np.sqrt(sq / count)


def rise_time_90(velocity: np.ndarray, direction: np.ndarray, target: float) -> float | None:
    """Ticks*dt until the velocity component along ``direction`` first reaches 90% of target."""
    along = velocity @ (direction / np.linalg.norm(direction))
    hit = np.nonzero(along >= 0.9 * target)[0]
    return None if len(hit) == 0 else float(hit[0] * BALL_DT)


def holdout_report(m: Maneuver, params: PlantParams) -> dict:
    actual = np.asarray(m.velocity)
    sim = simulate_plant(
        m.cmd_ticks,
        m.cmds,
        m.n_ticks,
        [params.time_constant],
        round(params.delay_s / BALL_DT),
        actual[0],
    )[0]
    first = np.asarray(m.cmds[int(np.argmax([np.linalg.norm(c) > 0 for c in m.cmds]))])
    target = float(np.max([np.linalg.norm(c) for c in m.cmds]))
    rt_actual = rise_time_90(actual, first, target)
    rt_model = rise_time_90(sim, first, target)
    return {
        "maneuver": m.name,
        "rms_velocity_error_m_s": float(np.sqrt(((sim - actual) ** 2).mean())),
        "rise_time_90_actual_s": rt_actual,
        "rise_time_90_model_s": rt_model,
        "rise_time_90_error_s": None
        if rt_actual is None or rt_model is None
        else round(rt_model - rt_actual, 4),
    }


def data_hash(maneuvers: list[Maneuver]) -> str:
    blob = json.dumps([asdict(m) for m in maneuvers], sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()


def fit_plant(maneuvers: list[Maneuver]) -> dict:
    fitting = [m for m in maneuvers if not m.holdout]
    holdout = [m for m in maneuvers if m.holdout]
    if not fitting:
        raise ValueError("no fitting maneuvers")
    rmse = _rmse_grid(fitting)
    # Lexicographic tie-break: minimum RMSE, then smaller delay, then smaller tau.
    best = min(
        (
            (float(rmse[i, j]), DELAY_GRID_S[i], TAU_GRID_S[j])
            for i in range(rmse.shape[0])
            for j in range(rmse.shape[1])
        ),
        key=lambda x: (round(x[0], 12), x[1], x[2]),
    )
    params = PlantParams(time_constant=float(best[2]), delay_s=float(best[1]))
    fit = {
        "plant": asdict(params),
        "fit_rmse_m_s": best[0],
        "grid": {
            "delay_s": [float(DELAY_GRID_S[0]), float(DELAY_GRID_S[-1]), 0.010],
            "time_constant_s": [float(TAU_GRID_S[0]), float(TAU_GRID_S[-1]), 0.025],
        },
        "fitting_maneuvers": [m.name for m in fitting],
        "holdout": [holdout_report(m, params) for m in holdout],
        "data_sha256": data_hash(maneuvers),
    }
    fit["fit_sha256"] = hashlib.sha256(
        json.dumps({k: fit[k] for k in ("plant", "data_sha256")}, sort_keys=True).encode()
    ).hexdigest()
    return fit


# --------------------------------------------------------------------------- calibration flights

# (name, start (east, north), [((cmd east, cmd north), seconds), ...], holdout)
# Steps in both directions on both axes at two magnitudes, each followed by a stop step, and one
# held-out diagonal. Start points keep every maneuver clear of the boundary buffer.
MANEUVERS = [
    ("east_2.0", (5.0, 0.0), [((2.0, 0.0), 1.6), ((0.0, 0.0), 1.6)], False),
    ("west_2.0", (10.5, 0.0), [((-2.0, 0.0), 1.6), ((0.0, 0.0), 1.6)], False),
    ("north_2.0", (8.0, -2.5), [((0.0, 2.0), 1.6), ((0.0, 0.0), 1.6)], False),
    ("south_2.0", (8.0, 2.5), [((0.0, -2.0), 1.6), ((0.0, 0.0), 1.6)], False),
    ("east_1.0", (6.0, 0.0), [((1.0, 0.0), 2.0), ((0.0, 0.0), 1.5)], False),
    ("north_1.0", (8.0, -1.5), [((0.0, 1.0), 2.0), ((0.0, 0.0), 1.5)], False),
    ("diagonal_holdout", (4.5, -3.0), [((1.5, 1.5), 2.5), ((0.0, 0.0), 1.6)], True),
]


def fly_calibration(log_dir) -> list[Maneuver]:
    from ballcatch.backends.px4 import PX4Backend

    backend = PX4Backend(log_dir=log_dir)
    try:
        flown = []
        for name, start, segments, holdout in MANEUVERS:
            print(f"[calibrate] flying {name}")
            flown.append(backend.fly_maneuver(name, start, segments, holdout))
        return flown
    finally:
        backend.close()


def save_maneuvers(maneuvers: list[Maneuver], path) -> None:
    import gzip

    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt") as f:
        json.dump([asdict(m) for m in maneuvers], f)


def load_maneuvers(path) -> list[Maneuver]:
    import gzip

    with gzip.open(path, "rt") as f:
        return [Maneuver(**m) for m in json.load(f)]
