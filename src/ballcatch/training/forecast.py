"""Learned ball-motion forecast: a residual MLP on top of the ballistic forecast.

At each decision tick the model predicts xyz offsets from a *base* forecast at 0.25, 0.50 and
0.75 s ahead. The base is the gravity-only ballistic fit when one exists (>= 4 samples), otherwise
the most recent observed position. With no observations the forecaster returns nothing (zero
slots and masks in the policy input).

Inputs (70 floats) use only the policy's observation history: 12 slots of position relative to
the forecast origin (latest observed position), age and mask; a ballistic-validity flag; and the
ballistic forecast at the three horizons relative to the origin (zero when invalid). Labels come
from ball truth; horizons after the ball reaches the floor or leaves the court are masked.

Training: Adam 1e-3, batch 256, masked MSE, <= 40 epochs, keep the minimum-validation-loss epoch,
stop after 5 epochs without improvement. Inputs are standardized with training statistics only.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ballcatch.controllers.ballistic import fit_ballistic
from ballcatch.controllers.base import PolicyInput
from ballcatch.court.ball import BallIntegrator
from ballcatch.court.geometry import COURT, DECISION_PERIOD_TICKS, seconds_to_ticks, tick_to_time
from ballcatch.court.observations import (
    HISTORY_SLOTS,
    ObservationHistory,
    ObservationQueue,
    build_sensor_schedule,
)
from ballcatch.court.scenarios import generate_training_scenarios
from ballcatch.court.scoring import Scorer, TruthSample
from ballcatch.training.features import FORECAST_HORIZONS_S

FORECAST_DIR = Path("checkpoints") / "forecast"
INPUT_DIM = HISTORY_SLOTS * 5 + 1 + 3 * len(FORECAST_HORIZONS_S)
OUTPUT_DIM = 3 * len(FORECAST_HORIZONS_S)
TRAIN_SEED, VAL_SEED = 1001, 2001
TRAIN_EPISODES, VAL_EPISODES = 8000, 1000


@dataclass(frozen=True)
class ForecastWindow:
    x: np.ndarray  # (INPUT_DIM,) model input
    base: np.ndarray  # (3, 3) absolute ENU base forecast
    ballistic_valid: bool


def forecast_window(observations, history, now: float) -> ForecastWindow | None:
    """Model input and base forecast from the policy-visible history; None without data."""
    valid = [o for o in observations if o.available]
    if not valid:
        return None
    origin = np.asarray(valid[0].position, dtype=float)  # newest capture first
    rel = (history.positions - origin) * history.mask[:, None]
    hist = np.concatenate([rel, history.ages[:, None], history.mask[:, None]], axis=1).ravel()

    fit = fit_ballistic(observations)
    if fit is not None:
        base = np.array([fit.position_at(now + h) for h in FORECAST_HORIZONS_S])
        ballistic_rel = (base - origin).ravel()
    else:
        base = np.tile(origin, (len(FORECAST_HORIZONS_S), 1))
        ballistic_rel = np.zeros(3 * len(FORECAST_HORIZONS_S))
    x = np.concatenate([hist, [1.0 if fit is not None else 0.0], ballistic_rel])
    return ForecastWindow(x.astype(np.float32), base, fit is not None)


# ------------------------------------------------------------------------------------- data


def _truth_trajectory(scenario, n_ticks: int):
    """Ball truth positions for ticks 0..n and the first tick at which it is out of play."""
    ball = BallIntegrator(scenario.launch_position, scenario.launch_velocity, scenario.drag_k)
    pos = [ball.position.copy()]
    out_tick = None
    for _ in range(n_ticks):
        ball.step()
        pos.append(ball.position.copy())
        p = ball.position
        if out_tick is None and (p[2] <= 0.0 or not COURT.contains_en(p[0], p[1])):
            out_tick = ball.tick
    return np.array(pos), out_tick


def episode_windows(scenario):
    """All decision-tick windows of one episode, until the stationary-net scorer terminates it.

    Returns lists of inputs, residual targets (3x3, flattened) and label masks (3,), plus the
    base forecasts and ballistic validity for metric reporting.
    """
    horizons = [seconds_to_ticks(h) for h in FORECAST_HORIZONS_S]
    max_ticks = seconds_to_ticks(scenario.max_duration)
    truth, out_tick = _truth_trajectory(scenario, max_ticks + max(horizons))
    queue = ObservationQueue(
        build_sensor_schedule(
            scenario.observation_profile, scenario.sensor_seed, scenario.max_duration
        )
    )
    history = ObservationHistory()
    scorer = Scorer(COURT, scenario.max_duration)
    net = COURT.spawn_net_center
    zero = np.zeros(3)

    xs, ys, masks, bases, valid = [], [], [], [], []
    prev = TruthSample(0.0, truth[0], zero, net)
    for tick in range(max_ticks + 1):
        if tick > 0:
            cur = TruthSample(tick_to_time(tick), truth[tick], truth[tick] - truth[tick - 1], net)
            if scorer.update(prev, cur) is not None:
                break
            prev = cur
        history.extend(queue.on_tick(tick, truth[tick]))
        if tick % DECISION_PERIOD_TICKS:
            continue
        now = tick_to_time(tick)
        w = forecast_window(history.observations, history.as_arrays(now), now)
        if w is None:
            continue
        target = np.array([truth[tick + h] for h in horizons])
        mask = np.array([1.0 if out_tick is None or tick + h < out_tick else 0.0 for h in horizons])
        xs.append(w.x)
        ys.append((target - w.base).ravel())
        masks.append(mask)
        bases.append(w.base.ravel())
        valid.append(w.ballistic_valid)
    return xs, ys, masks, bases, valid


def build_dataset(seed: int, n: int, split: str) -> dict[str, np.ndarray]:
    parts = {"x": [], "y": [], "mask": [], "base": [], "ballistic_valid": [], "episode": []}
    for i, scenario in enumerate(generate_training_scenarios(seed, n, split)):
        xs, ys, masks, bases, valid = episode_windows(scenario)
        parts["x"] += xs
        parts["y"] += ys
        parts["mask"] += masks
        parts["base"] += bases
        parts["ballistic_valid"] += valid
        parts["episode"] += [i] * len(xs)
    return {
        "x": np.asarray(parts["x"], np.float32),
        "y": np.asarray(parts["y"], np.float32),
        "mask": np.asarray(parts["mask"], np.float32),
        "base": np.asarray(parts["base"], np.float32),
        "ballistic_valid": np.asarray(parts["ballistic_valid"], bool),
        "episode": np.asarray(parts["episode"], np.int32),
    }


# ------------------------------------------------------------------------------- training


def _masked_mse(pred, y, mask):
    import torch

    m = mask.repeat_interleave(3, dim=1)
    return ((pred - y) ** 2 * m).sum() / torch.clamp(m.sum(), min=1.0)


def horizon_rmse(residual_pred: np.ndarray, y: np.ndarray, mask: np.ndarray) -> list[float]:
    """Euclidean displacement RMSE per horizon over labeled windows."""
    err = (residual_pred - y).reshape(-1, len(FORECAST_HORIZONS_S), 3)
    d2 = (err**2).sum(axis=2)
    return [float(np.sqrt(d2[mask[:, k] > 0, k].mean())) for k in range(len(FORECAST_HORIZONS_S))]


def train_forecast(out_dir: Path = FORECAST_DIR, seed: int = 0) -> dict:
    import torch
    from torch import nn

    t0 = time.monotonic()
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    print(f"[forecast] generating {TRAIN_EPISODES} train / {VAL_EPISODES} val episodes")
    train = build_dataset(TRAIN_SEED, TRAIN_EPISODES, "forecast-train")
    val = build_dataset(VAL_SEED, VAL_EPISODES, "forecast-val")
    print(f"[forecast] windows: train {len(train['x'])}, val {len(val['x'])}")

    mean = train["x"].mean(axis=0)
    std = train["x"].std(axis=0)
    std[std < 1e-6] = 1.0

    def tensors(d):
        x = torch.from_numpy((d["x"] - mean) / std)
        return x, torch.from_numpy(d["y"]), torch.from_numpy(d["mask"])

    xt, yt, mt = tensors(train)
    xv, yv, mv = tensors(val)
    model = nn.Sequential(
        nn.Linear(INPUT_DIM, 128),
        nn.ReLU(),
        nn.Linear(128, 128),
        nn.ReLU(),
        nn.Linear(128, OUTPUT_DIM),
    )
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    gen = torch.Generator().manual_seed(seed)

    best_loss, best_state, best_epoch, history = float("inf"), None, -1, []
    for epoch in range(40):
        model.train()
        perm = torch.randperm(len(xt), generator=gen)
        for i in range(0, len(perm), 256):
            idx = perm[i : i + 256]
            loss = _masked_mse(model(xt[idx]), yt[idx], mt[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            val_loss = float(_masked_mse(model(xv), yv, mv))
        history.append(round(val_loss, 6))
        print(f"[forecast] epoch {epoch + 1:2d} val masked MSE {val_loss:.5f}")
        if val_loss < best_loss:
            best_loss, best_epoch = val_loss, epoch + 1
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        elif epoch + 1 - best_epoch >= 5:
            break

    model.load_state_dict(best_state)
    with torch.no_grad():
        learned = model(xv).numpy()
    zeros = np.zeros_like(val["y"])
    valid = val["ballistic_valid"]
    metrics = {
        "selected_epoch": best_epoch,
        "epochs_run": len(history),
        "val_masked_mse": best_loss,
        "val_loss_history": history,
        "horizons_s": list(FORECAST_HORIZONS_S),
        "n_windows": {"train": int(len(train["x"])), "val": int(len(val["x"]))},
        # Same validation windows and labeled horizons for both forecasts.
        "val_rmse_m": {
            "learned": horizon_rmse(learned, val["y"], val["mask"]),
            "base_forecast": horizon_rmse(zeros, val["y"], val["mask"]),
        },
        "val_rmse_m_ballistic_valid_windows": {
            "learned": horizon_rmse(learned[valid], val["y"][valid], val["mask"][valid]),
            "ballistic": horizon_rmse(zeros[valid], val["y"][valid], val["mask"][valid]),
        },
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    layers = [m for m in model if isinstance(m, nn.Linear)]
    weights = {}
    for i, layer in enumerate(layers):
        weights[f"w{i}"] = layer.weight.detach().numpy()
        weights[f"b{i}"] = layer.bias.detach().numpy()
    np.savez(out_dir / "forecast.npz", mean=mean, std=std, **weights)
    torch.save(best_state, out_dir / "forecast_state.pt")
    files = {n: _sha256(out_dir / n) for n in ("forecast.npz", "forecast_state.pt")}
    manifest = {
        "model": "residual MLP 70-128-128-9 ReLU",
        "train": {"seed": TRAIN_SEED, "episodes": TRAIN_EPISODES},
        "val": {"seed": VAL_SEED, "episodes": VAL_EPISODES},
        "optimizer": {
            "name": "adam",
            "lr": 1e-3,
            "batch_size": 256,
            "max_epochs": 40,
            "patience": 5,
            "torch_seed": seed,
        },
        "metrics": metrics,
        "files_sha256": files,
        "checkpoint_id": hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()[
            :16
        ],
        "wall_s": round(time.monotonic() - t0, 1),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ------------------------------------------------------------------------------- inference


class Forecaster:
    """NumPy inference of the frozen forecast MLP; callable on a PolicyInput."""

    def __init__(self, path: Path = FORECAST_DIR / "forecast.npz"):
        d = np.load(path)
        self.mean, self.std = d["mean"], d["std"]
        self.layers = [(d[f"w{i}"], d[f"b{i}"]) for i in range(3)]

    def residual(self, x: np.ndarray) -> np.ndarray:
        h = (x - self.mean) / self.std
        for i, (w, b) in enumerate(self.layers):
            h = h @ w.T + b
            if i < len(self.layers) - 1:
                h = np.maximum(h, 0.0)
        return h

    def __call__(self, inp: PolicyInput):
        w = forecast_window(inp.observations, inp.history, inp.time)
        if w is None:
            return None
        positions = w.base + self.residual(w.x).reshape(len(FORECAST_HORIZONS_S), 3)
        return positions, np.ones(len(FORECAST_HORIZONS_S))


def load_forecaster(path: Path = FORECAST_DIR) -> Forecaster:
    if not (path / "forecast.npz").exists():
        raise FileNotFoundError(f"no forecast checkpoint in {path}; run `ballcatch train-forecast`")
    return Forecaster(path / "forecast.npz")


def forecaster_manifest(path: Path = FORECAST_DIR) -> dict:
    m = json.loads((path / "manifest.json").read_text())
    return {"checkpoint_id": m["checkpoint_id"], "files_sha256": m["files_sha256"]}
