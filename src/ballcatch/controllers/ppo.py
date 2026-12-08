"""Deterministic PPO inference from a packaged checkpoint (model + normalization state)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ballcatch.controllers.base import ControllerOutput, PolicyInput
from ballcatch.training.env import Forecaster, action_to_command
from ballcatch.training.features import policy_features


class PPOController:
    def __init__(self, checkpoint: Path, forecaster: Forecaster | None = None):
        from stable_baselines3 import PPO

        self.checkpoint = Path(checkpoint)
        manifest = json.loads((self.checkpoint / "manifest.json").read_text())
        self.variant = manifest["variant"]
        self.seed = manifest["seed"]
        self.checkpoint_id = manifest["checkpoint_id"]
        self.controller_id = f"ppo-{self.variant}"
        if self.variant == "forecast" and forecaster is None:
            from ballcatch.training.forecast import load_forecaster

            forecaster = load_forecaster()
        self.forecaster = forecaster
        norm = np.load(self.checkpoint / "normalization.npz")
        self._mean, self._var = norm["mean"], norm["var"]
        self._clip, self._eps = float(norm["clip_obs"]), float(norm["epsilon"])
        self.model = PPO.load(self.checkpoint / "model.zip", device="cpu")

    def reset(self) -> None:
        pass

    def act(self, inp: PolicyInput) -> ControllerOutput:
        fc = None if self.forecaster is None else self.forecaster(inp)
        obs = policy_features(inp, *(fc if fc is not None else (None, None)))
        obs = np.clip((obs - self._mean) / np.sqrt(self._var + self._eps), -self._clip, self._clip)
        action, _ = self.model.predict(obs.astype(np.float32), deterministic=True)
        prediction = None
        if fc is not None and fc[1][-1] > 0:
            prediction = np.asarray(fc[0][-1])
        forecast = None if fc is None else np.asarray(fc[0])[np.asarray(fc[1]) > 0]
        return ControllerOutput(
            command=action_to_command(action), prediction=prediction, forecast=forecast
        )
