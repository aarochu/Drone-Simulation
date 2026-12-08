"""Gymnasium environment over the lightweight plant, one step per 20 Hz decision.

Uses the same EpisodeStepper as evaluation, so stale-tracking fallback, common limits and the
geometric scorer are identical. Reward (training only): +1 catch, -1 miss, -0.01 per meter of
aircraft travel, and -0.1 x min(crossing error, 4 m) when a crossing exists.
"""

from __future__ import annotations

from collections.abc import Callable

import gymnasium as gym
import numpy as np

from ballcatch.backends.lightweight import LightweightBackend, PlantParams
from ballcatch.contracts import Outcome
from ballcatch.controllers.base import ControllerOutput, PolicyInput
from ballcatch.court.limits import LIMITS
from ballcatch.court.scenarios import ppo_training_seed_sequence, training_scenario
from ballcatch.eval.runner import EpisodeStepper
from ballcatch.training.features import OBS_DIM, policy_features

# Returns (positions (3, 3), mask (3,)) or None.
Forecaster = Callable[[PolicyInput], tuple[np.ndarray, np.ndarray] | None]

CATCH_REWARD = 1.0
MISS_REWARD = -1.0
TRAVEL_PENALTY_PER_M = 0.01
CROSSING_ERROR_PENALTY = 0.1
CROSSING_ERROR_CAP_M = 4.0


def action_to_command(action) -> np.ndarray:
    return np.clip(np.asarray(action, dtype=float), -1.0, 1.0) * LIMITS.max_speed


class BallCatchEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(
        self,
        model_seed: int,
        env_index: int,
        forecaster: Forecaster | None = None,
        plant: PlantParams | None = None,
        randomize_plant: bool = True,
    ):
        self.model_seed = model_seed
        self.env_index = env_index
        self.forecaster = forecaster
        self.base_plant = PlantParams.fitted() if plant is None else plant
        self.randomize_plant = randomize_plant
        self.episode = 0
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (OBS_DIM,), np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (2,), np.float32)

    def set_episode(self, episode: int) -> None:
        """Resume this environment's scenario stream at ``episode`` (recovery checkpoints)."""
        self.episode = episode

    def _observe(self) -> np.ndarray:
        inp = self._stepper.policy_input()
        fc = None if self.forecaster is None else self.forecaster(inp)
        return policy_features(inp, *(fc if fc is not None else (None, None)))

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        ss = ppo_training_seed_sequence(self.model_seed, self.env_index, self.episode)
        sid = f"ppo-s{self.model_seed}-e{self.env_index}-{self.episode:07d}"
        scenario = training_scenario(ss, sid, "ppo-train")
        plant_rng = np.random.default_rng(ss.spawn(3)[2])
        plant = self.base_plant.randomized(plant_rng) if self.randomize_plant else self.base_plant
        self.episode += 1
        self._stepper = EpisodeStepper(scenario, LightweightBackend(plant), record_trace=False)
        self._stepper.begin()
        return self._observe(), {"scenario_id": sid, "plant": plant}

    def step(self, action):
        self._stepper.apply(ControllerOutput(command=action_to_command(action)))
        event, traveled = self._stepper.advance()
        reward = -TRAVEL_PENALTY_PER_M * traveled
        if event is None:
            return self._observe(), reward, False, False, {}
        reward += CATCH_REWARD if event.outcome is Outcome.CATCH else MISS_REWARD
        if event.horizontal_error is not None:
            reward -= CROSSING_ERROR_PENALTY * min(event.horizontal_error, CROSSING_ERROR_CAP_M)
        obs = np.zeros(OBS_DIM, dtype=np.float32)  # terminal observation is never acted on
        info = {"outcome": event.outcome.value, "reason": event.reason.value}
        return obs, reward, True, False, info
