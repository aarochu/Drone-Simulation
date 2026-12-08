import numpy as np
import pytest

pytest.importorskip("gymnasium")

from ballcatch.backends.lightweight import PlantParams  # noqa: E402
from ballcatch.contracts import AircraftState  # noqa: E402
from ballcatch.controllers.base import PolicyInput  # noqa: E402
from ballcatch.court.observations import ObservationHistory  # noqa: E402
from ballcatch.court.scenarios import ppo_training_seed_sequence, training_scenario  # noqa: E402
from ballcatch.training.env import BallCatchEnv, action_to_command  # noqa: E402
from ballcatch.training.features import FORECAST_DIM, OBS_DIM, policy_features  # noqa: E402


def make_input():
    from ballcatch.contracts import Observation

    h = ObservationHistory()
    h.extend(
        [
            Observation(seq=i, capture_time=i * 0.05, delivery_time=i * 0.05, position=(i, 0, 2))
            for i in range(3)
        ]
    )
    return PolicyInput(
        time=0.1,
        observations=h.observations,
        history=h.as_arrays(0.1),
        aircraft=AircraftState(timestamp=0.1, position=(8.5, -0.5, 1.7), velocity=(1, 2, 0)),
        previous_command=np.array([0.3, -0.2]),
    )


def test_feature_layout():
    f = policy_features(make_input())
    assert f.shape == (OBS_DIM,) and f.dtype == np.float32
    # slot 0 = newest capture (seq 2 at x=2), relative to the aircraft
    assert f[:5] == pytest.approx([2 - 8.5, 0.5, 2 - 1.7, 0.0, 1.0])
    assert not f[3 * 5 : 60].any()  # unfilled slots are zero
    assert f[60:66] == pytest.approx([0.5, -0.5, 0.1, 1, 2, 0])
    assert f[66:68] == pytest.approx([0.3, -0.2])
    assert not f[-FORECAST_DIM:].any()  # plain variant: zero forecast slots and masks


def test_forecast_slots_relative_and_masked():
    fc = np.array([[9.0, 0.0, 2.0], [9.5, 0.0, 1.9], [10.0, 0.0, 1.8]])
    f = policy_features(make_input(), fc, np.array([1.0, 1.0, 0.0]))[-FORECAST_DIM:].reshape(3, 4)
    assert f[0] == pytest.approx([0.5, 0.5, 0.3, 1.0])
    assert f[2] == pytest.approx([0, 0, 0, 0])


def test_action_scaling():
    assert action_to_command([1.0, -2.0]) == pytest.approx([3.0, -3.0])


def test_training_stream_reproducible_and_disjoint():
    a = training_scenario(ppo_training_seed_sequence(3, 0, 5), "x", "t")
    b = training_scenario(ppo_training_seed_sequence(3, 0, 5), "x", "t")
    c = training_scenario(ppo_training_seed_sequence(7, 0, 5), "x", "t")
    d = training_scenario(ppo_training_seed_sequence(3, 1, 5), "x", "t")
    assert a == b
    assert a.launch_velocity != c.launch_velocity and a.launch_velocity != d.launch_velocity


def test_env_episode_rewards():
    env = BallCatchEnv(3, 0, plant=PlantParams(0.325, 0.33))
    rewards, outcomes = [], []
    for _ in range(30):
        env.reset()
        total, done = 0.0, False
        while not done:
            _, r, done, trunc, info = env.step(np.zeros(2))
            assert not trunc
            total += r
        rewards.append(total)
        outcomes.append(info["outcome"])
    for total, outcome in zip(rewards, outcomes, strict=True):
        # zero action never moves the aircraft: no travel penalty
        if outcome == "catch":
            assert 0.95 <= total <= 1.0
        else:
            assert -1.0 - 0.4 - 1e-9 <= total <= -1.0
    assert env.episode == 30


def test_env_is_reproducible_per_seed_and_index():
    def run(seed, index):
        env = BallCatchEnv(seed, index)
        obs, info = env.reset()
        return obs, info["scenario_id"], info["plant"]

    a, b = run(19, 2), run(19, 2)
    assert np.array_equal(a[0], b[0]) and a[1:] == b[1:]
