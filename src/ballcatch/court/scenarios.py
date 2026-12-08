"""Seeded scenario generation.

Benchmark suites draw each underlying pitch once and reuse it across all five observation
profiles, so controllers can be compared per pitch. Every random stream derives from a manifest
seed through NumPy SeedSequence.
"""

from __future__ import annotations

import numpy as np

from ballcatch.contracts import ObservationProfile, Scenario
from ballcatch.court.geometry import COURT

CLEAN_NOISE_STD = 0.02
EVAL_DRAG_K = 0.015
TRAIN_DRAG_RANGE = (0.0, 0.055)
SHIFTED_DRAG_RANGE = (0.07, 0.10)

LAUNCH_EAST_RANGE = (5.0, 7.0)
LAUNCH_NORTH_RANGE = (-1.0, 1.0)
LAUNCH_UP_RANGE = (6.5, 8.0)

PROFILES: dict[str, ObservationProfile] = {
    "clean": ObservationProfile(
        name="clean", noise_std=CLEAN_NOISE_STD, delay_s=0.0, dropout_prob=0.0
    ),
    "delay": ObservationProfile(
        name="delay", noise_std=CLEAN_NOISE_STD, delay_s=0.14, dropout_prob=0.0
    ),
    "dropout": ObservationProfile(
        name="dropout", noise_std=CLEAN_NOISE_STD, delay_s=0.0, dropout_prob=0.25
    ),
    "shifted_drag": ObservationProfile(
        name="shifted_drag", noise_std=CLEAN_NOISE_STD, delay_s=0.0, dropout_prob=0.0
    ),
    "combined": ObservationProfile(
        name="combined", noise_std=CLEAN_NOISE_STD, delay_s=0.14, dropout_prob=0.25
    ),
}
SHIFTED_DRAG_PROFILES = frozenset({"shifted_drag", "combined"})


def _seed_int(ss: np.random.SeedSequence) -> int:
    return int(ss.generate_state(1, dtype=np.uint32)[0])


def sample_launch_velocity(rng: np.random.Generator) -> tuple[float, float, float]:
    return (
        float(rng.uniform(*LAUNCH_EAST_RANGE)),
        float(rng.uniform(*LAUNCH_NORTH_RANGE)),
        float(rng.uniform(*LAUNCH_UP_RANGE)),
    )


def generate_benchmark_suite(
    manifest_seed: int,
    n_pitches: int,
    split: str,
    profiles: tuple[str, ...] = tuple(PROFILES),
) -> list[Scenario]:
    """``n_pitches`` underlying pitches x ``profiles``. Drag is fixed at the clean value except
    for shifted-drag profiles, which use a per-pitch draw shared between them."""
    pitch_root, sensor_root = np.random.SeedSequence(manifest_seed).spawn(2)
    pitch_children = pitch_root.spawn(n_pitches)
    sensor_children = sensor_root.spawn(n_pitches * len(profiles))

    scenarios: list[Scenario] = []
    for i, pitch_ss in enumerate(pitch_children):
        pitch_seed = _seed_int(pitch_ss)
        rng = np.random.default_rng(pitch_seed)
        velocity = sample_launch_velocity(rng)
        shifted_k = float(rng.uniform(*SHIFTED_DRAG_RANGE))
        pitch_id = f"{split}-p{i:04d}"
        for j, name in enumerate(profiles):
            scenarios.append(
                Scenario(
                    scenario_id=f"{pitch_id}-{name}",
                    split=split,
                    condition=name,
                    pitch_id=pitch_id,
                    pitch_seed=pitch_seed,
                    sensor_seed=_seed_int(sensor_children[i * len(profiles) + j]),
                    launch_position=COURT.launch_position,
                    launch_velocity=velocity,
                    drag_k=shifted_k if name in SHIFTED_DRAG_PROFILES else EVAL_DRAG_K,
                    observation_profile=PROFILES[name],
                )
            )
    return scenarios


def generate_training_scenarios(
    manifest_seed: int,
    n: int,
    split: str,
    profiles: tuple[str, ...] = ("clean", "delay", "dropout"),
) -> list[Scenario]:
    """Independent training episodes: drag ~ U(0, 0.055); observation profile drawn uniformly
    from ``profiles`` (shifted-drag conditions are held out for evaluation)."""
    children = np.random.SeedSequence(manifest_seed).spawn(n)
    scenarios = []
    for i, ss in enumerate(children):
        pitch_ss, sensor_ss = ss.spawn(2)
        pitch_seed = _seed_int(pitch_ss)
        rng = np.random.default_rng(pitch_seed)
        velocity = sample_launch_velocity(rng)
        drag_k = float(rng.uniform(*TRAIN_DRAG_RANGE))
        name = profiles[int(rng.integers(len(profiles)))]
        scenarios.append(
            Scenario(
                scenario_id=f"{split}-{i:06d}",
                split=split,
                condition=name,
                pitch_id=f"{split}-{i:06d}",
                pitch_seed=pitch_seed,
                sensor_seed=_seed_int(sensor_ss),
                launch_position=COURT.launch_position,
                launch_velocity=velocity,
                drag_k=drag_k,
                observation_profile=PROFILES[name],
            )
        )
    return scenarios
