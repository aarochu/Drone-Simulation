"""PPO training (Stable-Baselines3) and checkpoint packaging.

Per plan: 8 vectorized environments, 256 steps per env per rollout, batch 256, 10 epochs,
lr 3e-4, gamma 0.99, GAE lambda 0.95, clip 0.2, two width-128 layers, 489 rollouts
(1,001,472 env steps) per seed, seeds 3, 7, 19. The last checkpoint is the evaluated one.
Inputs are normalized with running training statistics, shipped with the checkpoint.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

CHECKPOINT_ROOT = Path("checkpoints")
SEEDS = (3, 7, 19)
VARIANTS = ("plain", "forecast")


@dataclass(frozen=True)
class PPOConfig:
    n_envs: int = 8
    n_steps: int = 256
    batch_size: int = 256
    n_epochs: int = 10
    learning_rate: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    net_arch: tuple[int, ...] = (128, 128)
    rollouts: int = 489
    clip_obs: float = 10.0
    recovery_every_rollouts: int = 25
    torch_threads: int = 2

    @property
    def total_steps(self) -> int:
        return self.rollouts * self.n_envs * self.n_steps


@dataclass
class TrainingSummary:
    variant: str
    seed: int
    steps: int
    wall_s: float
    episodes: int
    catch_rate_last_5000: float
    files: dict = field(default_factory=dict)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checkpoint_dir(variant: str, seed: int, root: Path = CHECKPOINT_ROOT) -> Path:
    return root / f"ppo-{variant}" / f"seed{seed}"


def _make_env_fns(seed: int, n_envs: int, variant: str):
    def factory(i: int):
        def make():
            from ballcatch.training.env import BallCatchEnv

            forecaster = None
            if variant == "forecast":
                from ballcatch.training.forecast import load_forecaster

                forecaster = load_forecaster()
            return BallCatchEnv(seed, i, forecaster=forecaster)

        return make

    return [factory(i) for i in range(n_envs)]


def train(
    variant: str,
    seed: int,
    config: PPOConfig = PPOConfig(),
    root: Path = CHECKPOINT_ROOT,
    resume: bool = True,
) -> TrainingSummary:
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor, VecNormalize

    from ballcatch.backends.lightweight import PLANT_FIT_PATH

    torch.set_num_threads(config.torch_threads)
    out = checkpoint_dir(variant, seed, root)
    recovery = out / "recovery"
    out.mkdir(parents=True, exist_ok=True)

    venv = VecMonitor(SubprocVecEnv(_make_env_fns(seed, config.n_envs, variant)))
    rollout_steps = config.n_envs * config.n_steps

    if resume and (recovery / "model.zip").exists():
        venv = VecNormalize.load(str(recovery / "vecnormalize.pkl"), venv)
        model = PPO.load(recovery / "model.zip", env=venv, device="cpu")
        log = json.loads((recovery / "outcomes.json").read_text())
        # Continue each environment's scenario stream where it stopped.
        counters = json.loads((recovery / "episode_counters.json").read_text())
        for i, episode in enumerate(counters):
            venv.env_method("set_episode", episode, indices=[i])
        print(f"[train {variant} s{seed}] resuming at {model.num_timesteps} steps")
    else:
        venv = VecNormalize(venv, norm_obs=True, norm_reward=False, clip_obs=config.clip_obs)
        model = PPO(
            "MlpPolicy",
            venv,
            n_steps=config.n_steps,
            batch_size=config.batch_size,
            n_epochs=config.n_epochs,
            learning_rate=config.learning_rate,
            gamma=config.gamma,
            gae_lambda=config.gae_lambda,
            clip_range=config.clip_range,
            policy_kwargs={"net_arch": list(config.net_arch)},
            seed=seed,
            device="cpu",
            verbose=0,
        )
        log = []

    class Progress(BaseCallback):
        def _on_step(self) -> bool:
            for info, done in zip(self.locals["infos"], self.locals["dones"], strict=True):
                if done and "outcome" in info:
                    log.append(1 if info["outcome"] == "catch" else 0)
            return True

        def _on_rollout_end(self) -> None:
            rollouts = self.num_timesteps // rollout_steps
            recent = log[-2000:]
            if rollouts % 10 == 0:
                rate = sum(recent) / max(len(recent), 1)
                print(
                    f"[train {variant} s{seed}] rollout {rollouts}/{config.rollouts} "
                    f"steps {self.num_timesteps} episodes {len(log)} catch(last 2k) {rate:.3f}",
                    flush=True,
                )
            if rollouts % config.recovery_every_rollouts == 0:
                tmp = out / "recovery.tmp"
                tmp.mkdir(exist_ok=True)
                self.model.save(tmp / "model.zip")
                venv.save(str(tmp / "vecnormalize.pkl"))
                (tmp / "outcomes.json").write_text(json.dumps(log))
                counters = self.training_env.get_attr("episode")
                (tmp / "episode_counters.json").write_text(json.dumps(counters))
                shutil.rmtree(recovery, ignore_errors=True)
                tmp.rename(recovery)

    remaining = config.total_steps - model.num_timesteps
    t0 = time.monotonic()
    if remaining > 0:
        model.learn(total_timesteps=remaining, callback=Progress(), reset_num_timesteps=False)
    wall = time.monotonic() - t0

    model.save(out / "model.zip")
    np.savez(
        out / "normalization.npz",
        mean=venv.obs_rms.mean,
        var=venv.obs_rms.var,
        count=venv.obs_rms.count,
        clip_obs=config.clip_obs,
        epsilon=venv.epsilon,
    )
    venv.close()

    files = {name: _sha256(out / name) for name in ("model.zip", "normalization.npz")}
    manifest = {
        "variant": variant,
        "seed": seed,
        "steps": int(model.num_timesteps),
        "config": asdict(config),
        "files_sha256": files,
        "checkpoint_id": hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()[
            :16
        ],
        "plant_fit_sha256": json.loads(PLANT_FIT_PATH.read_text())["fit_sha256"]
        if PLANT_FIT_PATH.exists()
        else None,
        "training_stream": {"root_seed": 3001, "spawn_key": "(model_seed, env_index, episode)"},
        "episodes": len(log),
        "catch_rate_last_5000": sum(log[-5000:]) / max(len(log[-5000:]), 1),
        "wall_s_this_session": round(wall, 1),
        "git_sha": os.popen("git rev-parse HEAD 2>/dev/null").read().strip() or None,
    }
    if variant == "forecast":
        from ballcatch.training.forecast import forecaster_manifest

        manifest["forecaster"] = forecaster_manifest()
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    shutil.rmtree(recovery, ignore_errors=True)
    return TrainingSummary(
        variant,
        seed,
        manifest["steps"],
        wall,
        len(log),
        manifest["catch_rate_last_5000"],
        files,
    )
