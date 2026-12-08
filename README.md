# PX4 X500 Ball Catch

A reproducible robotics benchmark: a simulated PX4 X500 carrying a virtual horizontal net catches a
foam ball pitched across a 3D indoor court. Compares a ballistic controller, PPO, and PPO with a
learned ball-motion forecast, all evaluated through the same PX4 software-in-the-loop flight stack.

See [the implementation plan](PX4_X500_Ball_Catch_Implementation_Plan.md) for the full specification.

## Quick start

```bash
uv sync                      # Python 3.12 env with core + dev dependencies
uv run pytest                # unit tests
uv run ruff check .          # lint
uv run ballcatch world-smoke # regenerate and check the seeded smoke fixtures
```

## PX4 SITL setup (Ubuntu 26.04)

PX4's own setup script targets 22.04/24.04 with Gazebo Harmonic, which has no 26.04 packages.
This project pins **PX4 v1.18.0 + Gazebo Jetty**, both versions recorded in
[`sim/sim_manifest.json`](sim/sim_manifest.json).

```bash
make sim-deps      # sudo: apt packages incl. gz-jetty and OpenCV (~1.2 GB)
make px4-setup     # clone PX4 v1.18.0 to ~/px4, Python venv, build SITL (~3 GB)
make sitl-smoke    # headless X500: arm, takeoff, hold 1.6 m, fly east, north, land
make sim-manifest  # re-record versions after any flight-stack change
```

Override the checkout location with `PX4_HOME`. Smoke logs go to `runs/sitl-smoke-*/`; the
reference passing run is in [`fixtures/sitl_smoke/`](fixtures/sitl_smoke/).

## Evaluating controllers

```bash
uv run ballcatch evaluate --suite smoke --backend lightweight --controller ballistic
make evaluate-smoke-px4   # same suite through PX4 SITL (builds the Gazebo adapter first)
```

Each run writes `runs/<run-id>/` with `config.json`, `suite.json`, one `results.jsonl` row per
attempt and zstd Parquet traces. The PX4 backend starts Gazebo with the court world
(`sim/worlds/`), the C++ truth adapter (`sim/adapter/`) and PX4 in standalone mode, then runs
startup checks (origin alignment, cardinal-direction agreement between Gazebo truth and the PX4
estimate, offboard setpoint-stream independence) before the first episode. An infrastructure
failure is retried once in a fresh instance under the same scenario ID. The reference passing
SITL run is in [`fixtures/sitl_ballistic_smoke/`](fixtures/sitl_ballistic_smoke/).

## Calibration and PPO training

```bash
uv run ballcatch calibrate                      # fly SITL maneuvers, fit configs/plant/plant_fit.json
uv run ballcatch calibrate --from-data configs/plant/calibration_data.json.gz   # refit offline
uv run ballcatch train-ppo --variant plain      # seeds 3, 7, 19 in parallel, 1,001,472 steps each
uv run ballcatch evaluate --suite dev --controller ppo --checkpoint checkpoints/ppo-plain/seed3
```

The lightweight plant is a horizontal first-order lag with a command delay, fitted to PX4 SITL
step responses (currently delay 0.33 s, time constant 0.325 s; see plan v1.3). PPO trains on it
with per-episode plant randomization through the same episode stepper used for evaluation.
Checkpoints (`checkpoints/`, not committed) contain the policy, its input-normalization state and
a manifest with file hashes, the plant-fit hash and the training configuration. Training writes a
rolling recovery checkpoint and resumes from it automatically.
