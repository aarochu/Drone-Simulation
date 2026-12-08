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

## Benchmark, report and replay viewer

```bash
uv run ballcatch benchmark --suite final              # PX4 SITL, all 7 controller runs, resumable
uv run ballcatch benchmark --suite dev --backend lightweight     # same harness, seconds
uv run ballcatch benchmark --suite final --report-only           # rebuild report from attempts
uv run ballcatch export-replays runs/benchmark-final-px4 --to viewer/replays
```

The benchmark runs the ballistic controller once per case and each PPO variant once per model
seed (3, 7, 19) and case. Every attempt is written atomically under a key containing scenario,
backend, controller, checkpoint hash and attempt number, so killing and rerunning the same
command resumes without duplicate rows. A resume refuses a changed suite, checkpoint or plant
fit. Infrastructure errors are retried once in a fresh simulator; the harness exits cleanly
(status 3) when free disk space falls below `--min-free-gb`. Each run directory gets
`report.md`/`report.json`: catch rate per condition and seed, paired differences with 95%
pitch-grouped bootstrap intervals, crossing error, travel, inference latency, coverage,
infrastructure failures and learned-vs-ballistic forecast accuracy.

**Live viewer: <https://aaronchu.work/drone>** (GitHub Pages, deployed from `viewer/` by `.github/workflows/pages.yml`).

`viewer/index.html` is a static page that works offline straight from disk. It loads the bundled
example replays (`viewer/replays/replays.js`), or any exported replay JSON through its file
picker. It has a realistic 3D view (three.js r159, vendored under `viewer/vendor/` with its MIT license): an indoor wooden court, a modeled X500 with spinning props and a hanging net, the launcher and the foam ball, with soft shadows, orbit and follow-drone cameras, and body tilt derived from the logged aircraft acceleration. It falls back to a plain canvas drawing without WebGL. Top and side views,  timeline scrubbing, ball truth, delivered and dropped observations, the
forecast trajectory at each decision, the net footprint and a catch/miss annotation. Deep links
like `index.html#i=1&t=1.2&cam=follow` open replay 1 paused at 1.2 s with the camera on the drone.

## Watching episodes live in Gazebo

```bash
uv run ballcatch watch                                   # smoke suite, ballistic, Gazebo window
uv run ballcatch watch --suite final --controller ppo-forecast-s3 \
    --cases final-p0025-delay final-p0001-delay --speed 0.5     # the two example replays
uv run ballcatch watch --suite dev --condition dropout --limit 5 --controller ppo-plain-s7
uv run ballcatch watch --loop --pause 1                  # repeat until Ctrl-C
make watch
```

`watch` flies episodes through PX4 SITL with a Gazebo GUI client attached
(`sim/worlds/gui.config` frames the court). The ball and a translucent net disc follow the
simulation every tick. `--speed` slows Gazebo's real-time factor (0.05 to 1.0); PX4 runs in
lockstep, so the flight is unchanged. Outcomes are printed and nothing is added to any
benchmark. SITL is not bit-for-bit repeatable, so a watched episode can land a few millimeters
from its benchmark result. Use `--headless` to run without the window.
