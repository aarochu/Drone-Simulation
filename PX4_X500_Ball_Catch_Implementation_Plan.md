# PX4 X500 Ball Catch
## Implementation specification v1.5

Build a reproducible robotics benchmark in which a simulated PX4 X500 carries a virtual horizontal net and catches a foam ball pitched across a 3D indoor court. Compare a ballistic controller, PPO, and PPO with a learned ball-motion forecast. Train in a lightweight environment, evaluate every controller through the same PX4 software-in-the-loop flight stack, and publish a replay and a paired evaluation report.

The virtual net scores a catch geometrically. It contributes zero mass and the ball continues along its simulated trajectory until the episode ends. V1 uses a fixed altitude target, simulated position observations and a stationary pitching machine. A real camera, vertical policy control and real-world flight are separate future experiments.

## Architecture

```mermaid
flowchart TD
    S["Seeded pitch and observation profile"] --> W["Court physics and observation queue"]
    W --> P["Controller: ballistic, PPO, or forecast PPO"]
    P --> L["Velocity limit and altitude hold"]
    L --> A["Aircraft backend: lightweight plant or PX4 SITL"]
    A --> W
    W --> R["Ground-truth scorer and replay exporter"]
```

| Layer | Choice and responsibility |
|---|---|
| Runtime | Linux x86-64, Ubuntu 26.04, Python 3.12 (uv-managed; the system Python is not used), PX4 v1.18.0 with Gazebo Jetty (gz-sim 10, gz-transport 15), verified in the bootstrap milestone. Use the upstream X500 model and custom SDF court; keep PX4 upstream unmodified. Exact versions are locked in `sim/sim_manifest.json`. |
| Flight interface | MAVSDK 4 Python binding (native, in-process; no gRPC `mavsdk_server`) on loopback for SITL telemetry, arm/takeoff, and offboard velocity setpoints. Gazebo Transport supplies world truth and world control. A small C++ adapter forwards Gazebo messages to Python over a local Unix socket using newline-delimited JSON. |
| Simulation | One Python ball integrator shared by lightweight and SITL backends. Gazebo displays a kinematic ball visual driven by the integrator. Scoring uses the integrator's ball truth and Gazebo aircraft pose. |
| ML | Gymnasium, Stable-Baselines3 PPO, PyTorch forecast model. CPU training is the default. |
| Data | Pydantic-validated JSON manifests, Parquet telemetry tables, plain JSON replay export, static Vite/TypeScript/Three.js replay viewer. |
| Toolchain | uv for Python, npm for viewer, CMake for the adapter, pytest and Ruff for local checks. Commit Python and npm lockfiles and a simulation manifest with the PX4 SHA, model revision, Gazebo package versions and Ubuntu package versions after the first passing smoke test. All experiment runs use that locked setup. |

### Free, low-storage development setup

Required project spend is **$0 on existing hardware with internet access**. Use the free PX4 and Gazebo toolchain, upstream X500 assets, CPU-only PyTorch and a locally served Three.js viewer. The project requires no paid APIs, cloud compute, hosted CI, GPU rental, subscriptions or hardware purchases. Run all acceptance checks locally. Download dependencies during setup and run experiments locally afterward.

| Phase | Default setup |
|---|---|
| Core | Install only the Python core and test dependencies. If less than 20 GB is free, start with the court, scorer and lightweight baseline. |
| PX4 | Target 25–30 GB free before installing the flight stack. This is a planning estimate. Use Ubuntu natively, with the checkout in the Linux filesystem (`~/px4` by default). Keep one shallow upstream checkout and one headless SITL build. Install directly on Ubuntu and skip container images. The measured footprint is about 1.2 GB of system packages plus 2.4 GB checkout and build and 0.3 GB Python build venv. |
| ML and viewer | Install CPU-only ML dependencies after the baseline passes. Install viewer dependencies when a replay is ready. Clear regenerable package download caches after setup verification and retain lockfiles. |
| Benchmark | Keep 5 GB free before starting. Stop scheduling new episodes below 3 GB free on the output filesystem, finish and flush the active attempt, and exit with a resumable status. |

The bootstrap records installed disk footprint. Check free space again after each install. If the SITL stack cannot fit, continue lightweight milestones and use an existing spare drive or an existing Linux machine for SITL when available. The full benchmark still requires SITL.

### Repository layout and ownership

| Path | Owner | Responsibility |
|---|---|---|
| `src/ballcatch/contracts.py`, `configs/` | Core | Typed frame, command, episode and result contracts. Versioned defaults and scenario manifests. |
| `src/ballcatch/court/` | Simulation | Ball physics, scenario generation, observation queue, scoring and airflow-free court geometry. |
| `src/ballcatch/backends/` | Flight integration | Aircraft interface, lightweight plant, PX4/MAVSDK adapter, lifecycle and clock alignment. |
| `sim/` | Flight integration | Gazebo court SDF, C++ bridge, dependency/bootstrap manifest and smoke scripts. |
| `src/ballcatch/controllers/`, `src/ballcatch/training/` | ML | Baseline, Gym wrapper, forecast training, PPO, model manifests and inference. |
| `src/ballcatch/eval/`, `viewer/` | Evaluation and UI | Paired runner, replay export, metrics, plots and read-only viewer. |
| `tests/` | Each owner | Unit tests alongside each contract, integration fixtures and headless SITL smoke suite. |

## Coordinates, contracts and timing

Use meters, seconds and radians. The shared world uses East-North-Up (ENU), with the court floor at z=0. MAVSDK velocity input uses North-East-Down (NED); at the adapter boundary map (east, north, up) to (north, east, minus up). Set the PX4 local origin to the X500 spawn by recording the simultaneous Gazebo and PX4 positions while stationary after estimator readiness. Use Gazebo world coordinates for scoring and put a cardinal-direction test before episode automation. Use yaw 0 degrees NED throughout. Keep the world-frame launch and spawn positions declarative in the scenario.

| Contract | Required fields |
|---|---|
| Scenario | schema_version, scenario_id, split, condition, pitch seed, sensor seed, initial ball position and velocity, drag coefficient, observation profile, max duration |
| Observation | monotonically increasing sequence, capture time, delivery time, ball xyz in ENU, availability mask |
| Aircraft state | timestamp, xyz, xyz velocity, flight mode, health; policy receives estimator state in SITL |
| Policy input | current simulation time, read-only observation history, current estimated aircraft state and previous applied horizontal command |
| Policy output | desired east and north velocity in m/s |
| Tick trace | episode ID, simulation tick/time, ball truth, aircraft truth and estimate, last delivered observation ID, desired and limited commands, prediction if available |
| Episode result | scenario/controller/backend/checkpoint identifiers, outcome, scorer event timestamp, horizontal error at crossing, trace path, infrastructure error code if applicable |

Use a 100 Hz ball step, a 20 Hz decision tick, and 20 Hz observation capture. Use integer simulation ticks for scheduling and monotonic wall time for connection timeouts. Deliver observations only when due, order equal-time deliveries by sequence and retain samples by capture time. Use a zero-filled 12-slot policy history with per-slot age and mask. Until a slot is filled its mask is zero. If tracking is stale for more than 350 ms since last capture, issue a zero horizontal command while holding altitude. Treat observation corruption as scenario logic shared by both backends.

Gazebo world timestamps are authoritative in SITL. Advance the Python ball to each simulation tick using world time. Align aircraft truth and estimator samples by timestamps and record the actual age and command application timing. SITL runs in real time with headless rendering. When the latest truth sample spans a scoring crossing, interpolate between neighbors. An unavailable bracketing sample after 100 ms of simulation time is an infrastructure error. Keep the offboard stream independent of inference through MAVSDK and verify its behavior in a startup smoke test.

## Court, pitches and scoring

- Court spans east 0–12 m and north −4–4 m. Spawn the X500 at (8, 0) and hold its center at 1.6 m. The virtual net is centered 0.2 m above the vehicle center and has radius 0.45 m. The net plane stays horizontal.
- Launch the ball from (0.5, 0, 1.1) m. The scenario generator samples east launch velocity 5–7 m/s, north velocity −1.0 to +1.0 m/s and up velocity 6.5–8.0 m/s. Include a fixed straight pitch and a fixed diagonal pitch in smoke fixtures.
- Use gravity (0, 0, −9.81) m/s² and quadratic drag acceleration `-k * |velocity| * velocity`. Integrate with semi-implicit Euler at 100 Hz. Training samples k uniformly from 0–0.055 inverse meters, with the observation profile drawn uniformly from clean, delay and dropout; shifted-drag conditions are held out of training. Clean evaluation fixes k=0.015. Shifted drag uses 0.07–0.10.
- In the official suite use five independently labeled profiles: clean (2 cm Gaussian position noise per axis, zero delay/drop), delay (140 ms additional fixed delay), dropout (25% independent loss), shifted drag, and combined (delay, dropout and shifted drag). Each profile retains the clean measurement noise. Derive scenario random streams from a manifest seed using NumPy SeedSequence, and serialize generated pitches and sensor profiles before evaluation.
- Clip horizontal command magnitude to 3 m/s, limit changes to 2 m/s², and suppress outward commands within a 0.5 m buffer of the court boundary. Apply them in this order: magnitude clip, rate limit against the previous applied command, then boundary suppression last so it is never undone. Apply these limits in both backends. Treat actual boundary exit as an episode failure.
- Score the first descending crossing where ball z minus net z changes from positive to nonpositive and the ball's interpolated vertical velocity is negative. Interpolate both centers to the root of that signed height difference. Score a catch when horizontal center distance is at most 0.45 m; otherwise score a miss. If the ball leaves the court or reaches the floor before any crossing, score a miss. Simulation timeout is 4 seconds from launch and is a miss. Preserve outcome reasons for all these paths.
- Generate a fixed smoke suite that includes at least one physically reachable catch, one miss, one ascending crossing, and one between-tick catch. Publish the full declared scenario distribution, including difficult pitches.

## Backend and controller design

### PX4 evaluation

1. Launch the X500 in the custom SDF world. Use the upstream `make px4_sitl gz_x500` target for the first airframe smoke, then start the court through the pinned custom-world configuration.
2. Wait for heartbeat, estimator and Gazebo truth. Arm, take off, move to spawn and establish offboard mode after seeding the setpoint stream. Verify position within 0.20 m and speed below 0.15 m/s for 1 second before releasing a pitch.
3. Use horizontal velocity commands through MAVSDK `VelocityNedYaw`. Compute vertical velocity each tick as `clip(1.5 * (1.6 - estimated_z), -0.5, 0.5)` in ENU before conversion. The policy API has two outputs.
4. Run the episode, record terminal outcome, command zero horizontal velocity, return to spawn and require the same stable start conditions before reuse. If return or offboard mode fails, log the attempt and restart the instance. Initial readiness has a 60-second wall-clock timeout. Episode watch has a 20-second wall-clock timeout.
5. An infrastructure failure retries once in a fresh instance with the same case and checkpoint. Keep both attempts, and publish any unresolved case as infrastructure error. Evaluate controllers against matching valid scenario pairs and separately report coverage and errors for the entire declared suite.

### Lightweight training aircraft

Fit a horizontal first-order lag with a command delay from step-response logs in both directions. Fit delay on a 0–500 ms grid in 10 ms increments (widened from 0–200 ms in v1.3; see Calibration decisions) and time constant on a 0.05–1.0 s grid in 0.025 s increments by minimizing velocity RMSE on calibration flights. Break ties toward the smaller delay and time constant. Hold out a diagonal maneuver and report RMS velocity error and 90% rise-time error. Randomize the chosen time constant ±20% and delay ±1 policy tick in training and clamp both to their valid ranges (0.05–1.0 s and 0–500 ms). Commands in calibration flights pass through the common limits, exactly as in episodes, and the fit re-simulates the plant on the recorded command issue ticks. Keep altitude at the nominal height in the lightweight environment and disclose that approximation. Before calibration, smoke tests can use a 0.25 s time constant and 50 ms delay; official training uses the fitted parameters.

### Ballistic controller

Use the latest 12 delivered observations, with at least 4 valid samples. Fit position and velocity by least squares after subtracting known gravity from the vertical observations. Predict from the most recent capture time, accounting for the elapsed age, and select the first future descending root at net height. Aim for the predicted horizontal crossing with proportional velocity `1.5 * displacement` clipped by the common limits. With insufficient samples, stale tracking or an invalid crossing, hold horizontal position by sending zero velocity.

### Learned forecast and PPO

- The forecast is a supervised residual MLP with two width-128 ReLU layers. Predict xyz offsets against the ballistic forecast at 0.25, 0.50 and 0.75 seconds from each decision tick. Train on the same observation history, ages and masks given to PPO. Label from ball truth, and mask horizons after the ball hits the floor or leaves the court. Include a validity mask for ballistic predictions and use the most recent observed position as the forecast origin when the ballistic fit is unavailable. With no observations return zero forecasts and zero masks.
- Fit preprocessing on training episodes only. Train the MLP with Adam at 0.001, batch size 256 and masked mean squared error for at most 40 epochs. Select the minimum validation-loss checkpoint and stop after 5 epochs without improvement. Report displacement RMSE at each horizon. Freeze the model before PPO training.
- PPO actions are continuous in [-1, 1]^2 and scale to 3 m/s before common limits. Inputs include history slots in relative ENU coordinates, aircraft state, last command and forecast slots. Zero the forecast slots and their masks in plain PPO to preserve network shape. Use two width-128 MLP layers, 8 vectorized training environments, 256 steps per environment per rollout, batch size 256, 10 optimization epochs, learning rate 0.0003, gamma 0.99, GAE lambda 0.95 and clip range 0.2. Run 489 rollouts per seed for 1,001,472 environment steps per variant, with seeds 3, 7 and 19.
- Reward +1 for catch, −1 for miss, −0.01 times traveled meters, and terminal shaping −0.1 times the horizontal crossing error capped at 4 m when a crossing exists. PPO reward is training-only. Final reports use the independent geometric scorer.
- Use the last PPO checkpoint for evaluation and run deterministic inference. Do not select the best seed. Report each seed and their mean. Normalize inputs using training statistics and ship the normalization state with each checkpoint.

## Experiment protocol and deliverables

| Split | Allocation |
|---|---|
| Forecast training | 8,000 distinct lightweight episodes using manifest seed 1001 |
| Forecast validation | 1,000 distinct episodes using seed 2001 |
| PPO training | Disjoint reproducible scenario streams rooted at seed 3001, shared across PPO variants per model seed |
| Development benchmark | 100 cases, 20 per profile, manifest seed 4001 |
| Final SITL benchmark | 250 cases, 50 per profile, manifest seed 5001. Reuse the same underlying pitch draws across profiles; each controller sees the same pitch and sensor schedule within each case. |

Run the ballistic controller once per case and the two PPO variants once per model seed and case. Report catch rate per condition, paired catch-rate differences with 95% bootstrap intervals grouped by underlying pitch ID, per-seed results, horizontal crossing error conditional on a crossing, commanded and actual travel, inference p50/p95 and deadline misses, coverage and all infrastructure failures. Bootstrap 2,000 pitch groups using seed 6001, resampling all profiles for each selected pitch; describe the intervals as scenario uncertainty conditional on the evaluated model seeds. Pair models by seed. Evaluate the learned and ballistic forecasts on the same input windows and labeled horizons. A negative result is an acceptable completed experiment.

Each run writes resolved config, seed manifests, dependency and Git versions, model/config hashes, metrics and compact telemetry under `runs/<run-id>/`. Keep a result row for every evaluation attempt. Store final benchmark traces at the 20 Hz decision rate in Zstandard-compressed Parquet. Preserve the original scoring event time and bracketing truth samples so the outcome can be recomputed. Keep full-rate traces for smoke tests, calibration, and selected debugging runs. Regenerate procedurally generated training episodes from their manifests and retain only compact forecast arrays needed across epochs. Retain one final PPO checkpoint per seed and variant with its normalization state, one selected forecast checkpoint, and one rolling recovery checkpoint per active training job. Export JSON for selected example replays and disable video capture for batch runs.

Write each attempt atomically under a key containing the scenario, backend, controller, checkpoint hash and attempt number. On resume, require matching manifests and skip completed attempts. Keep incomplete attempts separate from scored outcomes. Test low-space exit and resume without duplicate result rows before the final benchmark. Keep final benchmark artifacts locally or archive them to an existing drive before pruning development traces. Commit only smoke fixtures and example replays. Publish a browser replay with timeline scrubbing, ball truth, noisy observations, forecast trajectory, net footprint and catch/miss annotation. The viewer consumes exported files offline and has no live flight interface.

## Implementation sequence and acceptance

The command names below are interfaces to implement in this repository.

| Ticket | Depends on | Acceptance |
|---|---|---|
| 1. Contracts and court physics | None | `uv run ballcatch world-smoke` emits seeded fixtures. Unit tests cover scoring interpolation, radius boundary, ascending crosses, timeouts, delayed arrivals and repeatability. |
| 2. X500 bootstrap | None | `make sitl-smoke` launches headless, arms, takes off, holds 1.6 m, travels in east and north directions, stops and lands. Save command-vs-actual velocity and altitude logs with test output and record the installed footprint. |
| 3. End-to-end baseline | 1, 2 | `uv run ballcatch evaluate --suite smoke --backend px4 --controller ballistic` writes valid traces and scores a reachable pitch and a miss. Verify truth is unavailable through the policy interface, coordinate signs match and reconnect handling preserves the scenario ID. |
| 4. Aircraft calibration and PPO | 3 | `uv run ballcatch calibrate` produces a hashed plant fit and holdout report. `uv run ballcatch train-ppo --variant plain` produces complete checkpoints for the three training seeds. |
| 5. Forecast ablation | 4 | `uv run ballcatch train-forecast` emits validation metrics and the selected checkpoint. `uv run ballcatch train-ppo --variant forecast` matches the plain variant's seeds, steps and input schema. |
| 6. Evaluation and portfolio demo | 5 | `uv run ballcatch benchmark --suite final` produces the paired report and one successful and one unsuccessful replay. At least 98% of declared SITL cases per controller and seed resolve after the retry. Report lower coverage as an incomplete SITL benchmark and fix the harness before claiming completion. |

Tickets 1 and 2 can proceed in parallel. Start the replay viewer when ticket 1 produces the first fixture. Keep shared contracts under core ownership and update producers, consumers, fixture and schema version together when a breaking change is necessary. Each implementation PR includes its acceptance command, actual output and an example trace when applicable. Run lint, contract tests, deterministic smoke fixtures and the viewer build locally for each PR. Run the headless SITL smoke locally on changes to flight, simulation or contracts. Keep the final suite frozen until both variants have passed the development benchmark.

## Bootstrap decisions (v1.2)

Ticket 2 was completed on Ubuntu 26.04 rather than 24.04. Findings that changed the setup:

- PX4's `Tools/setup/ubuntu.sh` supports 22.04/24.04 and installs Gazebo Harmonic, which has no 26.04 packages. OSRF publishes Gazebo Jetty for 26.04, and PX4 v1.18.0 builds its `gz_bridge` against gz-transport 15. `sim/bootstrap/install_system_deps.sh` mirrors PX4's package list with `gz-jetty`.
- PX4's Gazebo optical-flow plugin requires OpenCV at configure time, so `libopencv-dev` is required. GStreamer is optional and not installed.
- PX4's Python build requirements go into a uv venv at `~/px4/venv` rather than system pip with `--break-system-packages`.
- MAVSDK 4 replaced the gRPC-based Python API with a native binding (`mavsdk.asyncio`). The project uses it; `mavsdk<4` remains a fallback if needed.
- The first headless smoke flight passed: maximum altitude error 0.037 m, 3.1 m east and north legs with under 0.05 m cross-track, and residual speed under 0.04 m/s. Reference logs are in `fixtures/sitl_smoke/`.

## Calibration decisions (v1.3)

- On the original 0–200 ms delay grid the PX4 SITL fit landed on the 200 ms edge (τ 0.475 s, fit RMSE 0.053 m/s, holdout 90% rise-time error +0.19 s). PX4's tilt-then-accelerate response looks like dead time to a first-order lag. Widening the grid to 0–500 ms gives an interior optimum at **delay 0.33 s, τ 0.325 s**: fit RMSE 0.018 m/s, holdout RMS velocity error 0.023 m/s, holdout rise-time error −0.01 s. A repeat calibration flight reproduced the same grid point.
- Maneuvers start from hover below 0.05 m/s for 1 s (stricter than the 0.15 m/s episode start rule) so step responses begin at rest.
- With the fitted plant, the ballistic controller's lightweight smoke results match SITL closely (diagonal miss 0.873 m vs 0.893 m in SITL; between-tick catch 0.134 m in both).

## Training decisions (v1.4)

Details the spec leaves open, fixed during Tickets 4 and 5:

- PPO observation (80 floats): 12 history slots × (position relative to the aircraft estimate, age, mask); aircraft estimate relative to spawn and hold altitude plus velocity; previous applied command; 3 forecast horizons × (position relative to the aircraft estimate, mask). Inputs are normalized with running training statistics (clip ±10) shipped with each checkpoint; rewards are not normalized. One environment step is one 20 Hz decision; stale tracking commands zero exactly as in evaluation.
- Training scenarios per (model seed, environment index, episode) come from `SeedSequence(3001, spawn_key=(seed, env, episode))`. Both PPO variants of the same seed see identical scenario and plant-randomization streams. A rolling recovery checkpoint every 25 rollouts also stores each environment's episode counter.
- Forecast model: inputs are the history relative to the most recent observed position, a ballistic-validity flag, and the ballistic forecast relative to that origin (70 floats, standardized with training statistics). Windows are taken at every decision tick from ball-only rollouts that end when a stationary net at spawn would score the episode; the windows do not depend on the aircraft. Training uses Adam at lr 1e-3, batch 256 and masked MSE for at most 40 epochs, keeping the epoch with the lowest validation loss and stopping after 5 epochs without improvement. Inference is a NumPy forward pass.
- First results on the lightweight dev suite (100 cases, deterministic policies):
  - **Catch rates:** ballistic 22%; plain PPO 13/12/6% and forecast PPO 13/11/9% for seeds 3/7/19. A controller that knows the true crossing point reaches 31%, so about two-thirds of pitches are out of reach for the fitted plant.
  - **Forecast accuracy (selected epoch 24):** displacement RMSE at 0.25/0.50/0.75 s is 0.07/0.13/0.22 m, against 0.17/0.32/0.53 m for the ballistic fit on the same windows and horizons.
  - Benchmark claims use the PX4 final suite (Ticket 6).

## Final results (v1.5)

The final SITL benchmark (`uv run ballcatch benchmark --suite final`) ran 1,750 PX4 episodes in about 2.2 hours. Every controller and seed resolved 250/250 cases, with no infrastructure failures and no inference deadline misses (p95 at most 1.3 ms). The full report is in `docs/results/final-px4-report.md`, and the example replays are in `viewer/replays/`.

- **Catch rate:** ballistic 18.0%; plain PPO 7.6% (seeds 8.4 / 7.2 / 7.2%); forecast PPO 8.4% (10.0 / 8.0 / 7.2%).
- **Forecast PPO − plain PPO:** +0.8 pp [−0.9, +2.7] overall. Clean pitches show +4.7 pp [+0.7, +10.0]; the delay and dropout intervals include zero. This is a small effect conditional on three model seeds.
- **PPO − ballistic:** plain −10.4 pp [−16.3, −5.1], forecast −9.6 pp [−15.7, −4.3]. Each seed trails ballistic by a similar margin.
- **Shifted-drag and combined conditions:** every controller catches 0%. Heavier drag shortens the pitches beyond what the fitted aircraft can reach in time, so these conditions do not separate the controllers.
- **Forecast accuracy:** on the suite's pitches the learned forecast roughly halves ballistic displacement RMSE (0.12 / 0.22 / 0.36 m vs 0.24 / 0.46 / 0.71 m at 0.25 / 0.50 / 0.75 s). The largest gains are under shifted drag. Better forecasts did not translate into catches, because the bottleneck is aircraft reach, not prediction.
- The dev suite through PX4 (700 episodes, 100% coverage) gave the same ordering. The lightweight and PX4 catch rates agree within a few points.

## Reference documentation

- [PX4 Gazebo vehicles and X500 launch target](https://docs.px4.io/main/en/sim_gazebo_gz/vehicles)
- [PX4 offboard control and continuous setpoint requirements](https://docs.px4.io/main/en/flight_modes/offboard.html)
- [MAVSDK offboard control API](https://mavsdk.mavlink.io/main/en/cpp/guide/offboard.html)
- [MAVSDK Python v4 migration](https://mavsdk.mavlink.io/main/en/python/migration.html)

This document specifies a new project. Runtime dependencies, commands defined by the project and performance targets are verified during implementation.
