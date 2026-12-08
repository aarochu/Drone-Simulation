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
