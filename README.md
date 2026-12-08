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
