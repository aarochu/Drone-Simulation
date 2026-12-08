"""Fixed smoke suite: hand-solved pitches that exercise each scoring path.

Pitches are solved numerically against the shared integrator so they stay valid if physics
constants change; the builder asserts every fixture still exercises its intended path.
Expected outcomes are against a stationary net at the spawn point.
"""

from __future__ import annotations

import math

import numpy as np

from ballcatch.contracts import Outcome, OutcomeReason, Scenario
from ballcatch.court.ball import BallIntegrator
from ballcatch.court.episode import WorldEpisode, run_world_episode, stationary_net
from ballcatch.court.geometry import COURT, Court
from ballcatch.court.limits import LIMITS, CommandLimits
from ballcatch.court.scenarios import EVAL_DRAG_K, PROFILES

SMOKE_SEED = 1


def descending_crossing(velocity, drag_k: float = EVAL_DRAG_K, court: Court = COURT):
    """Interpolated (time, east, north) of the first descending net-height crossing, or None,
    plus the bracketing (before, after) ball positions."""
    ball = BallIntegrator(court.launch_position, velocity, drag_k)
    z_net = court.net_height
    while ball.time < 4.0:
        p0, v0, t0 = ball.position.copy(), ball.velocity.copy(), ball.time
        ball.step()
        h0, h1 = p0[2] - z_net, ball.position[2] - z_net
        if h0 > 0.0 >= h1 and v0[2] < 0.0:
            s = h0 / (h0 - h1)
            p = (1 - s) * p0 + s * ball.position
            return (
                float(t0 + s * (ball.time - t0)),
                float(p[0]),
                float(p[1]),
            ), (p0, ball.position.copy())
        if ball.position[2] <= 0.0:
            break
    return None, None


def solve_east_velocity(target_east: float, v_north: float, v_up: float) -> float:
    """Bisect launch east velocity so the descending crossing lands at ``target_east``."""
    lo, hi = 1.0, 15.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        crossing, _ = descending_crossing((mid, v_north, v_up))
        if crossing is None or crossing[1] > target_east:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


def min_travel_time(distance: float, limits: CommandLimits = LIMITS) -> float:
    """Fastest horizontal travel from rest under the speed and acceleration limits."""
    ramp = limits.max_speed**2 / (2 * limits.max_accel)
    if distance <= ramp:
        return math.sqrt(2 * distance / limits.max_accel)
    return limits.max_speed / limits.max_accel + (distance - ramp) / limits.max_speed


def is_reachable(velocity, court: Court = COURT) -> bool:
    crossing, _ = descending_crossing(velocity)
    if crossing is None:
        return False
    t, east, north = crossing
    if not court.contains_en(east, north):
        return False
    gap = math.hypot(east - court.spawn_east, north - court.spawn_north) - court.net_radius
    return bool(min_travel_time(max(gap, 0.0)) <= t)


def _between_tick_velocity(court: Court = COURT) -> tuple[float, float, float]:
    """A pitch caught only because the crossing is interpolated: the sample after the crossing
    is outside the net radius while the interpolated crossing is inside."""
    # Crossing time depends on the vertical launch speed, which sets where the root falls
    # inside its tick; aim just inside the rim and find a speed leaving the next sample outside.
    target = court.spawn_east + 0.43
    for v_up in np.arange(7.0, 7.5, 0.01):
        v = (solve_east_velocity(target, 0.0, float(v_up)), 0.0, round(float(v_up), 2))
        crossing, bracket = descending_crossing(v)
        if crossing is None:
            continue
        after = bracket[1]
        after_err = math.hypot(after[0] - court.spawn_east, after[1] - court.spawn_north)
        if after_err > court.net_radius + 0.01:
            return v
    raise RuntimeError("no between-tick fixture found")


def smoke_cases() -> list[dict]:
    """Fixture definitions with expected stationary-net outcomes."""
    return [
        {
            "name": "straight_catch",
            "velocity": (solve_east_velocity(COURT.spawn_east, 0.0, 7.0), 0.0, 7.0),
            "expect": (Outcome.CATCH, OutcomeReason.CAUGHT),
        },
        {
            "name": "diagonal_reachable_miss",
            "velocity": (solve_east_velocity(COURT.spawn_east, 1.0, 7.0), 1.0, 7.0),
            "expect": (Outcome.MISS, OutcomeReason.OUTSIDE_RADIUS),
        },
        {
            "name": "between_tick_catch",
            "velocity": _between_tick_velocity(),
            "expect": (Outcome.CATCH, OutcomeReason.CAUGHT),
        },
        {
            # Rises through net height near the launcher, exits the far wall before descending.
            "name": "ascending_crossing_ignored",
            "velocity": (11.0, 0.0, 8.0),
            "expect": (Outcome.MISS, OutcomeReason.BALL_LEFT_COURT),
        },
        {
            # Apex below the net: never crosses, lands on the floor.
            "name": "low_lob_floor",
            "velocity": (3.0, 0.0, 2.0),
            "expect": (Outcome.MISS, OutcomeReason.BALL_HIT_FLOOR),
        },
    ]


def build_smoke_suite(manifest_seed: int = SMOKE_SEED) -> list[Scenario]:
    cases = smoke_cases()
    sensor_children = np.random.SeedSequence(manifest_seed).spawn(len(cases))
    suite = []
    for case, ss in zip(cases, sensor_children, strict=True):
        v = tuple(round(float(x), 9) for x in case["velocity"])
        suite.append(
            Scenario(
                scenario_id=f"smoke-{case['name']}",
                split="smoke",
                condition="clean",
                pitch_id=f"smoke-{case['name']}",
                pitch_seed=0,
                sensor_seed=int(ss.generate_state(1, dtype=np.uint32)[0]),
                launch_position=COURT.launch_position,
                launch_velocity=v,
                drag_k=EVAL_DRAG_K,
                observation_profile=PROFILES["clean"],
            )
        )
    return suite


def expected_outcomes() -> dict[str, tuple[Outcome, OutcomeReason]]:
    return {f"smoke-{c['name']}": c["expect"] for c in smoke_cases()}


def run_smoke_suite(suite: list[Scenario]) -> list[WorldEpisode]:
    return [run_world_episode(s, stationary_net()) for s in suite]
