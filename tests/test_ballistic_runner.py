import dataclasses

import numpy as np
import pytest

from ballcatch.backends.lightweight import LightweightBackend, PlantParams
from ballcatch.contracts import AircraftState, Observation, Outcome, OutcomeReason
from ballcatch.controllers.ballistic import (
    BallisticController,
    StationaryController,
    fit_ballistic,
)
from ballcatch.controllers.base import ControllerOutput, PolicyInput
from ballcatch.court.ball import BallIntegrator
from ballcatch.court.geometry import COURT
from ballcatch.court.observations import ObservationHistory
from ballcatch.court.smoke import build_smoke_suite
from ballcatch.eval.runner import run_episode
from ballcatch.eval.traces import read_trace, write_trace


def exact_observations(v, n=12, drag=0.0, period=5):
    ball = BallIntegrator(COURT.launch_position, v, drag)
    obs = []
    for i in range(n):
        ball.advance_to(i * period)
        obs.append(
            Observation(
                seq=i,
                capture_time=ball.time,
                delivery_time=ball.time,
                position=tuple(float(x) for x in ball.position),
            )
        )
    return obs[::-1]


def policy_input(obs, t, aircraft=(8.0, 0.0, 1.6)):
    h = ObservationHistory()
    h.extend(obs)
    return PolicyInput(
        time=t,
        observations=h.observations,
        history=h.as_arrays(t),
        aircraft=AircraftState(timestamp=t, position=aircraft, velocity=(0, 0, 0)),
        previous_command=np.zeros(2),
    )


def test_fit_recovers_dragless_state():
    obs = exact_observations((6.0, 0.5, 7.0))
    fit = fit_ballistic(obs)
    t = obs[0].capture_time
    # semi-implicit Euler differs from the analytic parabola by O(dt)
    assert fit.velocity == pytest.approx([6.0, 0.5, 7.0 - 9.81 * t], abs=0.06)


def test_insufficient_samples_returns_zero():
    obs = exact_observations((6.0, 0.0, 7.0), n=3)
    out = BallisticController().act(policy_input(obs, obs[0].capture_time))
    assert np.array_equal(out.command, [0.0, 0.0]) and out.prediction is None


def test_descending_root_and_gain():
    obs = exact_observations((6.0, 0.0, 7.0))
    t = obs[0].capture_time
    out = BallisticController().act(policy_input(obs, t))
    fit = fit_ballistic(obs)
    t_cross = fit.descending_crossing_time(COURT.net_height, after=t)
    assert fit.velocity[2] - 9.81 * (t_cross - fit.t_ref) < 0  # descending
    assert out.prediction[2] == pytest.approx(COURT.net_height, abs=1e-9)
    assert out.command == pytest.approx(1.5 * (out.prediction[:2] - [8.0, 0.0]))


def test_no_future_crossing_returns_zero():
    obs = exact_observations((3.0, 0.0, 2.0))  # apex below the net
    out = BallisticController().act(policy_input(obs, obs[0].capture_time))
    assert out.prediction is None


def test_policy_input_carries_no_truth():
    names = {f.name for f in dataclasses.fields(PolicyInput)}
    assert names == {"time", "observations", "history", "aircraft", "previous_command"}


class Spy:
    controller_id = "spy"

    def __init__(self):
        self.inputs = []

    def reset(self):
        pass

    def act(self, inp):
        self.inputs.append(inp)
        return ControllerOutput(command=np.zeros(2))


def test_runner_only_passes_delivered_observations():
    scenario = build_smoke_suite()[0]
    spy = Spy()
    run_episode(scenario, LightweightBackend(PlantParams()), spy)
    assert spy.inputs
    for inp in spy.inputs:
        assert all(o.delivery_time <= inp.time + 1e-9 for o in inp.observations)
        assert inp.time - inp.observations[0].capture_time <= 0.35 + 1e-9


def test_lightweight_lag_and_delay():
    backend = LightweightBackend(PlantParams(time_constant=0.25, delay_s=0.05))
    backend.start_episode(build_smoke_suite()[0])
    backend.command(np.array([1.0, 0.0]))
    backend.advance_to(0.05)
    assert backend.estimate().velocity[0] == 0.0
    backend.advance_to(0.30)  # one time constant after the delay
    assert backend.estimate().velocity[0] == pytest.approx(1 - np.exp(-1), abs=0.01)


@pytest.fixture(scope="module")
def smoke_records():
    suite = {s.scenario_id: s for s in build_smoke_suite()}
    return {
        name: {
            sid: run_episode(s, LightweightBackend(PlantParams()), ctrl())
            for sid, s in suite.items()
        }
        for name, ctrl in (("ballistic", BallisticController), ("stationary", StationaryController))
    }


def test_ballistic_smoke_on_lightweight(smoke_records):
    rec = smoke_records["ballistic"]
    assert rec["smoke-straight_catch"].result.outcome is Outcome.CATCH
    assert rec["smoke-between_tick_catch"].result.outcome is Outcome.CATCH
    assert rec["smoke-ascending_crossing_ignored"].result.reason is OutcomeReason.BALL_LEFT_COURT
    assert rec["smoke-low_lob_floor"].result.reason is OutcomeReason.BALL_HIT_FLOOR


def test_ballistic_moves_toward_diagonal_pitch(smoke_records):
    moving = smoke_records["ballistic"]["smoke-diagonal_reachable_miss"].result
    still = smoke_records["stationary"]["smoke-diagonal_reachable_miss"].result
    assert moving.horizontal_error < still.horizontal_error - 0.5


def test_stationary_matches_world_smoke(smoke_records):
    from ballcatch.court.smoke import expected_outcomes

    for sid, (outcome, reason) in expected_outcomes().items():
        r = smoke_records["stationary"][sid].result
        assert (r.outcome, r.reason) == (outcome, reason), sid


def test_trace_roundtrip_and_decision_rate(tmp_path, smoke_records):
    rows = smoke_records["ballistic"]["smoke-straight_catch"].trace
    full = read_trace(write_trace(rows, tmp_path / "full.parquet"))
    assert len(full) == len(rows)
    compact = read_trace(write_trace(rows, tmp_path / "c.parquet", decision_rate_only=True))
    assert all(r["tick"] % 5 == 0 for r in compact[:-1])
    assert compact[-1]["tick"] == rows[-1]["tick"]  # scoring event row kept
