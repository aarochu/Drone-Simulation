import json
from pathlib import Path

import pytest

from ballcatch.cli import main
from ballcatch.court.ball import BallIntegrator
from ballcatch.court.geometry import COURT
from ballcatch.court.smoke import (
    build_smoke_suite,
    descending_crossing,
    expected_outcomes,
    is_reachable,
    run_smoke_suite,
)

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "smoke"


@pytest.fixture(scope="module")
def episodes():
    return {ep.scenario.scenario_id: ep for ep in run_smoke_suite(build_smoke_suite())}


def test_every_fixture_hits_expected_path(episodes):
    for sid, (outcome, reason) in expected_outcomes().items():
        ev = episodes[sid].event
        assert (ev.outcome, ev.reason) == (outcome, reason), sid


def test_required_coverage(episodes):
    assert is_reachable(episodes["smoke-straight_catch"].scenario.launch_velocity)
    assert is_reachable(episodes["smoke-diagonal_reachable_miss"].scenario.launch_velocity)
    # ascending fixture rises through net height inside the court, and its descending
    # crossing would only happen beyond the east wall
    ep = episodes["smoke-ascending_crossing_ignored"]
    ball = BallIntegrator(COURT.launch_position, ep.scenario.launch_velocity, ep.scenario.drag_k)
    while ball.position[2] <= COURT.net_height:
        ball.step()
    assert COURT.contains_en(ball.position[0], ball.position[1])
    assert ball.time < ep.event.time
    crossing, _ = descending_crossing(ep.scenario.launch_velocity)
    assert crossing[1] > COURT.east_max


def test_between_tick_fixture_needs_interpolation(episodes):
    ev = episodes["smoke-between_tick_catch"].event
    assert 0.0 < ev.crossing_fraction < 1.0
    assert ev.horizontal_error <= 0.45
    after_err = abs(ev.after.ball_position[0] - ev.after.net_center[0])
    assert after_err > 0.45


def test_world_smoke_repeatable_and_matches_committed(tmp_path):
    assert main(["world-smoke", "--out", str(tmp_path / "a")]) == 0
    assert main(["world-smoke", "--out", str(tmp_path / "b")]) == 0
    for name in ("smoke_suite.json", "world_smoke_results.json"):
        a = json.loads((tmp_path / "a" / name).read_text())
        assert a == json.loads((tmp_path / "b" / name).read_text())
        committed = FIXTURES / name
        if committed.exists():
            assert a == json.loads(committed.read_text()), f"{name} drifted; rerun world-smoke"
