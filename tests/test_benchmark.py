import json

import numpy as np
import pytest

from ballcatch.backends.base import InfrastructureError
from ballcatch.backends.lightweight import LightweightBackend, PlantParams
from ballcatch.contracts import EpisodeResult, Outcome, OutcomeReason, Scenario
from ballcatch.eval import benchmark as bm
from ballcatch.eval.replay import build_replay, select_examples
from ballcatch.eval.report import _bootstrap, build_report, render_markdown


@pytest.fixture(autouse=True)
def lightweight_default_plant(monkeypatch):
    monkeypatch.setattr(bm, "make_backend", lambda name, **kw: LightweightBackend(PlantParams()))


def rows(run_dir):
    return [json.loads(line) for line in (run_dir / "results.jsonl").read_text().splitlines()]


def test_low_space_exit_and_resume_without_duplicates(tmp_path):
    run_dir = tmp_path / "run"
    calls = {"n": 0}

    def shrinking(_):
        calls["n"] += 1
        return 10.0 if calls["n"] <= 3 else 0.5

    status = bm.benchmark(
        "smoke", "lightweight", only=["ballistic"], run_dir=run_dir, free_space=shrinking
    )
    assert status == bm.LOW_SPACE_EXIT
    assert len(rows(run_dir)) == 3
    assert not list((run_dir / "incomplete").glob("*.json"))

    status = bm.benchmark("smoke", "lightweight", only=["ballistic"], run_dir=run_dir)
    assert status == 0
    r = rows(run_dir)
    assert len(r) == 5 and len({x["scenario_id"] for x in r}) == 5
    # a third session does nothing and adds no rows
    assert bm.benchmark("smoke", "lightweight", only=["ballistic"], run_dir=run_dir) == 0
    assert len(rows(run_dir)) == 5
    assert len((run_dir / "sessions.jsonl").read_text().splitlines()) == 3


def test_resume_refuses_mismatched_manifest(tmp_path):
    run_dir = tmp_path / "run"
    bm.benchmark("smoke", "lightweight", only=["ballistic"], run_dir=run_dir, limit=1)
    with pytest.raises(SystemExit, match="manifest mismatch"):
        bm.benchmark("smoke", "lightweight", only=["ballistic"], run_dir=run_dir, limit=2)


def test_interrupted_attempt_kept_apart_and_rerun(tmp_path):
    run_dir = tmp_path / "run"
    bm.benchmark("smoke", "lightweight", only=["ballistic"], run_dir=run_dir, limit=1)
    attempt = next((run_dir / "attempts").glob("*.json"))
    key = attempt.stem
    attempt.unlink()  # simulate a kill after the marker, before the result
    (run_dir / "incomplete" / f"{key}.json").write_text("{}")
    bm.benchmark("smoke", "lightweight", only=["ballistic"], run_dir=run_dir, limit=1)
    assert len(rows(run_dir)) == 1
    kept = list((run_dir / "incomplete").glob("*.json"))
    assert len(kept) == 1 and ".interrupted-" in kept[0].name


class FlakyBackend(LightweightBackend):
    failures = 0

    def start_episode(self, scenario):
        if FlakyBackend.failures < 1:
            FlakyBackend.failures += 1
            raise InfrastructureError("fake_disconnect")
        super().start_episode(scenario)


def test_infrastructure_error_retried_once_in_fresh_instance(tmp_path, monkeypatch):
    made = []

    def factory(name, **kw):
        made.append(FlakyBackend(PlantParams()))
        return made[-1]

    monkeypatch.setattr(bm, "make_backend", factory)
    FlakyBackend.failures = 0
    run_dir = tmp_path / "run"
    bm.benchmark("smoke", "lightweight", only=["ballistic"], run_dir=run_dir, limit=2)
    r = rows(run_dir)
    first = [x for x in r if x["scenario_id"] == "smoke-straight_catch"]
    assert [x["attempt"] for x in first] == [1, 2]
    assert first[0]["infra_error_code"] == "fake_disconnect" and first[1]["outcome"] == "catch"
    assert len(made) == 2
    rep = build_report(run_dir)
    assert rep["coverage"]["ballistic"]["fraction"] == 1.0 and rep["complete"]
    assert rep["infrastructure_failures"][0]["resolved_by_retry"]
    assert "Infrastructure failures: 1" in render_markdown(rep)


def test_result_records_bracket_timing_and_travel(tmp_path):
    run_dir = tmp_path / "run"
    bm.benchmark("smoke", "lightweight", only=["ballistic"], run_dir=run_dir)
    for r in map(EpisodeResult.model_validate, rows(run_dir)):
        assert r.event_before is not None and r.event_after is not None
        assert r.event_before.time < r.event_time <= r.event_after.time + 1e-9
        assert r.n_decisions > 0 and r.deadline_misses == 0
        assert r.commanded_travel_m >= 0 and r.actual_travel_m >= 0


def test_replay_export(tmp_path):
    run_dir = tmp_path / "run"
    bm.benchmark("smoke", "lightweight", only=["ballistic"], run_dir=run_dir)
    results = bm.load_attempts(run_dir)
    catch, miss = select_examples(results, prefer="ballistic")
    assert catch.outcome is Outcome.CATCH and miss.outcome is Outcome.MISS
    suite = {
        s["scenario_id"]: Scenario.model_validate(s)
        for s in json.loads((run_dir / "suite.json").read_text())
    }
    replay = build_replay(run_dir, catch, suite[catch.scenario_id])
    assert replay["event"]["outcome"] == "catch"
    assert replay["ball_truth"][0][0] == 0.0 and replay["ball_truth"][-1][0] >= catch.event_time
    assert replay["observations"] and replay["frames"]
    assert any(f["forecast"] for f in replay["frames"])  # ballistic forecast trajectory
    json.dumps(replay)


def _scen(i, pitch, cond):
    from ballcatch.court.scenarios import PROFILES

    return Scenario(
        scenario_id=f"c{i}",
        split="t",
        condition=cond,
        pitch_id=pitch,
        pitch_seed=0,
        sensor_seed=0,
        launch_position=(0.5, 0, 1.1),
        launch_velocity=(6, 0, 7),
        drag_k=0.0,
        observation_profile=PROFILES["clean"],
    )


def test_bootstrap_groups_by_pitch_and_is_seeded():
    cases = [_scen(i, f"p{i // 2}", "clean") for i in range(20)]
    diffs = {f"c{i}": float(i % 2) for i in range(20)}  # within-pitch spread only
    a = _bootstrap(diffs, cases, 6001)
    b = _bootstrap(diffs, cases, 6001)
    assert a == b and a["n_pitches"] == 10 and a["diff"] == pytest.approx(0.5)
    # every pitch has the same mean, so resampling pitches cannot move the estimate
    assert a["ci95"] == pytest.approx([0.5, 0.5])
    diffs = {f"c{i}": float(i < 10) for i in range(20)}
    lo, hi = _bootstrap(diffs, cases, 6001)["ci95"]
    assert lo < 0.5 < hi


def test_unresolved_infra_lowers_coverage(tmp_path):
    run_dir = tmp_path / "run"
    bm.benchmark("smoke", "lightweight", only=["ballistic"], run_dir=run_dir)
    # Replace one resolved attempt with two infrastructure failures.
    first = sorted((run_dir / "attempts").glob("*.json"))[0]
    r = EpisodeResult.model_validate_json(first.read_text())
    first.unlink()
    for a in (1, 2):
        bad = r.model_copy(
            update={
                "attempt": a,
                "outcome": Outcome.INFRA_ERROR,
                "reason": OutcomeReason.INFRASTRUCTURE,
                "infra_error_code": "x",
            }
        )
        (run_dir / "attempts" / first.name.replace("__a1", f"__a{a}")).write_text(
            bad.model_dump_json()
        )
    rep = build_report(run_dir)
    assert rep["coverage"]["ballistic"]["fraction"] == pytest.approx(0.8)
    assert not rep["complete"]
    assert np.isclose(rep["catch_rate"]["ballistic"]["all"]["n"], 4)


def test_watch_case_selection():
    from ballcatch.eval.watch import CONTROLLER_CHOICES, pick_cases

    assert [s.scenario_id for s in pick_cases("final", ["final-p0025-delay"], None, None)] == [
        "final-p0025-delay"
    ]
    drag = pick_cases("dev", None, "shifted_drag", 3)
    assert len(drag) == 3 and all(s.condition == "shifted_drag" for s in drag)
    with pytest.raises(SystemExit, match="unknown case"):
        pick_cases("final", ["nope"], None, None)
    assert "ppo-forecast-s19" in CONTROLLER_CHOICES and "ballistic" in CONTROLLER_CHOICES


def test_px4_backend_rejects_bad_speed():
    from ballcatch.backends.px4 import PX4Backend

    with pytest.raises(ValueError):
        PX4Backend(speed=2.0)
    b = PX4Backend(gui=True, speed=0.5)
    assert b.live_view and b._watch_s == pytest.approx(40.0)
