"""Export benchmark attempts as self-contained replay JSON for the offline browser viewer.

A replay holds the scenario, court geometry, 100 Hz ball truth (regenerated from the scenario,
which is deterministic), every captured observation with capture/delivery times and dropouts
(regenerated from the serialized sensor schedule), the recorded 20 Hz aircraft truth, estimate,
commands and forecasts, and the scoring event with its bracketing truth samples.
"""

from __future__ import annotations

import json
from pathlib import Path

from ballcatch.contracts import EpisodeResult, Outcome, Scenario
from ballcatch.court.ball import BallIntegrator
from ballcatch.court.geometry import COURT, seconds_to_ticks, tick_to_time
from ballcatch.court.observations import ObservationQueue, build_sensor_schedule
from ballcatch.eval.traces import read_trace

REPLAY_VERSION = 1


def _r(x, nd=4):
    return None if x is None else [round(float(v), nd) for v in x]


def build_replay(run_dir: Path, result: EpisodeResult, scenario: Scenario) -> dict:
    trace = read_trace(run_dir / result.trace_path)
    end_t = result.event_time if result.event_time is not None else scenario.max_duration

    ball = BallIntegrator(scenario.launch_position, scenario.launch_velocity, scenario.drag_k)
    queue = ObservationQueue(
        build_sensor_schedule(
            scenario.observation_profile, scenario.sensor_seed, scenario.max_duration
        )
    )
    truth = [[0.0, *_r(ball.position)]]
    queue.on_tick(0, ball.position)
    for tick in range(1, seconds_to_ticks(end_t) + 2):
        ball.step()
        truth.append([round(tick_to_time(tick), 3), *_r(ball.position)])
        queue.on_tick(tick, ball.position)
    # Every capture, including dropped ones (available=False), shown at their delivery time.
    observations = [
        {
            "seq": o.seq,
            "capture": round(o.capture_time, 3),
            "delivery": round(o.delivery_time, 3),
            "position": _r(o.position),
            "available": o.available,
        }
        for o in queue.captured
    ]

    frames = [
        {
            "t": round(row["time"], 3),
            "aircraft": _r(row["aircraft_position"]),
            "estimate": _r(row["aircraft_estimate"]),
            "command": _r(row["limited_command"], 3),
            "desired": _r(row["desired_command"], 3),
            "prediction": _r(row.get("prediction")),
            "forecast": _r(row.get("forecast")),
            "decision": bool(row["decision"]),
        }
        for row in trace
    ]
    return {
        "replay_version": REPLAY_VERSION,
        "title": f"{result.controller_id} · {scenario.scenario_id}",
        "controller": result.controller_id,
        "backend": result.backend,
        "checkpoint_id": result.checkpoint_id,
        "scenario": scenario.model_dump(mode="json"),
        "court": {
            "east": [COURT.east_min, COURT.east_max],
            "north": [COURT.north_min, COURT.north_max],
            "net_radius": COURT.net_radius,
            "net_offset": COURT.net_offset,
            "hold_altitude": COURT.hold_altitude,
            "spawn": [COURT.spawn_east, COURT.spawn_north],
        },
        "ball_truth": truth,
        "observations": observations,
        "frames": frames,
        "event": {
            "outcome": result.outcome.value,
            "reason": result.reason.value,
            "time": result.event_time,
            "horizontal_error": result.horizontal_error,
            "crossing_fraction": result.crossing_fraction,
            "before": None
            if result.event_before is None
            else result.event_before.model_dump(mode="json"),
            "after": None
            if result.event_after is None
            else result.event_after.model_dump(mode="json"),
        },
    }


def select_examples(results: list[EpisodeResult], prefer: str = "ppo-forecast-s3") -> tuple:
    """One catch and one crossing miss (nearest miss), preferring ``prefer``'s attempts."""
    ok = [r for r in results if r.trace_path and r.outcome is not Outcome.INFRA_ERROR]
    pool = [r for r in ok if r.controller_id == prefer] or ok
    catches = [r for r in pool if r.outcome is Outcome.CATCH]
    misses = [r for r in pool if r.outcome is Outcome.MISS and r.horizontal_error is not None]
    misses = misses or [r for r in pool if r.outcome is Outcome.MISS]
    catch = min(catches, key=lambda r: r.horizontal_error or 0.0) if catches else None
    miss = min(misses, key=lambda r: r.horizontal_error or 9e9) if misses else None
    return catch, miss


def export_replays(
    run_dir: Path,
    out_dir: Path,
    results: list[EpisodeResult] | None = None,
    prefer: str = "ppo-forecast-s3",
) -> list[Path]:
    from ballcatch.eval.benchmark import load_attempts

    suite = {
        s["scenario_id"]: Scenario.model_validate(s)
        for s in json.loads((run_dir / "suite.json").read_text())
    }
    results = load_attempts(run_dir) if results is None else results
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for tag, r in zip(("catch", "miss"), select_examples(results, prefer), strict=True):
        if r is None:
            print(f"[replay] no {tag} example available")
            continue
        replay = build_replay(run_dir, r, suite[r.scenario_id])
        path = out_dir / f"{tag}-{r.controller_id}-{r.scenario_id}.json"
        path.write_text(json.dumps(replay, separators=(",", ":")) + "\n")
        written.append(path)
    write_replay_index(out_dir)
    return written


def write_replay_index(out_dir: Path) -> Path:
    """``replays.js`` lets the viewer load bundled replays from file:// without a server."""
    replays = [json.loads(p.read_text()) for p in sorted(out_dir.glob("*.json"))]
    path = out_dir / "replays.js"
    path.write_text(
        "window.BALLCATCH_REPLAYS = " + json.dumps(replays, separators=(",", ":")) + ";\n"
    )
    return path
