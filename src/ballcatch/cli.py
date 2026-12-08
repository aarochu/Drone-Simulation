"""Command-line entry point: ``uv run ballcatch <command>``."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ballcatch.contracts import EpisodeResult
from ballcatch.court.smoke import (
    SMOKE_SEED,
    build_smoke_suite,
    expected_outcomes,
    is_reachable,
    run_smoke_suite,
)

DEFAULT_SMOKE_DIR = Path("fixtures/smoke")


def _write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n")
    tmp.replace(path)


def world_smoke(out_dir: Path, seed: int) -> int:
    suite = build_smoke_suite(seed)
    episodes = run_smoke_suite(suite)
    expected = expected_outcomes()

    results, failures = [], 0
    print(f"{'scenario':38} {'outcome':8} {'reason':22} {'t[s]':>6} {'err[m]':>7} reach  ok")
    for ep in episodes:
        ev, sid = ep.event, ep.scenario.scenario_id
        result = EpisodeResult(
            scenario_id=sid,
            controller_id="stationary",
            backend="world",
            outcome=ev.outcome,
            reason=ev.reason,
            event_time=round(ev.time, 9),
            horizontal_error=None if ev.horizontal_error is None else round(ev.horizontal_error, 9),
        )
        ok = (ev.outcome, ev.reason) == expected[sid]
        failures += not ok
        reach = is_reachable(ep.scenario.launch_velocity)
        err = "-" if ev.horizontal_error is None else f"{ev.horizontal_error:.3f}"
        print(
            f"{sid:38} {ev.outcome.value:8} {ev.reason.value:22} {ev.time:6.3f} {err:>7} "
            f"{'yes' if reach else 'no':5}  {'✓' if ok else '✗ expected ' + str(expected[sid])}"
        )
        results.append(
            {
                **result.model_dump(mode="json"),
                "reachable": reach,
                "observations_delivered": len(ep.delivered),
            }
        )

    _write_json(
        out_dir / "smoke_suite.json",
        {"manifest_seed": seed, "scenarios": [s.model_dump(mode="json") for s in suite]},
    )
    _write_json(out_dir / "world_smoke_results.json", {"manifest_seed": seed, "results": results})
    print(f"\nwrote {out_dir}/smoke_suite.json and world_smoke_results.json")
    if failures:
        print(f"{failures} fixture(s) did not match their expected outcome")
        return 1
    return 0


def calibrate(out_dir: Path, from_data: Path | None) -> int:
    from datetime import UTC, datetime

    from ballcatch.backends.calibration import (
        fit_plant,
        fly_calibration,
        load_maneuvers,
        save_maneuvers,
    )

    data_path = out_dir / "calibration_data.json.gz"
    if from_data is not None:
        maneuvers = load_maneuvers(from_data)
    else:
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        maneuvers = fly_calibration(Path("runs") / f"calibrate-{stamp}")
        save_maneuvers(maneuvers, data_path)
    fit = fit_plant(maneuvers)
    fit["data_path"] = str(data_path)
    _write_json(out_dir / "plant_fit.json", fit)
    print(json.dumps(fit, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ballcatch")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("world-smoke", help="Emit seeded smoke fixtures and score them")
    p.add_argument("--out", type=Path, default=DEFAULT_SMOKE_DIR)
    p.add_argument("--seed", type=int, default=SMOKE_SEED)

    p = sub.add_parser("evaluate", help="Run a controller over a scenario suite")
    p.add_argument("--suite", choices=["smoke", "dev", "final"], default="smoke")
    p.add_argument("--backend", choices=["lightweight", "px4"], default="lightweight")
    p.add_argument("--controller", choices=["ballistic", "stationary"], default="ballistic")
    p.add_argument("--out", type=Path, default=Path("runs"))
    p.add_argument("--limit", type=int, default=None, help="only the first N scenarios")

    p = sub.add_parser("calibrate", help="Fit the lightweight plant to PX4 SITL maneuvers")
    p.add_argument("--from-data", type=Path, default=None, help="refit saved maneuvers")
    p.add_argument("--out", type=Path, default=Path("configs/plant"))

    args = parser.parse_args(argv)
    if args.command == "calibrate":
        return calibrate(args.out, args.from_data)
    if args.command == "world-smoke":
        return world_smoke(args.out, args.seed)
    if args.command == "evaluate":
        from ballcatch.eval.evaluate import evaluate

        evaluate(args.suite, args.backend, args.controller, args.out, args.limit)
        return 0
    return 2
