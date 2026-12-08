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


def run_benchmark(args) -> int:
    from ballcatch.eval.benchmark import benchmark
    from ballcatch.eval.replay import export_replays
    from ballcatch.eval.report import write_report

    run_dir = args.run_dir or args.out / f"benchmark-{args.suite}-{args.backend}"
    status = 0
    if not args.report_only:
        status = benchmark(
            args.suite,
            args.backend,
            args.out,
            args.checkpoints,
            args.min_free_gb,
            args.limit,
            args.only,
            run_dir,
        )
        if status:
            return status
    rep = write_report(run_dir)
    for path in export_replays(run_dir, run_dir / "replays"):
        print(f"[replay] wrote {path}")
        if args.replays is not None:
            args.replays.mkdir(parents=True, exist_ok=True)
            (args.replays / path.name).write_text(path.read_text())
    if args.replays is not None:
        from ballcatch.eval.replay import write_replay_index

        write_replay_index(args.replays)
    print((run_dir / "report.md").read_text())
    if not rep["complete"]:
        print("[benchmark] INCOMPLETE: coverage below 98% for at least one controller")
        return 4
    return 0


def train_ppo(variant, seeds, rollouts, out, sequential) -> int:
    import subprocess
    import sys

    if len(seeds) == 1 or sequential:
        from ballcatch.training.ppo import PPOConfig, train

        config = PPOConfig() if rollouts is None else PPOConfig(rollouts=rollouts)
        for seed in seeds:
            s = train(variant, seed, config, out)
            print(
                f"[train-ppo] {variant} seed {seed}: {s.steps} steps, {s.episodes} episodes, "
                f"catch rate (last 5000) {s.catch_rate_last_5000:.3f}, {s.wall_s / 60:.1f} min"
            )
        return 0

    # One process per seed; each runs its own 8 vectorized environments.
    procs = []
    for seed in seeds:
        log = out / f"ppo-{variant}" / f"seed{seed}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            sys.executable,
            "-m",
            "ballcatch.cli",
            "train-ppo",
            "--variant",
            variant,
            "--seeds",
            str(seed),
            "--out",
            str(out),
        ]
        if rollouts is not None:
            cmd += ["--rollouts", str(rollouts)]
        procs.append(
            (seed, log, subprocess.Popen(cmd, stdout=log.open("w"), stderr=subprocess.STDOUT))
        )
        print(f"[train-ppo] seed {seed} started; log {log}")
    status = 0
    for seed, log, proc in procs:
        rc = proc.wait()
        tail = log.read_text().strip().splitlines()[-1:] if log.exists() else []
        print(f"[train-ppo] seed {seed} exit {rc}: {tail[0] if tail else ''}")
        status |= rc
    return status


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ballcatch")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("world-smoke", help="Emit seeded smoke fixtures and score them")
    p.add_argument("--out", type=Path, default=DEFAULT_SMOKE_DIR)
    p.add_argument("--seed", type=int, default=SMOKE_SEED)

    p = sub.add_parser("evaluate", help="Run a controller over a scenario suite")
    p.add_argument("--suite", choices=["smoke", "dev", "final"], default="smoke")
    p.add_argument("--backend", choices=["lightweight", "px4"], default="lightweight")
    p.add_argument("--controller", choices=["ballistic", "stationary", "ppo"], default="ballistic")
    p.add_argument("--checkpoint", type=Path, default=None, help="PPO checkpoint directory")
    p.add_argument("--out", type=Path, default=Path("runs"))
    p.add_argument("--limit", type=int, default=None, help="only the first N scenarios")

    p = sub.add_parser("calibrate", help="Fit the lightweight plant to PX4 SITL maneuvers")
    p.add_argument("--from-data", type=Path, default=None, help="refit saved maneuvers")
    p.add_argument("--out", type=Path, default=Path("configs/plant"))

    p = sub.add_parser("train-ppo", help="Train PPO on the lightweight plant")
    p.add_argument("--variant", choices=["plain", "forecast"], required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=[3, 7, 19])
    p.add_argument("--rollouts", type=int, default=None, help="override (smoke runs only)")
    p.add_argument("--out", type=Path, default=Path("checkpoints"))
    p.add_argument("--sequential", action="store_true", help="train seeds one at a time")

    p = sub.add_parser("benchmark", help="All controllers over a frozen suite, paired report")
    p.add_argument("--suite", choices=["smoke", "dev", "final"], required=True)
    p.add_argument("--backend", choices=["px4", "lightweight"], default="px4")
    p.add_argument("--out", type=Path, default=Path("runs"))
    p.add_argument("--run-dir", type=Path, default=None, help="override the run directory")
    p.add_argument("--checkpoints", type=Path, default=Path("checkpoints"))
    p.add_argument("--min-free-gb", type=float, default=2.0)
    p.add_argument("--limit", type=int, default=None, help="first N cases (debugging only)")
    p.add_argument("--only", nargs="+", default=None, help="controller labels or variants")
    p.add_argument("--report-only", action="store_true")
    p.add_argument("--replays", type=Path, default=None, help="also copy replays here")

    p = sub.add_parser("watch", help="Fly chosen episodes in PX4 SITL with the Gazebo window open")
    p.add_argument("--suite", choices=["smoke", "dev", "final"], default="smoke")
    p.add_argument(
        "--controller",
        default="ballistic",
        help="ballistic, ppo-plain-s3/s7/s19 or ppo-forecast-s3/s7/s19",
    )
    p.add_argument("--cases", nargs="+", default=None, help="scenario ids, e.g. final-p0025-delay")
    p.add_argument(
        "--condition",
        default=None,
        choices=["clean", "delay", "dropout", "shifted_drag", "combined"],
    )
    p.add_argument("--limit", type=int, default=None, help="first N selected cases")
    p.add_argument("--speed", type=float, default=1.0, help="real-time factor, 0.05-1.0")
    p.add_argument("--pause", type=float, default=2.0, help="seconds between episodes")
    p.add_argument("--loop", action="store_true", help="repeat until Ctrl-C")
    p.add_argument("--headless", action="store_true", help="no Gazebo window")

    p = sub.add_parser("export-replays", help="Export example replays from a benchmark run")
    p.add_argument("run_dir", type=Path)
    p.add_argument("--to", type=Path, default=Path("viewer/replays"))
    p.add_argument("--prefer", default="ppo-forecast-s3")

    p = sub.add_parser("train-forecast", help="Train the residual ball-motion forecast")
    p.add_argument("--out", type=Path, default=Path("checkpoints/forecast"))

    args = parser.parse_args(argv)
    if args.command == "watch":
        from ballcatch.eval.watch import watch

        return watch(
            args.suite,
            args.controller,
            args.cases,
            args.condition,
            args.limit,
            args.speed,
            args.pause,
            gui=not args.headless,
            loop=args.loop,
        )
    if args.command == "benchmark":
        return run_benchmark(args)
    if args.command == "export-replays":
        from ballcatch.eval.replay import export_replays

        for path in export_replays(args.run_dir, args.to, prefer=args.prefer):
            print(f"[replay] wrote {path}")
        return 0
    if args.command == "train-forecast":
        from ballcatch.training.forecast import train_forecast

        manifest = train_forecast(args.out)
        print(json.dumps({k: manifest[k] for k in ("checkpoint_id", "metrics")}, indent=2))
        return 0
    if args.command == "train-ppo":
        return train_ppo(args.variant, args.seeds, args.rollouts, args.out, args.sequential)
    if args.command == "calibrate":
        return calibrate(args.out, args.from_data)
    if args.command == "world-smoke":
        return world_smoke(args.out, args.seed)
    if args.command == "evaluate":
        from ballcatch.eval.evaluate import evaluate

        evaluate(
            args.suite,
            args.backend,
            args.controller,
            args.out,
            args.limit,
            checkpoint=args.checkpoint,
        )
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
