"""``ballcatch evaluate``: run a controller over a suite on a backend and write runs/<run-id>/."""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
from collections import Counter
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

from ballcatch.contracts import Outcome, Scenario
from ballcatch.controllers.ballistic import CONTROLLERS
from ballcatch.court.scenarios import generate_benchmark_suite
from ballcatch.court.smoke import build_smoke_suite
from ballcatch.eval.runner import run_episode
from ballcatch.eval.traces import write_trace

SUITES = {
    "smoke": lambda: build_smoke_suite(),
    "dev": lambda: generate_benchmark_suite(4001, 20, "dev"),
    "final": lambda: generate_benchmark_suite(5001, 50, "final"),
}


def make_backend(name: str, **kwargs):
    if name == "lightweight":
        from ballcatch.backends.lightweight import LightweightBackend

        return LightweightBackend()
    if name == "px4":
        from ballcatch.backends.px4 import PX4Backend

        return PX4Backend(**kwargs)
    raise ValueError(f"unknown backend {name!r}")


def _git_sha() -> str | None:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def suite_hash(suite: list[Scenario]) -> str:
    blob = json.dumps([s.model_dump(mode="json") for s in suite], sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def evaluate(
    suite_name: str,
    backend_name: str,
    controller_name: str,
    out_root: Path = Path("runs"),
    limit: int | None = None,
    full_rate_traces: bool | None = None,
    checkpoint: Path | None = None,
) -> tuple[Path, list]:
    suite = SUITES[suite_name]()
    if limit is not None:
        suite = suite[:limit]
    full_rate = suite_name == "smoke" if full_rate_traces is None else full_rate_traces

    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    run_dir = out_root / f"{stamp}-{suite_name}-{backend_name}-{controller_name}"
    run_dir.mkdir(parents=True)
    config = {
        "suite": suite_name,
        "suite_hash": suite_hash(suite),
        "backend": backend_name,
        "controller": controller_name,
        "n_scenarios": len(suite),
        "full_rate_traces": full_rate,
        "git_sha": _git_sha(),
        "python": platform.python_version(),
        "ballcatch": version("ballcatch"),
        "started_at": stamp,
    }
    (run_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    (run_dir / "suite.json").write_text(
        json.dumps([s.model_dump(mode="json") for s in suite], indent=2) + "\n"
    )

    if controller_name == "ppo":
        from ballcatch.controllers.ppo import PPOController

        if checkpoint is None:
            raise ValueError("--checkpoint is required for the ppo controller")
        controller = PPOController(checkpoint)
        config["checkpoint"] = {"path": str(checkpoint), "id": controller.checkpoint_id}
        (run_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    else:
        controller = CONTROLLERS[controller_name]()
    checkpoint_id = getattr(controller, "checkpoint_id", None)
    backend_kwargs = {"log_dir": run_dir / "sitl" / "instance-1"} if backend_name == "px4" else {}
    backend = make_backend(backend_name, **backend_kwargs)
    instances = 1
    results = []  # every attempt, including failed ones
    final = []  # one resolved (or unresolved) result per scenario
    try:
        with (run_dir / "results.jsonl").open("a") as results_file:
            for i, scenario in enumerate(suite):
                for attempt in (1, 2):
                    record = run_episode(
                        scenario, backend, controller, checkpoint_id=checkpoint_id, attempt=attempt
                    )
                    result = record.result
                    if record.trace:
                        name = f"{scenario.scenario_id}.a{attempt}.parquet"
                        path = run_dir / "traces" / name
                        write_trace(record.trace, path, decision_rate_only=not full_rate)
                        result = result.model_copy(
                            update={"trace_path": str(path.relative_to(run_dir))}
                        )
                    results_file.write(result.model_dump_json() + "\n")
                    results_file.flush()
                    results.append(result)
                    err = (
                        "-" if result.horizontal_error is None else f"{result.horizontal_error:.3f}"
                    )
                    extra = f" [{result.infra_error_code}]" if result.infra_error_code else ""
                    print(
                        f"[{i + 1:>3}/{len(suite)}] a{attempt} {scenario.scenario_id:38} "
                        f"{result.outcome.value:21} {result.reason.value:20} err={err}{extra}"
                    )
                    if result.outcome is not Outcome.INFRA_ERROR:
                        break
                    # Retry the same scenario once in a fresh instance.
                    backend.close()
                    instances += 1
                    if backend_name == "px4":
                        backend_kwargs = {"log_dir": run_dir / "sitl" / f"instance-{instances}"}
                    backend = make_backend(backend_name, **backend_kwargs)
                final.append(result)
    finally:
        backend.close()
        report = getattr(backend, "startup_report", None)
        if report:
            (run_dir / "startup_report.json").write_text(json.dumps(report, indent=2) + "\n")

    counts = Counter(r.outcome for r in final)
    valid = counts[Outcome.CATCH] + counts[Outcome.MISS]
    rate = counts[Outcome.CATCH] / valid if valid else float("nan")
    print(
        f"\ncatch rate {counts[Outcome.CATCH]}/{valid} = {rate:.1%}; "
        f"unresolved infrastructure errors {counts[Outcome.INFRA_ERROR]} "
        f"({len(results) - len(final)} retried); instances {instances}; run dir {run_dir}"
    )
    return run_dir, final
