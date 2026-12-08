"""``ballcatch benchmark``: every controller over one frozen suite, resumable and atomic.

Run directory ``runs/benchmark-<suite>-<backend>/``:

* ``manifest.json``  suite hash, backend, controllers with checkpoint ids, plant and forecast
  hashes. A resume must match it exactly; each session is appended to ``sessions.jsonl``.
* ``suite.json``     the serialized scenarios.
* ``attempts/<key>.json``  one file per finished evaluation attempt, written atomically. The key
  holds scenario, backend, controller, checkpoint hash and attempt number, so a resume can never
  duplicate a row.
* ``incomplete/``    markers of attempts that started but never finished (a crash or kill). They
  are kept apart from scored outcomes; the attempt is rerun on resume.
* ``traces/<key>.parquet``  20 Hz decision-rate traces (Zstandard Parquet).
* ``results.jsonl``  rebuilt from ``attempts/`` after every session: every attempt, sorted.

Ballistic runs once per case, each PPO variant once per model seed and case. An infrastructure
error is retried once in a fresh backend instance. Before each attempt the harness checks free
disk space and exits cleanly (status 3) below ``min_free_gb``.
"""

from __future__ import annotations

import json
import os
import platform
import shutil
import sys
from dataclasses import dataclass
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

from ballcatch.contracts import EpisodeResult, Outcome, Scenario
from ballcatch.eval.evaluate import SUITES, _git_sha, make_backend, suite_hash
from ballcatch.eval.runner import run_episode
from ballcatch.eval.traces import write_trace

PPO_SEEDS = (3, 7, 19)
LOW_SPACE_EXIT = 3


@dataclass(frozen=True)
class ControllerSpec:
    label: str  # e.g. "ballistic", "ppo-plain-s3"
    variant: str  # "ballistic", "ppo-plain", "ppo-forecast"
    seed: int | None
    checkpoint: Path | None


def controller_specs(checkpoints: Path = Path("checkpoints")) -> list[ControllerSpec]:
    specs = [ControllerSpec("ballistic", "ballistic", None, None)]
    for variant in ("plain", "forecast"):
        for seed in PPO_SEEDS:
            specs.append(
                ControllerSpec(
                    f"ppo-{variant}-s{seed}",
                    f"ppo-{variant}",
                    seed,
                    checkpoints / f"ppo-{variant}" / f"seed{seed}",
                )
            )
    return specs


def load_controller(spec: ControllerSpec, forecaster=None):
    if spec.checkpoint is None:
        from ballcatch.controllers.ballistic import BallisticController

        return BallisticController()
    from ballcatch.controllers.ppo import PPOController

    return PPOController(spec.checkpoint, forecaster=forecaster)


def attempt_key(scenario_id: str, backend: str, label: str, ckpt: str | None, attempt: int) -> str:
    return f"{scenario_id}__{backend}__{label}__{ckpt or 'none'}__a{attempt}"


def free_gb(path: Path) -> float:
    return shutil.disk_usage(path).free / 1e9


def _write_atomic(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def _manifest(suite_name, suite, backend, specs, controllers) -> dict:
    from ballcatch.backends.lightweight import PLANT_FIT_PATH

    plant = json.loads(PLANT_FIT_PATH.read_text()) if PLANT_FIT_PATH.exists() else {}
    forecast_id = None
    if any(s.variant == "ppo-forecast" for s in specs):
        from ballcatch.training.forecast import forecaster_manifest

        forecast_id = forecaster_manifest()["checkpoint_id"]
    return {
        "suite": suite_name,
        "suite_hash": suite_hash(suite),
        "n_cases": len(suite),
        "backend": backend,
        "controllers": [
            {
                "label": s.label,
                "variant": s.variant,
                "seed": s.seed,
                "checkpoint_id": getattr(controllers[s.label], "checkpoint_id", None),
            }
            for s in specs
        ],
        "plant_fit_sha256": plant.get("fit_sha256"),
        "forecast_checkpoint_id": forecast_id,
        "bootstrap": {"seed": 6001, "resamples": 2000, "group": "pitch_id"},
    }


def load_attempts(run_dir: Path) -> list[EpisodeResult]:
    out = []
    for p in sorted((run_dir / "attempts").glob("*.json")):
        out.append(EpisodeResult.model_validate_json(p.read_text()))
    return out


def rebuild_results(run_dir: Path) -> int:
    rows = [r.model_dump_json() for r in load_attempts(run_dir)]
    _write_atomic(run_dir / "results.jsonl", "".join(row + "\n" for row in rows))
    return len(rows)


def benchmark(
    suite_name: str,
    backend_name: str = "px4",
    out_root: Path = Path("runs"),
    checkpoints: Path = Path("checkpoints"),
    min_free_gb: float = 2.0,
    limit: int | None = None,
    only: list[str] | None = None,
    run_dir: Path | None = None,
    free_space=free_gb,
) -> int:
    suite: list[Scenario] = SUITES[suite_name]()
    if limit is not None:
        suite = suite[:limit]
    specs = controller_specs(checkpoints)
    if only:
        specs = [s for s in specs if s.label in only or s.variant in only]

    from ballcatch.training.forecast import load_forecaster

    shared_forecaster = None
    controllers = {}
    for spec in specs:
        if spec.variant == "ppo-forecast" and shared_forecaster is None:
            shared_forecaster = load_forecaster()
        controllers[spec.label] = load_controller(
            spec, shared_forecaster if spec.variant == "ppo-forecast" else None
        )
    run_dir = run_dir or out_root / f"benchmark-{suite_name}-{backend_name}"
    manifest = _manifest(suite_name, suite, backend_name, specs, controllers)
    if (run_dir / "manifest.json").exists():
        existing = json.loads((run_dir / "manifest.json").read_text())
        if existing != manifest:
            diff = sorted(k for k in manifest if existing.get(k) != manifest[k])
            raise SystemExit(f"[benchmark] {run_dir} manifest mismatch on {diff}; refusing resume")
        print(f"[benchmark] resuming {run_dir}")
    else:
        run_dir.mkdir(parents=True, exist_ok=True)
        _write_atomic(run_dir / "manifest.json", json.dumps(manifest, indent=2) + "\n")
        _write_atomic(
            run_dir / "suite.json",
            json.dumps([s.model_dump(mode="json") for s in suite], indent=2) + "\n",
        )
    for sub in ("attempts", "incomplete", "traces", "sitl"):
        (run_dir / sub).mkdir(exist_ok=True)

    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    with (run_dir / "sessions.jsonl").open("a") as f:
        f.write(
            json.dumps(
                {
                    "started_at": stamp,
                    "git_sha": _git_sha(),
                    "python": platform.python_version(),
                    "ballcatch": version("ballcatch"),
                    "argv": sys.argv[1:],
                }
            )
            + "\n"
        )

    instance = 0

    def new_backend():
        nonlocal instance
        instance += 1
        kwargs = {}
        if backend_name == "px4":
            kwargs = {"log_dir": run_dir / "sitl" / f"{stamp}-instance-{instance}"}
        return make_backend(backend_name, **kwargs)

    done = {p.stem for p in (run_dir / "attempts").glob("*.json")}
    backend = None
    status = 0
    ran = 0

    def run_attempt(scenario, spec, controller, ckpt, attempt, key) -> EpisodeResult:
        marker = run_dir / "incomplete" / f"{key}.json"
        if marker.exists():  # left by a crash or kill: keep it apart from scored outcomes
            marker.rename(marker.with_name(f"{key}.interrupted-{stamp}.json"))
        _write_atomic(marker, json.dumps({"key": key, "started_at": stamp}) + "\n")
        record = run_episode(scenario, backend, controller, checkpoint_id=ckpt, attempt=attempt)
        result = record.result.model_copy(update={"controller_id": spec.label})
        if record.trace:
            path = run_dir / "traces" / f"{key}.parquet"
            write_trace(record.trace, path, decision_rate_only=True)
            result = result.model_copy(update={"trace_path": str(path.relative_to(run_dir))})
        _write_atomic(run_dir / "attempts" / f"{key}.json", result.model_dump_json())
        marker.unlink()
        done.add(key)
        return result

    try:
        for i, scenario in enumerate(suite):
            for spec in specs:
                controller = controllers[spec.label]
                ckpt = getattr(controller, "checkpoint_id", None)
                keys = [
                    attempt_key(scenario.scenario_id, backend_name, spec.label, ckpt, a)
                    for a in (1, 2)
                ]
                prior = [
                    EpisodeResult.model_validate_json(
                        (run_dir / "attempts" / f"{k}.json").read_text()
                    )
                    for k in keys
                    if k in done
                ]
                while not any(r.outcome is not Outcome.INFRA_ERROR for r in prior) and len(
                    prior
                ) < len(keys):
                    attempt = len(prior) + 1
                    if free_space(run_dir) < min_free_gb:
                        print(
                            f"[benchmark] free space below {min_free_gb} GB; stopping cleanly. "
                            "Rerun the same command to resume.",
                            flush=True,
                        )
                        status = LOW_SPACE_EXIT
                        return status
                    if prior and backend is not None:
                        backend.close()  # a retry always runs in a fresh instance
                        backend = None
                    if backend is None:
                        backend = new_backend()
                    result = run_attempt(
                        scenario, spec, controller, ckpt, attempt, keys[attempt - 1]
                    )
                    prior.append(result)
                    ran += 1
                    err = (
                        "-" if result.horizontal_error is None else f"{result.horizontal_error:.3f}"
                    )
                    extra = f" [{result.infra_error_code}]" if result.infra_error_code else ""
                    print(
                        f"[{i + 1:>3}/{len(suite)}] {spec.label:18} a{attempt} "
                        f"{scenario.scenario_id:24} {result.outcome.value:21} "
                        f"{result.reason.value:20} err={err}{extra}",
                        flush=True,
                    )
                    if result.outcome is Outcome.INFRA_ERROR:
                        backend.close()
                        backend = None
    finally:
        if backend is not None:
            backend.close()
        n = rebuild_results(run_dir)
        print(f"[benchmark] {ran} attempts this session; {n} attempt rows in {run_dir}")
    return status
