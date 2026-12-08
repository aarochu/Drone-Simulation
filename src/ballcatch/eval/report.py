# ruff: noqa: E501  (markdown table literals)
"""Paired benchmark report from a benchmark run directory (``report.json`` + ``report.md``).

* Coverage: resolved cases per controller and seed over the declared suite (>= 98% required).
* Catch rate per condition, per seed and the PPO seed mean.
* Paired catch-rate differences with 95% percentile bootstrap intervals. Cases are grouped by
  underlying pitch ID; each resample draws pitch groups with replacement and keeps every profile
  of a selected pitch (2,000 resamples, seed 6001). PPO comparisons pair models by seed and
  average the seed-paired case differences, so intervals express scenario uncertainty
  conditional on the evaluated model seeds. Only cases resolved for every compared model count.
* Horizontal crossing error conditional on a crossing, commanded and actual travel, inference
  p50/p95 and deadline misses (pooled over decisions from traces), infrastructure failures.
* Learned vs ballistic forecast displacement RMSE on the same input windows and labeled horizons
  of the suite's pitches.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from ballcatch.contracts import EpisodeResult, Outcome, Scenario
from ballcatch.eval.benchmark import PPO_SEEDS, load_attempts
from ballcatch.eval.traces import read_trace

COVERAGE_REQUIRED = 0.98
BOOTSTRAP_SEED = 6001
BOOTSTRAP_RESAMPLES = 2000
DEADLINE_MS = 50.0
COMPARISONS = (
    ("ppo-forecast", "ppo-plain"),
    ("ppo-plain", "ballistic"),
    ("ppo-forecast", "ballistic"),
)


def _resolved(attempts: list[EpisodeResult]) -> dict[tuple[str, str], EpisodeResult]:
    out = {}
    for r in sorted(attempts, key=lambda r: r.attempt):
        if r.outcome is not Outcome.INFRA_ERROR:
            out[(r.controller_id, r.scenario_id)] = r
    return out


def _labels(variant: str) -> list[str]:
    return ["ballistic"] if variant == "ballistic" else [f"{variant}-s{s}" for s in PPO_SEEDS]


def _case_diffs(resolved, a: str, b: str, cases: list[Scenario]) -> dict[str, float]:
    """Per-case paired difference (A catch - B catch), averaged over seed pairs."""
    la, lb = _labels(a), _labels(b)
    if len(lb) == 1:
        pairs = [(x, lb[0]) for x in la]
    else:
        pairs = list(zip(la, lb, strict=True))  # pair PPO models by seed
    out = {}
    for s in cases:
        rows = [
            (resolved.get((x, s.scenario_id)), resolved.get((y, s.scenario_id))) for x, y in pairs
        ]
        if all(p is not None and q is not None for p, q in rows):
            out[s.scenario_id] = float(
                np.mean(
                    [(p.outcome is Outcome.CATCH) - (q.outcome is Outcome.CATCH) for p, q in rows]
                )
            )
    return out


def _bootstrap(diffs: dict[str, float], cases: list[Scenario], rng_seed: int) -> dict:
    groups: dict[str, list[float]] = defaultdict(list)
    for s in cases:
        if s.scenario_id in diffs:
            groups[s.pitch_id].append(diffs[s.scenario_id])
    if not groups:
        return {"n_cases": 0, "n_pitches": 0, "diff": None, "ci95": None}
    pitch_ids = sorted(groups)
    sums = np.array([sum(groups[p]) for p in pitch_ids])
    counts = np.array([len(groups[p]) for p in pitch_ids])
    rng = np.random.default_rng(rng_seed)
    idx = rng.integers(0, len(pitch_ids), size=(BOOTSTRAP_RESAMPLES, len(pitch_ids)))
    stats = sums[idx].sum(axis=1) / counts[idx].sum(axis=1)
    return {
        "n_cases": int(counts.sum()),
        "n_pitches": len(pitch_ids),
        "diff": float(sums.sum() / counts.sum()),
        "ci95": [float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))],
    }


def _rate(rows: list[EpisodeResult]) -> dict:
    n = len(rows)
    k = sum(r.outcome is Outcome.CATCH for r in rows)
    return {"catches": k, "n": n, "rate": k / n if n else None}


def _forecast_eval(suite: list[Scenario], run_dir: Path) -> dict | None:
    from ballcatch.training.forecast import FORECAST_DIR, Forecaster, episode_windows, horizon_rmse

    path = FORECAST_DIR / "forecast.npz"
    if not path.exists():
        return None
    model = Forecaster(path)
    by_condition: dict[str, dict[str, list]] = defaultdict(lambda: defaultdict(list))
    for s in suite:
        xs, ys, masks, _, valid = episode_windows(s)
        if not xs:
            continue
        for cond in (s.condition, "all"):
            by_condition[cond]["x"] += xs
            by_condition[cond]["y"] += ys
            by_condition[cond]["mask"] += masks
            by_condition[cond]["valid"] += valid
    out = {}
    for cond, d in by_condition.items():
        x, y = np.asarray(d["x"]), np.asarray(d["y"])
        mask, valid = np.asarray(d["mask"]), np.asarray(d["valid"])
        learned = model.residual(x)
        out[cond] = {
            "n_windows": int(len(x)),
            "n_ballistic_valid": int(valid.sum()),
            "learned_rmse_m": horizon_rmse(learned[valid], y[valid], mask[valid]),
            "ballistic_rmse_m": horizon_rmse(np.zeros_like(y[valid]), y[valid], mask[valid]),
        }
    return out


def build_report(run_dir: Path) -> dict:
    manifest = json.loads((run_dir / "manifest.json").read_text())
    suite = [Scenario.model_validate(s) for s in json.loads((run_dir / "suite.json").read_text())]
    attempts = load_attempts(run_dir)
    resolved = _resolved(attempts)
    labels = [c["label"] for c in manifest["controllers"]]
    variants = sorted(
        {c["variant"] for c in manifest["controllers"]},
        key=["ballistic", "ppo-plain", "ppo-forecast"].index,
    )
    conditions = sorted(
        {s.condition for s in suite}, key=lambda c: [s.condition for s in suite].index(c)
    )
    by_id = {s.scenario_id: s for s in suite}

    coverage = {}
    for label in labels:
        n = sum((label, s.scenario_id) in resolved for s in suite)
        coverage[label] = {"resolved": n, "declared": len(suite), "fraction": n / len(suite)}
    complete = all(c["fraction"] >= COVERAGE_REQUIRED for c in coverage.values())

    catch = {}
    for label in labels:
        rows = [r for (lab, _), r in resolved.items() if lab == label]
        entry = {"all": _rate(rows)}
        for cond in conditions:
            entry[cond] = _rate([r for r in rows if by_id[r.scenario_id].condition == cond])
        catch[label] = entry
    seed_mean = {}
    for variant in variants:
        if variant == "ballistic":
            continue
        ls = [x for x in _labels(variant) if x in catch]
        seed_mean[variant] = {
            cond: float(
                np.mean([catch[x][cond]["rate"] for x in ls if catch[x][cond]["rate"] is not None])
            )
            for cond in ["all", *conditions]
        }

    paired = []
    for a, b in COMPARISONS:
        if a not in variants or b not in variants:
            continue
        diffs = _case_diffs(resolved, a, b, suite)
        entry = {"a": a, "b": b, "all": _bootstrap(diffs, suite, BOOTSTRAP_SEED)}
        for cond in conditions:
            cases = [s for s in suite if s.condition == cond]
            entry[cond] = _bootstrap(diffs, cases, BOOTSTRAP_SEED)
        per_seed = {}
        for seed in PPO_SEEDS:
            la = "ballistic" if a == "ballistic" else f"{a}-s{seed}"
            lb = "ballistic" if b == "ballistic" else f"{b}-s{seed}"
            d = {}
            for s in suite:
                p, q = resolved.get((la, s.scenario_id)), resolved.get((lb, s.scenario_id))
                if p is not None and q is not None:
                    d[s.scenario_id] = float(
                        (p.outcome is Outcome.CATCH) - (q.outcome is Outcome.CATCH)
                    )
            per_seed[str(seed)] = _bootstrap(d, suite, BOOTSTRAP_SEED)
        entry["per_seed"] = per_seed
        paired.append(entry)

    metrics = {}
    for label in labels:
        rows = [r for (lab, _), r in resolved.items() if lab == label]
        errs = [r.horizontal_error for r in rows if r.horizontal_error is not None]
        ms = []
        for r in rows:
            if r.trace_path:
                ms += [
                    t["inference_ms"]
                    for t in read_trace(run_dir / r.trace_path)
                    if t.get("inference_ms") is not None
                ]
        ms = np.asarray(ms)
        reasons: dict[str, int] = defaultdict(int)
        for r in rows:
            reasons[r.reason.value] += 1
        metrics[label] = {
            "crossings": len(errs),
            "crossing_error_mean_m": float(np.mean(errs)) if errs else None,
            "crossing_error_median_m": float(np.median(errs)) if errs else None,
            "commanded_travel_mean_m": float(np.mean([r.commanded_travel_m for r in rows]))
            if rows
            else None,
            "actual_travel_mean_m": float(np.mean([r.actual_travel_m for r in rows]))
            if rows
            else None,
            "inference_ms_p50": float(np.percentile(ms, 50)) if ms.size else None,
            "inference_ms_p95": float(np.percentile(ms, 95)) if ms.size else None,
            "decisions": int(ms.size),
            "deadline_misses": int((ms > DEADLINE_MS).sum()),
            "reasons": dict(reasons),
        }

    infra = [
        {
            "scenario_id": r.scenario_id,
            "controller": r.controller_id,
            "attempt": r.attempt,
            "code": r.infra_error_code,
            "resolved_by_retry": (r.controller_id, r.scenario_id) in resolved,
        }
        for r in attempts
        if r.outcome is Outcome.INFRA_ERROR
    ]
    incomplete = sorted(p.name for p in (run_dir / "incomplete").glob("*.json"))

    return {
        "manifest": manifest,
        "conditions": conditions,
        "coverage": coverage,
        "coverage_required": COVERAGE_REQUIRED,
        "complete": complete,
        "catch_rate": catch,
        "ppo_seed_mean_catch_rate": seed_mean,
        "paired_differences": paired,
        "metrics": metrics,
        "infrastructure_failures": infra,
        "incomplete_attempt_markers": incomplete,
        "forecast_eval": _forecast_eval(suite, run_dir),
        "attempt_rows": len(attempts),
    }


def _pct(x) -> str:
    return "–" if x is None else f"{100 * x:.1f}%"


def _ci(b) -> str:
    if b["diff"] is None:
        return "–"
    lo, hi = b["ci95"]
    return f"{100 * b['diff']:+.1f} pp [{100 * lo:+.1f}, {100 * hi:+.1f}]"


def render_markdown(rep: dict) -> str:
    m = rep["manifest"]
    conds = rep["conditions"]
    lines = [
        f"# Ball-catch benchmark: suite `{m['suite']}` on `{m['backend']}`",
        "",
        f"Suite hash `{m['suite_hash']}`, {m['n_cases']} cases. Plant fit `{(m['plant_fit_sha256'] or '')[:12]}`, "
        f"forecast checkpoint `{m.get('forecast_checkpoint_id')}`.",
        "",
    ]
    if not rep["complete"]:
        lines += [
            f"> **Incomplete benchmark:** at least one controller resolved fewer than "
            f"{100 * rep['coverage_required']:.0f}% of declared cases.",
            "",
        ]
    lines += [
        "## Catch rate by condition",
        "",
        "| Controller | All | " + " | ".join(conds) + " |",
        "|---" * (len(conds) + 2) + "|",
    ]
    for label, entry in rep["catch_rate"].items():
        lines.append(
            f"| {label} | {_pct(entry['all']['rate'])} | "
            + " | ".join(_pct(entry[c]["rate"]) for c in conds)
            + " |"
        )
    for variant, entry in rep["ppo_seed_mean_catch_rate"].items():
        lines.append(
            f"| **{variant} (seed mean)** | {_pct(entry['all'])} | "
            + " | ".join(_pct(entry[c]) for c in conds)
            + " |"
        )
    lines += [
        "",
        "## Paired catch-rate differences",
        "",
        "Percentage points, 95% bootstrap interval over pitch groups (2,000 resamples, seed 6001), "
        "conditional on the evaluated model seeds. PPO models are paired by seed.",
        "",
        "| Comparison | All | " + " | ".join(conds) + " |",
        "|---" * (len(conds) + 2) + "|",
    ]
    for e in rep["paired_differences"]:
        lines.append(
            f"| {e['a']} − {e['b']} | {_ci(e['all'])} | "
            + " | ".join(_ci(e[c]) for c in conds)
            + " |"
        )
    lines += [
        "",
        "Per seed (all conditions):",
        "",
        "| Comparison | " + " | ".join(f"seed {s}" for s in PPO_SEEDS) + " |",
        "|---" * (len(PPO_SEEDS) + 1) + "|",
    ]
    for e in rep["paired_differences"]:
        lines.append(
            f"| {e['a']} − {e['b']} | "
            + " | ".join(_ci(e["per_seed"][str(s)]) for s in PPO_SEEDS)
            + " |"
        )
    lines += [
        "",
        "## Crossing error, travel and inference",
        "",
        "| Controller | Crossings | Error mean / median (m) | Commanded / actual travel (m) | Inference p50 / p95 (ms) | Deadline misses |",
        "|---|---|---|---|---|---|",
    ]
    for label, x in rep["metrics"].items():
        err = (
            "–"
            if x["crossings"] == 0
            else f"{x['crossing_error_mean_m']:.2f} / {x['crossing_error_median_m']:.2f}"
        )
        trav = (
            "–"
            if x["commanded_travel_mean_m"] is None
            else f"{x['commanded_travel_mean_m']:.2f} / {x['actual_travel_mean_m']:.2f}"
        )
        inf = (
            "–"
            if x["inference_ms_p50"] is None
            else f"{x['inference_ms_p50']:.2f} / {x['inference_ms_p95']:.2f}"
        )
        lines.append(
            f"| {label} | {x['crossings']} | {err} | {trav} | {inf} | {x['deadline_misses']}/{x['decisions']} |"
        )
    lines += [
        "",
        "## Coverage and infrastructure",
        "",
        "| Controller | Resolved | Coverage |",
        "|---|---|---|",
    ]
    for label, c in rep["coverage"].items():
        lines.append(f"| {label} | {c['resolved']}/{c['declared']} | {_pct(c['fraction'])} |")
    infra = rep["infrastructure_failures"]
    lines += [
        "",
        f"Infrastructure failures: {len(infra)} attempt(s); {sum(not f['resolved_by_retry'] for f in infra)} unresolved after retry.",
    ]
    for f in infra:
        lines.append(
            f"- `{f['scenario_id']}` {f['controller']} a{f['attempt']}: `{f['code']}`"
            + (" (resolved by retry)" if f["resolved_by_retry"] else " (unresolved)")
        )
    if rep["incomplete_attempt_markers"]:
        lines.append(
            f"\nInterrupted attempts (kept apart from scored outcomes): {len(rep['incomplete_attempt_markers'])}."
        )
    fe = rep["forecast_eval"]
    if fe:
        lines += [
            "",
            "## Forecast accuracy on the suite's pitches",
            "",
            "Displacement RMSE (m) at 0.25 / 0.50 / 0.75 s over the same input windows and labeled horizons, "
            "windows with a valid ballistic fit.",
            "",
            "| Condition | Windows | Learned | Ballistic |",
            "|---|---|---|---|",
        ]
        for cond in ["all", *conds]:
            if cond in fe:
                e = fe[cond]
                fmt = lambda v: " / ".join(f"{x:.2f}" for x in v)  # noqa: E731
                lines.append(
                    f"| {cond} | {e['n_ballistic_valid']} | {fmt(e['learned_rmse_m'])} | {fmt(e['ballistic_rmse_m'])} |"
                )
    return "\n".join(lines) + "\n"


def write_report(run_dir: Path) -> dict:
    rep = build_report(run_dir)
    (run_dir / "report.json").write_text(json.dumps(rep, indent=2) + "\n")
    (run_dir / "report.md").write_text(render_markdown(rep))
    return rep
