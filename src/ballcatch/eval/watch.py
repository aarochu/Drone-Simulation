"""``ballcatch watch``: fly chosen episodes in PX4 SITL with the Gazebo window open.

Display only. Episodes run exactly as in evaluation (same stepper, limits and scorer), and the
outcome is printed, but nothing is added to any benchmark. In watch mode the ball and a net
disc follow the simulation every 100 Hz tick, and ``--speed`` slows Gazebo's real-time
factor. PX4 runs in lockstep, so slow motion does not change the flight.
"""

from __future__ import annotations

import time
from datetime import UTC, datetime
from pathlib import Path

from ballcatch.contracts import Outcome
from ballcatch.eval.benchmark import controller_specs, load_controller
from ballcatch.eval.evaluate import SUITES
from ballcatch.eval.runner import run_episode

CONTROLLER_CHOICES = ["ballistic"] + [s.label for s in controller_specs()[1:]]


def pick_cases(suite_name: str, cases: list[str] | None, condition: str | None, limit: int | None):
    suite = SUITES[suite_name]()
    if cases:
        by_id = {s.scenario_id: s for s in suite}
        missing = [c for c in cases if c not in by_id]
        if missing:
            ids = ", ".join(s.scenario_id for s in suite[:6])
            raise SystemExit(f"unknown case(s) {missing}; e.g. {ids}, ...")
        suite = [by_id[c] for c in cases]
    if condition:
        suite = [s for s in suite if s.condition == condition]
    return suite[:limit] if limit else suite


def watch(
    suite_name: str = "smoke",
    controller_label: str = "ballistic",
    cases: list[str] | None = None,
    condition: str | None = None,
    limit: int | None = None,
    speed: float = 1.0,
    pause: float = 2.0,
    gui: bool = True,
    loop: bool = False,
    checkpoints: Path = Path("checkpoints"),
) -> int:
    from ballcatch.backends.px4 import PX4Backend

    suite = pick_cases(suite_name, cases, condition, limit)
    if not suite:
        raise SystemExit("no cases selected")
    spec = next((s for s in controller_specs(checkpoints) if s.label == controller_label), None)
    if spec is None:
        raise SystemExit(
            f"unknown controller {controller_label!r}; choose from {CONTROLLER_CHOICES}"
        )
    controller = load_controller(spec)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    backend = PX4Backend(log_dir=Path("runs") / f"watch-{stamp}" / "sitl", gui=gui, speed=speed)
    print(
        f"[watch] {len(suite)} case(s), controller {controller_label}, speed {speed}x"
        + (" (headless)" if not gui else "; the Gazebo window opens once PX4 is ready")
    )
    catches = done = 0
    try:
        while True:
            for scenario in suite:
                record = run_episode(
                    scenario,
                    backend,
                    controller,
                    checkpoint_id=getattr(controller, "checkpoint_id", None),
                )
                r = record.result
                done += 1
                catches += r.outcome is Outcome.CATCH
                err = "-" if r.horizontal_error is None else f"{r.horizontal_error:.3f} m"
                extra = f" [{r.infra_error_code}]" if r.infra_error_code else ""
                print(
                    f"[watch] {scenario.scenario_id:30} {r.outcome.value:8} "
                    f"{r.reason.value:20} err={err}{extra}",
                    flush=True,
                )
                if r.outcome is Outcome.INFRA_ERROR:
                    print("[watch] infrastructure error; restarting the simulator")
                    backend.close()
                    backend = PX4Backend(
                        log_dir=Path("runs") / f"watch-{stamp}" / f"sitl-{done}",
                        gui=gui,
                        speed=speed,
                    )
                time.sleep(pause)
            if not loop:
                break
    except KeyboardInterrupt:
        print("\n[watch] stopped")
    finally:
        backend.close()
    print(f"[watch] {catches}/{done} caught")
    return 0
