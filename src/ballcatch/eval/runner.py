"""Backend-independent episode loop: 100 Hz ball, 20 Hz observation capture and decisions."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ballcatch.backends.base import AircraftBackend, InfrastructureError
from ballcatch.contracts import EpisodeResult, Outcome, OutcomeReason, Scenario
from ballcatch.controllers.base import Controller, ControllerOutput, PolicyInput
from ballcatch.court.ball import BallIntegrator
from ballcatch.court.geometry import COURT, DECISION_PERIOD_TICKS, Court, tick_to_time
from ballcatch.court.limits import altitude_hold_velocity, limit_command
from ballcatch.court.observations import (
    ObservationHistory,
    ObservationQueue,
    build_sensor_schedule,
)
from ballcatch.court.scoring import ScoreEvent, Scorer, TruthSample


@dataclass
class EpisodeRecord:
    result: EpisodeResult
    trace: list[dict] = field(default_factory=list)
    event: ScoreEvent | None = None


def _v(x) -> list[float]:
    return [float(v) for v in x]


def run_episode(
    scenario: Scenario,
    backend: AircraftBackend,
    controller: Controller,
    court: Court = COURT,
    checkpoint_id: str | None = None,
    attempt: int = 1,
) -> EpisodeRecord:
    controller.reset()
    try:
        backend.start_episode(scenario)
        record = _run(scenario, backend, controller, court, checkpoint_id, attempt)
        backend.end_episode()
        return record
    except InfrastructureError as err:
        return EpisodeRecord(
            EpisodeResult(
                scenario_id=scenario.scenario_id,
                controller_id=controller.controller_id,
                backend=backend.name,
                checkpoint_id=checkpoint_id,
                attempt=attempt,
                outcome=Outcome.INFRA_ERROR,
                reason=OutcomeReason.INFRASTRUCTURE,
                event_time=None,
                infra_error_code=err.code,
            )
        )


def _run(scenario, backend, controller, court, checkpoint_id, attempt) -> EpisodeRecord:
    ball = BallIntegrator(scenario.launch_position, scenario.launch_velocity, scenario.drag_k)
    queue = ObservationQueue(
        build_sensor_schedule(
            scenario.observation_profile, scenario.sensor_seed, scenario.max_duration
        )
    )
    history = ObservationHistory()
    scorer = Scorer(court, scenario.max_duration)
    net_offset = np.array([0.0, 0.0, court.net_offset])

    applied = np.zeros(2)
    output: ControllerOutput | None = None
    desired = np.zeros(2)
    trace: list[dict] = []

    def truth_sample() -> TruthSample:
        t = ball.time
        return TruthSample(
            t, ball.position.copy(), ball.velocity.copy(), backend.truth_at(t) + net_offset
        )

    def decide(t: float) -> None:
        nonlocal applied, output, desired
        est = backend.estimate()
        if history.is_stale(t):
            output, desired = None, np.zeros(2)
        else:
            inp = PolicyInput(
                time=t,
                observations=history.observations,
                history=history.as_arrays(t),
                aircraft=est,
                previous_command=applied.copy(),
            )
            output = controller.act(inp)
            desired = np.asarray(output.command, dtype=float)
        applied = limit_command(desired, applied, est.position[:2], court=court)
        backend.command(applied, altitude_hold_velocity(est.position[2], court))

    def log(tick: int, aircraft_truth: np.ndarray, decided: bool) -> None:
        est = backend.estimate()
        latest = history.latest
        trace.append(
            {
                "episode_id": scenario.scenario_id,
                "tick": tick,
                "time": tick_to_time(tick),
                "ball_position": _v(ball.position),
                "ball_velocity": _v(ball.velocity),
                "aircraft_position": _v(aircraft_truth),
                "aircraft_estimate": _v(est.position),
                "estimate_age": tick_to_time(tick) - est.timestamp,
                "command_latency": getattr(backend, "last_command_latency", None),
                "last_observation_seq": None if latest is None else latest.seq,
                "decision": decided,
                "desired_command": _v(desired),
                "limited_command": _v(applied),
                "prediction": None
                if output is None or output.prediction is None
                else _v(output.prediction),
            }
        )

    history.extend(queue.on_tick(0, ball.position))
    prev = truth_sample()
    decide(0.0)
    log(0, prev.net_center - net_offset, True)

    while True:
        tick = ball.tick + 1
        t = tick_to_time(tick)
        backend.advance_to(t)
        ball.step()
        cur = truth_sample()
        event = scorer.update(prev, cur)
        history.extend(queue.on_tick(tick, ball.position))
        decided = tick % DECISION_PERIOD_TICKS == 0 and event is None
        if decided:
            decide(t)
            show_ball = getattr(backend, "show_ball", None)
            if show_ball is not None:
                show_ball(ball.position)
        log(tick, cur.net_center - net_offset, decided)
        if event is not None:
            break
        prev = cur

    result = EpisodeResult(
        scenario_id=scenario.scenario_id,
        controller_id=controller.controller_id,
        backend=backend.name,
        checkpoint_id=checkpoint_id,
        attempt=attempt,
        outcome=event.outcome,
        reason=event.reason,
        event_time=float(event.time),
        horizontal_error=None if event.horizontal_error is None else float(event.horizontal_error),
    )
    return EpisodeRecord(result, trace, event)
