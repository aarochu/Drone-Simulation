"""Backend-independent episode loop: 100 Hz ball, 20 Hz observation capture and decisions.

``EpisodeStepper`` advances one decision period at a time so the evaluation runner and the Gym
training environment share identical physics, observation delivery, staleness handling, command
limits and scoring.
"""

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


class EpisodeStepper:
    def __init__(
        self,
        scenario: Scenario,
        backend: AircraftBackend,
        court: Court = COURT,
        record_trace: bool = True,
    ):
        self.scenario = scenario
        self.backend = backend
        self.court = court
        self.record_trace = record_trace
        self.trace: list[dict] = []
        self.event: ScoreEvent | None = None
        self.applied = np.zeros(2)
        self.desired = np.zeros(2)
        self.output: ControllerOutput | None = None
        self._net_offset = np.array([0.0, 0.0, court.net_offset])
        self._show_ball = getattr(backend, "show_ball", None)

    # ---------------------------------------------------------------- lifecycle

    def begin(self) -> None:
        """Bring the aircraft to the start state and capture/deliver tick-0 observations."""
        s = self.scenario
        self.backend.start_episode(s)
        self.ball = BallIntegrator(s.launch_position, s.launch_velocity, s.drag_k)
        self.queue = ObservationQueue(
            build_sensor_schedule(s.observation_profile, s.sensor_seed, s.max_duration)
        )
        self.history = ObservationHistory()
        self.scorer = Scorer(self.court, s.max_duration)
        self.history.extend(self.queue.on_tick(0, self.ball.position))
        self._prev = self._truth_sample()
        self._decision_tick = 0

    @property
    def time(self) -> float:
        return tick_to_time(self._decision_tick)

    @property
    def stale(self) -> bool:
        return self.history.is_stale(self.time)

    def policy_input(self) -> PolicyInput:
        t = self.time
        return PolicyInput(
            time=t,
            observations=self.history.observations,
            history=self.history.as_arrays(t),
            aircraft=self.backend.estimate(),
            previous_command=self.applied.copy(),
        )

    def apply(self, output: ControllerOutput | None) -> None:
        """Apply a decision at the current decision tick. ``None`` (or stale tracking) commands
        zero horizontal velocity; altitude hold always runs."""
        est = self.backend.estimate()
        if output is None or self.stale:
            self.output, self.desired = None, np.zeros(2)
        else:
            self.output, self.desired = output, np.asarray(output.command, dtype=float)
        self.applied = limit_command(self.desired, self.applied, est.position[:2], court=self.court)
        self.backend.command(self.applied, altitude_hold_velocity(est.position[2], self.court))
        if self._show_ball is not None and self._decision_tick > 0:
            self._show_ball(self.ball.position)
        self._log(self._decision_tick, self._prev.net_center - self._net_offset, decided=True)

    def advance(self) -> tuple[ScoreEvent | None, float]:
        """Run ball ticks up to the next decision tick or a scoring event.

        Returns the event (if any) and the horizontal distance the aircraft truth traveled.
        """
        traveled = 0.0
        while True:
            tick = self.ball.tick + 1
            self.backend.advance_to(tick_to_time(tick))
            self.ball.step()
            cur = self._truth_sample()
            traveled += float(np.linalg.norm(cur.net_center[:2] - self._prev.net_center[:2]))
            event = self.scorer.update(self._prev, cur)
            self.history.extend(self.queue.on_tick(tick, self.ball.position))
            self._prev = cur
            if event is not None:
                self.event = event
                self._log(tick, cur.net_center - self._net_offset, decided=False)
                return event, traveled
            if tick % DECISION_PERIOD_TICKS == 0:
                self._decision_tick = tick
                return None, traveled
            self._log(tick, cur.net_center - self._net_offset, decided=False)

    # ---------------------------------------------------------------- internals

    def _truth_sample(self) -> TruthSample:
        t = self.ball.time
        return TruthSample(
            t,
            self.ball.position.copy(),
            self.ball.velocity.copy(),
            self.backend.truth_at(t) + self._net_offset,
        )

    def _log(self, tick: int, aircraft_truth: np.ndarray, decided: bool) -> None:
        if not self.record_trace:
            return
        est = self.backend.estimate()
        latest = self.history.latest
        out = self.output
        self.trace.append(
            {
                "episode_id": self.scenario.scenario_id,
                "tick": tick,
                "time": tick_to_time(tick),
                "ball_position": _v(self.ball.position),
                "ball_velocity": _v(self.ball.velocity),
                "aircraft_position": _v(aircraft_truth),
                "aircraft_estimate": _v(est.position),
                "estimate_age": tick_to_time(tick) - est.timestamp,
                "command_latency": getattr(self.backend, "last_command_latency", None),
                "last_observation_seq": None if latest is None else latest.seq,
                "decision": decided,
                "desired_command": _v(self.desired),
                "limited_command": _v(self.applied),
                "prediction": None if out is None or out.prediction is None else _v(out.prediction),
            }
        )


def run_episode(
    scenario: Scenario,
    backend: AircraftBackend,
    controller: Controller,
    court: Court = COURT,
    checkpoint_id: str | None = None,
    attempt: int = 1,
) -> EpisodeRecord:
    controller.reset()
    common = {
        "scenario_id": scenario.scenario_id,
        "controller_id": controller.controller_id,
        "backend": backend.name,
        "checkpoint_id": checkpoint_id,
        "attempt": attempt,
    }
    try:
        stepper = EpisodeStepper(scenario, backend, court)
        stepper.begin()
        while True:
            output = None if stepper.stale else controller.act(stepper.policy_input())
            stepper.apply(output)
            event, _ = stepper.advance()
            if event is not None:
                break
        backend.end_episode()
    except InfrastructureError as err:
        return EpisodeRecord(
            EpisodeResult(
                **common,
                outcome=Outcome.INFRA_ERROR,
                reason=OutcomeReason.INFRASTRUCTURE,
                event_time=None,
                infra_error_code=err.code,
            )
        )
    result = EpisodeResult(
        **common,
        outcome=event.outcome,
        reason=event.reason,
        event_time=float(event.time),
        horizontal_error=None if event.horizontal_error is None else float(event.horizontal_error),
    )
    return EpisodeRecord(result, stepper.trace, event)
