"""Ball-only world episode: integrator + observation queue + scorer against a net trajectory.

This is the backend-independent core loop. Aircraft backends supply the net center per tick;
``run_world_episode`` accepts any function of time so fixtures can use a stationary net.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from ballcatch.contracts import Observation, Scenario
from ballcatch.court.ball import BallIntegrator
from ballcatch.court.geometry import COURT, Court
from ballcatch.court.observations import ObservationQueue, build_sensor_schedule
from ballcatch.court.scoring import ScoreEvent, Scorer, TruthSample

NetFn = Callable[[float], np.ndarray]


@dataclass
class WorldEpisode:
    scenario: Scenario
    event: ScoreEvent
    ticks: int
    delivered: list[Observation] = field(default_factory=list)
    captured: list[Observation] = field(default_factory=list)


def stationary_net(court: Court = COURT) -> NetFn:
    center = court.spawn_net_center
    return lambda _t: center


def run_world_episode(scenario: Scenario, net_fn: NetFn, court: Court = COURT) -> WorldEpisode:
    ball = BallIntegrator(scenario.launch_position, scenario.launch_velocity, scenario.drag_k)
    queue = ObservationQueue(
        build_sensor_schedule(
            scenario.observation_profile, scenario.sensor_seed, scenario.max_duration
        )
    )
    scorer = Scorer(court, scenario.max_duration)

    def sample() -> TruthSample:
        return TruthSample(
            ball.time, ball.position.copy(), ball.velocity.copy(), np.asarray(net_fn(ball.time))
        )

    delivered = list(queue.on_tick(0, ball.position))
    prev = sample()
    while True:
        ball.step()
        cur = sample()
        event = scorer.update(prev, cur)
        delivered.extend(queue.on_tick(ball.tick, ball.position))
        if event is not None:
            return WorldEpisode(scenario, event, ball.tick, delivered, queue.captured)
        prev = cur
