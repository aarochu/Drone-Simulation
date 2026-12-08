"""Ground-truth geometric scorer.

A catch is the first *descending* crossing of the net plane (ball z minus net z goes from
positive to nonpositive with negative interpolated ball vertical velocity) whose interpolated
horizontal center distance is at most the net radius. The scorer consumes consecutive truth
samples and interpolates inside the bracketing pair, so crossings between ticks are scored
exactly (to linear order).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ballcatch.contracts import Outcome, OutcomeReason
from ballcatch.court.geometry import COURT, Court


@dataclass(frozen=True)
class TruthSample:
    time: float
    ball_position: np.ndarray
    ball_velocity: np.ndarray
    net_center: np.ndarray  # world ENU position of the net center


@dataclass(frozen=True)
class ScoreEvent:
    outcome: Outcome
    reason: OutcomeReason
    time: float
    horizontal_error: float | None = None
    crossing_fraction: float | None = None  # root location inside the bracketing pair, in [0, 1)
    before: TruthSample | None = None
    after: TruthSample | None = None


class Scorer:
    def __init__(self, court: Court = COURT, max_duration: float = 4.0):
        self.court = court
        self.max_duration = max_duration

    def update(self, before: TruthSample, after: TruthSample) -> ScoreEvent | None:
        """Score the interval (before, after]. Returns a terminal event or None.

        A crossing inside the interval takes precedence over terminal checks at its end.
        """
        crossing = self._descending_crossing(before, after)
        if crossing is not None:
            return crossing

        ball = after.ball_position
        if ball[2] <= 0.0:
            return self._miss(OutcomeReason.BALL_HIT_FLOOR, before, after)
        if not self.court.contains_en(ball[0], ball[1]):
            return self._miss(OutcomeReason.BALL_LEFT_COURT, before, after)
        net = after.net_center
        if not self.court.contains_en(net[0], net[1]):
            return self._miss(OutcomeReason.AIRCRAFT_LEFT_COURT, before, after)
        if after.time >= self.max_duration - 1e-9:
            return self._miss(OutcomeReason.TIMEOUT, before, after)
        return None

    def _descending_crossing(self, before: TruthSample, after: TruthSample) -> ScoreEvent | None:
        h0 = before.ball_position[2] - before.net_center[2]
        h1 = after.ball_position[2] - after.net_center[2]
        if not (h0 > 0.0 and h1 <= 0.0):
            return None
        s = h0 / (h0 - h1)
        vz = (1.0 - s) * before.ball_velocity[2] + s * after.ball_velocity[2]
        if vz >= 0.0:
            return None  # net rose through the ball; not a descending crossing
        ball_xy = (1.0 - s) * before.ball_position[:2] + s * after.ball_position[:2]
        net_xy = (1.0 - s) * before.net_center[:2] + s * after.net_center[:2]
        error = float(np.linalg.norm(ball_xy - net_xy))
        caught = error <= self.court.net_radius
        return ScoreEvent(
            outcome=Outcome.CATCH if caught else Outcome.MISS,
            reason=OutcomeReason.CAUGHT if caught else OutcomeReason.OUTSIDE_RADIUS,
            time=(1.0 - s) * before.time + s * after.time,
            horizontal_error=error,
            crossing_fraction=float(s),
            before=before,
            after=after,
        )

    @staticmethod
    def _miss(reason: OutcomeReason, before: TruthSample, after: TruthSample) -> ScoreEvent:
        return ScoreEvent(Outcome.MISS, reason, after.time, before=before, after=after)
