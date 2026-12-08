import numpy as np
import pytest

from ballcatch.contracts import Outcome, OutcomeReason
from ballcatch.court.geometry import COURT
from ballcatch.court.scoring import Scorer, TruthSample

NET = np.array([8.0, 0.0, 1.8])


def sample(t, ball, vel=(0.0, 0.0, -5.0), net=NET):
    return TruthSample(t, np.array(ball, float), np.array(vel, float), np.array(net, float))


def test_interpolates_crossing_root():
    # h goes +0.03 -> -0.01: root at s = 0.75
    before = sample(1.00, (8.0, 0.0, 1.83))
    after = sample(1.01, (8.4, 0.0, 1.79))
    ev = Scorer().update(before, after)
    assert ev.outcome is Outcome.CATCH
    assert ev.crossing_fraction == pytest.approx(0.75)
    assert ev.time == pytest.approx(1.0075)
    assert ev.horizontal_error == pytest.approx(0.3)


def test_between_tick_catch_where_end_sample_would_miss():
    before = sample(1.00, (8.38, 0.0, 1.81))
    after = sample(1.01, (8.48, 0.0, 1.79))  # 0.48 m away at the sample
    ev = Scorer().update(before, after)
    assert ev.outcome is Outcome.CATCH
    assert ev.horizontal_error == pytest.approx(0.43)


@pytest.mark.parametrize(
    ("offset", "outcome"),
    [(0.45, Outcome.CATCH), (0.4501, Outcome.MISS), (0.0, Outcome.CATCH)],
)
def test_radius_boundary(offset, outcome):
    ball = (8.0, offset, 1.8)
    ev = Scorer().update(sample(1.0, (8.0, offset, 1.81)), sample(1.01, ball))
    assert ev.outcome is outcome
    assert ev.reason is (
        OutcomeReason.CAUGHT if outcome is Outcome.CATCH else OutcomeReason.OUTSIDE_RADIUS
    )


def test_exact_touch_counts_as_crossing():
    ev = Scorer().update(sample(1.0, (8, 0, 1.81)), sample(1.01, (8, 0, 1.80)))
    assert ev is not None and ev.crossing_fraction == pytest.approx(1.0)


def test_ascending_crossing_ignored():
    ev = Scorer().update(
        sample(0.1, (8, 0, 1.79), vel=(0, 0, 5)), sample(0.11, (8, 0, 1.84), vel=(0, 0, 5))
    )
    assert ev is None


def test_net_rising_through_rising_ball_is_not_descending_crossing():
    ev = Scorer().update(
        sample(0.5, (8, 0, 1.81), vel=(0, 0, 0.5), net=(8, 0, 1.80)),
        sample(0.51, (8, 0, 1.815), vel=(0, 0, 0.4), net=(8, 0, 1.83)),
    )
    assert ev is None


def test_net_motion_is_interpolated():
    ev = Scorer().update(
        sample(1.0, (8.5, 0, 1.81), net=(8.0, 0, 1.8)),
        sample(1.01, (8.5, 0, 1.79), net=(8.2, 0, 1.8)),
    )
    assert ev.horizontal_error == pytest.approx(0.4)  # net at 8.1 when s = 0.5


def test_floor():
    ev = Scorer().update(sample(1.0, (5, 0, 0.02)), sample(1.01, (5, 0, -0.01)))
    assert (ev.outcome, ev.reason) == (Outcome.MISS, OutcomeReason.BALL_HIT_FLOOR)
    assert ev.horizontal_error is None


def test_ball_leaves_court():
    ev = Scorer().update(sample(1.0, (11.99, 0, 2.5)), sample(1.01, (12.05, 0, 2.5)))
    assert ev.reason is OutcomeReason.BALL_LEFT_COURT


def test_aircraft_leaves_court():
    ev = Scorer().update(
        sample(1.0, (5, 0, 2.5), net=(8, 3.99, 1.8)), sample(1.01, (5, 0, 2.5), net=(8, 4.01, 1.8))
    )
    assert ev.reason is OutcomeReason.AIRCRAFT_LEFT_COURT


def test_timeout():
    scorer = Scorer(COURT, max_duration=4.0)
    assert scorer.update(sample(3.98, (5, 0, 3)), sample(3.99, (5, 0, 3))) is None
    ev = scorer.update(sample(3.99, (5, 0, 3)), sample(4.0, (5, 0, 3)))
    assert ev.reason is OutcomeReason.TIMEOUT


def test_crossing_takes_precedence_over_end_of_interval_checks():
    ev = Scorer(COURT, max_duration=4.0).update(
        sample(3.99, (8, 0, 1.81)), sample(4.0, (8, 0, 1.79))
    )
    assert ev.reason is OutcomeReason.CAUGHT
