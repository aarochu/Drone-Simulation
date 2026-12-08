import numpy as np
import pytest

from ballcatch.contracts import Observation, ObservationProfile
from ballcatch.court.observations import (
    HISTORY_SLOTS,
    ObservationHistory,
    ObservationQueue,
    build_sensor_schedule,
)
from ballcatch.court.scenarios import PROFILES


def run_queue(profile, seed=7, ticks=400):
    queue = ObservationQueue(build_sensor_schedule(profile, seed, 4.0))
    out = []
    for tick in range(ticks + 1):
        for obs in queue.on_tick(tick, np.array([tick / 100, 0.0, 1.0])):
            out.append((tick, obs))
    return queue, out


def test_clean_delivers_on_capture_tick_at_20hz():
    _, out = run_queue(PROFILES["clean"])
    assert [t for t, _ in out[:4]] == [0, 5, 10, 15]
    assert all(o.delivery_time == o.capture_time for _, o in out)
    assert [o.seq for _, o in out] == list(range(len(out)))


def test_delay_shifts_delivery_by_14_ticks():
    _, out = run_queue(PROFILES["delay"])
    tick, first = out[0]
    assert tick == 14
    assert first.capture_time == 0.0 and first.delivery_time == pytest.approx(0.14)
    # positions reflect truth at capture time, not delivery time
    assert first.position[0] == pytest.approx(0.0, abs=0.1)


def test_noise_statistics():
    _, out = run_queue(PROFILES["clean"], seed=3)
    errors = np.array([np.array(o.position) - [o.capture_time, 0, 1] for _, o in out])
    assert abs(errors.mean()) < 0.01
    assert 0.012 < errors.std() < 0.028


def test_dropout_is_deterministic_and_near_rate():
    profile = PROFILES["dropout"]
    rates = []
    for seed in range(40):
        q1, out1 = run_queue(profile, seed)
        _, out2 = run_queue(profile, seed)
        assert [o for _, o in out1] == [o for _, o in out2]
        rates.append(1 - len(out1) / len(q1.captured))
        assert all(not o.available for o in q1.captured if o not in [x for _, x in out1])
    assert 0.2 < np.mean(rates) < 0.3


def test_equal_time_deliveries_ordered_by_sequence():
    # 1-tick delay on a capture every 5 ticks never collides, so inject directly:
    profile = ObservationProfile(name="t", noise_std=0.0, delay_s=0.0, dropout_prob=0.0)
    queue = ObservationQueue(build_sensor_schedule(profile, 0, 1.0))
    late = Observation(seq=9, capture_time=0.0, delivery_time=0.0, position=(0, 0, 0))
    early = Observation(seq=3, capture_time=0.0, delivery_time=0.0, position=(0, 0, 0))
    queue._pending = [late, early]
    out = queue.on_tick(1, np.zeros(3))
    assert [o.seq for o in out] == [3, 9]


def obs(seq, t):
    return Observation(seq=seq, capture_time=t, delivery_time=t, position=(seq, 0.0, 1.0))


def test_history_zero_filled_until_slots_fill():
    h = ObservationHistory()
    arr = h.as_arrays(0.0)
    assert arr.positions.shape == (HISTORY_SLOTS, 3)
    assert not arr.mask.any() and not arr.positions.any()

    h.extend([obs(0, 0.0), obs(1, 0.05)])
    arr = h.as_arrays(0.1)
    assert arr.mask.tolist() == [1, 1] + [0] * 10
    assert arr.positions[0, 0] == 1  # newest first
    assert arr.ages[:2] == pytest.approx([0.05, 0.1])


def test_history_retains_by_capture_time_and_truncates():
    h = ObservationHistory()
    h.extend([obs(i, i * 0.05) for i in range(20)])
    h.extend([obs(99, 0.0)])  # very late arrival of an old capture is dropped
    assert [o.seq for o in h.observations] == list(range(19, 7, -1))


def test_staleness_350ms():
    h = ObservationHistory()
    assert h.is_stale(0.0)
    h.extend([obs(0, 1.0)])
    assert not h.is_stale(1.35)
    assert h.is_stale(1.36)
