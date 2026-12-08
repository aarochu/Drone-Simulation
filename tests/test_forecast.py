import numpy as np
import pytest

from ballcatch.contracts import AircraftState, Observation
from ballcatch.controllers.ballistic import fit_ballistic
from ballcatch.controllers.base import PolicyInput
from ballcatch.court.observations import ObservationHistory
from ballcatch.court.scenarios import generate_training_scenarios
from ballcatch.training import forecast as fc
from ballcatch.training.features import FORECAST_HORIZONS_S


def history_of(points, t_step=0.05):
    h = ObservationHistory()
    h.extend(
        [
            Observation(seq=i, capture_time=i * t_step, delivery_time=i * t_step, position=p)
            for i, p in enumerate(points)
        ]
    )
    return h


def test_no_observations_gives_no_forecast():
    h = ObservationHistory()
    assert fc.forecast_window(h.observations, h.as_arrays(0.0), 0.0) is None


def test_base_is_latest_position_without_ballistic_fit():
    h = history_of([(1.0, 0.0, 2.0), (1.3, 0.0, 2.3)])
    w = fc.forecast_window(h.observations, h.as_arrays(0.05), 0.05)
    assert not w.ballistic_valid
    assert w.base == pytest.approx(np.tile([1.3, 0.0, 2.3], (3, 1)))
    assert w.x[fc.HISTORY_SLOTS * 5] == 0.0  # ballistic-validity flag
    assert not w.x[-9:].any()


def test_base_is_ballistic_with_enough_samples():
    pts = [(0.5 + 0.3 * i, 0.0, 1.1 + 0.35 * i - 0.01226 * i * i) for i in range(6)]
    h = history_of(pts)
    now = 0.25
    w = fc.forecast_window(h.observations, h.as_arrays(now), now)
    fit = fit_ballistic(h.observations)
    assert w.ballistic_valid
    for k, horizon in enumerate(FORECAST_HORIZONS_S):
        assert w.base[k] == pytest.approx(fit.position_at(now + horizon))
    assert w.x.shape == (fc.INPUT_DIM,)


def test_labels_mask_after_floor_or_exit():
    scenario = generate_training_scenarios(1001, 1, "t")[0]
    xs, ys, masks, bases, valid = fc.episode_windows(scenario)
    assert len(xs) == len(ys) == len(masks) > 10
    masks = np.array(masks)
    assert masks[0].all()  # early windows are fully labeled
    # once a horizon is masked, later windows stay masked at that horizon
    for k in range(3):
        col = masks[:, k]
        first_zero = np.argmax(col == 0) if (col == 0).any() else len(col)
        assert not col[first_zero:].any()


def test_dataset_is_reproducible():
    a = fc.build_dataset(1001, 5, "t")
    b = fc.build_dataset(1001, 5, "t")
    assert all(np.array_equal(a[k], b[k]) for k in a)


def test_numpy_forecaster_matches_zero_residual(tmp_path):
    # A forecaster whose last layer is zero must return the base forecast exactly.
    rng = np.random.default_rng(0)
    weights = {
        "w0": rng.normal(size=(128, fc.INPUT_DIM)),
        "b0": np.zeros(128),
        "w1": rng.normal(size=(128, 128)),
        "b1": np.zeros(128),
        "w2": np.zeros((9, 128)),
        "b2": np.zeros(9),
    }
    np.savez(
        tmp_path / "forecast.npz", mean=np.zeros(fc.INPUT_DIM), std=np.ones(fc.INPUT_DIM), **weights
    )
    f = fc.Forecaster(tmp_path / "forecast.npz")
    pts = [(0.5 + 0.3 * i, 0.0, 1.1 + 0.35 * i) for i in range(6)]
    h = history_of(pts)
    inp = PolicyInput(
        time=0.25,
        observations=h.observations,
        history=h.as_arrays(0.25),
        aircraft=AircraftState(timestamp=0.25, position=(8, 0, 1.6), velocity=(0, 0, 0)),
        previous_command=np.zeros(2),
    )
    positions, mask = f(inp)
    w = fc.forecast_window(h.observations, h.as_arrays(0.25), 0.25)
    assert positions == pytest.approx(w.base) and mask.tolist() == [1, 1, 1]
