import numpy as np
import pytest

from ballcatch.backends.calibration import (
    MANEUVERS,
    Maneuver,
    fit_plant,
    load_maneuvers,
    rise_time_90,
    save_maneuvers,
    simulate_plant,
)
from ballcatch.backends.lightweight import LightweightBackend, PlantParams
from ballcatch.court.limits import limit_command
from ballcatch.court.smoke import build_smoke_suite


def fly_lightweight(params: PlantParams, name, start, segments, holdout, noise=0.0, seed=0):
    """Fly a maneuver on the lightweight plant the way the SITL routine does."""
    backend = LightweightBackend(params)
    backend.start_episode(build_smoke_suite()[0])
    backend.position[:2] = start
    applied = np.zeros(2)
    cmd_ticks, cmds, vel = [], [], [backend.velocity[:2].copy()]
    for desired, duration in segments:
        for _ in range(round(duration / 0.05)):
            applied = limit_command(desired, applied, backend.position[:2])
            cmd_ticks.append(backend.tick)
            cmds.append(applied.tolist())
            backend.command(applied)
            for _ in range(5):
                backend._step()
                vel.append(backend.velocity[:2].copy())
    rng = np.random.default_rng(seed)
    v = np.array(vel) + rng.normal(0, noise, size=(len(vel), 2))
    return Maneuver(name, holdout, cmd_ticks, cmds, v.tolist())


def test_simulate_plant_matches_lightweight_backend():
    params = PlantParams(time_constant=0.375, delay_s=0.08)
    m = fly_lightweight(params, *MANEUVERS[0])
    sim = simulate_plant(m.cmd_ticks, m.cmds, m.n_ticks, [0.375], 8)[0]
    assert sim == pytest.approx(np.array(m.velocity), abs=1e-12)


@pytest.mark.parametrize(("tau", "delay"), [(0.3, 0.07), (0.125, 0.0), (0.6, 0.15)])
def test_fit_recovers_known_plant(tau, delay):
    params = PlantParams(time_constant=tau, delay_s=delay)
    maneuvers = [
        fly_lightweight(params, *spec, noise=0.02, seed=i) for i, spec in enumerate(MANEUVERS)
    ]
    fit = fit_plant(maneuvers)
    assert fit["plant"] == {"time_constant": tau, "delay_s": delay}
    (holdout,) = fit["holdout"]
    assert holdout["maneuver"] == "diagonal_holdout"
    assert holdout["rms_velocity_error_m_s"] < 0.03
    # 90% crossing time is noise-sensitive for slow plants (shallow slope near the threshold)
    assert abs(holdout["rise_time_90_error_s"]) <= 0.1


def test_tie_breaks_toward_smaller_delay_and_tau():
    # All-zero commands and velocities: every grid point fits perfectly.
    still = Maneuver("still", False, [0, 5, 10], [[0, 0]] * 3, [[0.0, 0.0]] * 16)
    assert fit_plant([still])["plant"] == {"time_constant": 0.05, "delay_s": 0.0}


def test_fit_hash_is_stable_and_data_sensitive(tmp_path):
    maneuvers = [fly_lightweight(PlantParams(0.3, 0.05), *spec) for spec in MANEUVERS[:2]]
    save_maneuvers(maneuvers, tmp_path / "d.json.gz")
    reloaded = load_maneuvers(tmp_path / "d.json.gz")
    a, b = fit_plant(maneuvers), fit_plant(reloaded)
    assert a["fit_sha256"] == b["fit_sha256"] and a["data_sha256"] == b["data_sha256"]
    reloaded[0].velocity[3][0] += 0.01
    assert fit_plant(reloaded)["data_sha256"] != a["data_sha256"]


def test_rise_time():
    v = np.array([[0, 0], [0.5, 0], [0.89, 0], [0.9, 0], [1.0, 0]])
    assert rise_time_90(v, np.array([1.0, 0.0]), 1.0) == pytest.approx(0.03)


def test_randomization_bounds():
    rng = np.random.default_rng(0)
    base = PlantParams(0.3, 0.05)
    draws = [base.randomized(rng) for _ in range(500)]
    taus = [d.time_constant for d in draws]
    assert 0.24 <= min(taus) and max(taus) <= 0.36
    assert {round(d.delay_s, 3) for d in draws} == {0.0, 0.05, 0.1}
    for seed in range(20):
        edge = PlantParams(0.99, 0.49).randomized(np.random.default_rng(seed))
        assert edge.time_constant <= 1.0 and edge.delay_s <= 0.5
