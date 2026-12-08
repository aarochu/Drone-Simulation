from ballcatch.court.scenarios import (
    EVAL_DRAG_K,
    PROFILES,
    generate_benchmark_suite,
    generate_training_scenarios,
)


def test_suite_is_repeatable():
    a = generate_benchmark_suite(4001, 20, "dev")
    b = generate_benchmark_suite(4001, 20, "dev")
    assert [s.model_dump() for s in a] == [s.model_dump() for s in b]
    assert a != generate_benchmark_suite(4002, 20, "dev")


def test_suite_shape_and_pitch_reuse():
    suite = generate_benchmark_suite(4001, 20, "dev")
    assert len(suite) == 100
    assert len({s.scenario_id for s in suite}) == 100
    by_pitch = {}
    for s in suite:
        by_pitch.setdefault(s.pitch_id, []).append(s)
    assert len(by_pitch) == 20
    for group in by_pitch.values():
        assert {s.condition for s in group} == set(PROFILES)
        assert len({s.launch_velocity for s in group}) == 1
        assert len({s.sensor_seed for s in group}) == len(PROFILES)
        shifted = {s.drag_k for s in group if s.condition in ("shifted_drag", "combined")}
        assert len(shifted) == 1 and 0.07 <= shifted.pop() <= 0.10
        assert {s.drag_k for s in group if s.condition in ("clean", "delay", "dropout")} == {
            EVAL_DRAG_K
        }


def test_launch_ranges():
    for s in generate_benchmark_suite(5001, 50, "final"):
        ve, vn, vu = s.launch_velocity
        assert 5 <= ve <= 7 and -1 <= vn <= 1 and 6.5 <= vu <= 8
        assert s.launch_position == (0.5, 0.0, 1.1)


def test_training_scenarios():
    train = generate_training_scenarios(1001, 500, "forecast-train")
    assert train == generate_training_scenarios(1001, 500, "forecast-train")
    assert all(0 <= s.drag_k <= 0.055 for s in train)
    assert {s.condition for s in train} == {"clean", "delay", "dropout"}
    val = generate_training_scenarios(2001, 500, "forecast-val")
    assert not {s.launch_velocity for s in train} & {s.launch_velocity for s in val}


def test_scenario_json_roundtrip():
    from ballcatch.contracts import Scenario

    s = generate_benchmark_suite(4001, 1, "dev")[0]
    assert Scenario.model_validate_json(s.model_dump_json()) == s
