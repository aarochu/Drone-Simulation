import json

from ballcatch.backends.base import InfrastructureError
from ballcatch.backends.lightweight import LightweightBackend, PlantParams
from ballcatch.contracts import Outcome
from ballcatch.eval import evaluate as ev


class FlakyBackend(LightweightBackend):
    """Fails its first episode with an infrastructure error, like a dropped SITL instance."""

    instances = 0
    closed = 0

    def __init__(self, fail: bool):
        super().__init__(PlantParams())
        FlakyBackend.instances += 1
        self.fail = fail

    def start_episode(self, scenario):
        if self.fail:
            self.fail = False
            raise InfrastructureError("adapter_disconnected", "simulated")
        super().start_episode(scenario)

    def close(self):
        FlakyBackend.closed += 1


def test_infra_error_retries_once_in_fresh_instance(tmp_path, monkeypatch):
    FlakyBackend.instances = FlakyBackend.closed = 0
    monkeypatch.setattr(
        ev, "make_backend", lambda name, **kw: FlakyBackend(fail=FlakyBackend.instances == 0)
    )
    run_dir, final = ev.evaluate("smoke", "lightweight", "ballistic", tmp_path, limit=2)

    rows = [json.loads(line) for line in (run_dir / "results.jsonl").read_text().splitlines()]
    assert [(r["scenario_id"], r["attempt"], r["outcome"]) for r in rows[:2]] == [
        ("smoke-straight_catch", 1, "infrastructure_error"),
        ("smoke-straight_catch", 2, "catch"),
    ]
    assert rows[0]["infra_error_code"] == "adapter_disconnected"
    assert len(rows) == 3 and rows[2]["attempt"] == 1
    assert FlakyBackend.instances == 2 and FlakyBackend.closed == 2
    assert [r.outcome for r in final] == [Outcome.CATCH, Outcome.MISS]


def test_unresolved_after_retry_is_reported(tmp_path, monkeypatch):
    class AlwaysFails(LightweightBackend):
        def start_episode(self, scenario):
            raise InfrastructureError("readiness_timeout")

    monkeypatch.setattr(ev, "make_backend", lambda name, **kw: AlwaysFails())
    _, final = ev.evaluate("smoke", "lightweight", "ballistic", tmp_path, limit=1)
    assert final[0].outcome is Outcome.INFRA_ERROR and final[0].attempt == 2
