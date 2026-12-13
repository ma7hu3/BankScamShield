import pytest

from evals import run as runner
from evals import store
from evals.data import Message
from evals.store import Prediction
from evals.systems import RateLimited


class Fake:
    def __init__(self, paid=False, behaviour=None, cost=0.0):
        self.name, self.paid, self.calls = "fake", paid, 0
        self.behaviour, self.cost = behaviour, cost

    def predict(self, text, sender):
        self.calls += 1
        if self.behaviour:
            raise self.behaviour
        return Prediction(is_scam=True, cost_usd=self.cost)


@pytest.fixture
def ids(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "RESULTS_DIR", tmp_path)

    def make(n):
        msgs = [Message(f"m{i}", "hi", "Unknown", "scam", "x", "real") for i in range(n)]
        monkeypatch.setattr(runner, "load_set", lambda name: msgs)
    return make


def test_resume_skips_done_ids(ids):
    ids(5)
    system = Fake()
    assert runner.run(system, "test", limit=3) == 0
    assert runner.run(system, "test") == 0
    assert system.calls == 5
    assert len(store.load("fake")) == 5


def test_paid_first_run_is_trial(ids):
    ids(50)
    runner.run(Fake(paid=True, cost=0.001), "test")
    assert len(store.load("fake")) == 20


def test_three_consecutive_errors_stop_the_run(ids):
    ids(10)
    assert runner.run(Fake(behaviour=ValueError("bad key")), "test") == 2
    rows = store.load("fake")
    assert len(rows) == 3 and all(r["error"] for r in rows.values())


def test_rate_limit_retries_then_stops_without_row(ids):
    ids(5)
    sleeps = []
    system = Fake(behaviour=RateLimited("429"))
    assert runner.run(system, "test", sleep=sleeps.append) == 2
    assert system.calls == 3 and sleeps == [20, 20]
    assert store.load("fake") == {}


def test_retry_errors_reruns_error_rows(ids):
    ids(2)
    runner.run(Fake(behaviour=ValueError("x")), "test")
    system = Fake()
    runner.run(system, "test", retry_errors=True)
    assert system.calls == 2
    assert all(r["error"] is None for r in store.load("fake").values())


def test_budget_refusal_exits_2(ids):
    ids(1000)
    for i in range(20):
        store.append("fake", f"m{i}", Prediction(is_scam=True, cost_usd=0.01))
    system = Fake(paid=True, cost=0.01)
    assert runner.run(system, "test") == 2  # 980 more at $0.01 = $9.80 > $5
    assert system.calls == 0


def test_paid_system_reporting_zero_cost_stops_the_run(ids):
    ids(50)
    system = Fake(paid=True, cost=0.0)
    assert runner.run(system, "test") == 2  # a paid call that cost nothing means the cost tracking is broken
    assert system.calls == 1
