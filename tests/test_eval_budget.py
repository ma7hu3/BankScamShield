import pytest

from evals import store
from evals.budget import BudgetError, allowed, check
from evals.prices import cost_usd
from evals.store import Prediction


@pytest.fixture
def results(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "RESULTS_DIR", tmp_path)
    return tmp_path


def test_first_run_is_a_20_message_trial():
    assert allowed(1000, [], 0.0) == 20


def test_refuses_when_projection_exceeds_cap():
    with pytest.raises(BudgetError, match="5.00"):
        allowed(1000, [{"cost_usd": 0.01, "error": None}] * 20, 0.20)  # 0.20 + 10.00 > 5


def test_allows_when_under_cap():
    assert allowed(1000, [{"cost_usd": 0.0025, "error": None}] * 20, 0.05) == 1000


def test_check_stops_at_cap():
    check(4.99)
    with pytest.raises(BudgetError):
        check(5.0)


def test_cost_math():
    assert cost_usd("anthropic/claude-haiku-5-5", 1_000_000, 1_000_000) == pytest.approx(0.60)


def test_unknown_model_is_an_error():
    with pytest.raises(KeyError):
        cost_usd("openai/gpt-x", 10, 10)


def test_store_roundtrip_skips_truncated_line(results):
    store.append("sys", "a", Prediction(is_scam=True, cost_usd=0.01))
    store.append("sys", "b", Prediction(is_scam=False, cost_usd=0.02))
    with open(results / "sys.jsonl", "a", encoding="utf-8") as f:
        f.write('{"id": "c", "is_sc')  # crash mid-write
    with pytest.warns(UserWarning):
        rows = store.load("sys")
    assert set(rows) == {"a", "b"}
    assert rows["a"]["is_scam"] is True
    with pytest.warns(UserWarning):
        assert store.total_spend() == pytest.approx(0.03)


def test_drop_errors(results):
    store.append("sys", "a", Prediction(is_scam=None, error="boom"))
    store.append("sys", "b", Prediction(is_scam=True))
    assert store.drop_errors("sys") == 1
    assert set(store.load("sys")) == {"b"}


def test_drop_errors_keeps_paid_unparseable_rows(results):
    store.append("sys", "a", Prediction(is_scam=None, error="unparseable", cost_usd=0.5))
    store.append("sys", "b", Prediction(is_scam=None, error="ValueError: bad key"))
    assert store.drop_errors("sys") == 1
    assert set(store.load("sys")) == {"a"}
    assert store.total_spend() == pytest.approx(0.5)


def test_append_after_truncated_line_keeps_new_row(results):
    store.append("sys", "a", Prediction(is_scam=True))
    with open(results / "sys.jsonl", "a", encoding="utf-8") as f:
        f.write('{"id": "b", "is_sc')
    store.append("sys", "c", Prediction(is_scam=True))
    with pytest.warns(UserWarning):
        assert set(store.load("sys")) == {"a", "c"}


def test_error_rows_do_not_count_as_a_trial():
    assert allowed(1000, [{"cost_usd": 0.0, "error": "AuthError"}] * 3, 0.0) == 20


def test_projection_ignores_zero_cost_error_rows():
    rows = [{"cost_usd": 0.01, "error": None}] * 20 + [{"cost_usd": 0.0, "error": "x"}] * 80
    with pytest.raises(BudgetError):
        allowed(1000, rows, 0.20)  # 1000 x $0.01 > $5, though the all-rows mean would be $0.002
