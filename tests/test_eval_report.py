import pytest

from evals import report, store
from evals.data import Message
from evals.metrics import rates
from evals.store import Prediction

MSGS = [Message("a", "t", "Unknown", "scam", "bank", "real"), Message("b", "t", "Unknown", "scam", "prize", "real"),
        Message("c", "t", "Unknown", "safe", "-", "real"), Message("d", "t", "Unknown", "spam", "-", "real")]


@pytest.fixture
def results(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(report, "load_set", lambda name: MSGS)


def put(system, preds):
    for msg_id, pred in preds.items():
        store.append(system, msg_id, pred)


def test_table_rows_match_rates(results):
    put("rules", {"a": Prediction(True), "b": Prediction(False), "c": Prediction(True), "d": Prediction(False)})
    t = report.table_rows("rules", "test")
    expected = rates([True, True, False, False], [True, False, True, False], ["scam", "scam", "safe", "spam"])
    assert t["n"] == 4
    assert t["recall"] == expected["recall"] and t["fpr_safe"] == expected["fpr_safe"]
    assert t["confusion"] == {"tp": 1, "fp": 1, "fn": 1, "tn": 1}
    assert t["pr_auc"] is None  # rules have no score


def test_missing_id_means_incomplete(results):
    put("rules", {"a": Prediction(True), "b": Prediction(True), "c": Prediction(False)})
    assert report.table_rows("rules", "test") is None


def test_error_rows_count_as_not_flagged(results):
    put("crew_haiku", {"a": Prediction(None, error="unparseable"), "b": Prediction(True),
                       "c": Prediction(False), "d": Prediction(False)})
    t = report.table_rows("crew_haiku", "test")
    assert t["recall"] == 0.5 and t["error_rate"] == 0.25


def test_jev_rules_reads_jev_rows(results):
    put("jev", {m.id: Prediction(m.is_scam, cost_usd=0.001) for m in MSGS})
    t = report.table_rows("jev_rules", "test")
    assert t["recall"] == 1.0 and t["cost_per_1k"] == pytest.approx(1.0)


def test_duplicate_overlap_finds_planted_duplicate():
    exact, near = report.duplicate_overlap(["Your  DBS card is LOCKED", "dinner at 7", "pay the bill today"],
                                           ["your dbs card is locked", "a totally new message here"])
    assert exact == 1 and near >= 1
