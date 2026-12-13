import pytest

from evals.metrics import bootstrap_ci, confusion, per_family_recall, percentile, pr_auc, rates

Y = [True, True, True, False, False, False]
P = [True, True, False, True, False, False]
LABELS = ["scam", "scam", "scam", "safe", "spam", "spam"]


def recall_of(idx):
    return rates([Y[i] for i in idx], [P[i] for i in idx], [LABELS[i] for i in idx])["recall"]


def test_confusion_counts():
    assert confusion(Y, P) == {"tp": 2, "fp": 1, "fn": 1, "tn": 2}


def test_rates_split_false_positives_by_negative_label():
    r = rates(Y, P, LABELS)
    assert r["recall"] == pytest.approx(2 / 3)
    assert r["precision"] == pytest.approx(2 / 3)
    assert r["f1"] == pytest.approx(2 / 3)
    assert r["fpr_safe"] == 1.0
    assert r["fpr_spam"] == 0.0


def test_rates_are_none_without_a_denominator():
    assert rates([False], [False], ["safe"])["recall"] is None


def test_bootstrap_ci_brackets_the_estimate_and_is_deterministic():
    lo, hi = bootstrap_ci(recall_of, len(Y))
    assert 0 <= lo <= 2 / 3 <= hi <= 1
    assert bootstrap_ci(recall_of, len(Y)) == (lo, hi)


def test_pr_auc_perfect_ranking():
    assert pr_auc([True, False, True], [0.9, 0.1, 0.8]) == pytest.approx(1.0)


def test_per_family_recall_counts_scams_only():
    fams = ["bank", "bank", "prize", "-", "-", "-"]
    assert per_family_recall(Y, P, fams) == {"bank": (1.0, 2), "prize": (0.0, 1)}


def test_percentile():
    assert percentile([1, 2, 3, 4], 50) == pytest.approx(2.5)
