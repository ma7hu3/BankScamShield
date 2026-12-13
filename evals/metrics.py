"""Metrics for a scam detector. Positive class = scam; safe and spam false alarms are counted separately."""

import random
from collections import defaultdict
from collections.abc import Callable
from statistics import quantiles


def _div(a, b):
    return a / b if b else None


def confusion(y_true: list[bool], y_pred: list[bool]) -> dict:
    pairs = list(zip(y_true, y_pred, strict=True))
    return {"tp": pairs.count((True, True)), "fp": pairs.count((False, True)),
            "fn": pairs.count((True, False)), "tn": pairs.count((False, False))}


def rates(y_true: list[bool], y_pred: list[bool], labels: list[str]) -> dict:
    c = confusion(y_true, y_pred)
    recall = _div(c["tp"], c["tp"] + c["fn"])
    precision = _div(c["tp"], c["tp"] + c["fp"])
    f1 = _div(2 * recall * precision, recall + precision) if recall is not None and precision is not None else None

    def fpr(label):
        preds = [p for p, lab in zip(y_pred, labels, strict=True) if lab == label]
        return _div(sum(preds), len(preds))

    return {"recall": recall, "precision": precision, "f1": f1, "fpr_safe": fpr("safe"), "fpr_spam": fpr("spam")}


def bootstrap_ci(fn: Callable[[list[int]], float | None], n_items: int, n_boot: int = 1000,
                 seed: int = 0) -> tuple[float, float]:
    rng = random.Random(seed)
    stats = [s for _ in range(n_boot) if (s := fn([rng.randrange(n_items) for _ in range(n_items)])) is not None]
    stats.sort()
    return stats[int(0.025 * (len(stats) - 1))], stats[int(0.975 * (len(stats) - 1))]


def pr_auc(y_true: list[bool], scores: list[float]) -> float:
    from sklearn.metrics import average_precision_score

    return float(average_precision_score(y_true, scores))


def per_family_recall(y_true: list[bool], y_pred: list[bool], families: list[str]) -> dict[str, tuple[float, int]]:
    hits = defaultdict(list)
    for t, p, fam in zip(y_true, y_pred, families, strict=True):
        if t:
            hits[fam].append(p)
    return {fam: (sum(ps) / len(ps), len(ps)) for fam, ps in hits.items()}


def percentile(xs: list[float], q: float) -> float:
    return xs[0] if len(xs) == 1 else quantiles(xs, n=100, method="inclusive")[int(q) - 1]
