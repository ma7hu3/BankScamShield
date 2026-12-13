"""Builds reports/EVALUATION.md and its charts from the committed results.

    uv run python -m evals.report
"""

import csv
import re
from collections import Counter
from functools import cache
from pathlib import Path
from statistics import mean

from evals import store
from evals.data import DATASET, REVISION, load_public, load_set
from evals.metrics import bootstrap_ci, confusion, per_family_recall, percentile, pr_auc, rates

REPORTS = Path("reports")
SOURCE = {"jev_rules": "jev", "jev_logreg": "jev"}  # report name -> results file when they differ
SYSTEMS = ("rules", "tfidf_logreg", "jev_rules", "jev_logreg", "crew_llama", "crew_haiku", "crew_sonnet")
RATE_KEYS = ("recall", "precision", "f1", "fpr_safe", "fpr_spam")


@cache
def fit_jev_logreg():
    """Learned weights over Jev's 7 answers: fit on train_2000, threshold on val. None until those rows exist."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import precision_recall_curve

    rows = store.load("jev")

    def xy(set_name):
        msgs = [m for m in load_set(set_name) if (rows.get(m.id) or {}).get("features")]
        return [sorted(rows[m.id]["features"].items()) for m in msgs], [m.is_scam for m in msgs]

    (x_train, y_train), (x_val, y_val) = xy("train_2000"), xy("val")
    if not x_train or not x_val or len(set(y_train)) < 2:
        return None
    clf = LogisticRegression(max_iter=1000, class_weight="balanced")
    clf.fit([[v for _, v in x] for x in x_train], y_train)

    def score(features: dict[str, float]) -> float:
        return float(clf.predict_proba([[v for _, v in sorted(features.items())]])[0, 1])

    precision, recall, thresholds = precision_recall_curve(y_val, [score(dict(x)) for x in x_val])
    f1 = [2 * p * r / (p + r) if p + r else 0.0 for p, r in zip(precision[:-1], recall[:-1], strict=True)]
    return score, float(thresholds[f1.index(max(f1))])


def _rows(system: str) -> dict[str, dict]:
    rows = store.load(SOURCE.get(system, system))
    if system != "jev_logreg":
        return rows
    fitted = fit_jev_logreg()
    if fitted is None:
        return {}
    score, threshold = fitted
    out = {}
    for msg_id, r in rows.items():
        s = score(r["features"]) if r.get("features") else None
        out[msg_id] = {**r, "score": s, "is_scam": None if s is None else s >= threshold}
    return out


def coverage(system: str, set_name: str) -> tuple[int, int]:
    rows, msgs = _rows(system), load_set(set_name)
    return sum(m.id in rows for m in msgs), len(msgs)


def table_rows(system: str, set_name: str) -> dict | None:
    rows, msgs = _rows(system), load_set(set_name)
    if any(m.id not in rows for m in msgs):
        return None
    got = [rows[m.id] for m in msgs]
    y, labels = [m.is_scam for m in msgs], [m.label for m in msgs]
    pred = [bool(r["is_scam"]) for r in got]  # an error (None) is "not flagged": a crash catches no scam
    out = {"n": len(msgs), **rates(y, pred, labels), "confusion": confusion(y, pred)}
    for key in RATE_KEYS:
        out[f"{key}_ci"] = None if out[key] is None else bootstrap_ci(
            lambda idx, k=key: rates([y[i] for i in idx], [pred[i] for i in idx], [labels[i] for i in idx])[k],
            len(msgs))
    scores = [r["score"] for r in got]
    out["pr_auc"] = pr_auc(y, scores) if None not in scores and len(set(y)) == 2 else None
    latencies = [r["latency_s"] for r in got]
    out["p50_s"], out["p95_s"] = percentile(latencies, 50), percentile(latencies, 95)
    out["cost_per_1k"] = mean(r["cost_usd"] for r in got) * 1000
    out["error_rate"] = sum(r["error"] is not None for r in got) / len(got)
    out["family_recall"] = per_family_recall(y, pred, [m.family for m in msgs])
    return out


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower()).strip()


def duplicate_overlap(train_texts: list[str], test_texts: list[str]) -> tuple[int, int]:
    """Test messages that also appear in train: exact (normalised) and near (TF-IDF cosine >= 0.9)."""
    from sklearn.feature_extraction.text import TfidfVectorizer

    seen = {_norm(t) for t in train_texts}
    exact = sum(_norm(t) in seen for t in test_texts)
    vec = TfidfVectorizer(ngram_range=(1, 2))
    train_m, test_m = vec.fit_transform(train_texts), vec.transform(test_texts)
    near = 0
    for start in range(0, test_m.shape[0], 500):
        sims = test_m[start:start + 500] @ train_m.T
        near += int((sims.max(axis=1).toarray().ravel() >= 0.9).sum())
    return exact, near


def data_checks() -> dict:
    from huggingface_hub import hf_hub_download

    splits = {}
    for split in ("train", "val", "test"):
        path = hf_hub_download(DATASET, f"{split}.csv", repo_type="dataset", revision=REVISION)
        with open(path, encoding="utf-8", newline="") as f:
            raw = list(csv.DictReader(f))
        sms = [r for r in raw if r["channel"] == "sms"]
        splits[split] = {"channel": Counter(r["channel"] for r in raw), "origin": Counter(r["origin"] for r in raw),
                         "sms_labels": Counter(r["label"] for r in sms)}
    exact, near = duplicate_overlap([m.text for m in load_public("train")], [m.text for m in load_public("test")])
    return {"splits": splits, "exact_dups": exact, "near_dups": near}


# ---------- rendering ----------

def _fmt(value, ci=None) -> str:
    if value is None:
        return "–"
    return f"{value:.3f}" if ci is None else f"{value:.3f} ({ci[0]:.2f}–{ci[1]:.2f})"


def _table(set_name: str, systems=SYSTEMS) -> tuple[str, dict]:
    head = ("| System | n | Recall | Precision | F1 | FPR safe | FPR spam | PR-AUC | p50 / p95 s | $ per 1k "
            "| Errors |\n|---|---|---|---|---|---|---|---|---|---|---|")
    lines, done = [head], {}
    for system in systems:
        have, n = coverage(system, set_name)
        if have == 0:
            continue
        t = table_rows(system, set_name)
        if t is None:
            lines.append(f"| {system} | incomplete ({have}/{n}) |" + " |" * 9)
            continue
        done[system] = t
        lines.append(f"| {system} | {t['n']} | " + " | ".join(_fmt(t[k], t[f'{k}_ci']) for k in RATE_KEYS)
                     + f" | {_fmt(t['pr_auc'])} | {t['p50_s']:.2f} / {t['p95_s']:.2f} | ${t['cost_per_1k']:.2f} "
                       f"| {t['error_rate']:.1%} |")
    return ("\n".join(lines) if done or len(lines) > 1 else "_No results yet._"), done


def _charts(done: dict) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, ink2, blue = "#191919", "#666666", "#257de0"
    ramp = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
    files = []

    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=150)
    for system, t in done.items():
        lo, hi = t["recall_ci"]
        ax.errorbar(t["cost_per_1k"], t["recall"], yerr=[[t["recall"] - lo], [hi - t["recall"]]],
                    fmt="o", ms=8, color=blue, ecolor=blue, elinewidth=2, capsize=0)
        ax.annotate(system, (t["cost_per_1k"], t["recall"]), xytext=(8, 4), textcoords="offset points",
                    color=ink, fontsize=9)
    ax.set_xscale("symlog", linthresh=0.01)
    right = max(1.0, 3 * max(t["cost_per_1k"] for t in done.values()))
    ax.set_xlim(-0.003, right)  # a hair below $0 so free systems aren't clipped by the axis
    ticks = [t for t in (0, 0.01, 0.1, 1, 10, 100) if t <= right]
    ax.set_xticks(ticks, [f"${t:g}" for t in ticks])
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Cost per 1,000 messages (USD, log scale above $0.01)", color=ink2)
    ax.set_ylabel("Scam recall (95% CI)", color=ink2)
    ax.set_title("Recall vs cost on test_300", color=ink, loc="left")
    ax.grid(color="#e5e5e5", linewidth=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(REPORTS / "cost_vs_recall.png")
    plt.close(fig)
    files.append("cost_vs_recall.png")

    fig, axes = plt.subplots(1, len(done), figsize=(2.3 * len(done), 2.6), dpi=150, squeeze=False)
    for ax, (system, t) in zip(axes[0], done.items(), strict=True):
        c = t["confusion"]
        grid, top = [[c["tp"], c["fn"]], [c["fp"], c["tn"]]], max(c.values()) or 1
        for i in range(2):
            for j in range(2):
                v = grid[i][j]
                shade = ramp[min(int(v / top * (len(ramp) - 1)), len(ramp) - 1)]
                ax.add_patch(plt.Rectangle((j, 1 - i), 0.96, 0.96, color=shade))
                ax.text(j + 0.48, 1.48 - i, str(v), ha="center", va="center", fontsize=10,
                        color="white" if v / top > 0.5 else ink)
        ax.set_xlim(0, 2)
        ax.set_ylim(0, 2)
        ax.set_xticks([0.48, 1.48], ["flagged", "not flagged"], fontsize=7, color=ink2)
        ax.set_yticks([1.48, 0.48], ["scam", "not scam"], fontsize=7, color=ink2)
        ax.tick_params(length=0)
        ax.set_title(system, fontsize=9, color=ink)
        for s in ax.spines.values():
            s.set_visible(False)
    fig.tight_layout()
    fig.savefig(REPORTS / "confusion_test_300.png")
    plt.close(fig)
    files.append("confusion_test_300.png")
    return files


def main() -> None:
    REPORTS.mkdir(exist_ok=True)
    out = ["# BankScamShield evaluation", "",
           "_Generated by `uv run python -m evals.report` from `evals/results/`. Do not edit by hand._", "",
           "## How to read this", "",
           "- **Positive = scam.** `safe` and `spam` are both negatives; false alarms on each are shown separately.",
           "- **Every rate has a 95% bootstrap confidence interval** (1,000 resamples). Small samples are wide.",
           ("- **Public links are masked as `<URL>`**, so `rules` (the link and sender checks) can't see domains on "
           "public messages. Its real test is the SG and adversarial slices, which keep real links."),
           "- **Errors** (API failures, unreadable verdicts) count as *not flagged*.",
           ("- `jev_rules` is Jev's 7 signals through a hand-written decision table; `jev_logreg` learns weights "
           "for the same signals (fitted on train_2000, threshold on val). Both use the same API calls."), ""]

    headline, done300 = _table("test_300", [s for s in SYSTEMS if s != "crew_sonnet"])
    out += ["## Headline: test_300 (stratified sample of the public test set)", "", headline, ""]
    out += ["## test_50 (includes Sonnet)", "", _table("test_50")[0], ""]
    out += ["## Full public test set (1,558 SMS)", "",
            _table("test", ("rules", "tfidf_logreg", "jev_rules", "jev_logreg"))[0], ""]
    try:
        out += ["## Singapore slice", "", _table("sg")[0], ""]
    except ValueError as e:
        out += ["## Singapore slice", "", f"_Pending verification: {str(e).count('sg-')} rows not yet checked (see `evals/data/SG_SLICE.md`)._", ""]
    out += ["## Prompt-injection slice (all scams)", "", _table("adversarial")[0], ""]

    if done300:
        families = sorted({f for t in done300.values() for f in t["family_recall"]})
        out += ["## Recall by scam family (test_300)", "",
                "| Family | n | " + " | ".join(done300) + " |", "|---|---|" + "---|" * len(done300)]
        for fam in families:
            n = next(t["family_recall"][fam][1] for t in done300.values() if fam in t["family_recall"])
            out.append(f"| {fam} | {n} | " + " | ".join(
                f"{t['family_recall'][fam][0]:.2f}" if fam in t["family_recall"] else "–" for t in done300.values())
                + " |")
        out += [""] + [f"![{f}]({f})" for f in _charts(done300)] + [""]

    checks = data_checks()
    out += ["## Data checks", "", f"Dataset `{DATASET}` at revision `{REVISION}`.", "",
            "| Split | Channels | Origin | SMS labels |", "|---|---|---|---|"]
    for split, s in checks["splits"].items():
        out.append(f"| {split} | {dict(s['channel'])} | {dict(s['origin'])} | {dict(s['sms_labels'])} |")
    out += ["", (f"- Test SMS that also appear in train SMS: **{checks['exact_dups']} exact** (case and whitespace "
                f"ignored), **{checks['near_dups']} near-duplicates** (TF-IDF cosine ≥ 0.9)."), "",
            "## Spend", "", f"Total paid API spend so far: **${store.total_spend():.4f}** of the $5.00 cap.", ""]
    (REPORTS / "EVALUATION.md").write_text("\n".join(out), encoding="utf-8")
    print(f"wrote {REPORTS / 'EVALUATION.md'}")


if __name__ == "__main__":
    main()
