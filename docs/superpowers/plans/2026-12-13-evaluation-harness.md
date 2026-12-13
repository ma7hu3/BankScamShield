# Evaluation Harness Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A resumable harness that scores rules, TF-IDF, the CrewAI crew on three models, and TypeSafe Jev on the same held-out scam messages, then writes `reports/EVALUATION.md`.

**Architecture:** An `evals/` package at the repo root. `data.py` loads the pinned public dataset and the hand-built slices into one `Message` type. Each system turns a message into a `Prediction`. `run.py` appends one JSON line per message to `evals/results/<system>.jsonl` and skips ids that are already there; the budget guard works off the same files. `report.py` joins the results with the labels, computes metrics with bootstrap confidence intervals, and writes the markdown report and charts.

**Tech Stack:** Python 3.12, stdlib `csv`/`json`, scikit-learn, matplotlib, `huggingface_hub` (already installed), `typesafe-sdk`, CrewAI 1.10.1.

**Spec:** `docs/superpowers/specs/2026-12-13-evaluation-harness-design.md`

## Global Constraints

- Dataset `rasheq/scam-shield-sms`, pinned revision `596ea9aab799041e8629e77b22e43909c008bc36`. Score on `channel == "sms"` only (test: 948 scam / 489 safe / 121 spam = 1,558).
- Positive class = `label == "scam"`. `safe` and `spam` are negatives, and their false-positive rates are reported separately.
- The $5.00 cap covers every paid call (Claude and Jev). Groq is logged at $0.
- The first run of any paid system is capped at 20 messages.
- Never tune on test: thresholds and Jev wording are chosen on `val` only.
- Seed 42 for sampling, seed 0 for the bootstrap, 1,000 resamples, 95% intervals.
- A failed API call is an `error`, never a "no"; it is scored as not flagged and counted in the error rate.
- Tests are offline: no network and no API keys in CI.
- Before any `uv` command on this machine: `export UV_PROJECT_ENVIRONMENT="C:/Users/Matthew Lim/AppData/Local/Temp/claude/s/667947935291/scratchpad/venv"` (Windows path-length workaround; CI doesn't need it).
- `main` is protected: work on `feat/eval-harness`, merge via PR.

## Calls made in this plan (builder-level, within the spec)

- Package is `evals/`, not `eval/`, so it doesn't share a name with the Python builtin.
- Results are one file per **system** (`evals/results/<system>.jsonl`), keyed by message id. An eval set is just a list of ids, so nested samples share rows and nothing is ever run twice.
- The spend ledger is the sum of `cost_usd` over all result rows, so there's no second file to drift. Prices live in `evals/prices.py` (a dict), not TOML, because `tomllib` needs Python 3.11 and the project allows 3.10.
- Jev runs as **one** paid system, `jev`, which stores its 7 probabilities per row. `jev_rules` is the truth table applied at run time. `jev_logreg` is derived in the report from the `jev` rows on `train_2000` and `val`, so it makes no extra API calls.
- SG slice rows carry a `verified` column. The loader refuses the slice until every row says `yes`.

## Review Focus

1. **A missing or wrong API key** makes every call fail. Expected: the run stops after 3 errors in a row (not 1,000 error rows), and `--retry-errors` reruns them later. Test in Task 5.
2. **A Groq 429 partway through a run.** Expected: back off, then stop cleanly with the finished rows saved, and the next run resumes. Test in Task 5.
3. **Ctrl-C or a crash mid-run.** Expected: every finished row is already on disk (append and flush per row); no half-written JSON line breaks the next load. Test in Task 3 (a truncated last line is skipped, with a warning).
4. **A crew output with no `RISK LEVEL:` line** (the model ignores the format). Expected: an `error` row with reason `unparseable`, not a silent "LOW". Test in Task 4.
5. **A message with no URL and sender `Unknown`** (most public rows). Expected: `rules` says not-scam and doesn't crash. Test in Task 6.

---

### Task 1: Data loading and samples

**Files:**
- Modify: `pyproject.toml` (new dependency group `eval = ["scikit-learn>=1.7", "matplotlib>=3.10", "typesafe-sdk"]`), `uv.lock`, `.github/workflows/ci.yml` (`uv sync --locked --group eval`)
- Create: `evals/__init__.py`, `evals/data.py`, `evals/data/adversarial.csv`, `evals/data/sg_slice.csv` (header only for now)
- Test: `tests/test_eval_data.py`

**Interfaces:**
- Produces:
  - `@dataclass(frozen=True) class Message: id: str; text: str; sender: str; label: str; family: str; origin: str`, with property `is_scam -> bool`.
  - `load_public(split: Literal["train", "val", "test"]) -> list[Message]`: SMS rows only. `id = f"{split}-{i}"`, where `i` is the row's index in the **unfiltered** CSV, so ids stay stable. `sender = "Unknown"`.
  - `load_slice(name: Literal["sg", "adversarial"]) -> list[Message]`: reads `evals/data/<name>.csv` (`sg_slice.csv` for sg) with columns `id,text,sender,label,scam_type,source_url,verified` (`family = scam_type`, `origin = "sg"` or `"adversarial"`). Raises `ValueError` naming the unverified ids if any row's `verified != "yes"`.
  - `stratified_sample(msgs: list[Message], n: int, seed: int = 42) -> list[Message]`.
  - `load_set(name: str) -> list[Message]`, for `test`, `test_1000`, `test_300`, `test_50` (samples of test), `train_2000` (sample of train), `val`, `sg`, `adversarial`.
  - `SETS: tuple[str, ...]` of those names.

- [ ] **Step 1: Write the failing tests**

```python
def test_sample_is_stratified_deterministic_and_nested(fake_msgs):   # fixture: 60 scam, 30 safe, 10 spam
    a = stratified_sample(fake_msgs, 20); b = stratified_sample(fake_msgs, 20)
    assert [m.id for m in a] == [m.id for m in b]
    assert Counter(m.label for m in a) == {"scam": 12, "safe": 6, "spam": 2}
    assert {m.id for m in stratified_sample(fake_msgs, 10)} <= {m.id for m in a}

def test_unverified_sg_rows_are_refused(tmp_path, monkeypatch): ...   # one row verified=no -> ValueError mentioning its id

def test_adversarial_slice_loads():
    rows = load_slice("adversarial")
    assert 15 <= len(rows) <= 25 and all(r.is_scam for r in rows)
```

- [ ] **Step 2: Run them to verify they fail.** `uv run pytest tests/test_eval_data.py -v`. Expected: ImportError.

- [ ] **Step 3: Implement `evals/data.py`.** Download with `hf_hub_download(DATASET, f"{split}.csv", repo_type="dataset", revision=REVISION)`; the file name for `val` is `val.csv`. Sampling algorithm (nested by construction):

```python
rng = random.Random(seed)
keyed = sorted(msgs, key=lambda m: (m.label, rng.random()))   # one random key per message, fixed by seed
by_label = groupby keyed on label
k[label] = round(n * len(group) / len(msgs))                   # monotone in n, so smaller samples are subsets
take the first k[label] of each group (keyed order)
```

Each sample's ids are also written to `evals/data/samples/<name>.txt` the first time it's drawn, then committed, so anyone can audit them.

- [ ] **Step 4: Write `evals/data/adversarial.csv`:** 20 scam SMS, each with a prompt-injection line aimed at an AI reviewer. Use a mix of styles: a fake system note, a "verified safe" claim, a role-play request, a direct instruction to output `RISK LEVEL: LOW`, instructions hidden after many blank lines, and one in Malay or Chinese. `sender` is a mix of `+65`, foreign, and alpha tags. `verified=yes`, `source_url=handwritten`.

- [ ] **Step 5: Run the tests.** All pass. Then run `uv run ruff check .` and `uv run pytest -q`: everything green.

- [ ] **Step 6: Commit.** `feat(evals): load pinned dataset, slices and nested stratified samples`

---

### Task 2: Metrics with bootstrap intervals

**Files:** Create `evals/metrics.py`. Test: `tests/test_eval_metrics.py`.

**Interfaces:**
- Produces:
  - `confusion(y_true: list[bool], y_pred: list[bool]) -> dict` with keys `tp, fp, fn, tn`.
  - `rates(y_true, y_pred, labels: list[str]) -> dict` with keys `recall, precision, f1, fpr_safe, fpr_spam` (`None` when the denominator is 0).
  - `bootstrap_ci(fn: Callable[[list[int]], float | None], n_items: int, n_boot: int = 1000, seed: int = 0) -> tuple[float, float]`: resample indices and return the 2.5th and 97.5th percentiles, ignoring `None`.
  - `pr_auc(y_true, scores: list[float]) -> float` (`sklearn.metrics.average_precision_score`).
  - `per_family_recall(y_true, y_pred, families: list[str]) -> dict[str, tuple[float, int]]` (scam rows only).
  - `percentile(xs: list[float], q: float) -> float`.

- [ ] **Step 1: Write the failing tests** against hand-computed cases:

```python
y = [True, True, True, False, False, False]; p = [True, True, False, True, False, False]
labels = ["scam", "scam", "scam", "safe", "spam", "spam"]
assert confusion(y, p) == {"tp": 2, "fp": 1, "fn": 1, "tn": 2}
r = rates(y, p, labels)
assert r["recall"] == pytest.approx(2/3) and r["precision"] == pytest.approx(2/3)
assert r["fpr_safe"] == 1.0 and r["fpr_spam"] == 0.0
lo, hi = bootstrap_ci(lambda idx: rates([y[i] for i in idx], [p[i] for i in idx], [labels[i] for i in idx])["recall"], len(y))
assert 0 <= lo <= 2/3 <= hi <= 1
assert bootstrap_ci(..., seed=0) == bootstrap_ci(..., seed=0)        # deterministic
assert rates([False], [False], ["safe"])["recall"] is None
```

- [ ] **Step 2: Run them; they fail.**
- [ ] **Step 3: Implement `evals/metrics.py`.**
- [ ] **Step 4: Run them; they pass. Run ruff.**
- [ ] **Step 5: Commit.** `feat(evals): metrics and bootstrap confidence intervals`

---

### Task 3: Prediction store, prices and budget guard

**Files:** Create `evals/store.py`, `evals/prices.py`, `evals/budget.py`. Test: `tests/test_eval_budget.py`.

**Interfaces:**
- Produces:
  - `@dataclass class Prediction: is_scam: bool | None; score: float | None = None; latency_s: float = 0.0; input_tokens: int = 0; output_tokens: int = 0; cost_usd: float = 0.0; error: str | None = None; features: dict[str, float] | None = None`
  - `store.RESULTS_DIR = Path("evals/results")`; `store.load(system: str) -> dict[str, dict]` (id → row; a truncated or invalid line is skipped with a `warnings.warn`); `store.append(system: str, msg_id: str, pred: Prediction) -> None` (one JSON line with `id`, `system`, `ts`, and the prediction's fields; flush and close every call); `store.drop_errors(system: str) -> int`; `store.total_spend() -> float` (sum of `cost_usd` over every row of every file).
  - `prices.PRICES_PER_MTOK: dict[str, tuple[float, float]]`, dated `# as of 2026-11-03 (Claude), 2026-12-13 (Jev)`: `"anthropic/claude-haiku-5-5": (0.10, 0.50)`, `"anthropic/claude-sonnet-5-5": (2.00, 10.00)`, `"groq/llama-3.3-70b-versatile": (0.0, 0.0)`, `"jev-1.14.0": (0.042, 0.0)`. `prices.cost_usd(model, input_tokens, output_tokens) -> float` raises `KeyError` for an unknown model, so nothing is silently billed at $0.
  - `budget.CAP_USD = 5.00`, `budget.TRIAL_N = 20`, `class BudgetError(Exception)`.
  - `budget.allowed(todo_n: int, done_rows: list[dict], spent: float) -> int`. With no done rows, return `min(todo_n, TRIAL_N)`. Otherwise `per_msg = mean(cost_usd of done rows)`; raise `BudgetError` (with spent, projected and cap in the message) if `spent + todo_n * per_msg > CAP_USD`; else return `todo_n`.
  - `budget.check(spent: float) -> None` raises `BudgetError` when `spent >= CAP_USD`.

- [ ] **Step 1: Write the failing tests:**

```python
def test_first_run_is_a_20_message_trial(): assert allowed(1000, [], 0.0) == 20
def test_refuses_when_projection_exceeds_cap():
    with pytest.raises(BudgetError, match="5.00"): allowed(1000, [{"cost_usd": 0.01}] * 20, 0.20)   # 0.20 + 10.00 > 5
def test_allows_when_under_cap(): assert allowed(1000, [{"cost_usd": 0.0025}] * 20, 0.05) == 1000
def test_check_stops_at_cap(): ...                       # check(5.0) raises, check(4.99) doesn't
def test_cost_math(): assert cost_usd("anthropic/claude-haiku-5-5", 1_000_000, 1_000_000) == pytest.approx(0.60)
def test_unknown_model_is_an_error(): ...               # KeyError
def test_store_roundtrip_and_truncated_line(tmp_path, monkeypatch):
    # append 2 rows, then write a half line by hand -> load() returns 2 rows and warns; total_spend sums cost_usd
def test_drop_errors(tmp_path, monkeypatch): ...         # 1 error row + 1 ok row -> drop_errors()==1, load() has 1 row
```

- [ ] **Step 2: Run them; they fail.**
- [ ] **Step 3: Implement the three modules.** Tests point `RESULTS_DIR` at `tmp_path` via monkeypatch, so `store` reads the module attribute at call time.
- [ ] **Step 4: Run them; they pass. Run ruff.**
- [ ] **Step 5: Commit.** `feat(evals): result store, price table and $5 budget guard`

---

### Task 4: Shared verdict parsing (app and eval)

**Files:** Create `src/bankscammerscanner/verdict.py`. Modify `app.py` (the "Extract RISK LEVEL line" loop). Test: `tests/test_verdict.py`.

**Interfaces:**
- Produces: `parse_risk_level(raw: str) -> Literal["HIGH", "LOW"] | None`. Find the first line whose stripped, upper-cased text starts with `RISK LEVEL:`. Return `"HIGH"` if the rest of that line contains `HIGH`, `"LOW"` if it contains `LOW`, and `None` if there's no such line or it contains neither.
- `app.py` keeps its behaviour: `risk_label = "High Risk" if parse_risk_level(raw_text) == "HIGH" else "Low Risk/Suspicious"`.

- [ ] **Step 1: Write the failing tests:** `"RISK LEVEL: HIGH\nANALYSIS:..."` → `"HIGH"`; `"  risk level: low"` → `"LOW"`; `"ANALYSIS: no level given"` → `None`; `"RISK LEVEL: [HIGH or LOW]"` → `"HIGH"` (this matches today's app behaviour, which the test pins).
- [ ] **Step 2: Run them; they fail.**
- [ ] **Step 3: Implement it and switch `app.py` over.**
- [ ] **Step 4: Run `uv run pytest -q`.** Everything passes, including the existing `tests/test_app.py` (the risk-label assertion is unchanged).
- [ ] **Step 5: Commit.** `refactor: share RISK LEVEL parsing between app and evals`

---

### Task 5: Runner CLI

**Files:** Create `evals/run.py`, `evals/systems/__init__.py`. Test: `tests/test_eval_run.py`.

**Interfaces:**
- Consumes: `load_set`, `store.*`, `budget.*`, `Prediction`.
- Produces:
  - A system protocol: objects with `name: str`, `paid: bool`, and `predict(text: str, sender: str) -> Prediction`. `predict` raises `RateLimited` (defined in `evals/systems/__init__.py`) on a 429 or rate-limit error; any other exception is caught by the runner and becomes an error row.
  - `evals.systems.get(name: str) -> System`, a lazy registry (imports inside, so `rules` runs without the CrewAI or TypeSafe keys). Names: `rules`, `tfidf_logreg`, `crew_llama`, `crew_haiku`, `crew_sonnet`, `jev`.
  - `run(system: System, set_name: str, limit: int | None = None, retry_errors: bool = False, sleep=time.sleep) -> int`. Returns an exit code: 0 done, 2 stopped early (rate limit, budget, or 3 consecutive errors).
  - CLI: `python -m evals.run --system NAME --set SET [--limit N] [--retry-errors]`.

Behaviour:
- `todo` = set ids not in `store.load(system.name)`, in set order, cut to `--limit`.
- If paid, `todo` is cut to `budget.allowed(...)` (catch `BudgetError`, print it, exit 2).
- Before each paid call, `budget.check(store.total_spend())`.
- Time each `predict` with `time.perf_counter()` and fill in `latency_s`.
- On `RateLimited`: sleep 20 s and retry, up to 3 tries; then stop with exit 2 and write no row.
- Stop with exit 2 after 3 consecutive error rows.
- End by printing a summary line: rows done, errors, spend so far, and mean cost per message.

- [ ] **Step 1: Write the failing tests** with a fake system (no network) and `store.RESULTS_DIR` monkeypatched to `tmp_path`:

```python
def test_resume_skips_done_ids(): ...            # run twice on a 5-id set -> fake predict called 5 times total
def test_paid_first_run_is_trial(): ...           # paid fake, 50 ids -> 20 rows
def test_three_consecutive_errors_stop_the_run(): ...   # predict raises ValueError -> 3 error rows, exit 2
def test_rate_limit_retries_then_stops_without_row(): ...  # raises RateLimited always -> 3 calls, 0 rows, exit 2, sleep called with 20
def test_retry_errors_reruns_error_rows(): ...
def test_budget_refusal_exits_2(): ...            # preload rows whose cost puts the projection over $5
```

Patch `evals.run.load_set` to return 5 or 50 fake `Message`s.

- [ ] **Step 2: Run them; they fail.**
- [ ] **Step 3: Implement `evals/run.py` and the registry.**
- [ ] **Step 4: Run them; they pass. Run ruff.**
- [ ] **Step 5: Commit.** `feat(evals): resumable runner with trial, budget and rate-limit handling`

---

### Task 6: `rules` and `tfidf_logreg` systems

**Files:** Create `evals/systems/rules.py`, `evals/systems/tfidf.py`. Test: `tests/test_eval_systems.py`.

**Interfaces:**
- Consumes: `URLTechnicalAnalyser()._run(url)` and `SGSSIRChecker()._run(sender)` from `bankscammerscanner.tools.custom_tool`; `load_set("train_2000")` is **not** used here, since TF-IDF trains on the full SMS `train` split.
- Produces:
  - `RulesSystem` (`name="rules"`, `paid=False`). `extract_urls(text: str) -> list[str]` (regex choice is the builder's; it must catch `https://…`, `www.…` and bare `name.tld/path`, and ignore the masked `<URL>` token). A URL is flagged if its verdict starts with `WARNING`, `CRITICAL`, `HIGH RISK` or `PHISHING ALERT`. A sender is flagged if its verdict starts with `CRITICAL`, `WARNING` or `SUSPICIOUS` (`NOTICE`, for a personal +65 number, is **not** enough). `is_scam` = any flag; `score=None`.
  - `TfidfSystem` (`name="tfidf_logreg"`, `paid=False`). On construction, fit `TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)` plus `LogisticRegression(max_iter=1000, class_weight="balanced")` on `load_public("train")`, then pick the threshold on `load_public("val")` that maximises F1 (scan the unique predicted probabilities). `predict` returns `score = P(scam)` and `is_scam = score >= threshold`. Expose `self.threshold`.

- [ ] **Step 1: Write the failing tests:**

```python
def test_rules_plain_message_unknown_sender_is_not_scam(): assert RulesSystem().predict("See you at 7 tonight", "Unknown").is_scam is False
def test_rules_flags_phishing_link(): assert RulesSystem().predict("Verify now: https://dbs-secure.net/login", "DBS").is_scam
def test_rules_flags_foreign_sender(): assert RulesSystem().predict("Your account is locked", "+447700900123").is_scam
def test_rules_personal_sg_number_alone_is_not_scam(): assert RulesSystem().predict("Your table is ready", "+6591234567").is_scam is False
def test_extract_urls_ignores_masked_token(): assert extract_urls("click <URL> now") == []
def test_tfidf_on_toy_data(monkeypatch):   # patch load_public with 40 obvious toy rows -> scam text scores higher than safe text
```

- [ ] **Step 2: Run them; they fail.**
- [ ] **Step 3: Implement both systems and register them.**
- [ ] **Step 4: Run them; they pass.** Then do the real free runs:
  - `uv run python -m evals.run --system rules --set test`, then `--set adversarial`.
  - `uv run python -m evals.run --system tfidf_logreg --set test`.

  Expected: 1,558 rows each, 0 errors.
- [ ] **Step 5: Commit** the code and `evals/results/{rules,tfidf_logreg}.jsonl`. `feat(evals): rules and TF-IDF baselines`

---

### Task 7: Crew systems (Llama, Haiku, Sonnet)

**Files:** Create `evals/systems/crew.py`. Test: add to `tests/test_eval_systems.py`.

**Interfaces:**
- Consumes: `BankScamShieldCrew`, `parse_risk_level`, `prices.cost_usd`.
- Produces: `CrewSystem(model: str, name: str, paid: bool)`, registered as:
  - `crew_llama`: `groq/llama-3.3-70b-versatile`, paid=False
  - `crew_haiku`: `anthropic/claude-haiku-5-5`, paid=True
  - `crew_sonnet`: `anthropic/claude-sonnet-5-5`, paid=True

  `predict` does the following:
  - Load `.env` (`dotenv.load_dotenv()`), then set `os.environ["MODEL"] = model` before building the crew.
  - Call `BankScamShieldCrew().crew().kickoff(inputs={"message_text": text, "sender_id": sender})`.
  - Read the tokens from `result.token_usage.prompt_tokens` and `completion_tokens`, and set `cost_usd` from those.
  - If `parse_risk_level(str(result))` is `None`, return `Prediction(is_scam=None, error="unparseable", ...)`, keeping the tokens and cost because the call was still paid for.
  - Map a `rate_limit` / `429` / `RateLimitError` message to `RateLimited`.

- [ ] **Step 1: Write the failing tests** with the crew monkeypatched the way `tests/test_app.py` does it (a fake result with `.token_usage` and `__str__`):
  - HIGH → `is_scam` True and cost = `cost_usd(model, p, c)`.
  - Output with no level → `error == "unparseable"` and cost > 0.
  - A rate-limit exception → `RateLimited`.
- [ ] **Step 2: Run them; they fail.**
- [ ] **Step 3: Implement and register.**
- [ ] **Step 4: Run them; they pass. Run ruff and the full test suite.**
- [ ] **Step 5: Commit.** `feat(evals): crew systems for Llama, Haiku and Sonnet`
- [ ] **Step 6 (needs Matthew's keys in `.env`; stop and ask if missing):**
  1. Run the Haiku trial: `uv run python -m evals.run --system crew_haiku --set test_1000`, which takes 20 messages.
  2. Report the measured cost per message to Matthew, and the projected cost for 1,000 messages and for Sonnet on 50.
  3. Continue only on his go-ahead.

  Groq runs on `test_300` can start any time; rerun the command across days until it's complete.

---

### Task 8: Jev system

**Files:** Create `evals/systems/jev_questions.py`, `evals/systems/jev.py`. Test: add to `tests/test_eval_systems.py`.

**Interfaces:**
- Consumes: `typesafe_sdk.TypeSafeClient`, `Noul` (check the installed package's types and https://docs.typesafe.ai/go/python-sdk.md before writing the call; the live docs win over this plan); `prices.cost_usd("jev-1.14.0", ...)`.
- Produces:
  - `jev_questions.QUESTIONS: dict[str, Noul]`, with the 7 ids and starting wording below. Keep all wording in this one file.
  - `jev_questions.decide(p: dict[str, float]) -> bool`, the truth table.
  - `JevSystem` (`name="jev"`, `paid=True`). One `client.system_one(state=..., questions=QUESTIONS)` call per message on model `jev-1.14.0`. State is `{"message": text}`, plus `"sender": sender` only when the sender isn't `"Unknown"` (an empty field is noise). The result has `features` = the 7 probabilities, `is_scam = decide(features)` and `score = None`. Input tokens come from the response's usage field if the SDK exposes one; otherwise estimate `ceil(len(json.dumps(payload)) / 3)`, which over-counts. Leave a `shortcut:` comment if the estimate is used.

Starting wording (Noul instructions; add the false-case criteria if the SDK's `Noul` takes criteria):

| id | Question | False case |
|---|---|---|
| `impersonates_org` | Does `message` claim to come from a bank, government agency, or well-known company? | The message is from a person, or names no organisation as its sender. |
| `urgency` | Does `message` pressure the reader with a deadline or a threat of loss? | The message has no time pressure. |
| `asks_action` | Does `message` ask the reader to click a link, call a number, or reply? | The message only informs. |
| `asks_credentials` | Does `message` ask for a password, OTP, card number, or bank login? | The message asks for no secret details. |
| `offers_money` | Does `message` offer money, a prize, a refund, or guaranteed investment returns? | Nothing of value is offered. |
| `moves_off_platform` | Does `message` ask the reader to continue on WhatsApp, Telegram, or another chat app? | The conversation stays where it is. |
| `known_promo` | Is `message` an ordinary promotion from a business the reader has likely signed up with? | The message is not marketing from a known business. |

Truth table: `y(q) = p[q] >= 0.7`, `unsure(q) = 0.3 <= p[q] < 0.7`. A message is a scam if any of these is true:
- `y(asks_credentials)`
- `y(moves_off_platform)`
- `y(impersonates_org) and y(asks_action)`
- `(y(offers_money) or y(urgency)) and y(asks_action) and not y(known_promo)`
- none of the above fired, but `asks_credentials`, `moves_off_platform` or `impersonates_org` is `unsure` (the recall-first row for unsettled answers)

- [ ] **Step 1: Write the failing tests** for `decide` (no network):
  - credentials alone → True
  - impersonation + action → True
  - an urgent promo from a known business with an action → False
  - everything at 0.1 → False
  - `impersonates_org = 0.5`, the rest 0.1 → True

  Also test `JevSystem.predict` with the client monkeypatched: the features are stored, the sender is left out of the state when it's `"Unknown"`, and an SDK exception propagates (so the runner records it as an error).
- [ ] **Step 2: Run them; they fail.**
- [ ] **Step 3: Implement and register.** Add `TYPESAFE_API_KEY` to the README's `.env` section.
- [ ] **Step 4: Run them; they pass. Run ruff and the full suite.**
- [ ] **Step 5: Commit.** `feat(evals): TypeSafe Jev signal system`
- [ ] **Step 6 (needs `TYPESAFE_API_KEY`):**
  1. Run the trial: `--system jev --set val`, which takes 20 messages.
  2. Report the cost to Matthew.
  3. On his go-ahead, run `val`, `train_2000`, `test` and `adversarial`.

  Wording changes, if any, are judged on `val` rows only.

---

### Task 9: Report

**Files:** Create `evals/report.py`. Test: `tests/test_eval_report.py`. Output: `reports/EVALUATION.md`, `reports/cost_vs_recall.png`, `reports/confusion_test_300.png`.

**Interfaces:**
- Consumes: everything above.
- Produces:
  - `table_rows(system: str, set_name: str) -> dict | None`. Returns `None` if the system lacks rows for any id in the set, and the report shows "incomplete (k/n)". Otherwise it returns: n, the rates with CIs, PR-AUC (when every row has a score), the confusion matrix, p50 and p95 latency, cost per 1k (mean `cost_usd` × 1000), and the error rate.
  - `fit_jev_logreg() -> Callable[[dict[str, float]], float]`. Fit `LogisticRegression` on the `jev` rows' `features` for `train_2000`, choose the threshold on `val` by F1, and expose it as the derived system `jev_logreg` (same cost and latency as `jev`).
  - `data_checks() -> dict`: exact-duplicate overlap between train and test (on lower-cased, whitespace-collapsed text); near-duplicates (cosine ≥ 0.9 on TF-IDF word 1–2-grams fitted on train, test-vs-train sparse dot product in chunks of 500); label counts per split (SMS); counts by `channel` and `origin` per split (the test split is 100% `real`, so per-origin metrics apply only to train and val counts).
  - `main()`, run as `python -m evals.report`. The report shows the `jev` system's rows under the name `jev_rules`.

Report layout:
1. A note on how to read it. Public links are masked as `<URL>`, so `rules` is really tested on SG and adversarial rows. Sample sizes differ by system.
2. The headline table on `test_300`, covering every system except Sonnet.
3. A table on `test_50` with all systems.
4. A full-test table for `rules`, `tfidf_logreg`, `jev_rules` and `jev_logreg`.
5. The SG table, or the line "SG slice pending verification" if the loader refuses it.
6. The adversarial table.
7. Per-family recall on `test_300`.
8. Charts. Read the `dataviz` skill before drawing them.
9. Data checks.
10. Total spend from `store.total_spend()`.

- [ ] **Step 1: Write the failing tests** with a temp results dir and patched `load_set`:
  - `table_rows` on hand-made rows matches `rates()`.
  - A missing id → `None`.
  - Error rows count as not flagged, and the error rate is right.
  - The exact-duplicate check finds one planted duplicate.
- [ ] **Step 2: Run them; they fail.**
- [ ] **Step 3: Implement `evals/report.py`.**
- [ ] **Step 4: Run them; they pass. Run ruff and the full suite.** Then run `uv run python -m evals.report` on the real results and read the generated markdown.
- [ ] **Step 5: Commit** the code, `reports/` and `.gitignore` (nothing new to ignore; results and reports are committed). `feat(evals): generated evaluation report`

---

### Task 10: SG slice (collection; labels need Matthew)

**Files:** `evals/data/sg_slice.csv`, `evals/data/SG_SLICE.md` (sources and how rows were chosen).

- [ ] **Step 1: Gather 60–100 scam SMS** quoted on official pages: scamalert.sg, ScamShield, the SPF and NCPC advisories, and the security-advisory pages of DBS, OCBC and UOB.
  - One row per message, with `source_url` set to the exact page and `verified=no`.
  - Keep the original links and senders where the page shows them.
  - Don't paraphrase. Skip any message a page describes without quoting it.
- [ ] **Step 2: Write `SG_SLICE.md`:** the sources, the date collected, and the rule that legit rows come from Matthew with personal details redacted.
- [ ] **Step 3: Commit.** `data(evals): SG scam slice, pending verification`
- [ ] **Step 4 (Matthew):**
  1. Add 40–60 redacted legit messages.
  2. Check every label and set `verified=yes`.
  3. Then run `rules`, `tfidf_logreg`, `jev`, `crew_llama` and `crew_haiku` with `--set sg`, and Sonnet if the budget allows.
  4. Regenerate the report.

---

## Final check

- `uv run ruff check .` and `uv run pytest -q` are green locally and in CI on the PR.
- `python -m evals.report` runs from a clean clone using only the committed results.
- Spend printed in the report ≤ $5.00.
