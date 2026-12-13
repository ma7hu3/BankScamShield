"""Score one system on one eval set, resuming where the last run stopped.

    uv run python -m evals.run --system crew_haiku --set test_1000 [--limit N] [--retry-errors]
"""

import argparse
import sys
import time
from statistics import mean

from evals import budget, store
from evals.data import SETS, load_set
from evals.store import Prediction
from evals.systems import NAMES, RateLimited, get

RATE_LIMIT_TRIES, RATE_LIMIT_SLEEP_S, MAX_ERRORS_IN_ROW = 3, 20, 3


def _predict(system, msg, sleep) -> Prediction | None:
    for attempt in range(RATE_LIMIT_TRIES):
        start = time.perf_counter()
        try:
            pred = system.predict(msg.text, msg.sender)
        except RateLimited:
            if attempt + 1 < RATE_LIMIT_TRIES:
                sleep(RATE_LIMIT_SLEEP_S)
            continue
        except Exception as e:  # noqa: BLE001 -- any provider failure becomes an error row, never a "no"
            pred = Prediction(is_scam=None, error=f"{type(e).__name__}: {e}"[:500])
        pred.latency_s = time.perf_counter() - start
        return pred
    return None


def run(system, set_name: str, limit: int | None = None, retry_errors: bool = False, sleep=time.sleep) -> int:
    if retry_errors:
        print(f"dropped {store.drop_errors(system.name)} error rows")
    done = store.load(system.name)
    todo = [m for m in load_set(set_name) if m.id not in done][:limit]
    spent = store.total_spend()
    if system.paid:
        try:
            todo = todo[: budget.allowed(len(todo), list(done.values()), spent)]
        except budget.BudgetError as e:
            print(f"refused: {e}")
            return 2
        if len(todo) <= budget.TRIAL_N and not any(r["cost_usd"] > 0 for r in done.values()):
            print(f"trial run: first {len(todo)} messages only")

    code, errors_in_row, new = 0, 0, []
    for msg in todo:
        if system.paid:
            try:
                budget.check(spent)
            except budget.BudgetError as e:
                print(f"stopped: {e}")
                code = 2
                break
        pred = _predict(system, msg, sleep)
        if pred is None:
            print("stopped: still rate-limited after retries; rerun later to resume")
            code = 2
            break
        if system.paid and pred.error is None and pred.cost_usd == 0:
            print("stopped: a paid call reported $0, so cost tracking is broken; nothing recorded")
            code = 2
            break
        store.append(system.name, msg.id, pred)
        new.append(pred)
        spent += pred.cost_usd
        errors_in_row = errors_in_row + 1 if pred.error else 0
        if errors_in_row >= MAX_ERRORS_IN_ROW:
            print(f"stopped: {MAX_ERRORS_IN_ROW} errors in a row, last: {pred.error}")
            code = 2
            break

    errors = sum(p.error is not None for p in new)
    per_msg = mean(p.cost_usd for p in new) if new else 0.0
    print(f"{system.name} on {set_name}: {len(new)} new rows, {errors} errors, "
          f"${per_msg:.5f}/message, total spend ${spent:.4f}")
    return code


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--system", required=True, choices=NAMES)
    ap.add_argument("--set", required=True, choices=SETS, dest="set_name")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--retry-errors", action="store_true")
    args = ap.parse_args()
    return run(get(args.system), args.set_name, args.limit, args.retry_errors)


if __name__ == "__main__":
    sys.exit(main())
