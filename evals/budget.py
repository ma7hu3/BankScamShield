"""The $5 cap on paid API calls (Claude and Jev together)."""

from statistics import mean

CAP_USD = 5.00
TRIAL_N = 20


class BudgetError(Exception):
    pass


def allowed(todo_n: int, done_rows: list[dict], spent: float) -> int:
    costed = [r["cost_usd"] for r in done_rows if r["cost_usd"] > 0]  # $0 error rows say nothing about price
    if not costed:
        return min(todo_n, TRIAL_N)
    projected = todo_n * mean(costed)
    if spent + projected > CAP_USD:
        raise BudgetError(f"spent ${spent:.2f} + projected ${projected:.2f} for {todo_n} messages "
                          f"exceeds the ${CAP_USD:.2f} cap")
    return todo_n


def check(spent: float) -> None:
    if spent >= CAP_USD:
        raise BudgetError(f"spent ${spent:.2f} has reached the ${CAP_USD:.2f} cap")
