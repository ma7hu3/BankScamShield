"""Results: one JSON line per message in evals/results/<system>.jsonl, appended as each call finishes."""

import json
import warnings
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

RESULTS_DIR = Path(__file__).parent / "results"


@dataclass
class Prediction:
    is_scam: bool | None
    score: float | None = None
    latency_s: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    error: str | None = None
    features: dict[str, float] | None = None


def _path(system: str) -> Path:
    return RESULTS_DIR / f"{system}.jsonl"


def _read(path: Path) -> list[dict]:
    rows = []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:  # a run killed mid-write leaves a partial last line
            warnings.warn(f"{path.name}:{n}: skipping unreadable line", stacklevel=3)
    return rows


def load(system: str) -> dict[str, dict]:
    path = _path(system)
    return {r["id"]: r for r in _read(path)} if path.exists() else {}


def append(system: str, msg_id: str, pred: Prediction) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    row = {"id": msg_id, "system": system, "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"), **asdict(pred)}
    path = _path(system)
    with open(path, "a+b") as f:
        f.seek(0, 2)
        if f.tell() and (f.seek(-1, 2), f.read(1))[1] != b"\n":  # a killed run left a partial line: end it first
            f.write(b"\n")
        f.write((json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8"))


def drop_errors(system: str) -> int:
    rows = list(load(system).values())
    keep = [r for r in rows if r["error"] in (None, "unparseable")]  # unparseable rows were paid for: keep them
    _path(system).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in keep), encoding="utf-8")
    return len(rows) - len(keep)


def total_spend() -> float:
    return sum(r.get("cost_usd", 0.0) for p in RESULTS_DIR.glob("*.jsonl") for r in _read(p))
