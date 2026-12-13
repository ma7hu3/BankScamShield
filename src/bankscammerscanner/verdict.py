"""Reads the crew's final verdict. Shared by the web app and the evaluation harness so they can't disagree."""

from typing import Literal


def parse_risk_level(raw: str) -> Literal["HIGH", "LOW"] | None:
    for line in raw.splitlines():
        upper = line.strip().upper()
        if upper.startswith("RISK LEVEL:"):
            return "HIGH" if "HIGH" in upper else "LOW" if "LOW" in upper else None
    return None
