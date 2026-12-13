"""Detectors under evaluation. Each has `name`, `paid` and `predict(text, sender) -> Prediction`."""

CREW_MODELS = {  # name -> (MODEL for CrewAI, paid)
    "crew_llama": ("groq/llama-3.3-70b-versatile", False),
    "crew_haiku": ("anthropic/claude-haiku-5-5", True),
    "crew_sonnet": ("anthropic/claude-sonnet-5-5", True),
}
NAMES = ("rules", "tfidf_logreg", *CREW_MODELS, "jev")


class RateLimited(Exception):
    """The provider said slow down; the runner backs off and never records a row for it."""


def get(name: str):
    # Imports are lazy so the free systems run without CrewAI or TypeSafe keys.
    if name == "rules":
        from .rules import RulesSystem
        return RulesSystem()
    if name == "tfidf_logreg":
        from .tfidf import TfidfSystem
        return TfidfSystem()
    if name in CREW_MODELS:
        from .crew import CrewSystem
        return CrewSystem(CREW_MODELS[name][0], name, CREW_MODELS[name][1])
    if name == "jev":
        from .jev import JevSystem
        return JevSystem()
    raise ValueError(f"unknown system {name!r}; choose from {', '.join(NAMES)}")
