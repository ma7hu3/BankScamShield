"""The real BankScamShield crew, with the LLM chosen through CrewAI's MODEL environment variable."""

import os
import time

from dotenv import load_dotenv

from bankscammerscanner.crew import BankScamShieldCrew
from bankscammerscanner.verdict import parse_risk_level
from evals.prices import cost_usd
from evals.store import Prediction
from evals.systems import RateLimited

RATE_LIMIT_MARKERS = ("rate_limit", "429", "RateLimitError")


class CrewSystem:
    def __init__(self, model: str, name: str, paid: bool):
        self.model, self.name, self.paid = model, name, paid
        load_dotenv()

    def _kickoff(self, inputs):
        for attempt in range(3):  # same retry the web app does for Groq's flaky tool calls
            try:
                return BankScamShieldCrew().crew().kickoff(inputs=inputs)
            except Exception as e:
                if any(m in f"{type(e).__name__} {e}" for m in RATE_LIMIT_MARKERS):
                    raise RateLimited(str(e)) from e
                if "tool_use_failed" not in str(e) or attempt == 2:
                    raise
                time.sleep(10)

    def predict(self, text: str, sender: str) -> Prediction:
        os.environ["MODEL"] = self.model  # read by CrewAI when the agents are built
        result = self._kickoff({"message_text": text, "sender_id": sender})
        usage = result.token_usage
        level = parse_risk_level(str(result))
        return Prediction(
            is_scam=None if level is None else level == "HIGH",
            error=None if level else "unparseable",
            input_tokens=usage.prompt_tokens,
            output_tokens=usage.completion_tokens,
            cost_usd=cost_usd(self.model, usage.prompt_tokens, usage.completion_tokens),
        )
