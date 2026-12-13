"""The crew's two deterministic tools, run on every URL and the sender, with no LLM."""

import re

from bankscammerscanner.tools.custom_tool import SGSSIRChecker, URLTechnicalAnalyser
from evals.store import Prediction

URL_RE = re.compile(r"https?://\S+|www\.\S+|\b[a-z0-9-]+(?:\.[a-z0-9-]+)*\.[a-z]{2,}\b(?:/\S*)?", re.IGNORECASE)
URL_FLAGS = ("WARNING", "CRITICAL", "HIGH RISK", "PHISHING ALERT")
SENDER_FLAGS = ("CRITICAL", "WARNING", "SUSPICIOUS")  # NOTICE (a personal +65 number) alone is not enough


def extract_urls(text: str) -> list[str]:
    return [m.rstrip(".,;:!?)]}'\"") for m in URL_RE.findall(text)]


class RulesSystem:
    name, paid = "rules", False

    def __init__(self):
        self.url_tool, self.sender_tool = URLTechnicalAnalyser(), SGSSIRChecker()

    def predict(self, text: str, sender: str) -> Prediction:
        url_hit = any(self.url_tool._run(u).startswith(URL_FLAGS) for u in extract_urls(text))
        sender_hit = self.sender_tool._run(sender).startswith(SENDER_FLAGS)
        return Prediction(is_scam=url_hit or sender_hit)
