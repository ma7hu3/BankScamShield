"""TypeSafe Jev answers 7 yes/no scam signals in one request; code decides (jev_questions.decide)."""

import json
from math import ceil

from dotenv import load_dotenv
from typesafe_sdk import TypeSafeClient, TypeSafeRateLimitError

from evals.prices import cost_usd
from evals.store import Prediction
from evals.systems import RateLimited
from evals.systems.jev_questions import QUESTIONS, decide

MODEL = "jev-1.14.0"
QUESTION_CHARS = sum(len(json.dumps([q.instructions, q.criteria])) for q in QUESTIONS.values())


class JevSystem:
    name, paid = "jev", True

    def __init__(self):
        load_dotenv()
        self.client = TypeSafeClient()

    def predict(self, text: str, sender: str) -> Prediction:
        state = {"message": text} if sender == "Unknown" else {"message": text, "sender": sender}
        try:
            response = self.client.system_one(state=state, questions=QUESTIONS, model=MODEL)
        except TypeSafeRateLimitError as e:
            raise RateLimited(str(e)) from e
        features = {q: float(a.noul) for q, a in response.nouls.items()}
        billed = response.usage.input_tokens
        if billed is None:
            # shortcut: ~3 chars per token over-counts on purpose; drop once the API always reports usage.
            billed = ceil((len(json.dumps(state)) + QUESTION_CHARS) / 3)
        return Prediction(is_scam=decide(features), features=features, input_tokens=billed,
                          cost_usd=cost_usd(MODEL, billed, 0))
