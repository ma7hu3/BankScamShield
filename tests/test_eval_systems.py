from types import SimpleNamespace

import pytest
from typesafe_sdk import NoulAnswer, SystemOneResponse
from typesafe_sdk._core.response_types import Usage

from evals.data import Message
from evals.prices import cost_usd
from evals.systems import CREW_MODELS, RateLimited, tfidf
from evals.systems import crew as crew_mod
from evals.systems import jev as jev_mod
from evals.systems.jev_questions import QUESTIONS, decide
from evals.systems.rules import RulesSystem, extract_urls


def test_rules_plain_message_unknown_sender_is_not_scam():
    assert RulesSystem().predict("See you at 7 tonight", "Unknown").is_scam is False


def test_rules_flags_phishing_link():
    assert RulesSystem().predict("Verify now: https://dbs-secure.net/login", "DBS").is_scam is True


def test_rules_flags_foreign_sender():
    assert RulesSystem().predict("Your account is locked", "+447700900123").is_scam is True


def test_rules_personal_sg_number_alone_is_not_scam():
    assert RulesSystem().predict("Your table is ready", "+6591234567").is_scam is False


@pytest.mark.parametrize(("text", "urls"), [
    ("click <URL> now", []),
    ("go to https://a.com/x?y=1, then", ["https://a.com/x?y=1"]),
    ("visit www.dbs.com.sg today", ["www.dbs.com.sg"]),
    ("claim at uob-rewards.sg/claim.", ["uob-rewards.sg/claim"]),
    ("chat wa.me/6598765432", ["wa.me/6598765432"]),
    ("ends with a full stop. Next sentence", []),
])
def test_extract_urls(text, urls):
    assert extract_urls(text) == urls


def test_tfidf_learns_toy_data(monkeypatch):
    scam = [Message(f"s{i}", f"urgent verify your bank account now link {i}", "Unknown", "scam", "x", "real")
            for i in range(20)]
    safe = [Message(f"h{i}", f"see you at dinner tonight with mum {i}", "Unknown", "safe", "x", "real")
            for i in range(20)]
    monkeypatch.setattr(tfidf, "load_public", lambda split: scam + safe)
    system = tfidf.TfidfSystem()
    s, h = system.predict("please verify your bank account urgent", "Unknown"), system.predict("dinner tonight?", "x")
    assert s.score > h.score and not h.is_scam
    assert s.is_scam == (s.score >= system.threshold)  # a perfectly separable val set puts the threshold high


HAIKU = "anthropic/claude-haiku-5-5"


class FakeCrewResult:
    def __init__(self, text):
        self.text = text
        self.token_usage = SimpleNamespace(prompt_tokens=3000, completion_tokens=800)

    def __str__(self):
        return self.text


def patch_crew(monkeypatch, *outcomes):
    calls = []

    def kickoff(inputs):
        calls.append(inputs)
        outcome = outcomes[min(len(calls), len(outcomes)) - 1]
        if isinstance(outcome, Exception):
            raise outcome
        return outcome
    monkeypatch.setattr(crew_mod, "BankScamShieldCrew",
                        lambda: SimpleNamespace(crew=lambda: SimpleNamespace(kickoff=kickoff)))
    monkeypatch.setattr(crew_mod.time, "sleep", lambda s: None)
    return calls


def test_crew_high_is_scam_and_costed(monkeypatch):
    calls = patch_crew(monkeypatch, FakeCrewResult("RISK LEVEL: HIGH\nANALYSIS:\n- x"))
    pred = crew_mod.CrewSystem(HAIKU, "crew_haiku", True).predict("hi", "DBS")
    assert pred.is_scam is True and pred.error is None
    assert pred.cost_usd == pytest.approx(cost_usd(HAIKU, 3000, 800))
    assert calls == [{"message_text": "hi", "sender_id": "DBS"}]
    assert crew_mod.os.environ["MODEL"] == HAIKU


def test_crew_unparseable_output_is_an_error_but_still_costed(monkeypatch):
    patch_crew(monkeypatch, FakeCrewResult("I think this is fine."))
    pred = crew_mod.CrewSystem(HAIKU, "crew_haiku", True).predict("hi", "DBS")
    assert pred.is_scam is None and pred.error == "unparseable" and pred.cost_usd > 0


def test_crew_rate_limit_becomes_rate_limited(monkeypatch):
    patch_crew(monkeypatch, RuntimeError("Error code: 429 rate_limit_exceeded"))
    with pytest.raises(RateLimited):
        crew_mod.CrewSystem(HAIKU, "crew_haiku", True).predict("hi", "DBS")


def test_crew_retries_tool_use_failed_like_the_app(monkeypatch):
    calls = patch_crew(monkeypatch, RuntimeError("tool_use_failed"), FakeCrewResult("RISK LEVEL: LOW"))
    pred = crew_mod.CrewSystem(HAIKU, "crew_haiku", True).predict("hi", "DBS")
    assert pred.is_scam is False and len(calls) == 2


# --- Jev (TypeSafe client mocked, no network) ---

LOW = dict.fromkeys(QUESTIONS, 0.1)


@pytest.mark.parametrize(("overrides", "expected"), [
    ({"asks_credentials": 0.9}, True),
    ({"moves_off_platform": 0.8}, True),
    ({"impersonates_org": 0.9, "asks_action": 0.9}, True),
    ({"offers_money": 0.9, "asks_action": 0.9}, True),
    ({"urgency": 0.9, "asks_action": 0.9, "known_promo": 0.9}, False),
    ({}, False),
    ({"impersonates_org": 0.5}, True),  # unsure on a strong signal: recall-first
    ({"urgency": 0.5, "asks_action": 0.9}, False),
])
def test_jev_truth_table(overrides, expected):
    assert decide({**LOW, **overrides}) is expected


class FakeClient:
    input_tokens = 480

    def __init__(self, *a, **k):
        self.calls = []

    def system_one(self, state, questions, model=None):
        self.calls.append({"state": state, "model": model, "questions": questions})
        answers = {q: NoulAnswer(noul=0.95 if q == "asks_credentials" else 0.05) for q in questions}
        return SystemOneResponse(model=model, usage=Usage(input_tokens=self.input_tokens), answers=answers)


def test_jev_predict_stores_features_and_cost(monkeypatch):
    monkeypatch.setattr(jev_mod, "TypeSafeClient", FakeClient)
    system = jev_mod.JevSystem()
    pred = system.predict("Send your OTP", "Unknown")
    call = system.client.calls[0]
    assert call["state"] == {"message": "Send your OTP"}  # an "Unknown" sender is noise, left out
    assert call["model"] == "jev-1.14.0"
    assert pred.is_scam is True and pred.features["asks_credentials"] == 0.95
    assert pred.input_tokens == 480 and pred.cost_usd == pytest.approx(cost_usd("jev-1.14.0", 480, 0))
    system.predict("hi", "DBS")
    assert system.client.calls[1]["state"] == {"message": "hi", "sender": "DBS"}


def test_jev_sdk_error_propagates(monkeypatch):
    from typesafe_sdk import TypeSafeError

    class Boom(FakeClient):
        def system_one(self, *a, **k):
            raise TypeSafeError("auth failed")
    monkeypatch.setattr(jev_mod, "TypeSafeClient", Boom)
    with pytest.raises(TypeSafeError):  # runner records it as an error row, never a "no"
        jev_mod.JevSystem().predict("hi", "DBS")


def test_jev_unreported_usage_is_estimated_not_zero(monkeypatch):
    class NoUsage(FakeClient):
        input_tokens = None
    monkeypatch.setattr(jev_mod, "TypeSafeClient", NoUsage)
    pred = jev_mod.JevSystem().predict("Send your OTP now", "Unknown")
    assert pred.input_tokens > 0 and pred.cost_usd > 0


@pytest.mark.parametrize("name", list(CREW_MODELS))
def test_crew_builds_for_every_model(name, monkeypatch):
    # Offline: building the crew must not fail for lack of a provider package.
    for key in ("ANTHROPIC_API_KEY", "GROQ_API_KEY"):
        monkeypatch.setenv(key, "dummy")
    monkeypatch.setenv("MODEL", CREW_MODELS[name][0])
    from bankscammerscanner.crew import BankScamShieldCrew
    assert BankScamShieldCrew().crew().agents
