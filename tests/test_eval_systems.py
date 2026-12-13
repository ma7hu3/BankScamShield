from types import SimpleNamespace

import pytest

from evals.data import Message
from evals.prices import cost_usd
from evals.systems import RateLimited, tfidf
from evals.systems import crew as crew_mod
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
