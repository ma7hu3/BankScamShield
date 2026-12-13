import pytest

from evals.data import Message
from evals.systems import tfidf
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
