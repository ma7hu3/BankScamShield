import pytest

from bankscammerscanner.tools.custom_tool import SGSSIRChecker, URLTechnicalAnalyser

url = URLTechnicalAnalyser()._run
sender = SGSSIRChecker()._run


@pytest.mark.parametrize("link", [
    "https://www.dbs.com.sg/personal/default.page",
    "dbs.com/sg",
    "https://internet-banking.ocbc.com/login",
    "https://www.uob.com.sg",
    "https://www.information.gov.sg",       # contains ".info" but is not a .info domain
    "https://feedbs.com",                  # contains "dbs" but is not a DBS lookalike
])
def test_legitimate_urls_pass(link):
    assert url(link) == "Technical Check: URL structure appears standard."


@pytest.mark.parametrize("link, expected", [
    ("https://dbs-secure.net/verify", "PHISHING ALERT"),
    ("https://dbs.com.sg.verify-acct.io", "PHISHING ALERT"),   # official name used as a subdomain
    ("http://0cbc-login.com", "PHISHING ALERT"),               # digit-for-letter swap
    ("uob-rewards.sg/claim", "PHISHING ALERT"),                # no scheme, as in most SMS
    ("https://claim-prize.xyz", "HIGH RISK"),
    ("http://192.168.10.5/login", "CRITICAL"),
    ("https://wa.me/6591234567", "WhatsApp"),
    ("https://t.me/fastloans", "Telegram"),
])
def test_scam_urls_flagged(link, expected):
    assert expected in url(link)


@pytest.mark.parametrize("sid, expected", [
    ("Likely-SCAM DBS", "CRITICAL"),
    ("+65 9123 4567", "NOTICE"),
    ("81234567", "NOTICE"),
    ("+1 415 555 0100", "WARNING: Foreign mobile number (+14155550100)"),
    ("DBSBankAlertsSG", "SUSPICIOUS"),
    ("DBS", "Neutral"),
])
def test_sender_checks(sid, expected):
    assert expected in sender(sid)
