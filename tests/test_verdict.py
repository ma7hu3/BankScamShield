import pytest

from bankscammerscanner.verdict import parse_risk_level


@pytest.mark.parametrize(("raw", "expected"), [
    ("RISK LEVEL: HIGH\nANALYSIS:\n- bad link", "HIGH"),
    ("Intro line\n  risk level: low\nANALYSIS:", "LOW"),
    ("ANALYSIS: no level given", None),
    ("RISK LEVEL: unsure", None),
    ("RISK LEVEL: [HIGH or LOW]", "HIGH"),
    ("**RISK LEVEL:** HIGH\n**ANALYSIS:**", "HIGH"),
    ("## Risk Level: LOW", "LOW"),  # pins the app's existing behaviour
])
def test_parse_risk_level(raw, expected):
    assert parse_risk_level(raw) == expected
