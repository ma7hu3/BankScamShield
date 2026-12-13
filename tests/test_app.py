from types import SimpleNamespace

import pytest

FINAL = """RISK LEVEL: HIGH

ANALYSIS:
- Link <img src=x onerror=alert(1)> is not a DBS domain

ACTIONS:
- Do not click the link
"""


class FakeResult:
    tasks_output = (SimpleNamespace(raw="<script>alert(1)</script>"), SimpleNamespace(raw="auditor ok"))

    def __str__(self):
        return FINAL


@pytest.fixture
def app_module(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # app.py creates scams.db in the working directory on import
    import app as app_module
    app_module.init_db()
    return app_module


def fake_crew(result=None, error=None):
    def kickoff(inputs):
        if error:
            raise error
        return result
    return lambda: SimpleNamespace(crew=lambda: SimpleNamespace(kickoff=kickoff))


def test_analyze_escapes_model_output(app_module, monkeypatch):
    monkeypatch.setattr(app_module, "BankScamShieldCrew", fake_crew(FakeResult()))
    data = app_module.app.test_client().post("/analyze", json={"message": "hi", "sender": "<b>x</b>"}).get_json()

    assert data["risk_label"] == "High Risk"
    assert "<script>" not in data["linguist_output"]
    assert "&lt;script&gt;" in data["linguist_output"]
    assert "<img" not in data["analysis_bullets"]
    assert "<li>Do not click the link</li>" in data["action_bullets"]
    assert data["history"][0][0] == "<b>x</b>"  # stored raw; the page renders it with textContent


def test_analyze_failure_hides_internals(app_module, monkeypatch):
    monkeypatch.setattr(app_module, "BankScamShieldCrew", fake_crew(error=RuntimeError("secret key sk-123 rejected")))
    resp = app_module.app.test_client().post("/analyze", json={"message": "hi"})

    assert resp.status_code == 500
    assert resp.get_json()["status"] == "error"
    assert "sk-123" not in resp.get_data(as_text=True)
