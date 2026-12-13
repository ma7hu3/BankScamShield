# BankScamShield

[![CI](https://github.com/ma7hu3/BankScamShield/actions/workflows/ci.yml/badge.svg)](https://github.com/ma7hu3/BankScamShield/actions/workflows/ci.yml)

A web app that checks whether an SMS or chat message is a banking scam, aimed at Singapore. Paste the message and the sender ID, and two LLM agents explain what looks wrong and what to do about it, instead of just returning "scam / not scam".

## How it works

```
Browser ──POST /analyze──▶ Flask (app.py) ──▶ CrewAI crew (sequential)
                                               1. Forensic linguist   – manipulation cues, investment/betting hype → score 1–10
                                               2. Security auditor    – sender + link checks via two rule-based tools
                                               3. Security auditor    – final verdict: RISK LEVEL / ANALYSIS / ACTIONS
                          ◀── JSON ── parse verdict, escape output, log to SQLite (scams.db)
```

- **Agents and tasks** are defined in `src/bankscammerscanner/config/*.yaml` and wired up in `crew.py`. The LLM is Llama 3.3 70B on Groq.
- **Rule-based tools** (`tools/custom_tool.py`):
  - `SG_SSIR_Checker` flags "Likely-SCAM" tags, personal +65 mobile numbers, foreign numbers and over-long alpha tags.
  - `URL_Technical_Analyser` parses the link's hostname and flags messaging-app links, raw IP addresses, suspicious TLDs, and bank-name lookalikes (including `0`→`o` style swaps) that aren't on the bank's official domain.
- **History:** every scan is stored in SQLite, and the five most recent are shown on the page.

## Running it

Needs Python 3.10–3.13, [uv](https://docs.astral.sh/uv/) and a [Groq API key](https://console.groq.com/).

```bash
git clone https://github.com/ma7hu3/BankScamShield.git
cd BankScamShield
uv sync
```

Create a `.env` file in the repo root:

```text
GROQ_API_KEY=your_key_here
MODEL=groq/llama-3.3-70b-versatile
```

The evaluation harness (`evals/`) also needs `ANTHROPIC_API_KEY` for the Claude runs and `TYPESAFE_API_KEY` for Jev.

Start the web app (http://127.0.0.1:5000):

```bash
# macOS/Linux
PYTHONPATH=src uv run python app.py
# Windows PowerShell
$env:PYTHONPATH = "src"; uv run python app.py
```

Or run the crew once from the terminal: `uv run crewai run`.

## Tests

```bash
uv run pytest        # tool rules + /analyze route (the crew is mocked, so no API key is needed)
uv run ruff check .
```

CI runs both on every push and pull request.

## Limitations

- There is no measured accuracy yet: there's no labelled dataset or comparison against simpler baselines. That is the next piece of work.
- The LLM decides whether to call the rule-based tools and which URL to pass them.
- Bank domain lists cover DBS, OCBC and UOB only.
