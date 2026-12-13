# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

BankScamShield: a Flask web app that runs a CrewAI crew to judge whether an SMS/message is a bank scam (Singapore context: SSIR sender IDs, +65 numbers, local bank domains).

## Commands

```powershell
uv sync                                  # install deps from pyproject.toml / uv.lock (crewai pinned to 1.10.1)
$env:PYTHONPATH = "src"; python app.py   # web app on http://127.0.0.1:5000 (app.py imports bankscammerscanner from src/)
crewai run                               # CLI path: src/bankscammerscanner/main.py:run, prompts for message + sender
uv run pytest                            # all tests; the crew is mocked in tests/test_app.py, so no API key needed
uv run pytest tests/test_tools.py -k phishing   # a single test or subset
uv run ruff check .                      # lint (CI runs this + pytest: .github/workflows/ci.yml)
```

Needs a `.env` in the repo root with `GROQ_API_KEY` and `MODEL` (e.g. `groq/llama-3.3-70b-versatile`).

## Architecture

Request flow: `templates/index.html` → `POST /analyze` (`app.py`) → `BankScamShieldCrew().crew().kickoff(inputs={message_text, sender_id})` → result parsed into HTML snippets → `log_scan` into SQLite → JSON back to the page.

- **Crew** (`src/bankscammerscanner/crew.py` + `config/agents.yaml`, `config/tasks.yaml`): `@CrewBase` class, `Process.sequential`, 2 agents, 3 tasks. `{message_text}` and `{sender_id}` are interpolated into the YAML prompts. The third task (`final_security_recommendation_task`) runs on the technical auditor agent; there is no separate manager agent despite the README.
- **Tools** (`tools/custom_tool.py`): `SGSSIRChecker` and `URLTechnicalAnalyser` are deterministic regex/substring rules. Only the auditor agent has them, and the LLM decides whether to call them and which URL string to pass.
- **Coupling to watch:**
  - `app.py` reads `result.tasks_output[0]` / `[1]` as linguist / auditor output, so task order in `crew.py` matters.
  - `app.py` parses the final output by the literal markers `RISK LEVEL:`, `ANALYSIS:`, `ACTIONS:` and bullets split on `"- "`. Changing the output format in `tasks.yaml` breaks this parsing.
  - LLM output repeats the user's (possibly hostile) message, so `app.py` HTML-escapes it in `to_html_bullets` / `to_html_paragraphs`, and the page renders history with `textContent`. Keep both when changing rendering.
  - `database.get_history()` returns tuples; `index.html` reads them by index (`item[0]` sender, `[1]` risk, `[2]` timestamp, `[3]` message, `[4]` analysis). Keep the SELECT column order in sync.
- **Persistence** (`database.py`): `scams.db` is opened by relative path, so run from the repo root. Timestamps are stored as SGT via `datetime('now', '+8 hours')`.
- `/analyze` retries the kickoff up to 3× with a 10 s sleep on Groq `rate_limit_exceeded` / `tool_use_failed` errors.

## CrewAI reference

`AGENTS.md` is the auto-generated CrewAI reference from `crewai create`. Read the relevant section before changing CrewAI code. CrewAI's API changes quickly, so check the installed version (`uv run python -c "import crewai; print(crewai.__version__)"`) and the live docs rather than relying on memory.
