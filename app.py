import time
from html import escape

from flask import Flask, jsonify, render_template, request

from bankscammerscanner.crew import BankScamShieldCrew
from database import get_history, init_db, log_scan

app = Flask(__name__)


# LLM output echoes the attacker-controlled message, so it must be escaped before it becomes HTML.
def to_html_bullets(text):
    return "".join(f"<li>{escape(b.strip())}</li>" for b in text.split("- ") if b.strip())


def to_html_paragraphs(text):
    return "".join(f"<p>{escape(line.strip())}</p>" for line in text.splitlines() if line.strip())


# Initialize the database once when the server starts
init_db()

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/history')
def history():
    return jsonify(get_history())

@app.route('/analyze', methods=['POST'])
def analyze():
    data = request.json
    try:
        # 1. Prepare inputs for CrewAI
        msg_content = data.get('message', '')
        sender_id = data.get('sender', 'Unknown')
        
        inputs = {
            'message_text': msg_content, 
            'sender_id': sender_id
        }
        
        # 2. Run the Agentic Crew (retry up to 3 times on transient Groq errors)
        last_error = None
        for _ in range(3):
            try:
                result = BankScamShieldCrew().crew().kickoff(inputs=inputs)
                last_error = None
                break
            except Exception as e:
                err = str(e)
                if "rate_limit_exceeded" in err or "tool_use_failed" in err:
                    last_error = e
                    time.sleep(10)
                else:
                    raise
        if last_error:
            raise last_error
        raw_text = str(result)

        # 3. Extract individual agent outputs
        tasks_output = result.tasks_output
        linguist_raw = tasks_output[0].raw if len(tasks_output) > 0 else ""
        auditor_raw = tasks_output[1].raw if len(tasks_output) > 1 else ""

        # 4. Process the final recommendation into structured parts
        # Extract RISK LEVEL line
        risk_label = "Low Risk/Suspicious"
        for line in raw_text.splitlines():
            if line.strip().upper().startswith("RISK LEVEL:"):
                if "HIGH" in line.upper():
                    risk_label = "High Risk"
                break

        stripped = raw_text
        if "RISK LEVEL:" in raw_text.upper():
            stripped = raw_text[raw_text.upper().index("RISK LEVEL:"):]
            stripped = stripped.split("\n", 1)[1] if "\n" in stripped else ""

        parts = stripped.split("ACTIONS:")
        analysis_part = parts[0].replace("ANALYSIS:", "").strip()
        actions_part = parts[1].strip() if len(parts) > 1 else "No specific actions provided."

        analysis_html = to_html_bullets(analysis_part)
        actions_html = to_html_bullets(actions_part)

        # 5. Persistence Layer (SQLite Logging)
        log_scan(sender_id, msg_content, risk_label, raw_text)

        # 6. Return JSON to the frontend
        return jsonify({
            "status": "success",
            "risk_label": risk_label,
            "linguist_output": to_html_paragraphs(linguist_raw),
            "auditor_output": to_html_paragraphs(auditor_raw),
            "analysis_bullets": analysis_html,
            "action_bullets": actions_html,
            "history": get_history()
        })

    except Exception:
        app.logger.exception("Error during analysis")
        return jsonify({"status": "error", "message": "Analysis failed. Please try again."}), 500

if __name__ == '__main__':
    app.run(debug=True, port=5000)