#!/usr/bin/env python
import warnings

# Note: Ensure the import matches your actual project folder name
from bankscammerscanner.crew import BankScamShieldCrew

warnings.filterwarnings("ignore", category=SyntaxWarning, module="pysbd")

def run():
    """
    Run the crew locally via terminal for testing.
    """
    print("## BankScamShield: Agentic Security Analysis ##")
    print("-----------------------------------------------")
    
    # These inputs simulate what the user will eventually type into your website
    msg = input("Paste the suspicious message: ")
    sender = input("Enter the Sender ID/Number (or press Enter for 'Unknown'): ")

    inputs = {
        'message_text': msg,
        'sender_id': sender if sender else "Unknown",
    }

    result = BankScamShieldCrew().crew().kickoff(inputs=inputs)
    print("\n\n" + "=" * 30)
    print("FINAL SECURITY BRIEFING")
    print("=" * 30 + "\n")
    print(result)

if __name__ == "__main__":
    run()
