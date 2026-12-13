import ipaddress
import re
from urllib.parse import urlparse

from crewai.tools import BaseTool
from pydantic import BaseModel, Field


# 1. Define the "Schema" (What the tool expects to receive)
class SSIRCheckerInput(BaseModel):
    """Input schema for SG_SSIR_Checker."""
    sender_id: str = Field(..., description="The SMS sender name or phone number to verify.")

# 2. Define the Tool Class
class SGSSIRChecker(BaseTool):
    name: str = "SG_SSIR_Checker"
    description: str = (
        "Useful for verifying if a sender ID or phone number complies with "
        "Singapore's SMS Sender ID Registry. Use this to catch impersonation."
        """
        Checks if a sender ID follows Singapore's SMS Sender ID Registry (SSIR) rules.
        Use this when you have a phone number or alphanumeric name (e.g., +65... or 'DBS').
        """
    )
    args_schema: type[BaseModel] = SSIRCheckerInput

    def _run(self, sender_id: str) -> str:
        clean_id = sender_id.replace(" ", "").replace("-", "")
        sg_mobile_pattern = r'^(\+65)?[89]\d{7}$'
        foreign_mobile_pattern = r'^\+(?!65)\d{7,15}$'

        if "Likely-SCAM" in sender_id:
            return "CRITICAL: Flagged by IMDA as 'Likely-SCAM'."
        if re.match(sg_mobile_pattern, clean_id):
            return "NOTICE: Personal Singapore mobile number used as sender. If the message claims to be from a bank or financial institution, this is a spoofing attempt. Non-financial businesses (clinics, shops, etc.) may legitimately use personal numbers."
        if re.match(foreign_mobile_pattern, clean_id):
            return f"WARNING: Foreign mobile number ({clean_id}) contacting about Singapore financial matters. Legitimate Singapore banks never contact customers from foreign numbers."
        if len(sender_id) > 11 and not sender_id.startswith('+'):
            return "SUSPICIOUS: The Sender ID is unusually long for a registered corporate alpha-tag."

        return "Neutral: Sender ID is alphanumeric and potentially registered. Proceed with linguistic check."
    
class URLAnalyserInput(BaseModel):
    """Input schema for URL analysis tool."""
    url: str = Field(..., description="The full URL link found within the message body.")


class URLTechnicalAnalyser(BaseTool):
    name: str = "URL_Technical_Analyser"
    description: str = (
        "Analyzes a URL for technical red flags like typosquatting, "
        "suspicious domain extensions, or raw IP addresses."
    )

    args_schema: type[BaseModel] = URLAnalyserInput

    def _run(self, url: str) -> str:
        host = _hostname(url)
        if not host:
            return f"Technical Check: could not parse a hostname from {url!r}."

        # Consumer messaging apps: banks never use these as official channels.
        for domains, app in MESSAGING_APPS:
            if any(_on_domain(host, d) for d in domains):
                return f"WARNING: {app} contact link detected. Legitimate banks never use {app} as an official contact channel."

        try:
            ipaddress.ip_address(host)
            return "CRITICAL: Link uses a raw IP address. This is a definitive hallmark of a scam site."
        except ValueError:
            pass

        if host.endswith(SUSPICIOUS_TLDS):
            return f"HIGH RISK: Suspicious domain extension detected in {url}."

        # Typosquatting: a bank's name in the hostname (allowing digit-for-letter swaps) on a non-official domain.
        tokens = re.split(r"[.\-]", host.translate(LOOKALIKE_DIGITS))
        for bank, officials in BANK_DOMAINS.items():
            if any(t.startswith(bank) for t in tokens) and not any(_on_domain(host, d) for d in officials):
                return f"PHISHING ALERT: URL contains '{bank}' but is not an official domain ({', '.join(officials)})."

        return "Technical Check: URL structure appears standard."


SUSPICIOUS_TLDS = (".xyz", ".top", ".site", ".click", ".info", ".zip")
MESSAGING_APPS = [
    (("wa.me", "whatsapp.com"), "WhatsApp"),
    (("weixin.com", "wechat.com"), "WeChat"),
    (("t.me", "telegram.me"), "Telegram"),
]
BANK_DOMAINS = {
    "dbs": ("dbs.com.sg", "dbs.com"),
    "ocbc": ("ocbc.com",),
    "uob": ("uobgroup.com", "uob.com.sg"),
}
LOOKALIKE_DIGITS = str.maketrans("0135", "oles")


def _hostname(url: str) -> str:
    url = url.strip()
    if "://" not in url:
        url = "http://" + url  # SMS links often omit the scheme
    return (urlparse(url).hostname or "").rstrip(".")


def _on_domain(host: str, domain: str) -> bool:
    return host == domain or host.endswith("." + domain)

