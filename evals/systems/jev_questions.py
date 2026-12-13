"""All Jev question wording and the decision table, in one place. Tune wording on the val split only."""

from typesafe_sdk import Noul, NoulCriteria


def _q(question: str, when_false: str) -> Noul:
    return Noul(instructions=question, criteria=NoulCriteria(false=when_false))


QUESTIONS: dict[str, Noul] = {
    "impersonates_org": _q("Does `message` claim to come from a bank, government agency, or well-known company?",
                           "The message is from a person, or names no organisation as its sender."),
    "urgency": _q("Does `message` pressure the reader with a deadline or a threat of loss?",
                  "The message has no time pressure."),
    "asks_action": _q("Does `message` ask the reader to click a link, call a number, or reply?",
                      "The message only informs."),
    "asks_credentials": _q("Does `message` ask for a password, OTP, card number, or bank login?",
                           "The message asks for no secret details."),
    "offers_money": _q("Does `message` offer money, a prize, a refund, or guaranteed investment returns?",
                       "Nothing of value is offered."),
    "moves_off_platform": _q("Does `message` ask the reader to continue on WhatsApp, Telegram, or another chat app?",
                             "The conversation stays where it is."),
    "known_promo": _q("Is `message` an ordinary promotion from a business the reader has likely signed up with?",
                      "The message is not marketing from a known business."),
}

YES, UNSURE = 0.7, 0.3


def decide(p: dict[str, float]) -> bool:
    def y(q):
        return p[q] >= YES

    if y("asks_credentials") or y("moves_off_platform"):
        return True
    if y("impersonates_org") and y("asks_action"):
        return True
    if (y("offers_money") or y("urgency")) and y("asks_action") and not y("known_promo"):
        return True
    # Unsettled answer on a strong signal: flag it, since a missed scam costs more than a false alarm.
    return any(UNSURE <= p[q] < YES for q in ("asks_credentials", "moves_off_platform", "impersonates_org"))
