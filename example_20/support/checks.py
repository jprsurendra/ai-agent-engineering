"""
checks.py: code checks on the LLM's reply, BEFORE the customer sees it (the validate node).

Each problem is a short code the answer node can be told about on its one retry:

    empty              no text
    unsupported_number a number that is in no fact and not in the customer's message
                       ("Rs 500 compensation", "within 3 days")
    unknown_order      an order id that is not the ticket's order
    overpromise        "guarantee", "immediately", "today itself", "100%"
    false_refund_claim says a refund was started/processed although no refund was paid
    too_long           more than 120 words

What code cannot see: a reply whose every number is right but whose statement is wrong.
Example 23's LLM critic is for that; this graph keeps to checks that cost nothing.
"""
import re

NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")
ORDER = re.compile(r"ORD-\d{6}")
OVERPROMISE = re.compile(r"(?i)\b(guarantee[sd]?|immediately|right away|today itself)\b|100\s?%")
# "has been started" is a claim; "the refund is started after the quality check" (policy text) is not
REFUND_CLAIM = re.compile(r"(?i)\brefund\b[^.]{0,40}\b(has been|have been|is now|was)\s+"
                          r"(started|processed|initiated|issued|credited|sent)\b"
                          r"|\b(have|has)\s+(started|processed|initiated|issued)\b[^.]{0,30}\brefund\b")


def numbers_in(text: str) -> set[str]:
    return {match.replace(",", "").rstrip(".") for match in NUMBER.findall(text)}


def reply_problems(reply: str, facts: list[str], message: str, order_id: str | None,
                   refund_paid: bool) -> list[str]:
    if not reply.strip():
        return ["empty"]
    problems = []
    allowed = numbers_in(" ".join(facts) + " " + message)
    invented = sorted(numbers_in(ORDER.sub("", reply)) - allowed)
    if invented:
        problems.append("unsupported_number: " + ", ".join(invented))
    others = sorted(set(ORDER.findall(reply)) - {order_id})
    if others:
        problems.append("unknown_order: " + ", ".join(others))
    if OVERPROMISE.search(reply):
        problems.append("overpromise")
    if not refund_paid and REFUND_CLAIM.search(reply):
        problems.append("false_refund_claim")
    if len(reply.split()) > 120:
        problems.append("too_long")
    return problems
