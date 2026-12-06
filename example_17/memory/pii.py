"""
pii.py: remove personal data BEFORE anything is saved, summarised or embedded.

Rule of this example: long-term memory keeps PREFERENCES and FACTS ("prefers replies in Hindi",
"lives in Pune"), never identifiers or secrets. Even if the customer types them, they are
replaced by a placeholder first, and the extractor is told to ignore placeholders.

    "my email is ravi@example.com and card 4111 1111 1111 1111"
 -> "my email is [email] and card [card_number]"

Order matters: longer / more specific patterns run first (a card number contains digits
that could also look like a phone number).

What is NOT removed: order ids (ORD-100001), product names, city names. They are needed to
help the customer, and they do not identify a person on their own. A real system decides this
list with its privacy / legal team.
"""
import re

PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("email", re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")),
    ("api_key", re.compile(r"\b(?:sk|pk|ghp|gho|xox[abp])[-_][A-Za-z0-9_\-]{16,}\b")),
    ("card_number", re.compile(r"\b(?:\d[ -]?){13,19}\b")),
    ("aadhaar", re.compile(r"\b\d{4}[ -]?\d{4}[ -]?\d{4}\b")),
    ("pan", re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b")),
    ("phone", re.compile(r"(?:\+91[ -]?|\b0)?\b[6-9]\d{9}\b")),
    ("secret", re.compile(r"(?i)\b(?:password|passcode|pin|otp|cvv)\b\s*(?:is|=|:)?\s*\S+")),
]


def redact_pii(text: str) -> tuple[str, list[str]]:
    """Returns (clean text, kinds found). kinds lets the caller log WHAT was removed, never the value."""
    found: list[str] = []
    for kind, pattern in PATTERNS:
        text, count = pattern.subn(f"[{kind}]", text)
        if count:
            found.append(kind)
    return text, found
