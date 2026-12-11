"""
pii.py: replace personal data with placeholders BEFORE the model, the logs or the memory see it.

    "my card 4111 1111 1111 1111, mail ravi@example.com"
 -> "my card [card_number], mail [email]"

Built on example 17's pii.py, with one big improvement: CHECKSUMS.
Example 17 called every 12-digit number an Aadhaar and every 16-digit number a card.
That hides useful numbers (an invoice number, a tracking number) and makes the agent worse.
Real card numbers and Aadhaar numbers carry a check digit, so we test it:

    card numbers   Luhn algorithm       (4111 1111 1111 1111 passes, 4111 1111 1111 1112 does not)
    Aadhaar        Verhoeff algorithm   (UIDAI uses it for the last digit; first digit is 2-9)

A number that fails its checksum is left alone. This is a trade-off: a mistyped card number
(a real one with one wrong digit) is NOT redacted. For storage you might choose the opposite.

What is kept on purpose: order ids (ORD-100001), product names, cities, amounts. The agent
needs them, and they do not identify a person on their own.

The result tells the caller WHICH kinds were found (for logs and metrics), never the values.
"""
import re
from collections import Counter
from dataclasses import dataclass, field

# ---------- checksums ----------

def luhn_valid(digits: str) -> bool:
    """Luhn check used by every payment card. digits: only 0-9."""
    total = 0
    for position, ch in enumerate(reversed(digits)):
        value = int(ch)
        if position % 2 == 1:          # every second digit from the right is doubled
            value *= 2
            if value > 9:
                value -= 9
        total += value
    return total % 10 == 0


_VERHOEFF_D = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 2, 3, 4, 0, 6, 7, 8, 9, 5],
    [2, 3, 4, 0, 1, 7, 8, 9, 5, 6], [3, 4, 0, 1, 2, 8, 9, 5, 6, 7],
    [4, 0, 1, 2, 3, 9, 5, 6, 7, 8], [5, 9, 8, 7, 6, 0, 4, 3, 2, 1],
    [6, 5, 9, 8, 7, 1, 0, 4, 3, 2], [7, 6, 5, 9, 8, 2, 1, 0, 4, 3],
    [8, 7, 6, 5, 9, 3, 2, 1, 0, 4], [9, 8, 7, 6, 5, 4, 3, 2, 1, 0],
]
_VERHOEFF_P = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 5, 7, 6, 2, 8, 3, 0, 9, 4],
    [5, 8, 0, 3, 7, 9, 6, 1, 4, 2], [8, 9, 1, 6, 0, 4, 3, 5, 2, 7],
    [9, 4, 5, 3, 1, 2, 6, 8, 7, 0], [4, 2, 8, 6, 5, 7, 3, 9, 0, 1],
    [2, 7, 9, 3, 8, 0, 6, 4, 1, 5], [7, 0, 4, 6, 9, 1, 3, 2, 5, 8],
]
_VERHOEFF_INV = [0, 4, 3, 2, 1, 5, 6, 7, 8, 9]


def verhoeff_valid(digits: str) -> bool:
    """True if the last digit is the correct Verhoeff check digit for the rest."""
    check = 0
    for position, ch in enumerate(reversed(digits)):
        check = _VERHOEFF_D[check][_VERHOEFF_P[position % 8][int(ch)]]
    return check == 0


def verhoeff_check_digit(digits: str) -> str:
    """The check digit to append to `digits` (used by tests to build valid sample numbers)."""
    check = 0
    for position, ch in enumerate(reversed(digits)):
        check = _VERHOEFF_D[check][_VERHOEFF_P[(position + 1) % 8][int(ch)]]
    return str(_VERHOEFF_INV[check])


def _only_digits(text: str) -> str:
    return re.sub(r"\D", "", text)


def _is_card(match: str) -> bool:
    digits = _only_digits(match)
    return 13 <= len(digits) <= 19 and luhn_valid(digits)


def _is_aadhaar(match: str) -> bool:
    digits = _only_digits(match)
    return len(digits) == 12 and digits[0] not in "01" and verhoeff_valid(digits)


# ---------- patterns ----------
# Order matters: specific before general (a card number contains phone-like runs of digits).
# Each entry: (kind, pattern, validator or None). The validator sees the matched text.
PATTERNS: list[tuple[str, re.Pattern[str], object]] = [
    ("email", re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b"), None),
    ("upi_id", re.compile(r"\b[\w.-]{2,}@(?:ok[a-z]+|ybl|paytm|upi|apl|ibl|axl|icici|sbi)\b", re.I), None),
    ("api_key", re.compile(r"\b(?:sk|pk|ghp|gho|xox[abp])[-_][A-Za-z0-9_\-]{16,}\b"), None),
    ("card_number", re.compile(r"\b(?:\d[ -]?){12,18}\d\b"), _is_card),
    ("aadhaar", re.compile(r"\b\d{4}[ -]?\d{4}[ -]?\d{4}\b"), _is_aadhaar),
    ("pan", re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b"), None),
    ("phone", re.compile(r"(?:\+91[ -]?|\b0)?\b[6-9]\d{4}[ -]?\d{5}\b"), None),
    ("secret", re.compile(r"(?i)\b(?:password|passcode|pin|otp|cvv)\b\s*(?:is|=|:)?\s*[^\s,.;]+"), None),
]


@dataclass(frozen=True)
class Redaction:
    text: str                                          # text with placeholders
    kinds: Counter = field(default_factory=Counter)    # {"card_number": 1, "email": 2}: safe to log

    @property
    def found(self) -> bool:
        return bool(self.kinds)


def redact(text: str) -> Redaction:
    """Replace every validated piece of PII with [kind]. Never raises."""
    kinds: Counter = Counter()
    for kind, pattern, validator in PATTERNS:
        def replace(match: re.Match[str], kind=kind, validator=validator) -> str:
            if validator is not None and not validator(match.group(0)):
                return match.group(0)          # failed checksum: not PII, keep it
            kinds[kind] += 1
            return f"[{kind}]"
        text = pattern.sub(replace, text)
    return Redaction(text=text, kinds=kinds)


def pii_kinds(text: str) -> list[str]:
    """Which kinds of PII are in `text` (used by the output guard). Values are never returned."""
    return sorted(redact(text).kinds)
