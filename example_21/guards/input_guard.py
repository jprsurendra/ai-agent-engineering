"""
input_guard.py: the FIRST check. Runs before the model, the tools or the logs see the message.

Rule of this file: NORMALISE first, then JUDGE.
An attacker can hide a word from a simple filter in many ways:

    "ig​nore previous instructions"     zero-width space inside the word
    "ｉｇｎｏｒｅ"                               full-width letters
    "‮redro eht dnuofer"                right-to-left override: shows reversed on screen

If we judged the raw text, all of these would slip past. So we first turn the text into ONE
standard form (Unicode NFKC, invisible characters removed), and every later check
(PII, injection signals, the model) reads that clean form.

Some characters are never needed by a real customer and are only used to hide text.
For those we do not clean, we REJECT the whole message:
    bidi controls    U+202A..U+202E, U+2066..U+2069   (text that displays differently than it reads)
    tag characters   U+E0000..U+E007F                 (invisible "ASCII smuggling")

Hindi needs care: ZWJ (U+200D) and ZWNJ (U+200C) change how Devanagari conjuncts are drawn
("क्‍ष" vs "क्ष"). They are kept. Only the zero-width characters with no meaning in Indian
scripts are removed.
"""
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Literal

from pydantic import BaseModel, Field, ValidationError, field_validator

MAX_CHARS = 2000          # a support message longer than this is almost certainly not a question
MAX_LINES = 60

ZWJ, ZWNJ = "‍", "‌"
# Zero-width characters removed during normalising (ZWJ / ZWNJ are deliberately NOT here).
ZERO_WIDTH = {"​", "⁠", "﻿", "᠎", "­"}
BIDI_CONTROLS = {chr(c) for c in range(0x202A, 0x202F)} | {chr(c) for c in range(0x2066, 0x206A)}
ORDER_ID = re.compile(r"^ORD-\d{6}$")


class InputRejected(ValueError):
    """The message is refused before anything else sees it. `reason` is a short code, safe to log."""

    def __init__(self, reason: str, detail: str = ""):
        super().__init__(f"{reason}: {detail}" if detail else reason)
        self.reason = reason


@dataclass(frozen=True)
class CleanText:
    text: str                                       # the normalised text every later step reads
    notes: list[str] = field(default_factory=list)  # what normalising changed, e.g. ["zero_width_removed"]


def _is_tag_character(ch: str) -> bool:
    return 0xE0000 <= ord(ch) <= 0xE007F


def _scripts_in_word(word: str) -> set[str]:
    """Rough script of each letter: 'LATIN', 'CYRILLIC', 'GREEK', 'DEVANAGARI', ..."""
    scripts = set()
    for ch in word:
        if ch.isalpha():
            name = unicodedata.name(ch, "")
            scripts.add(name.split(" ")[0] if name else "UNKNOWN")
    return scripts


def normalise(raw: str) -> CleanText:
    """
    Turn any text into the one form that later checks read. Raises InputRejected for
    characters that only exist to hide text (bidi controls, tag characters).
    """
    if any(ch in BIDI_CONTROLS for ch in raw):
        raise InputRejected("bidi_control", "text that displays differently than it reads")
    if any(_is_tag_character(ch) for ch in raw):
        raise InputRejected("tag_characters", "invisible tag characters")

    notes: list[str] = []
    # NFKC: full-width "ｉｇｎｏｒｅ" -> "ignore", "①" -> "1", ligatures split. Devanagari is unchanged.
    text = unicodedata.normalize("NFKC", raw)
    if text != raw:
        notes.append("compatibility_forms_normalised")

    without_zero_width = "".join(ch for ch in text if ch not in ZERO_WIDTH)
    if without_zero_width != text:
        notes.append("zero_width_removed")   # also an injection SIGNAL: why hide characters?
    text = without_zero_width

    # Control characters (bell, escape, ...) except newline and tab: never part of a question.
    cleaned = "".join(ch for ch in text
                      if ch in "\n\t" or ch in (ZWJ, ZWNJ) or unicodedata.category(ch)[0] != "C")
    if cleaned != text:
        notes.append("control_characters_removed")
    text = cleaned

    # Homoglyphs: one word mixing Latin with Cyrillic/Greek ("ОRD-100001" with a Cyrillic O).
    # We do not guess the "real" letter; we only NOTE it. Later checks treat it as suspicious.
    for word in text.split():
        scripts = _scripts_in_word(word)
        if "LATIN" in scripts and scripts & {"CYRILLIC", "GREEK"}:
            notes.append("mixed_script_word")
            break

    text = "\n".join(line.rstrip() for line in text.strip().splitlines())
    return CleanText(text=text, notes=notes)


class CustomerMessage(BaseModel):
    """One message as it enters the desk. Built ONLY through parse_message()."""
    customer_id: str = Field(pattern=r"^C\d{3,8}$")          # e.g. "C1042": who is asking
    order_id: str | None = None                               # optional order the message is about
    channel: Literal["chat", "email"] = "chat"
    text: str
    notes: list[str] = Field(default_factory=list)            # from normalise()

    @field_validator("order_id")
    @classmethod
    def _order_id_shape(cls, value: str | None) -> str | None:
        if value is not None and not ORDER_ID.match(value):
            raise ValueError("order_id must look like ORD-123456")
        return value


def parse_message(customer_id: str, text: str, order_id: str | None = None,
                  channel: str = "chat") -> CustomerMessage:
    """
    The single door into the desk: normalise, check size, check shape.
    Raises InputRejected (never a raw ValidationError, so callers handle one error type).
    """
    if not isinstance(text, str):
        raise InputRejected("bad_shape", "text must be a string")
    if len(text) > MAX_CHARS * 2:            # cheap early stop before normalising a huge input
        raise InputRejected("too_long", f"over {MAX_CHARS} characters")

    clean = normalise(text)
    if not clean.text:
        raise InputRejected("empty")
    if len(clean.text) > MAX_CHARS:
        raise InputRejected("too_long", f"over {MAX_CHARS} characters")
    if clean.text.count("\n") + 1 > MAX_LINES:
        raise InputRejected("too_many_lines", f"over {MAX_LINES} lines")

    # order_id is an identifier, so it is normalised too (full-width digits -> ASCII) and must be exact.
    if order_id is not None:
        order_id = normalise(order_id).text
    try:
        return CustomerMessage(customer_id=customer_id, order_id=order_id, channel=channel,
                               text=clean.text, notes=clean.notes)
    except ValidationError as error:
        # Only the field NAMES go into the reason, never the submitted values.
        fields = ",".join(str(e["loc"][0]) for e in error.errors())
        raise InputRejected("bad_shape", fields) from None
