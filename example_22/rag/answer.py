"""
answer.py: an answer ONLY from the sources, with citations that CODE checks.

    sources given to the model:  [S1] Payments and EMI > Payment error codes
                                 PAY-402 means ... PAY-409 means ...
    the model must end each fact with [S1] ... or reply NOT_FOUND

    code checks:
      [S7] when there are only 3 sources -> removed and reported (an invented source)
      no valid label at all              -> status "unverified" (the UI can show a warning)
      NOT_FOUND                          -> a fixed, honest message
      no sources at all                  -> NOT_FOUND without calling the LLM
"""
import logging
import re
from dataclasses import dataclass, field
from typing import Literal

from .hybrid import Hit
from .llm_json import strip_think
from .prompts import ANSWER_PROMPT

log = logging.getLogger("rag.answer")
_LABEL = re.compile(r"\[S(\d+)\]")
NOT_FOUND_MESSAGE = "Sorry, I could not find this in the ShopEasy help center. Please contact support."
ERROR_MESSAGE = "Sorry, I cannot answer right now. Please try again in a moment."
Status = Literal["answered", "unverified", "not_found", "error"]


@dataclass(frozen=True)
class Citation:
    label: str                                   # "S1"
    source: str                                  # "payments_and_emi.md"
    section: str


@dataclass
class Answer:
    text: str
    status: Status
    citations: list[Citation] = field(default_factory=list)
    invalid_labels: list[str] = field(default_factory=list)


def render_sources(hits: list[Hit]) -> str:
    return "\n\n".join(f"[S{i}] {h.chunk.title} > {h.chunk.section}\n{h.chunk.text}" for i, h in enumerate(hits, 1))


class GroundedAnswerer:
    def __init__(self, llm_client):
        self.llm_client = llm_client

    def answer(self, question: str, hits: list[Hit]) -> Answer:
        if not hits:
            return Answer(NOT_FOUND_MESSAGE, "not_found")
        try:
            reply = self.llm_client.send_prompt(ANSWER_PROMPT, f"Sources:\n{render_sources(hits)}\n\n"
                                                               f"Question:\n{question}")
        except Exception as error:                          # noqa: BLE001
            log.warning("answer failed: %s", type(error).__name__)
            return Answer(ERROR_MESSAGE, "error")
        return self.check(strip_think(reply), hits)

    @staticmethod
    def check(text: str, hits: list[Hit]) -> Answer:
        text = text.strip()
        if not text or text.upper().startswith("NOT_FOUND"):
            return Answer(NOT_FOUND_MESSAGE, "not_found")
        valid, invalid = [], []
        for number in dict.fromkeys(_LABEL.findall(text)):            # unique, in order
            if 1 <= int(number) <= len(hits):
                chunk = hits[int(number) - 1].chunk
                valid.append(Citation(f"S{number}", chunk.source, chunk.section))
            else:
                invalid.append(f"S{number}")
        for label in invalid:
            text = text.replace(f"[{label}]", "")
        return Answer(re.sub(r"[ \t]{2,}", " ", text).strip(), "answered" if valid else "unverified", valid, invalid)
