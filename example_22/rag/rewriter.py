"""
rewriter.py: make the question searchable before searching.

    customer: What does error PAY-409 mean?
    bot     : The payment is still pending with the bank ... [S1]
    customer: and how long does that take?          <- searched as is: "that" matches nothing useful
    query   : How long does a pending PAY-409 payment take to be confirmed or reversed?

    customer: paisa kat gaya par order nahi bana    <- Hinglish: few words match the English help center
    query   : Money was debited but no order was created

Rules enforced by CODE, not only asked in the prompt:
    - standalone English question, no history -> no LLM call at all (it is used as is)
    - codes and ids in the message (PAY-409, AC-150, ORD-100001) must survive, else the original is used
    - empty, too long or failed -> the original (rewriting may help; it must never hurt)
"""
import logging
import re
from dataclasses import dataclass

from .llm_json import json_object
from .prompts import REWRITE_PROMPT

log = logging.getLogger("rag.rewriter")
_CODE = re.compile(r"\b[A-Z]{2,}-[A-Z0-9]+\b")
_HINGLISH = re.compile(r"\b(kya|kab|kaise|kitne|kitna|nahi|nahin|hai|hain|mera|meri|mujhe|paisa|paise|kat|wapas|"
                       r"karna|karu|kar|ho|gaya|gayi|chahiye|kaun|kyun)\b|[ऀ-ॿ]", re.I)


@dataclass(frozen=True)
class Rewrite:
    query: str
    changed: bool
    reason: str = ""


class QueryRewriter:
    def __init__(self, llm_client, history_turns: int = 3):
        self.llm_client, self.history_turns = llm_client, history_turns

    def rewrite(self, question: str, history: list[dict] | None = None) -> Rewrite:
        question = question.strip()
        recent = [m for m in (history or []) if m.get("role") in ("user", "assistant")][-2 * self.history_turns:]
        if not recent and not _HINGLISH.search(question):
            return Rewrite(question, False, "standalone")
        lines = "\n".join(f"{m['role'].title()}: {m['content'][:300]}" for m in recent) or "(none)"
        try:
            reply = self.llm_client.send_prompt(REWRITE_PROMPT,
                                                f"Earlier conversation:\n{lines}\n\nLatest message:\n{question}")
        except Exception as error:                          # noqa: BLE001 - never worse than no rewrite
            log.warning("rewrite skipped: %s", type(error).__name__)
            return Rewrite(question, False, "llm_error")
        query = str((json_object(reply) or {}).get("query", "")).strip()
        if not query or len(query) > 300:
            return Rewrite(question, False, "unusable reply")
        lost = [code for code in _CODE.findall(question) if code not in query]
        if lost:
            log.warning("rewrite dropped %s: using the original", lost)
            return Rewrite(question, False, f"dropped {', '.join(lost)}")
        return Rewrite(query, query != question, "rewritten")
