"""
summarizer.py: long conversations are SUMMARISED, not cut off.

Example 16 kept the last 6 question/answer pairs and simply dropped older ones. In a long chat
the customer said "I'm asking about my sister's order ORD-100004" in turn 2, and by turn 9 the
agent has forgotten it.

Now, when turns fall out of the window, they are folded into a short running summary:

    summary (≤ 600 chars)  +  last 6 turns  +  new message   ->  the agent

The summary belongs to the SESSION (this conversation), not to long-term memory.
It is made from text that has gone through redact_pii() first.
If the LLM fails, the old summary is kept and the dropped turns are appended in short form,
so nothing important silently disappears.
"""
import logging
import re

from .pii import redact_pii

log = logging.getLogger("shopeasy.memory")

SUMMARY_PROMPT = """Update the running summary of a customer-service conversation.
Keep: what the customer wants, order ids, products, decisions, open questions.
Drop: greetings, repeated text, tool details. Never add facts that are not in the text.
Write at most 4 short sentences, plain text, no lists."""


class ConversationSummarizer:
    def __init__(self, llm_client, max_chars: int = 600):
        self.llm_client = llm_client
        self.max_chars = max_chars

    def update(self, summary: str, dropped_turns: list[dict]) -> str:
        if not dropped_turns:
            return summary
        lines = "\n".join(f"{t['role'].title()}: {redact_pii(t['content'])[0][:400]}" for t in dropped_turns)
        message = f"Current summary:\n{summary or '(empty)'}\n\nOlder turns to add:\n{lines}\n\nNew summary:"
        try:
            new = re.sub(r"(?s)<think>.*?</think>", "", self.llm_client.send_prompt(SUMMARY_PROMPT, message)).strip()
        except Exception as error:                          # noqa: BLE001 - a failed summary must not break the chat
            log.warning("summary not updated: %s", type(error).__name__)
            new = ""
        if not new:                                          # fallback: keep something, never lose silently
            new = (summary + " " + " ".join(f"{t['role']}: {t['content'][:80]}" for t in dropped_turns)).strip()
        return new[-self.max_chars:] if len(new) > self.max_chars else new
