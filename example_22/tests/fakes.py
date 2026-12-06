"""
fakes.py: a scripted LLM for the RAG tests (no Ollama). It plays the three roles by system prompt:

    rewriter   a few scripted rewrites (follow-ups, Hinglish); otherwise echoes the message
    reranker   scores = share of the question's words found in the passage; an ORACLE list of
               topics the help center does not cover scores 0 (a real model judges this itself)
    answerer   the sentence of [S1] that shares most words with the question + " [S1]"

Every reply starts with <think>...</think> like qwen3, so the code must strip it.
`calls` counts calls per role, so tests can prove that a step did NOT call the LLM.
"""
import json
import re
from collections import Counter

from rag.bm25 import tokenize
from rag.prompts import ANSWER_PROMPT, REWRITE_PROMPT, RERANK_PROMPT

THINK = "<think>let me see</think>\n"
NOT_COVERED = {"drones", "bitcoin", "membership"}
REWRITES = {
    "and how long does that take?": "How long does a pending PAY-409 payment take to be reversed automatically?",
    "how soon will the technician come?": "When does the technician visit for WM-7FL installation after delivery?",
    "paisa kat gaya par order nahi bana": "Money was debited from my account but no order was created",
    "return kitne din mein kar sakte hain?": "How many days do I have to return an item?",
}


class RagFake:
    model_name = "fake"

    def __init__(self, fail: set[str] = frozenset(), drop_codes: bool = False, invent_label: bool = False):
        self.fail, self.drop_codes, self.invent_label = set(fail), drop_codes, invent_label
        self.calls: Counter = Counter()
        self.last_usage = {}

    def send_prompt(self, system_prompt, user_message, temperature=0.0, conversation_history=None):
        role = {REWRITE_PROMPT: "rewrite", RERANK_PROMPT: "rerank", ANSWER_PROMPT: "answer"}[system_prompt]
        self.calls[role] += 1
        if role in self.fail:
            raise TimeoutError(f"{role} model timed out")
        return THINK + getattr(self, "_" + role)(user_message)

    def _rewrite(self, message):
        latest = message.split("Latest message:\n", 1)[1].strip()
        query = REWRITES.get(latest, latest)
        if self.drop_codes:
            query = re.sub(r"\b[A-Z]{2,}-[A-Z0-9]+\b", "the code", query)
        return json.dumps({"query": query})

    def _rerank(self, message):
        question = message.split("Question:\n", 1)[1].split("\n\nPassages:", 1)[0]
        words = set(tokenize(question)) - {"shopeasy"}
        passages = re.split(r"\n\n(?=\[\d+\] )", message.split("Passages:\n", 1)[1])
        scores = []
        for passage in passages:
            number = int(re.match(r"\[(\d+)\]", passage).group(1))
            found = words & set(tokenize(passage))
            score = 0 if words & NOT_COVERED else round(100 * len(found) / max(len(words), 1))
            scores.append({"id": number, "score": score})
        return json.dumps({"scores": scores})

    def _answer(self, message):
        source = message.split("[S1] ", 1)[1].split("\n", 2)[1]
        words = set(tokenize(message.rsplit("Question:\n", 1)[1]))
        sentence = max(re.split(r"(?<=\.)\s", source), key=lambda s: len(words & set(tokenize(s))))
        return sentence + (" [S1][S9]" if self.invent_label else " [S1]")
