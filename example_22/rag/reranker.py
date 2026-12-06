"""
reranker.py: one LLM call reads the question with ALL candidates and scores each 0-100.

Retrieval (BM25, vectors) compares the question and a chunk SEPARATELY. A reranker reads them
TOGETHER, so it can tell "Refund timeline" from "EMI and returns" for "when do I get my money back
for an EMI purchase?". It is slower, so it only sees the top 8 candidates.

    one call for all candidates (not one call per candidate: 8x cheaper)
    <think> removed, scores clamped to 0..100, unknown passage numbers ignored
    min_score: passages the model calls unrelated are DROPPED -> "not found" becomes possible
    any failure -> the fused order is kept, used_llm=False and the reason: never fails silently

Production alternative: a cross-encoder model (e.g. bge-reranker) does the same job without an LLM.
"""
import logging
from dataclasses import dataclass, field

from .hybrid import Hit
from .llm_json import json_object
from .prompts import RERANK_PROMPT

log = logging.getLogger("rag.reranker")


@dataclass
class RerankResult:
    hits: list[Hit]
    used_llm: bool
    scores: dict[str, float] = field(default_factory=dict)        # chunk id -> 0..100
    problem: str = ""


class LLMReranker:
    def __init__(self, llm_client, max_candidates: int = 8, passage_chars: int = 600, min_score: float = 30.0):
        self.llm_client, self.max_candidates = llm_client, max_candidates
        self.passage_chars, self.min_score = passage_chars, min_score

    def rerank(self, question: str, hits: list[Hit], k: int = 3) -> RerankResult:
        candidates = hits[: self.max_candidates]
        if not candidates:
            return RerankResult([], used_llm=False)
        passages = "\n\n".join(f"[{i}] ({h.chunk.title} > {h.chunk.section})\n{h.chunk.text[: self.passage_chars]}"
                               for i, h in enumerate(candidates, start=1))
        try:
            reply = self.llm_client.send_prompt(RERANK_PROMPT, f"Question:\n{question}\n\nPassages:\n{passages}")
        except Exception as error:                          # noqa: BLE001
            log.warning("rerank skipped: %s", type(error).__name__)
            return RerankResult(candidates[:k], used_llm=False, problem="llm_error")
        scores = self.parse(reply, len(candidates))
        if not scores:
            log.warning("rerank reply unusable: keeping the fused order")
            return RerankResult(candidates[:k], used_llm=False, problem="no valid scores")
        order = sorted(range(len(candidates)), key=lambda i: (-scores.get(i + 1, -1.0), i))   # unscored last
        kept = [candidates[i] for i in order if scores.get(i + 1, self.min_score) >= self.min_score]
        return RerankResult(kept[:k], used_llm=True,
                            scores={candidates[i - 1].chunk.id: s for i, s in scores.items()})

    @staticmethod
    def parse(reply: str, count: int) -> dict[int, float]:
        items = (json_object(reply) or {}).get("scores")
        scores: dict[int, float] = {}
        for item in items if isinstance(items, list) else []:
            try:
                number, score = int(item["id"]), float(item["score"])
            except (KeyError, TypeError, ValueError):
                continue
            if 1 <= number <= count:
                scores[number] = min(max(score, 0.0), 100.0)
        return scores
