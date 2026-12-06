"""
pipeline.py: RagPipeline, the whole flow in one place.

    question (+ chat history)
      1. rewrite    follow-up / Hinglish -> standalone English query       (LLM, only when needed)
      2. retrieve   hybrid BM25 + vectors, top 8 candidates                 (no LLM)
      3. rerank     one LLM call scores the 8, keeps the best 3, drops unrelated ones
      4. answer     only from those 3, with [S1] citations checked by code
    -> RagResult: the answer, its status, the sources, AND every intermediate step (for debugging/eval)

Each LLM step can be switched off (rewrite=False, rerank=False) to measure what it adds:
see main.py --eval.
"""
import time
from dataclasses import dataclass, field

from .answer import Answer, GroundedAnswerer
from .hybrid import Hit, HybridRetriever, Mode
from .reranker import LLMReranker
from .rewriter import QueryRewriter


@dataclass
class RagResult:
    question: str
    query: str                                   # what was actually searched
    answer: Answer
    candidates: list[Hit] = field(default_factory=list)
    context: list[Hit] = field(default_factory=list)           # what the answer LLM read
    reranked: bool = False
    degraded: list[str] = field(default_factory=list)          # e.g. ["vector search off", "rerank: llm_error"]
    seconds: dict[str, float] = field(default_factory=dict)


class RagPipeline:
    def __init__(self, retriever: HybridRetriever, llm_client, mode: Mode = "hybrid", candidates: int = 8,
                 context_k: int = 3, rewrite: bool = True, rerank: bool = True):
        self.retriever, self.mode = retriever, mode
        self.candidates, self.context_k = candidates, context_k
        self.rewriter = QueryRewriter(llm_client) if rewrite else None
        self.reranker = LLMReranker(llm_client) if rerank else None
        self.answerer = GroundedAnswerer(llm_client)

    def retrieve(self, question: str, history: list[dict] | None = None,
                 source: str | None = None) -> RagResult:
        """Steps 1-3 only (no answer): used by the eval and by the MCP tool."""
        seconds, degraded = {}, []
        started = time.perf_counter()
        query = question
        if self.rewriter:
            rewrite = self.rewriter.rewrite(question, history)
            query = rewrite.query
            if rewrite.reason in ("llm_error", "unusable reply") or rewrite.reason.startswith("dropped"):
                degraded.append(f"rewrite: {rewrite.reason}")
        seconds["rewrite"] = time.perf_counter() - started

        started = time.perf_counter()
        candidates = self.retriever.search(query, self.candidates, self.mode, source)
        if self.retriever.last_degraded:
            degraded.append("vector search off")
        seconds["retrieve"] = time.perf_counter() - started

        started = time.perf_counter()
        context, reranked = candidates[: self.context_k], False
        if self.reranker:
            result = self.reranker.rerank(query, candidates, self.context_k)
            context, reranked = result.hits, result.used_llm
            if result.problem:
                degraded.append(f"rerank: {result.problem}")
        seconds["rerank"] = time.perf_counter() - started
        return RagResult(question, query, Answer("", "not_found"), candidates, context, reranked, degraded,
                         {name: round(value, 3) for name, value in seconds.items()})

    def ask(self, question: str, history: list[dict] | None = None, source: str | None = None) -> RagResult:
        result = self.retrieve(question, history, source)
        started = time.perf_counter()
        result.answer = self.answerer.answer(question if result.query == question else
                                             f"{question}\n(Search query used: {result.query})", result.context)
        result.seconds["answer"] = round(time.perf_counter() - started, 3)
        return result
