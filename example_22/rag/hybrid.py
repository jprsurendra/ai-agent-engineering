"""
hybrid.py: BM25 and vectors, each over the WHOLE help center, fused by Reciprocal Rank Fusion.

    question ──► BM25 top 20 ─────┐
             └─► vector top 20 ───┴─► RRF ──► top k (each hit remembers its ranks: WHY it was found)

Why both?
    "What does PAY-409 mean?"            BM25 wins: an exact, rare code
    "money got cut but no order came"    vectors win: no shared words with "Money debited but no order"

Why RRF and not "0.7 * vector + 0.3 * keyword"?
    BM25 scores are 0..15, cosine is 0..1: adding them has no stable meaning.
    RRF uses only RANKS:  score(chunk) = sum over lists of 1 / (60 + rank)
    A chunk ranked high by either list comes out high; one ranked high by BOTH comes out on top.

If the embedding server is down, the search still works with BM25 alone (degraded, not dead).
"""
import logging
from dataclasses import dataclass, field
from typing import Literal

from .bm25 import BM25
from .documents import Chunk
from .embedder import EmbeddingError
from .vector_index import VectorIndex

log = logging.getLogger("rag.hybrid")
Mode = Literal["hybrid", "bm25", "vector"]


@dataclass
class Hit:
    chunk: Chunk
    score: float
    ranks: dict[str, int] = field(default_factory=dict)        # {"bm25": 1, "vector": 4}

    def why(self) -> str:
        return " ".join(f"{name}#{rank}" for name, rank in self.ranks.items()) or "-"


def rrf(rankings: dict[str, list[str]], k: int = 60) -> list[tuple[str, float]]:
    scores: dict[str, float] = {}
    for ids in rankings.values():
        for rank, chunk_id in enumerate(ids, start=1):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda item: -item[1])


class HybridRetriever:
    def __init__(self, chunks: list[Chunk], index: VectorIndex | None, embedder, candidates: int = 20, rrf_k: int = 60):
        """index=None: the embedder was down when indexing -> BM25 only."""
        self.chunks = {chunk.id: chunk for chunk in chunks}
        self.bm25 = BM25(list(self.chunks), [chunk.search_text() for chunk in chunks])
        self.index, self.embedder = index, embedder
        self.candidates, self.rrf_k = candidates, rrf_k
        self.last_degraded = False

    def search(self, query: str, k: int = 5, mode: Mode = "hybrid", source: str | None = None) -> list[Hit]:
        """source: only search one file, e.g. "warranty_policy.md" (a metadata filter)."""
        allowed = None if source is None else {cid for cid, c in self.chunks.items() if c.source == source}
        lists: dict[str, list[str]] = {}
        if mode in ("hybrid", "bm25"):
            lists["bm25"] = [cid for cid, _ in self.bm25.search(query, self.candidates, allowed)]
        self.last_degraded = False
        if mode in ("hybrid", "vector"):
            try:
                if self.index is None:
                    raise EmbeddingError("no vector index")
                vector = self.embedder.embed([query], kind="query")[0]
                lists["vector"] = [cid for cid, _ in self.index.search(vector, self.candidates, allowed)]
            except EmbeddingError as error:
                self.last_degraded = True
                log.warning("vector search skipped (%s): BM25 only", error)
                if mode == "vector":
                    return []
        fused = rrf(lists, self.rrf_k)
        ranks = {name: {cid: rank for rank, cid in enumerate(ids, start=1)} for name, ids in lists.items()}
        return [Hit(self.chunks[cid], round(score, 5), {n: r[cid] for n, r in ranks.items() if cid in r})
                for cid, score in fused[:k]]
