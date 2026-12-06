"""
evaluation.py: measure retrieval instead of guessing.

A golden case names the TEXT that answers it, not a chunk id:
    {"id": "g05", "question": "What does PAY-409 mean?", "must_contain": "payment is still pending"}
Every chunk that contains that text is relevant, so the SAME golden set works for every chunk size,
every chunker and every retrieval mode.

Per case: the rank of the first relevant chunk. Over all answerable cases:
    hit@1, hit@3   share of cases with a relevant chunk in the top 1 / top 3
    MRR            mean of 1/rank (rank 1 -> 1.0, rank 2 -> 0.5, missed -> 0)
    words          words in the top 3 chunks = what the answer LLM must read (big chunks "win" hit@k unfairly)
Not-found cases (must_contain: null): correct when NOTHING is returned (only a reranker with
min_score can do that; plain retrieval always returns something).
"""
import json
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from statistics import mean

from .documents import Chunk


@dataclass
class GoldenCase:
    id: str
    question: str
    must_contain: str | None
    history: list[str] = field(default_factory=list)       # alternating customer / assistant turns
    tags: list[str] = field(default_factory=list)

    def history_messages(self) -> list[dict]:
        return [{"role": "user" if i % 2 == 0 else "assistant", "content": t} for i, t in enumerate(self.history)]


def load_golden(path: Path) -> list[GoldenCase]:
    return [GoldenCase(**json.loads(line)) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def first_relevant_rank(chunks: list[Chunk], must_contain: str) -> int | None:
    needle = " ".join(must_contain.lower().split())
    for rank, chunk in enumerate(chunks, start=1):
        if needle in " ".join(chunk.text.lower().split()):
            return rank
    return None


@dataclass
class Row:
    config: str
    hit1: float
    hit3: float
    mrr: float
    words: int
    not_found: str
    misses: list[str]


def evaluate(config: str, cases: list[GoldenCase], retrieve: Callable[[GoldenCase], list[Chunk]]) -> Row:
    ranks, words, empty = {}, [], []
    for case in cases:
        chunks = retrieve(case)
        if case.must_contain is None:
            empty.append(not chunks)
            continue
        ranks[case.id] = first_relevant_rank(chunks, case.must_contain)
        words.append(sum(len(chunk.text.split()) for chunk in chunks[:3]))
    found = list(ranks.values())
    return Row(config,
               hit1=round(mean(r is not None and r <= 1 for r in found), 2),
               hit3=round(mean(r is not None and r <= 3 for r in found), 2),
               mrr=round(mean(1 / r if r else 0.0 for r in found), 3),
               words=round(mean(words)) if words else 0,
               not_found=f"{sum(empty)}/{len(empty)}",
               misses=[case_id for case_id, r in ranks.items() if r is None or r > 3])


def report(rows: list[Row]) -> str:
    lines = [f"{'config':<28}{'hit@1':>7}{'hit@3':>7}{'MRR':>7}{'words':>7}{'not-found':>11}   missed (not in top 3)"]
    lines += [f"{r.config:<28}{r.hit1:>7}{r.hit3:>7}{r.mrr:>7}{r.words:>7}{r.not_found:>11}   {', '.join(r.misses) or '-'}"
              for r in rows]
    return "\n".join(lines)
