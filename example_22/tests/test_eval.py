"""The golden set and the retrieval metrics, plus a regression floor for every configuration."""
from rag import RagPipeline
from rag.evaluation import Row, evaluate, first_relevant_rank, load_golden, report
from tests.conftest import GOLDEN
from tests.fakes import RagFake

CASES = load_golden(GOLDEN)


def test_every_golden_answer_exists_in_the_help_center(retriever):
    chunks = list(retriever.chunks.values())
    for case in CASES:
        if case.must_contain:
            assert first_relevant_rank(chunks, case.must_contain), case.id
    assert len(CASES) == 27 and sum(c.must_contain is None for c in CASES) == 3


def test_metrics_by_hand():
    class C:
        def __init__(self, text):
            self.text = text
    cases = load_golden(GOLDEN)[:2] + [load_golden(GOLDEN)[-1]]       # g01, g02, g27 (not-found)
    answers = {"g01": [C("x"), C("PAY-409 means the payment is still pending")], "g02": [C("y")], "g27": []}
    row = evaluate("hand", cases, lambda case: answers[case.id])
    assert (row.hit1, row.hit3, row.mrr, row.not_found, row.misses) == (0.0, 0.5, 0.25, "1/1", ["g02"])
    assert "hand" in report([row])


def run(retriever, mode="hybrid", **pipeline) -> Row:
    if pipeline:
        p = RagPipeline(retriever, RagFake(), context_k=5, **pipeline)
        return evaluate(mode, CASES, lambda c: [h.chunk for h in p.retrieve(c.question, c.history_messages()).context])
    return evaluate(mode, CASES, lambda c: [h.chunk for h in retriever.search(c.question, 5, mode)])


def test_regression_floors(retriever):
    """Not a quality claim (test embedder + scripted LLM): a guard that a change does not break retrieval."""
    assert run(retriever, "bm25").hit3 >= 0.85
    hybrid = run(retriever, "hybrid")
    rewritten = run(retriever, rewrite=True, rerank=False)
    reranked = run(retriever, rewrite=True, rerank=True)
    assert hybrid.hit3 >= 0.85 and hybrid.not_found == "0/3"     # retrieval alone never says "not found"
    assert rewritten.hit3 > hybrid.hit3                          # follow-ups and Hinglish are rescued
    assert {"g21", "g22", "g23", "g24"}.isdisjoint(rewritten.misses)
    assert reranked.not_found == "3/3"                           # only the reranker can drop everything


def test_a_weak_reranker_can_hurt_measure_it(retriever):
    """The scripted reranker only counts shared words. It drops "swap my shoes for a bigger size"
    although retrieval found it: a reranker is not automatically better. That is why --eval exists."""
    rewritten = run(retriever, rewrite=True, rerank=False)
    reranked = run(retriever, rewrite=True, rerank=True)
    assert "g13" in reranked.misses and "g13" not in rewritten.misses
