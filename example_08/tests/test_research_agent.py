"""
Tests for example 08 (Research & Synthesis Agent). They run WITHOUT Ollama.

Run from inside the example_08 folder:
    python3 -m pytest -q
"""
from pathlib import Path

import pytest

from knowledge import Document, Retriever, VectorIndex, cosine_similarity, load_documents, split_into_chunks
from research import NOT_IN_DOCUMENTS, QueryPlanner, ResearchAgent, check_citations, remove_invalid_citations
from tests.fakes import FakeEmbeddingClient, FakeLLMClient

DOCUMENTS = Path(__file__).resolve().parent.parent / "documents"


@pytest.fixture
def chunks():
    return [chunk for document in load_documents(DOCUMENTS) for chunk in split_into_chunks(document)]


@pytest.fixture
def retriever(chunks, tmp_path):
    embeddings = FakeEmbeddingClient()
    index = VectorIndex.build_or_load(chunks, embeddings, tmp_path / "cache.json")
    return Retriever(embeddings, index, top_k=3, min_score=0.2)


# ---------------- Chunking ----------------

def test_chunks_never_cross_headings_and_know_their_section(chunks):
    refund = [c for c in chunks if c.section == "Refund timeline"]
    assert len(refund) == 1 and refund[0].source == "returns_and_refunds.md"
    assert refund[0].text.startswith("Document: Returns and Refunds Policy | Section: Refund timeline\n")
    assert "Shipping" not in refund[0].text


def test_long_sections_are_split_with_overlap():
    text = "# T\n\n## S\n\n" + "\n\n".join(f"Paragraph {n} " + "x" * 80 for n in range(4))
    pieces = split_into_chunks(Document("t.md", text), max_characters=200)
    assert len(pieces) == 3
    assert "Paragraph 1" in pieces[0].text and "Paragraph 1" in pieces[1].text  # repeated = overlap


# ---------------- Embeddings, index, cache ----------------

def test_cosine_similarity():
    assert cosine_similarity([1, 0], [1, 0]) == pytest.approx(1.0)
    assert cosine_similarity([1, 0], [0, 1]) == pytest.approx(0.0)
    assert cosine_similarity([0, 0], [1, 1]) == 0.0


def test_search_finds_the_right_section(retriever):
    hits = retriever.search("refund money payment method working days")
    assert hits[0].chunk.section == "Refund timeline"


def test_min_score_removes_unrelated_chunks(retriever):
    assert retriever.search("annual revenue profit shareholders") == []


def test_cache_is_reused_until_a_document_changes(chunks, tmp_path):
    cache, embeddings = tmp_path / "cache.json", FakeEmbeddingClient()
    VectorIndex.build_or_load(chunks, embeddings, cache)
    VectorIndex.build_or_load(chunks, embeddings, cache)
    assert embeddings.calls == 1  # second time: loaded from the cache

    changed = chunks[:-1] + [split_into_chunks(Document("new.md", "# New\n\nSomething new"))[0]]
    VectorIndex.build_or_load(changed, embeddings, cache)
    assert embeddings.calls == 2  # a change means re-embedding


# ---------------- Planner ----------------

def test_planner_reads_queries_and_falls_back_to_the_question():
    planner = QueryPlanner(FakeLLMClient('{"search_queries": ["coins on return", "refund time", "x", "y"]}',
                                         "I am not sure"))
    assert planner.plan("question") == ["coins on return", "refund time", "x"]  # at most 3
    assert planner.plan("the original question") == ["the original question"]


# ---------------- Citations ----------------

def test_citation_checker():
    good = check_citations("Returns are allowed for 10 days [1]. Money arrives in 5-7 days [2][3].", 3)
    assert good.is_valid and good.cited_numbers == {1, 2, 3}

    bad = check_citations("Returns are allowed for 10 days [1]. Coins never expire. Ask support [7].", 3)
    assert bad.invalid_numbers == {7}
    assert bad.sentences_without_citation == ["Coins never expire."]


def test_remove_invalid_citations():
    assert remove_invalid_citations("A [1]. B [9]. C [2, 9].", 2) == "A [1]. B . C [2]."


# ---------------- The agent ----------------

def test_answer_with_citations_and_sources(retriever):
    llm = FakeLLMClient('{"search_queries": ["refund timeline money"]}',
                        "Money reaches the original payment method in 5-7 working days [1].")
    answer = ResearchAgent(llm, retriever, QueryPlanner(llm)).research("When will I get my refund?")
    assert answer.citation_problems == []
    assert answer.cited_sources()[0][1].chunk.section == "Refund timeline"
    assert "[1] (returns_and_refunds.md > Refund timeline)" in llm.calls[1]["system"]  # numbered sources


def test_bad_citations_are_sent_back_once(retriever):
    llm = FakeLLMClient('{"search_queries": ["refund timeline money"]}',
                        "It takes 5-7 days [8]. That is quick.",
                        "It takes 5-7 working days [1].")
    answer = ResearchAgent(llm, retriever, QueryPlanner(llm)).research("Refund time?")
    assert answer.text == "It takes 5-7 working days [1]." and answer.citation_problems == []
    assert "[8]" in llm.calls[2]["history"][-1]["content"] and "do not exist: [8]" in llm.calls[2]["user"]


def test_nothing_relevant_means_no_answer_is_written(retriever):
    llm = FakeLLMClient('{"search_queries": ["annual revenue profit shareholders"]}')
    answer = ResearchAgent(llm, retriever, QueryPlanner(llm)).research("What was last year's revenue?")
    assert answer.text == NOT_IN_DOCUMENTS
    assert len(llm.calls) == 1  # only the planner ran; the writer was never asked


def test_sources_from_several_queries_are_merged_without_duplicates(retriever):
    llm = FakeLLMClient('{"search_queries": ["coins return wallet expiry", "coins return wallet expiry"]}',
                        "Coins go back to the wallet [1].")
    answer = ResearchAgent(llm, retriever, QueryPlanner(llm)).research("Coins on return?")
    ids = [hit.chunk.chunk_id for hit in answer.sources]
    assert len(ids) == len(set(ids))
