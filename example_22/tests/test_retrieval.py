"""Documents, chunking, BM25, vectors, RRF and the hybrid retriever (no LLM, no Ollama)."""
import numpy as np
import pytest

from rag import (ChunkingPolicy, EmbeddingError, HashingEmbedder, HybridRetriever, VectorIndex, build_retriever,
                 chunk_by_words, chunk_document, load_folder, parse_markdown, rrf)
from rag.bm25 import BM25, tokenize
from tests.conftest import HELP_CENTER

DOC = """# Payments and EMI

## Payment methods
We accept UPI and cards.

## Payment error codes
PAY-402 means your bank declined the payment. Check the card limit.
PAY-409 means the payment is still pending.
"""


# ---------------- documents and chunking ----------------

def test_markdown_keeps_title_and_sections():
    doc = parse_markdown("payments.md", DOC)
    assert doc.title == "Payments and EMI"
    assert [s.heading for s in doc.sections] == ["Payment methods", "Payment error codes"]


def test_chunks_never_cross_a_section():
    chunks = chunk_document(parse_markdown("payments.md", DOC))
    assert [c.section for c in chunks] == ["Payment methods", "Payment error codes"]
    assert "UPI" not in chunks[1].text and chunks[1].search_text().startswith("Payments and EMI > Payment error codes")


def test_long_sections_are_split_at_sentences_with_overlap():
    text = "# T\n\n## Long\n" + " ".join(f"Sentence number {i} has five words." for i in range(30))
    chunks = chunk_document(parse_markdown("t.md", text), ChunkingPolicy(max_words=30, overlap_words=12))
    assert len(chunks) > 1 and all(len(c.text.split()) <= 30 for c in chunks)
    assert all(c.text.endswith(".") for c in chunks)                       # never cut mid-sentence
    from rag.chunker import sentences
    assert sentences(chunks[1].text)[:2] == sentences(chunks[0].text)[-2:]   # overlap = 2 whole sentences (12 words)


def test_chunk_ids_depend_on_content_not_position():
    first = chunk_document(parse_markdown("p.md", DOC))
    edited = chunk_document(parse_markdown("p.md", DOC.replace("UPI and cards", "UPI, cards and wallets")))
    assert first[1].id == edited[1].id and first[0].id != edited[0].id


def test_bad_policy_is_rejected():
    with pytest.raises(ValueError):
        ChunkingPolicy(max_words=50, overlap_words=50)


def test_word_windows_mix_sections():
    window = chunk_by_words(parse_markdown("p.md", DOC))[0]
    assert "UPI" in window.text and "PAY-409" in window.text      # one chunk, two topics: what sections avoid


def test_whole_help_center_loads():
    documents = load_folder(HELP_CENTER)
    assert len(documents) == 10 and all(d.sections for d in documents)


# ---------------- BM25 ----------------

def test_codes_are_one_token_and_stopwords_go():
    assert tokenize("What does PAY-409 mean?") == ["pay-409", "mean"]


def test_bm25_prefers_the_rare_exact_code():
    bm25 = BM25(["a", "b"], ["PAY-402 means your bank declined the payment",
                             "PAY-409 means the payment is still pending"])
    assert bm25.search("PAY-409", 2)[0][0] == "b"
    assert bm25.search("drones", 2) == []                          # no shared word -> nothing


# ---------------- RRF and hybrid ----------------

def test_rrf_uses_only_ranks():
    fused = dict(rrf({"bm25": ["a", "b"], "vector": ["b", "c"]}, k=60))
    assert fused["b"] == pytest.approx(1 / 62 + 1 / 61)            # in both lists: wins
    assert max(fused, key=fused.get) == "b"


def test_hybrid_explains_why_a_chunk_was_found(retriever):
    top = retriever.search("What does PAY-409 mean?", 3)[0]
    assert top.chunk.section == "Payment error codes" and "bm25" in top.ranks and "vector" in top.ranks


def test_vectors_rescue_a_synonym_that_bm25_misses(retriever):
    question = "Can I swap my shoes for a bigger size?"
    bm25_sections = [h.chunk.section for h in retriever.search(question, 3, "bm25")]
    hybrid_sections = [h.chunk.section for h in retriever.search(question, 3, "hybrid")]
    assert "What can be exchanged" in hybrid_sections
    assert hybrid_sections.index("What can be exchanged") <= (bm25_sections + ["What can be exchanged"]).index(
        "What can be exchanged")


def test_source_filter(retriever):
    hits = retriever.search("warranty", 5, source="installation_and_demo.md")
    assert hits and {h.chunk.source for h in hits} == {"installation_and_demo.md"}


class DownEmbedder:
    model = "down"

    def embed(self, texts, kind="document"):
        raise EmbeddingError("connection refused")


def test_embedder_down_while_searching_means_bm25_only(retriever):
    degraded = HybridRetriever(list(retriever.chunks.values()), retriever.index, DownEmbedder())
    hits = degraded.search("What does PAY-409 mean?", 3)
    assert hits[0].chunk.section == "Payment error codes" and degraded.last_degraded
    assert list(hits[0].ranks) == ["bm25"]
    assert degraded.search("PAY-409", 3, mode="vector") == []


def test_embedder_down_while_indexing_still_builds_a_retriever():
    retriever = build_retriever(HELP_CENTER, DownEmbedder())
    assert retriever.index is None and retriever.search("PAY-409", 1)[0].chunk.section == "Payment error codes"


# ---------------- vector index and cache ----------------

def test_cache_embeds_only_new_or_changed_chunks(tmp_path):
    folder = tmp_path / "hc"
    folder.mkdir()
    (folder / "p.md").write_text(DOC)
    chunks = [c for d in load_folder(folder) for c in chunk_document(d)]
    embedder = HashingEmbedder()
    assert VectorIndex(chunks, embedder, tmp_path / "cache").embedded_now == 2
    assert VectorIndex(chunks, embedder, tmp_path / "cache").embedded_now == 0          # restart: nothing to do
    (folder / "p.md").write_text(DOC.replace("UPI and cards", "UPI, cards and wallets"))
    changed = [c for d in load_folder(folder) for c in chunk_document(d)]
    assert VectorIndex(changed, embedder, tmp_path / "cache").embedded_now == 1
    other_model = HashingEmbedder(model="other-model")
    assert VectorIndex(changed, other_model, tmp_path / "cache").embedded_now == 2      # never mixes models


def test_a_broken_cache_is_rebuilt(tmp_path):
    (tmp_path / "hashing-test.npz").write_bytes(b"not a numpy file")
    chunks = chunk_document(parse_markdown("p.md", DOC))
    index = VectorIndex(chunks, HashingEmbedder(), tmp_path)
    assert index.embedded_now == 2 and np.isclose(np.linalg.norm(index.matrix[0]), 1.0)
