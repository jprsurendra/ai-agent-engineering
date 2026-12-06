"""rag: advanced retrieval for the ShopEasy help center (example 22). Start with pipeline.py."""
from .answer import NOT_FOUND_MESSAGE, Answer, GroundedAnswerer
from .chunker import ChunkingPolicy, chunk_all, chunk_by_words, chunk_document
from .documents import Chunk, Document, load_folder, parse_markdown
from .embedder import EmbeddingError, HashingEmbedder, OllamaEmbedder
from .hybrid import Hit, HybridRetriever, rrf
from .pipeline import RagPipeline, RagResult
from .reranker import LLMReranker
from .rewriter import QueryRewriter
from .vector_index import VectorIndex

__all__ = ["NOT_FOUND_MESSAGE", "Answer", "Chunk", "ChunkingPolicy", "Document", "EmbeddingError", "GroundedAnswerer",
           "HashingEmbedder", "Hit", "HybridRetriever", "LLMReranker", "OllamaEmbedder", "QueryRewriter",
           "RagPipeline", "RagResult", "VectorIndex", "build_retriever", "chunk_all", "chunk_by_words",
           "chunk_document", "load_folder", "parse_markdown", "rrf"]


def build_retriever(folder, embedder, cache_folder=None, policy: ChunkingPolicy = ChunkingPolicy()) -> HybridRetriever:
    """Load, chunk, embed (cached) and index. Embedding server down -> a BM25-only retriever (logged)."""
    import logging
    chunks = chunk_all(load_folder(folder), policy)
    try:
        index = VectorIndex(chunks, embedder, cache_folder)
    except EmbeddingError as error:
        logging.getLogger("rag").warning("could not embed the help center (%s): BM25 only", error)
        index = None
    return HybridRetriever(chunks, index, embedder)
