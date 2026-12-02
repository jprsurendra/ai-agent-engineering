"""
vector_index.py: stores chunk embeddings and finds the chunks closest to a question.

COSINE SIMILARITY: how close are two embeddings?
    It measures the ANGLE between two lists of numbers, from -1 to 1:
        close to 1   -> same meaning
        around 0.3   -> unrelated
    Formula: (a . b) / (|a| x |b|)   = dot product divided by the two lengths.

    Here it is written in plain Python so you can read every step. With thousands of
    chunks you would use numpy, or a vector database (Chroma, pgvector, Qdrant, ...),
    which do exactly this, only faster.

THE CACHE
    Embedding every chunk takes time (one model call per batch). The index is saved to
    a JSON file together with a FINGERPRINT of the documents and settings. Next run,
    if nothing changed, the saved embeddings are reused; if any document changed,
    everything is rebuilt.
"""
import hashlib
import json
import math
from pathlib import Path

from .chunker import Chunk


def cosine_similarity(vector_a: list[float], vector_b: list[float]) -> float:
    dot_product = sum(a * b for a, b in zip(vector_a, vector_b))
    length_a = math.sqrt(sum(a * a for a in vector_a))
    length_b = math.sqrt(sum(b * b for b in vector_b))
    if length_a == 0 or length_b == 0:
        return 0.0
    return dot_product / (length_a * length_b)


class VectorIndex:
    def __init__(self):
        self.chunks: list[Chunk] = []
        self.embeddings: list[list[float]] = []
        self.fingerprint = ""

    def add(self, chunks: list[Chunk], embeddings: list[list[float]]):
        if len(chunks) != len(embeddings):
            raise ValueError("every chunk needs exactly one embedding")
        self.chunks.extend(chunks)
        self.embeddings.extend(embeddings)

    def search(self, query_embedding: list[float], top_k: int = 4) -> list[tuple[Chunk, float]]:
        """The `top_k` chunks most similar to the query, best first, as (chunk, score)."""
        scored = [(chunk, cosine_similarity(query_embedding, embedding))
                  for chunk, embedding in zip(self.chunks, self.embeddings)]
        scored.sort(key=lambda pair: pair[1], reverse=True)
        return scored[:top_k]

    # ------------------------------------------------------------------
    # Building with a cache
    # ------------------------------------------------------------------
    @staticmethod
    def make_fingerprint(chunks: list[Chunk], model_name: str) -> str:
        """Changes whenever a chunk's text or id, or the embedding model, changes."""
        digest = hashlib.sha256(model_name.encode())
        for chunk in chunks:
            digest.update(chunk.chunk_id.encode())
            digest.update(chunk.text.encode())
        return digest.hexdigest()

    @classmethod
    def build_or_load(cls, chunks: list[Chunk], embedding_client, cache_file: Path) -> "VectorIndex":
        fingerprint = cls.make_fingerprint(chunks, embedding_client.model_name)
        cache_file = Path(cache_file)

        if cache_file.exists():
            saved = json.loads(cache_file.read_text(encoding="utf-8"))
            if saved.get("fingerprint") == fingerprint:
                print(f"   index: loaded {len(chunks)} chunk embeddings from {cache_file.name}")
                index = cls()
                index.add(chunks, saved["embeddings"])
                index.fingerprint = fingerprint
                return index

        print(f"   index: embedding {len(chunks)} chunks with {embedding_client.model_name} ...")
        index = cls()
        index.add(chunks, embedding_client.embed_documents([chunk.text for chunk in chunks]))
        index.fingerprint = fingerprint
        cache_file.write_text(json.dumps({"fingerprint": fingerprint, "embeddings": index.embeddings}),
                              encoding="utf-8")
        return index
