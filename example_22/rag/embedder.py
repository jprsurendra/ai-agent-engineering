"""
embedder.py: text -> unit-length vector.

    OllamaEmbedder   nomic-embed-text on Ollama (as in examples 08 and 17), with the
                     task prefixes the model was trained with: "search_query: " / "search_document: "
    HashingEmbedder  TESTS ONLY: bag of words (+ an optional synonym table), no server, no meaning

Every failure becomes EmbeddingError, so the retriever can fall back to BM25 only.
"""
import hashlib
import re

import numpy as np
from openai import OpenAI


class EmbeddingError(RuntimeError):
    pass


def unit_rows(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (matrix / norms).astype(np.float32)


class OllamaEmbedder:
    def __init__(self, base_url: str, api_key: str, model: str = "nomic-embed-text", timeout_seconds: float = 30.0,
                 batch_size: int = 32):
        self.client = OpenAI(base_url=base_url, api_key=api_key, timeout=timeout_seconds, max_retries=1)
        self.model, self.batch_size = model, batch_size

    def embed(self, texts: list[str], kind: str = "document") -> np.ndarray:
        prefix = "search_query: " if kind == "query" else "search_document: "
        rows = []
        try:
            for start in range(0, len(texts), self.batch_size):
                batch = [prefix + text for text in texts[start:start + self.batch_size]]
                rows += [item.embedding for item in self.client.embeddings.create(model=self.model, input=batch).data]
        except Exception as error:                          # noqa: BLE001 - one type for the caller
            raise EmbeddingError(f"{type(error).__name__}: {error}") from error
        return unit_rows(np.asarray(rows, dtype=np.float32))


class HashingEmbedder:
    def __init__(self, dimensions: int = 512, synonyms: dict[str, str] | None = None, model: str = "hashing-test"):
        self.dimensions, self.synonyms, self.model = dimensions, synonyms or {}, model

    def embed(self, texts: list[str], kind: str = "document") -> np.ndarray:
        matrix = np.zeros((len(texts), self.dimensions), dtype=np.float32)
        for row, text in enumerate(texts):
            for word in re.findall(r"[a-z0-9]+", text.lower()):
                word = self.synonyms.get(word, word)
                matrix[row, int(hashlib.md5(word.encode()).hexdigest(), 16) % self.dimensions] += 1.0
        return unit_rows(matrix)
