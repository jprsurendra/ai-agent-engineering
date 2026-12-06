"""
embedder.py: text -> vector (a list of numbers), so "Which language do I like?" can find
"The customer prefers replies in Hindi." although they share almost no words.

    OllamaEmbedder   the real one: nomic-embed-text on Ollama (the same model as example 08)
    HashingEmbedder  for tests only: counts words, knows nothing about meaning, needs no server

Every vector is scaled to length 1 here, once. Then "cosine similarity" is just a dot product.
"""
import hashlib
import re

import numpy as np
from openai import OpenAI


def _unit_rows(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (matrix / norms).astype(np.float32)


class OllamaEmbedder:
    def __init__(self, base_url: str, api_key: str, model: str = "nomic-embed-text", timeout_seconds: float = 30.0):
        self.client = OpenAI(base_url=base_url, api_key=api_key, timeout=timeout_seconds, max_retries=1)
        self.model = model

    def embed(self, texts: list[str]) -> np.ndarray:
        response = self.client.embeddings.create(model=self.model, input=texts)
        return _unit_rows(np.asarray([item.embedding for item in response.data], dtype=np.float32))


class HashingEmbedder:
    model = "hashing-test"

    def __init__(self, dimensions: int = 256):
        self.dimensions = dimensions

    def embed(self, texts: list[str]) -> np.ndarray:
        matrix = np.zeros((len(texts), self.dimensions), dtype=np.float32)
        for row, text in enumerate(texts):
            for word in re.findall(r"[a-z0-9]+", text.lower()):
                matrix[row, int(hashlib.md5(word.encode()).hexdigest(), 16) % self.dimensions] += 1.0
        return _unit_rows(matrix)
