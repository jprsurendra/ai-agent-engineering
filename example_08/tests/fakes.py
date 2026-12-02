"""Test doubles: a fake LLM and a fake embedding model. No Ollama needed."""
import hashlib
import math
import re

STOP_WORDS = {"the", "a", "an", "is", "are", "of", "to", "and", "or", "in", "on", "for", "it", "my",
              "i", "do", "can", "be", "with", "what", "how", "when", "will", "if", "after", "you", "your"}


class FakeEmbeddingClient:
    """
    Bag-of-words "embeddings": each word adds 1 to one of 256 slots (chosen by a hash).
    Texts sharing words get similar vectors, which is enough to test ranking.
    """

    model_name = "fake-embeddings"

    def __init__(self):
        self.calls = 0

    def _vector(self, text: str) -> list[float]:
        vector = [0.0] * 256
        for word in re.findall(r"[a-z]+", text.lower()):
            if word not in STOP_WORDS:
                vector[int(hashlib.md5(word.encode()).hexdigest(), 16) % 256] += 1.0
        length = math.sqrt(sum(v * v for v in vector)) or 1.0
        return [v / length for v in vector]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.calls += 1
        return [self._vector(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)


class FakeLLMClient:
    """Same send_prompt() as LLMClient. Returns scripted replies and records every call."""

    def __init__(self, *scripted_replies: str):
        self.scripted_replies = list(scripted_replies)
        self.calls = []

    def send_prompt(self, system_prompt, user_message, temperature=0.0, conversation_history=None):
        self.calls.append({"system": system_prompt, "user": user_message, "history": conversation_history or []})
        return self.scripted_replies.pop(0)
