"""
embedding_client.py: turns text into EMBEDDINGS (lists of numbers) with nomic-embed-text.

WHAT IS AN EMBEDDING?
    A list of numbers (768 for nomic-embed-text) that represents the MEANING of a text.
    Texts with similar meaning get similar numbers, even with different words:

        "How long does a refund take?"            \\
                                                    >  close together
        "Money reaches you in 5-7 working days"   /

        "Shipping is free above Rs. 499"           -> far away from both

    So instead of searching for matching WORDS, we search for matching MEANING.

TWO PREFIXES (a rule of the nomic-embed-text model)
    nomic-embed-text was trained to see what KIND of text it is embedding:
        "search_document: " before every chunk we store
        "search_query: "    before every question we search with
    Leaving them out makes the search noticeably worse.

Ollama offers embeddings at the same OpenAI-compatible address as chat
(http://localhost:11434/v1), so the same `openai` library works.
"""
from openai import OpenAI

DOCUMENT_PREFIX = "search_document: "
QUERY_PREFIX = "search_query: "


class EmbeddingClient:
    def __init__(self, base_url: str, api_key: str, model_name: str = "nomic-embed-text", batch_size: int = 32):
        self.openai_client = OpenAI(base_url=base_url, api_key=api_key)
        self.model_name = model_name
        self.batch_size = batch_size  # how many texts to send in one request

    def _embed(self, texts: list[str]) -> list[list[float]]:
        vectors = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start: start + self.batch_size]
            response = self.openai_client.embeddings.create(model=self.model_name, input=batch)
            vectors.extend(item.embedding for item in response.data)  # same order as `batch`
        return vectors

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embeddings for chunks that will be STORED in the index."""
        return self._embed([DOCUMENT_PREFIX + text for text in texts])

    def embed_query(self, text: str) -> list[float]:
        """The embedding for one QUESTION we search with."""
        return self._embed([QUERY_PREFIX + text])[0]
