"""
retriever.py: question in -> the most relevant chunks out (the "R" in RAG).

RAG = Retrieval-Augmented Generation:
    1. RETRIEVE the few chunks that are most relevant to the question
    2. AUGMENT the prompt with them
    3. GENERATE the answer from those chunks only

min_score: chunks below this similarity are thrown away. Without it, a question the
documents cannot answer ("What was last year's revenue?") would still get the 4
"least bad" chunks, and the LLM would be tempted to build an answer from them.
The right value depends on the embedding model: look at the scores printed by
main.py and adjust it.
"""
from dataclasses import dataclass

from .chunker import Chunk
from .vector_index import VectorIndex


@dataclass(frozen=True)
class SearchHit:
    chunk: Chunk
    score: float


class Retriever:
    def __init__(self, embedding_client, index: VectorIndex, top_k: int = 4, min_score: float = 0.5):
        self.embedding_client = embedding_client
        self.index = index
        self.top_k = top_k
        self.min_score = min_score

    def search(self, query: str) -> list[SearchHit]:
        query_embedding = self.embedding_client.embed_query(query)
        return [SearchHit(chunk, score) for chunk, score in self.index.search(query_embedding, self.top_k)
                if score >= self.min_score]
