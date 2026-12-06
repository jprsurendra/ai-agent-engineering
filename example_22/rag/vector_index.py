"""
vector_index.py: cosine search with numpy, plus an embedding CACHE on disk.

For a help center of a few hundred chunks, a numpy matrix is enough: one matrix product per
question, well under a millisecond. A vector database (Chroma, Qdrant, pgvector) is worth it
for millions of chunks, filters on many fields, or several writers. The interface stays the same.

The cache (rag_cache/<model>.npz) maps content hash -> vector:
    - change one paragraph in one file -> only that chunk is embedded again
    - vectors are stored per MODEL: switching EMBED_MODEL never mixes vectors of two models
"""
import logging
from pathlib import Path

import numpy as np

from .documents import Chunk

log = logging.getLogger("rag.index")


class VectorIndex:
    def __init__(self, chunks: list[Chunk], embedder, cache_folder: Path | None = None):
        self.ids = [chunk.id for chunk in chunks]
        self.embedder = embedder
        cache = self._load(cache_folder)
        missing = [chunk for chunk in chunks if chunk.content_hash not in cache]
        if missing:                                             # may raise EmbeddingError: the caller decides
            vectors = embedder.embed([chunk.search_text() for chunk in missing], kind="document")
            cache.update({chunk.content_hash: vector for chunk, vector in zip(missing, vectors)})
        self.embedded_now = len(missing)
        self.matrix = (np.stack([cache[chunk.content_hash] for chunk in chunks]) if chunks
                       else np.zeros((0, 1), np.float32))
        self._save(cache_folder, {chunk.content_hash: cache[chunk.content_hash] for chunk in chunks})

    def search(self, query_vector: np.ndarray, k: int, allowed: set[str] | None = None) -> list[tuple[str, float]]:
        scores = self.matrix @ np.asarray(query_vector, np.float32)
        order = [i for i in np.argsort(-scores) if allowed is None or self.ids[i] in allowed]
        return [(self.ids[i], round(float(scores[i]), 4)) for i in order[:k]]

    # ------------------------------------------------ cache on disk
    def _path(self, folder: Path) -> Path:
        safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in self.embedder.model)
        return folder / f"{safe}.npz"

    def _load(self, folder: Path | None) -> dict[str, np.ndarray]:
        if folder is None or not self._path(folder).exists():
            return {}
        try:
            with np.load(self._path(folder)) as data:
                return {key: data[key] for key in data.files}
        except (OSError, ValueError) as error:                  # a broken cache is rebuilt, never trusted
            log.warning("embedding cache ignored: %s", error)
            return {}

    def _save(self, folder: Path | None, vectors: dict[str, np.ndarray]) -> None:
        if folder is not None:
            folder.mkdir(parents=True, exist_ok=True)
            np.savez(self._path(folder), **vectors)             # only current chunks: old ones are dropped
