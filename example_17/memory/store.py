"""
store.py: the memory table in SQLite (one file, survives restarts).

    memories
    ─────────────────────────────────────────────────────────────────────────────
    id | user_id | text                                   | category   | embedding (float32 bytes) | model
     7 | ravi    | The customer prefers replies in Hindi. | preference | ...                       | nomic-embed-text
     9 | ravi    | The customer lives in Pune.            | identity   | ...                       | nomic-embed-text

Design rules (each one fixes a real problem from the course's Day 11 code, see Chapter 11):
    - user_id on every row and in EVERY query: one customer never sees another's memory
    - UNIQUE(user_id, text_key): the same fact is stored once
    - superseded_by: "moved to Delhi" replaces "lives in Pune" without losing the history
    - the embedding model is stored: vectors of different models are never compared
    - embeddings are float32 bytes, not JSON text: 5x smaller and fast to search with numpy
    - a "with" block per operation: committed on success, rolled back on error, always closed
"""
import re
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

SCHEMA = """
CREATE TABLE IF NOT EXISTS memories (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id       TEXT    NOT NULL,
    text          TEXT    NOT NULL CHECK (length(text) BETWEEN 1 AND 300),
    text_key      TEXT    NOT NULL,
    category      TEXT    NOT NULL,
    embedding     BLOB    NOT NULL,
    model         TEXT    NOT NULL,
    created_at    TEXT    NOT NULL,
    superseded_by INTEGER,
    UNIQUE (user_id, text_key)
);
CREATE INDEX IF NOT EXISTS idx_memories_user ON memories (user_id, superseded_by);
"""


@dataclass
class MemoryRecord:
    id: int
    user_id: str
    text: str
    category: str
    created_at: str
    score: float = 0.0


def text_key(text: str) -> str:
    """"The customer prefers Hindi." and "the customer prefers hindi" are the same memory."""
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


class MemoryStore:
    def __init__(self, path: str | Path):
        self.path = str(path)
        with self._connect() as db:
            db.execute("PRAGMA journal_mode = WAL")       # readers and one writer at the same time
            db.executescript(SCHEMA)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self.path, timeout=5)
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def add(self, user_id: str, text: str, category: str, vector: np.ndarray, model: str) -> tuple[int, bool]:
        """Returns (id, created). The same text twice -> the existing id, created=False."""
        with self._connect() as db:
            cursor = db.execute(
                "INSERT INTO memories (user_id, text, text_key, category, embedding, model, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?) ON CONFLICT (user_id, text_key) DO NOTHING",
                (user_id, text, text_key(text), category, np.asarray(vector, np.float32).tobytes(), model,
                 datetime.now(timezone.utc).isoformat(timespec="seconds")))
            row = db.execute("SELECT id FROM memories WHERE user_id = ? AND text_key = ?",
                             (user_id, text_key(text))).fetchone()
            return row[0], cursor.rowcount == 1

    def supersede(self, user_id: str, old_id: int, new_id: int) -> None:
        with self._connect() as db:
            db.execute("UPDATE memories SET superseded_by = ? WHERE id = ? AND user_id = ?", (new_id, old_id, user_id))

    def delete(self, user_id: str, memory_id: int) -> bool:
        with self._connect() as db:
            return db.execute("DELETE FROM memories WHERE id = ? AND user_id = ?", (memory_id, user_id)).rowcount == 1

    def delete_user(self, user_id: str) -> int:
        """"Forget me": every row of this customer, including old (superseded) ones."""
        with self._connect() as db:
            return db.execute("DELETE FROM memories WHERE user_id = ?", (user_id,)).rowcount

    def current(self, user_id: str, categories: tuple[str, ...] | None = None) -> list[MemoryRecord]:
        sql = "SELECT id, user_id, text, category, created_at FROM memories WHERE user_id = ? AND superseded_by IS NULL"
        params: list = [user_id]
        if categories:
            sql += f" AND category IN ({','.join('?' * len(categories))})"
            params += list(categories)
        with self._connect() as db:
            return [MemoryRecord(*row) for row in db.execute(sql + " ORDER BY id DESC", params).fetchall()]

    def search(self, user_id: str, query: np.ndarray, model: str, top_k: int, min_score: float) -> list[MemoryRecord]:
        """Cosine similarity over this customer's current memories made with the same model."""
        with self._connect() as db:
            rows = db.execute("SELECT id, user_id, text, category, created_at, embedding FROM memories "
                              "WHERE user_id = ? AND model = ? AND superseded_by IS NULL", (user_id, model)).fetchall()
        if not rows:
            return []
        matrix = np.stack([np.frombuffer(row[5], dtype=np.float32) for row in rows])
        scores = matrix @ np.asarray(query, np.float32)
        best = np.argsort(-scores)[:top_k]
        return [MemoryRecord(*rows[i][:5], score=round(float(scores[i]), 3)) for i in best if scores[i] >= min_score]
