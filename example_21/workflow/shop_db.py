"""
shop_db.py: the shop's payments, in their OWN SQLite file (a separate system from the workflow).

A refund must survive the process that made it, or a resumed workflow could not tell whether
the money already left. The table is the "bank statement": what really happened.

Idempotency (part 2): an approved refund carries a key (workflow id + approval id). The key
column is UNIQUE, so the same approved refund can be sent again after a crash and the shop
pays it once: "INSERT ... ON CONFLICT DO NOTHING" and rowcount says whether it was new.
A real payment API needs the same promise ("Idempotency-Key" headers); without it, no
workflow engine can avoid paying twice when it crashes at the wrong moment.
"""
import sqlite3
import time
from pathlib import Path

from agent.tools import Shop


class SqliteShop(Shop):
    def __init__(self, path: str | Path):
        super().__init__()
        self.path = str(path)
        with self._connect() as db:
            db.execute("CREATE TABLE IF NOT EXISTS refunds (seq INTEGER PRIMARY KEY AUTOINCREMENT, "
                       "order_id TEXT NOT NULL, amount INTEGER NOT NULL, at REAL NOT NULL, key TEXT UNIQUE)")

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.path, timeout=10)
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("PRAGMA synchronous=FULL")
        return db

    def add_refund(self, order_id: str, amount: int, key: str | None = None) -> bool:
        with self._connect() as db:                       # commits on success
            cursor = db.execute("INSERT INTO refunds (order_id, amount, at, key) VALUES (?, ?, ?, ?) "
                                "ON CONFLICT(key) DO NOTHING", (order_id, amount, time.time(), key))
            return cursor.rowcount == 1

    def paid(self) -> list[tuple[str, int]]:
        db = self._connect()
        try:
            return [tuple(row) for row in db.execute("SELECT order_id, amount FROM refunds ORDER BY seq")]
        finally:
            db.close()

    def refunded_total(self, order_id: str) -> int:
        db = self._connect()
        try:
            return db.execute("SELECT COALESCE(SUM(amount), 0) FROM refunds WHERE order_id=?", (order_id,)).fetchone()[0]
        finally:
            db.close()

    def has_key(self, key: str) -> bool:
        db = self._connect()
        try:
            return db.execute("SELECT 1 FROM refunds WHERE key=?", (key,)).fetchone() is not None
        finally:
            db.close()

