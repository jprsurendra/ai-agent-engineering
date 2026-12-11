"""
checkpoint.py (from example 20, + latest_by_status): saves the graph's state after EVERY node, in SQLite.

One row per step of a thread (a thread = one conversation / one ticket):

    seq  after_node     next_node      status        state (JSON)
    0    __start__      triage         running       {"message": ...}
    1    triage         lookup_order   running       {... "intent": "refund"}
    2    lookup_order   refund_check   running       ...
    3    approval       approval       interrupted   ... (+ the question for the person)

Why this is enough for three hard problems:
    pause      an interrupted thread is just its last row; the process can exit
    crash      the last row says which node comes next; run it again (invoke(None))
    debugging  the rows are a full, replayable history of what the graph did

(thread_id, seq) is the PRIMARY KEY. If two processes continue the same thread at the same
time, both try to write the same seq and the second INSERT fails: ConcurrentRunError instead
of two silently mixed histories. (The node itself may still have run twice; that is why a node
with a side effect needs an idempotency key. See support/nodes.py issue_refund.)
"""
import json
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

Status = Literal["running", "interrupted", "done"]


class ConcurrentRunError(RuntimeError):
    """Another run already wrote this step of the thread."""


@dataclass(frozen=True)
class Checkpoint:
    thread_id: str
    seq: int
    after_node: str
    next_node: str
    status: Status
    state_json: str
    interrupt: Any            # what the graph asked the person; None unless status == "interrupted"
    created: float


class SqliteCheckpointer:
    def __init__(self, path: str | Path):
        self.path = str(path)
        db = self._connect()
        try:
            with db:                                  # commits; closing is separate
                db.execute("""CREATE TABLE IF NOT EXISTS checkpoints (
                    thread_id TEXT NOT NULL, seq INTEGER NOT NULL,
                    after_node TEXT NOT NULL, next_node TEXT NOT NULL,
                    status TEXT NOT NULL CHECK (status IN ('running', 'interrupted', 'done')),
                    state TEXT NOT NULL, interrupt TEXT, created REAL NOT NULL,
                    PRIMARY KEY (thread_id, seq))""")
        finally:
            db.close()

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.path, timeout=10)
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("PRAGMA synchronous=FULL")       # a saved step survives a power cut
        return db

    def save(self, thread_id: str, seq: int, after_node: str, next_node: str, status: Status,
             state_json: str, interrupt: Any = None) -> None:
        db = self._connect()
        try:
            with db:                                  # one transaction, committed on success
                db.execute("INSERT INTO checkpoints VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                           (thread_id, seq, after_node, next_node, status, state_json,
                            None if interrupt is None else json.dumps(interrupt), time.time()))
        except sqlite3.IntegrityError:
            raise ConcurrentRunError(f"thread {thread_id!r} step {seq} was already written by another run") from None
        finally:
            db.close()

    def latest(self, thread_id: str) -> Checkpoint | None:
        rows = self._select("WHERE thread_id = ? ORDER BY seq DESC LIMIT 1", (thread_id,))
        return rows[0] if rows else None

    def latest_by_status(self, status: Status) -> list[Checkpoint]:
        """Every thread whose LATEST step has this status (example 26: 'interrupted' = the approval
        queue, 'running' = runs a crash left unfinished)."""
        return self._select("AS c WHERE status = ? AND seq = (SELECT MAX(seq) FROM checkpoints WHERE "
                            "thread_id = c.thread_id) ORDER BY created", (status,))

    def history(self, thread_id: str) -> list[Checkpoint]:
        return self._select("WHERE thread_id = ? ORDER BY seq", (thread_id,))

    def _select(self, where: str, params: tuple) -> list[Checkpoint]:
        db = self._connect()
        try:
            rows = db.execute("SELECT thread_id, seq, after_node, next_node, status, state, interrupt, created "
                              f"FROM checkpoints {where}", params).fetchall()
        finally:
            db.close()
        return [Checkpoint(r[0], r[1], r[2], r[3], r[4], r[5], None if r[6] is None else json.loads(r[6]), r[7])
                for r in rows]
