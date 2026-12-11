"""
store.py: sessions, turns and long-term memory in SQLite (a volume: survives restarts).

    sessions   (session_id, customer_id, created)        a conversation belongs to ONE customer
    turns      (session_id, seq, role, text, created)    stored REDACTED: no phone, e-mail, card, Aadhaar
    memories   (customer_id, memory_id, text, created)   only after consent; checked for PII again
    consents   (customer_id, given_at)

"Forget me" (DELETE /v1/memory) removes the customer's memories, consent, sessions and turns in
ONE transaction. Another customer's session id behaves exactly like an unknown one.
"""
import secrets
import sqlite3
import time
from pathlib import Path

from .guards.pii import redact

MAX_MEMORIES = 20


class Store:
    def __init__(self, path: str | Path):
        self.path = str(path)
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        db = self._connect()
        try:
            with db:
                db.executescript("""
                    CREATE TABLE IF NOT EXISTS sessions (session_id TEXT PRIMARY KEY, customer_id TEXT NOT NULL,
                                                         created REAL NOT NULL);
                    CREATE TABLE IF NOT EXISTS turns (session_id TEXT NOT NULL REFERENCES sessions ON DELETE CASCADE,
                                                      seq INTEGER NOT NULL, role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
                                                      text TEXT NOT NULL, created REAL NOT NULL,
                                                      in_context INTEGER NOT NULL DEFAULT 1,
                                                      PRIMARY KEY (session_id, seq));
                    CREATE TABLE IF NOT EXISTS memories (memory_id TEXT PRIMARY KEY, customer_id TEXT NOT NULL,
                                                         text TEXT NOT NULL, created REAL NOT NULL);
                    CREATE TABLE IF NOT EXISTS consents (customer_id TEXT PRIMARY KEY, given_at REAL NOT NULL);
                    CREATE TABLE IF NOT EXISTS refunds (refund_id TEXT PRIMARY KEY, customer_id TEXT NOT NULL,
                                                        order_id TEXT NOT NULL, created REAL NOT NULL);
                    CREATE TABLE IF NOT EXISTS views (refund_id TEXT NOT NULL, staff_id TEXT NOT NULL, at REAL NOT NULL,
                                                      PRIMARY KEY (refund_id, staff_id));
                    CREATE TABLE IF NOT EXISTS audit (seq INTEGER PRIMARY KEY AUTOINCREMENT, at REAL NOT NULL,
                                                      actor TEXT NOT NULL, action TEXT NOT NULL,
                                                      refund_id TEXT, detail TEXT NOT NULL);
                    CREATE TRIGGER IF NOT EXISTS audit_append_only_u BEFORE UPDATE ON audit
                        BEGIN SELECT RAISE(ABORT, 'audit is append-only'); END;
                    CREATE TRIGGER IF NOT EXISTS audit_append_only_d BEFORE DELETE ON audit
                        BEGIN SELECT RAISE(ABORT, 'audit is append-only'); END;
                """)
        finally:
            db.close()

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.path, timeout=10)
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("PRAGMA foreign_keys=ON")
        return db

    def _run(self, sql: str, params: tuple = ()) -> list[tuple]:
        db = self._connect()
        try:
            with db:
                return db.execute(sql, params).fetchall()
        finally:
            db.close()

    # ---- sessions and turns ------------------------------------------------------------
    def new_session(self, customer_id: str) -> str:
        session_id = "S-" + secrets.token_urlsafe(12)
        self._run("INSERT INTO sessions VALUES (?, ?, ?)", (session_id, customer_id, time.time()))
        return session_id

    def owns(self, session_id: str, customer_id: str) -> bool:
        return bool(self._run("SELECT 1 FROM sessions WHERE session_id = ? AND customer_id = ?",
                              (session_id, customer_id)))

    def add_turns(self, session_id: str, user_text: str, assistant_text: str, in_context: bool = True) -> None:
        """in_context=False: kept for the record, but never sent to the model again. Used for turns the
        output guard BLOCKED: measured, an injection attempt left in the history made the gullible
        model leak again on the NEXT, harmless question."""
        db = self._connect()
        try:
            with db:
                seq = db.execute("SELECT COALESCE(MAX(seq), 0) FROM turns WHERE session_id = ?",
                                 (session_id,)).fetchone()[0]
                now = time.time()
                db.execute("INSERT INTO turns VALUES (?, ?, 'user', ?, ?, ?)",
                           (session_id, seq + 1, redact(user_text).text, now, int(in_context)))
                db.execute("INSERT INTO turns VALUES (?, ?, 'assistant', ?, ?, ?)",
                           (session_id, seq + 2, redact(assistant_text).text, now, int(in_context)))
        finally:
            db.close()

    def history(self, session_id: str, last_turns: int) -> list[dict]:
        """What the model sees: the last turns that are in context."""
        rows = self._run("SELECT role, text FROM turns WHERE session_id = ? AND in_context = 1 "
                         "ORDER BY seq DESC LIMIT ?", (session_id, last_turns * 2))
        return [{"role": role, "content": text} for role, text in reversed(rows)]

    def transcript(self, session_id: str) -> list[dict]:
        """Every turn, for the customer and for audits."""
        rows = self._run("SELECT role, text, in_context FROM turns WHERE session_id = ? ORDER BY seq", (session_id,))
        return [{"role": role, "content": text, "in_context": bool(flag)} for role, text, flag in rows]

    # ---- memory ------------------------------------------------------------------------
    def set_consent(self, customer_id: str, given: bool) -> None:
        if given:
            self._run("INSERT OR REPLACE INTO consents VALUES (?, ?)", (customer_id, time.time()))
        else:                                    # withdrawing consent also removes what was kept
            db = self._connect()
            try:
                with db:
                    db.execute("DELETE FROM consents WHERE customer_id = ?", (customer_id,))
                    db.execute("DELETE FROM memories WHERE customer_id = ?", (customer_id,))
            finally:
                db.close()

    def has_consent(self, customer_id: str) -> bool:
        return bool(self._run("SELECT 1 FROM consents WHERE customer_id = ?", (customer_id,)))

    def remember(self, customer_id: str, text: str) -> str:
        if not self.has_consent(customer_id):
            return "not saved: the customer has not agreed to be remembered"
        if redact(text).found:
            return "not saved: preferences must not contain personal data (phone, e-mail, card, ID numbers)"
        if len(self.memories(customer_id)) >= MAX_MEMORIES:
            return f"not saved: at most {MAX_MEMORIES} preferences"
        self._run("INSERT INTO memories VALUES (?, ?, ?, ?)",
                  ("M-" + secrets.token_hex(6), customer_id, text.strip()[:200], time.time()))
        return "saved"

    def memories(self, customer_id: str) -> list[str]:
        return [row[0] for row in self._run("SELECT text FROM memories WHERE customer_id = ? ORDER BY created",
                                            (customer_id,))]

    def forget(self, customer_id: str) -> dict:
        db = self._connect()
        try:
            with db:
                counts = {"memories": db.execute("DELETE FROM memories WHERE customer_id = ?", (customer_id,)).rowcount,
                          "sessions": db.execute("DELETE FROM sessions WHERE customer_id = ?", (customer_id,)).rowcount}
                db.execute("DELETE FROM consents WHERE customer_id = ?", (customer_id,))
            return counts
        finally:
            db.close()

    # ---- refunds, views, audit (part 2) --------------------------------------------------------
    def add_refund(self, refund_id: str, customer_id: str, order_id: str) -> None:
        self._run("INSERT INTO refunds VALUES (?, ?, ?, ?)", (refund_id, customer_id, order_id, time.time()))

    def refunds_of(self, customer_id: str, order_id: str | None = None) -> list[str]:
        if order_id is None:
            rows = self._run("SELECT refund_id FROM refunds WHERE customer_id = ? ORDER BY created", (customer_id,))
        else:
            rows = self._run("SELECT refund_id FROM refunds WHERE customer_id = ? AND order_id = ? ORDER BY created",
                             (customer_id, order_id))
        return [row[0] for row in rows]

    def mark_viewed(self, refund_id: str, staff_id: str) -> None:
        self._run("INSERT OR IGNORE INTO views VALUES (?, ?, ?)", (refund_id, staff_id, time.time()))

    def viewed(self, refund_id: str, staff_id: str) -> bool:
        return bool(self._run("SELECT 1 FROM views WHERE refund_id = ? AND staff_id = ?", (refund_id, staff_id)))

    def audit(self, actor: str, action: str, refund_id: str | None, detail: str) -> None:
        self._run("INSERT INTO audit (at, actor, action, refund_id, detail) VALUES (?, ?, ?, ?, ?)",
                  (time.time(), actor, action, refund_id, redact(detail).text))

    def audit_of(self, refund_id: str) -> list[dict]:
        rows = self._run("SELECT at, actor, action, detail FROM audit WHERE refund_id = ? ORDER BY seq", (refund_id,))
        return [{"at": at, "actor": actor, "action": action, "detail": detail} for at, actor, action, detail in rows]
