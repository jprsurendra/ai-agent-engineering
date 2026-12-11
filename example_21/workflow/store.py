"""
store.py: the durable part. One SQLite file holds every workflow, approval, journal line and
outgoing message, so a person can approve hours later, in another process, after a restart.

    workflows   one customer turn: status + its saved state (JSON)
    approvals   one row per paused tool call: what, why, for which exact arguments, who decided
    journal     what happened, in order (for people: status changes and decisions, no PII)
    outbox      replies for the customer that were decided later

Workflow status (every change is ONE conditional UPDATE, see _move):

    running ──(a WRITE needs a person)──► waiting_approval ──approve──► approved ──resume──► running ─► done
                                                │                                              │
                                                ├──reject──► rejected ──resume──► running ─────┘
                                                └──(too late)──► expired ──resume──► running ──┘
    running ──(our code failed)──► failed

Why conditional updates? "UPDATE ... SET status='approved' WHERE id=? AND status='waiting_approval'"
changes 1 row or 0. Two approvers clicking at the same moment, or a double click: exactly one
wins, the other gets a clear answer. No read-then-write gap.

SQLite settings: WAL (readers do not block the writer) and synchronous=FULL (a commit is on disk
before it returns). busy_timeout lets two processes take turns instead of failing at once.

Leases (part 2): a "running" workflow belongs to ONE worker until lease_until. The worker renews
the lease at every checkpoint, and every save checks "AND lease_owner = me". If a worker dies
(crash, kill -9, machine gone), its lease runs out and recover() lets another worker take the
workflow over from its last checkpoint. If a slow worker comes back after losing its lease, its
next save changes 0 rows: it raises LeaseLost and stops, so two workers never both continue.
"""
import json
import re
import sqlite3
import time
import uuid
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

STAFF_ID = re.compile(r"^[a-z][a-z0-9._-]{1,31}$")

SCHEMA = """
CREATE TABLE IF NOT EXISTS workflows (
    id          TEXT PRIMARY KEY,
    customer_id TEXT NOT NULL,
    started_by  TEXT NOT NULL,
    status      TEXT NOT NULL,
    state       TEXT NOT NULL,
    created_at  REAL NOT NULL,
    updated_at  REAL NOT NULL,
    lease_owner TEXT,
    lease_until REAL
);
CREATE TABLE IF NOT EXISTS approvals (
    id           TEXT PRIMARY KEY,
    workflow_id  TEXT NOT NULL REFERENCES workflows(id),
    tool         TEXT NOT NULL,
    summary      TEXT NOT NULL,
    reasons      TEXT NOT NULL,
    sources      TEXT NOT NULL,
    args         TEXT NOT NULL,
    args_key     TEXT NOT NULL,
    requested_by TEXT NOT NULL,
    status       TEXT NOT NULL,
    decided_by   TEXT,
    decided_at   REAL,
    note         TEXT,
    created_at   REAL NOT NULL,
    expires_at   REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS journal (
    seq         INTEGER PRIMARY KEY AUTOINCREMENT,
    workflow_id TEXT NOT NULL,
    at          REAL NOT NULL,
    event       TEXT NOT NULL,
    detail      TEXT NOT NULL DEFAULT ''
);
CREATE TABLE IF NOT EXISTS outbox (
    seq         INTEGER PRIMARY KEY AUTOINCREMENT,
    workflow_id TEXT NOT NULL,
    customer_id TEXT NOT NULL,
    text        TEXT NOT NULL,
    created_at  REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS views (
    approval_id TEXT NOT NULL,
    staff_id    TEXT NOT NULL,
    at          REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS approvals_by_status ON approvals(status, created_at);
CREATE INDEX IF NOT EXISTS workflows_by_status ON workflows(status, updated_at);
"""


class LeaseLost(Exception):
    """This worker no longer owns the workflow (its lease ran out and another worker took over)."""


class DecisionRefused(Exception):
    """approve()/reject() said no. `code` is short and safe to show to the staff member."""

    def __init__(self, code: str):
        super().__init__(code)
        self.code = code


@dataclass(frozen=True)
class Approval:
    id: str
    workflow_id: str
    tool: str
    summary: str
    reasons: tuple[str, ...]
    sources: tuple[str, ...]
    args: dict
    args_key: str
    requested_by: str
    status: str
    decided_by: str | None
    decided_at: float | None
    note: str | None
    created_at: float
    expires_at: float


class WorkflowStore:
    def __init__(self, path: str | Path, clock: Callable[[], float] = time.time,
                 approval_ttl_seconds: float = 24 * 3600, lease_seconds: float = 120.0, require_view: bool = True):
        self.path, self.clock, self.approval_ttl_seconds = str(path), clock, approval_ttl_seconds
        self.lease_seconds = lease_seconds
        self.require_view = require_view            # part 3: nobody approves what they have not opened
        with self._connect() as db:
            db.executescript(SCHEMA)

    # ------------------------------------------------ connections and transactions

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.path, timeout=10, isolation_level=None)   # we BEGIN ourselves
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("PRAGMA synchronous=FULL")
        db.execute("PRAGMA foreign_keys=ON")
        return db

    @contextmanager
    def _transaction(self):
        """BEGIN IMMEDIATE: take the write lock at the start, so two processes never interleave."""
        db = self._connect()
        try:
            db.execute("BEGIN IMMEDIATE")
            yield db
            db.execute("COMMIT")
        except BaseException:
            db.execute("ROLLBACK")
            raise
        finally:
            db.close()

    def _log(self, db, workflow_id: str, event: str, detail: str = "") -> None:
        db.execute("INSERT INTO journal (workflow_id, at, event, detail) VALUES (?, ?, ?, ?)",
                   (workflow_id, self.clock(), event, detail))

    @staticmethod
    def _move(db, workflow_id: str, from_status: tuple[str, ...], to_status: str, now: float,
              state: dict | None = None) -> bool:
        marks = ",".join("?" * len(from_status))
        if state is None:
            cursor = db.execute(f"UPDATE workflows SET status=?, updated_at=? WHERE id=? AND status IN ({marks})",
                                (to_status, now, workflow_id, *from_status))
        else:
            cursor = db.execute(f"UPDATE workflows SET status=?, state=?, updated_at=? WHERE id=? AND status IN ({marks})",
                                (to_status, json.dumps(state), now, workflow_id, *from_status))
        return cursor.rowcount == 1

    # ------------------------------------------------ workflows

    def create(self, customer_id: str, started_by: str, state: dict, owner: str) -> str:
        """A new running workflow, leased to `owner` (the worker that runs it now)."""
        if not STAFF_ID.match(started_by):
            raise ValueError("bad staff id")
        workflow_id = "W-" + uuid.uuid4().hex[:10]
        now = self.clock()
        with self._transaction() as db:
            db.execute("INSERT INTO workflows VALUES (?, ?, ?, 'running', ?, ?, ?, ?, ?)",
                       (workflow_id, customer_id, started_by, json.dumps(state), now, now, owner,
                        now + self.lease_seconds))
            self._log(db, workflow_id, "started", f"by {started_by}")
        return workflow_id

    def load(self, workflow_id: str) -> dict | None:
        db = self._connect()
        try:
            row = db.execute("SELECT * FROM workflows WHERE id=?", (workflow_id,)).fetchone()
        finally:
            db.close()
        if row is None:
            return None
        return {"id": row["id"], "customer_id": row["customer_id"], "started_by": row["started_by"],
                "status": row["status"], "state": json.loads(row["state"]), "updated_at": row["updated_at"],
                "lease_owner": row["lease_owner"], "lease_until": row["lease_until"]}

    def save(self, workflow_id: str, state: dict, owner: str, status: str = "running", event: str = "",
             detail: str = "", outbox_text: str | None = None, customer_id: str = "") -> None:
        """A checkpoint (status running: the lease is renewed) or the end (done / failed: the lease is
        released). Only the lease owner may save; otherwise LeaseLost. outbox_text is written in the SAME
        transaction, so a finished workflow always has its reply, even if the process dies right after."""
        now = self.clock()
        lease = (owner, now + self.lease_seconds) if status == "running" else (None, None)
        with self._transaction() as db:
            cursor = db.execute("UPDATE workflows SET status=?, state=?, updated_at=?, lease_owner=?, lease_until=? "
                                "WHERE id=? AND status='running' AND lease_owner=?",
                                (status, json.dumps(state), now, *lease, workflow_id, owner))
            if cursor.rowcount != 1:
                raise LeaseLost(workflow_id)
            if event:
                self._log(db, workflow_id, event, detail)
            if outbox_text is not None:
                db.execute("INSERT INTO outbox (workflow_id, customer_id, text, created_at) VALUES (?, ?, ?, ?)",
                           (workflow_id, customer_id, outbox_text, now))

    def pause_for_approval(self, workflow_id: str, state: dict, owner: str, tool: str, summary: str, reasons,
                           sources, args: dict, args_key: str) -> str:
        """running -> waiting_approval and a new pending approval, in ONE transaction; the lease is released.
        The approval id is also written into state["pending"], so a resumed worker knows which decision it acts on."""
        approval_id = "A-" + uuid.uuid4().hex[:10]
        now = self.clock()
        state = {**state, "pending": {**(state.get("pending") or {}), "approval_id": approval_id}}
        with self._transaction() as db:
            started_by = db.execute("SELECT started_by FROM workflows WHERE id=?", (workflow_id,)).fetchone()[0]
            cursor = db.execute("UPDATE workflows SET status='waiting_approval', state=?, updated_at=?, "
                                "lease_owner=NULL, lease_until=NULL WHERE id=? AND status='running' AND lease_owner=?",
                                (json.dumps(state), now, workflow_id, owner))
            if cursor.rowcount != 1:
                raise LeaseLost(workflow_id)
            db.execute("INSERT INTO approvals VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending', NULL, NULL, NULL, ?, ?)",
                       (approval_id, workflow_id, tool, summary, json.dumps(list(reasons)), json.dumps(list(sources)),
                        json.dumps(args), args_key, started_by, now, now + self.approval_ttl_seconds))
            self._log(db, workflow_id, "waiting_approval", f"{approval_id}: {summary}")
        return approval_id

    def claim(self, workflow_id: str, owner: str) -> str | None:
        """approved / rejected / expired -> running, leased to ONE resumer. Returns the status it had, or None."""
        now = self.clock()
        with self._transaction() as db:
            row = db.execute("SELECT status FROM workflows WHERE id=?", (workflow_id,)).fetchone()
            if row is None or row[0] not in ("approved", "rejected", "expired"):
                return None
            cursor = db.execute("UPDATE workflows SET status='running', updated_at=?, lease_owner=?, lease_until=? "
                                "WHERE id=? AND status=?", (now, owner, now + self.lease_seconds, workflow_id, row[0]))
            if cursor.rowcount != 1:
                return None
            self._log(db, workflow_id, "resumed", f"after {row[0]}")
            return row[0]

    def take_over(self, workflow_id: str, owner: str) -> bool:
        """A running workflow whose lease ran out (its worker died): lease it to `owner`."""
        now = self.clock()
        with self._transaction() as db:
            cursor = db.execute("UPDATE workflows SET lease_owner=?, lease_until=?, updated_at=? WHERE id=? "
                                "AND status='running' AND (lease_until IS NULL OR lease_until < ?)",
                                (owner, now + self.lease_seconds, now, workflow_id, now))
            if cursor.rowcount == 1:
                self._log(db, workflow_id, "recovered", "the previous worker's lease ran out")
            return cursor.rowcount == 1

    def stale(self) -> list[str]:
        """Running workflows whose worker is gone (lease expired)."""
        db = self._connect()
        try:
            rows = db.execute("SELECT id FROM workflows WHERE status='running' AND "
                              "(lease_until IS NULL OR lease_until < ?) ORDER BY updated_at", (self.clock(),)).fetchall()
        finally:
            db.close()
        return [row[0] for row in rows]

    def decision_for(self, approval_id: str) -> str | None:
        approval = self.approval(approval_id)
        return approval.status if approval and approval.status in ("approved", "rejected", "expired") else None

    def sweep(self) -> list[str]:
        """Mark every pending approval that is past its time as expired (and its workflow). Returns their ids."""
        now = self.clock()
        expired = []
        with self._transaction() as db:
            for row in db.execute("SELECT * FROM approvals WHERE status='pending' AND expires_at <= ?", (now,)).fetchall():
                self._expire(db, row, now)
                expired.append(row["id"])
        return expired

    def ready_to_resume(self) -> list[str]:
        db = self._connect()
        try:
            rows = db.execute("SELECT id FROM workflows WHERE status IN ('approved','rejected','expired') "
                              "ORDER BY updated_at").fetchall()
        finally:
            db.close()
        return [row[0] for row in rows]

    # ------------------------------------------------ approvals

    def _approval(self, row) -> Approval:
        return Approval(row["id"], row["workflow_id"], row["tool"], row["summary"], tuple(json.loads(row["reasons"])),
                        tuple(json.loads(row["sources"])), json.loads(row["args"]), row["args_key"],
                        row["requested_by"], row["status"], row["decided_by"], row["decided_at"], row["note"],
                        row["created_at"], row["expires_at"])

    def approvals(self, status: str | None = "pending") -> list[Approval]:
        db = self._connect()
        try:
            if status is None:
                rows = db.execute("SELECT * FROM approvals ORDER BY created_at").fetchall()
            else:
                rows = db.execute("SELECT * FROM approvals WHERE status=? ORDER BY created_at", (status,)).fetchall()
        finally:
            db.close()
        return [self._approval(row) for row in rows]

    def approval(self, approval_id: str) -> Approval | None:
        db = self._connect()
        try:
            row = db.execute("SELECT * FROM approvals WHERE id=?", (approval_id,)).fetchone()
        finally:
            db.close()
        return self._approval(row) if row else None

    def decide(self, approval_id: str, staff_id: str, approve: bool, note: str = "") -> Approval:
        """A person's decision. Refused (DecisionRefused) when:
            bad_staff_id        not a staff id
            not_found           no such approval
            own_request         four-eyes: the person who started the workflow cannot approve it
            already_<status>    someone decided first (or it expired)
            expired             too late: the approval is marked expired, the workflow will say so
            not_viewed          (part 3) an approval by someone who never opened the review screen
        A rejection needs a note (why), so the decision can be explained later."""
        if not STAFF_ID.match(staff_id or ""):
            raise DecisionRefused("bad_staff_id")
        if not approve and not note.strip():
            raise DecisionRefused("note_required")
        now = self.clock()
        with self._transaction() as db:
            row = db.execute("SELECT * FROM approvals WHERE id=?", (approval_id,)).fetchone()
            if row is None:
                raise DecisionRefused("not_found")
            if row["status"] != "pending":
                raise DecisionRefused(f"already_{row['status']}")
            if staff_id == row["requested_by"]:
                raise DecisionRefused("own_request")
            if approve and self.require_view and db.execute(
                    "SELECT 1 FROM views WHERE approval_id=? AND staff_id=?", (approval_id, staff_id)).fetchone() is None:
                raise DecisionRefused("not_viewed")
            if now >= row["expires_at"]:
                self._expire(db, row, now)
                expired = True
            else:
                expired = False
                status = "approved" if approve else "rejected"
                db.execute("UPDATE approvals SET status=?, decided_by=?, decided_at=?, note=? "
                           "WHERE id=? AND status='pending'", (status, staff_id, now, note.strip()[:300], approval_id))
                if not self._move(db, row["workflow_id"], ("waiting_approval",), status, now):
                    raise RuntimeError("approval and workflow disagree")
                self._log(db, row["workflow_id"], status, f"{approval_id} by {staff_id}")
        if expired:
            raise DecisionRefused("expired")
        return self.approval(approval_id)

    def _expire(self, db, row, now: float) -> None:
        db.execute("UPDATE approvals SET status='expired', decided_at=? WHERE id=? AND status='pending'", (now, row["id"]))
        self._move(db, row["workflow_id"], ("waiting_approval",), "expired", now)
        self._log(db, row["workflow_id"], "expired", row["id"])

    def record_view(self, approval_id: str, staff_id: str) -> None:
        """Part 3: a staff member opened the review screen of this approval."""
        if not STAFF_ID.match(staff_id or ""):
            raise DecisionRefused("bad_staff_id")
        with self._transaction() as db:
            db.execute("INSERT INTO views VALUES (?, ?, ?)", (approval_id, staff_id, self.clock()))

    def first_view(self, approval_id: str, staff_id: str) -> float | None:
        db = self._connect()
        try:
            row = db.execute("SELECT MIN(at) FROM views WHERE approval_id=? AND staff_id=?",
                             (approval_id, staff_id)).fetchone()
        finally:
            db.close()
        return row[0]

    # ------------------------------------------------ journal and outbox

    def note(self, workflow_id: str, event: str, detail: str = "") -> None:
        with self._transaction() as db:
            self._log(db, workflow_id, event, detail)

    def journal_has(self, workflow_id: str, event: str) -> bool:
        return any(e == event for e, _ in self.journal(workflow_id))

    def journal(self, workflow_id: str) -> list[tuple[str, str]]:
        db = self._connect()
        try:
            rows = db.execute("SELECT event, detail FROM journal WHERE workflow_id=? ORDER BY seq",
                              (workflow_id,)).fetchall()
        finally:
            db.close()
        return [(row[0], row[1]) for row in rows]

    def outbox(self, customer_id: str | None = None) -> list[tuple[str, str, str]]:
        db = self._connect()
        try:
            if customer_id:
                rows = db.execute("SELECT workflow_id, customer_id, text FROM outbox WHERE customer_id=? ORDER BY seq",
                                  (customer_id,)).fetchall()
            else:
                rows = db.execute("SELECT workflow_id, customer_id, text FROM outbox ORDER BY seq").fetchall()
        finally:
            db.close()
        return [tuple(row) for row in rows]
