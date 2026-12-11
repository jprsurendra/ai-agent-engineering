"""
A REAL crash: the process dies (os._exit) right after the refund was paid and BEFORE the
checkpoint after issue_refund was written. A new process continues the ticket.

Measured:
    - the last checkpoint still says next_node = issue_refund, so the node runs again
    - the idempotency key makes the second run see "already paid": the money left ONCE
"""
import os
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent.parent


def run(data: Path, *args: str, crash_at: str | None = None) -> subprocess.CompletedProcess:
    env = {k: v for k, v in os.environ.items() if k != "EXAMPLE20_CRASH_AT"}
    if crash_at:
        env["EXAMPLE20_CRASH_AT"] = crash_at
    return subprocess.run([sys.executable, "main.py", "--data", str(data), "--offline", *args],
                          cwd=HERE, env=env, capture_output=True, text=True, timeout=60)


def paid(data: Path) -> list[tuple]:
    db = sqlite3.connect(data / "shop.db")
    try:
        return db.execute("SELECT order_id, amount, key FROM refunds").fetchall()
    finally:
        db.close()


def test_crash_after_payment_then_continue_pays_once(tmp_path):
    crashed = run(tmp_path, "ask", "I want to return ORD-100004", "--ticket", "T9", "--today", "2026-12-08",
                  crash_at="after_payment")
    assert crashed.returncode == 137 and "REPLY" not in crashed.stdout
    assert paid(tmp_path) == [("ORD-100004", 449, "T9:refund")]

    history = run(tmp_path, "history", "T9").stdout.splitlines()
    assert history[-1].split() == ["3", "refund_check", "->", "issue_refund", "running"]

    resumed = run(tmp_path, "continue", "T9")
    assert resumed.returncode == 0, resumed.stderr
    assert "issue_refund: already paid (same key), not paid twice" in resumed.stdout
    assert "path : issue_refund -> answer -> validate" in resumed.stdout
    assert paid(tmp_path) == [("ORD-100004", 449, "T9:refund")]


def test_crash_while_waiting_for_a_person_loses_nothing(tmp_path):
    first = run(tmp_path, "ask", "Please refund ORD-100001", "--ticket", "T5", "--today", "2026-12-08")
    assert "WAITING FOR A PERSON" in first.stdout
    # the first process has exited; a different process answers
    second = run(tmp_path, "resume", "T5", "--approve", "--reviewer", "Meera", "--amount", "2499")
    assert second.returncode == 0 and "approval: approved by Meera" in second.stdout
    assert paid(tmp_path) == [("ORD-100001", 2499, "T5:refund")]
    third = run(tmp_path, "resume", "T5", "--approve", "--reviewer", "Meera", "--amount", "2499")
    assert third.returncode == 2 and "not waiting" in third.stderr and len(paid(tmp_path)) == 1


# ---- the same crash on LangGraph, in each durability mode ---------------------------------
# durability decides WHEN LangGraph writes a checkpoint:
#   sync   before the next step starts (like graphkit)
#   async  in a background thread while the next step already runs (LangGraph's default)
#   exit   only when the run ends or pauses
# Measured with os._exit right after the payment:
#   sync   the last checkpoint is after refund_check; continue re-runs issue_refund
#   async  0 to 3 steps survive, depending on timing; snapshot.next can be EMPTY for an
#          unfinished run (the adapter looks at snapshot.tasks instead)
#   exit   nothing of the run survives: the ticket is gone, but the money left
# In every mode the refund is paid ONCE and the customer is told it was started, because the
# key belongs to the ticket and refund_check recognises this ticket's own payment.

def lg_run(data: Path, mode: str, *args: str, crash_at: str | None = None) -> subprocess.CompletedProcess:
    return run(data, "--engine", "langgraph", "--durability", mode, *args, crash_at=crash_at)


@pytest.mark.langgraph
@pytest.mark.parametrize("mode", ["sync", "async", "exit"])
def test_langgraph_crash_after_payment(tmp_path, mode):
    pytest.importorskip("langgraph")
    crashed = lg_run(tmp_path, mode, "ask", "I want to return ORD-100004", "--ticket", "T9",
                     "--today", "2026-12-08", crash_at="after_payment")
    assert crashed.returncode == 137 and paid(tmp_path) == [("ORD-100004", 449, "T9:refund")]

    resumed = lg_run(tmp_path, mode, "continue", "T9")
    if mode == "exit":
        assert resumed.returncode == 2 and "no unfinished run" in resumed.stderr      # the ticket is gone
        resumed = lg_run(tmp_path, mode, "ask", "I want to return ORD-100004", "--ticket", "T9",
                         "--today", "2026-12-08")                                    # so it is asked again
    assert resumed.returncode == 0, resumed.stderr
    assert "has been started" in resumed.stdout and "No refund" not in resumed.stdout
    assert paid(tmp_path) == [("ORD-100004", 449, "T9:refund")]
    if mode == "sync":
        assert "path : issue_refund -> answer -> validate" in resumed.stdout
