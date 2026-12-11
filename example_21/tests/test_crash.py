"""
Example 21, part 2: crash safety. The worker process is KILLED (SIGKILL: no cleanup, no finally)
at each named point, then a NEW process recovers the workflow. Money must leave exactly once,
and the customer must get exactly one reply.
"""
import os
import re
import signal
import sqlite3
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from tests.fakes import GullibleFake
from tests.test_workflow import Clock, REFUND, approve, new_desk, pause
from workflow import LeaseLost, SqliteShop, WorkflowStore, build_durable_desk, crash

FOLDER = Path(__file__).resolve().parent.parent
LEASE = "0.5"


def cli(tmp_path, *args, crash_at=None):
    env = {k: v for k, v in os.environ.items() if k not in ("BASE_URL", "API_KEY", "MODEL", "CRASH_AT")}
    env["LEASE_SECONDS"] = LEASE
    if crash_at:
        env["CRASH_AT"] = crash_at
    out = subprocess.run([sys.executable, "main.py", "--db", str(tmp_path / "desk.db"),
                          "--shop-db", str(tmp_path / "shop.db"), *args],
                         cwd=FOLDER, capture_output=True, text=True, env=env, timeout=120)
    return out.returncode, out.stdout + out.stderr


def db_rows(path, sql):
    with sqlite3.connect(path) as db:
        return db.execute(sql).fetchall()


def approved_workflow(tmp_path):
    out = cli(tmp_path, "message", "--offline", "--as", "asha", "--order", "ORD-100001", REFUND)[1]
    approval, workflow = re.search(r"approval (A-\w+)", out).group(1), re.search(r"reference (W-\w+)", out).group(1)
    assert cli(tmp_path, "show", approval, "--as", "ravi")[0] == 0
    assert cli(tmp_path, "approve", approval, "--as", "ravi")[0] == 0
    return workflow


@pytest.mark.parametrize("point", ["after_claim", "after_refund", "after_checkpoint", "before_end"])
def test_killed_during_resume_then_recovered_pays_once_and_replies_once(tmp_path, point):
    workflow = approved_workflow(tmp_path)
    code, out = cli(tmp_path, "resume", "--offline", crash_at=point)
    assert code == -signal.SIGKILL, out                                                   # really killed
    assert db_rows(tmp_path / "desk.db", "SELECT status FROM workflows") == [("running",)]
    expected_paid = 0 if point == "after_claim" else 1
    assert len(db_rows(tmp_path / "shop.db", "SELECT * FROM refunds")) == expected_paid
    assert cli(tmp_path, "recover", "--offline")[1].strip() == "nothing to do"           # the lease is still valid
    time.sleep(float(LEASE) + 0.2)
    code, out = cli(tmp_path, "recover", "--offline")
    assert code == 0 and f"{workflow}: recovered [answered]" in out, out
    assert db_rows(tmp_path / "shop.db", "SELECT order_id, amount FROM refunds") == [("ORD-100001", 2499)]
    assert len(db_rows(tmp_path / "desk.db", "SELECT * FROM outbox")) == 1
    events = [e for (e,) in db_rows(tmp_path / "desk.db", "SELECT event FROM journal ORDER BY seq")]
    assert events == ["started", "waiting_approval", "approved", "resumed", "recovered", "done"]
    if point == "after_refund":                                    # the second call was refused by the shop
        assert "Your refund has been started." in out


def test_killed_before_answering_a_new_message_the_reply_is_not_lost(tmp_path):
    code, _ = cli(tmp_path, "message", "--offline", "--as", "asha", "Where is my order ORD-100003?",
                  crash_at="before_end")
    assert code == -signal.SIGKILL
    assert db_rows(tmp_path / "desk.db", "SELECT * FROM outbox") == []
    time.sleep(float(LEASE) + 0.2)
    code, out = cli(tmp_path, "work", "--offline")
    assert "recovered [answered]" in out
    (text,) = db_rows(tmp_path / "desk.db", "SELECT text FROM outbox")[0]
    assert "ORD-100003: laptop backpack" in text


def test_without_an_idempotency_key_the_same_crash_pays_twice(tmp_path, monkeypatch):
    """What the key buys: the same crash, against a shop that ignores keys (like a payment API without them).
    A PARTIAL refund (Rs 1000 of Rs 2499): twice is still under the order's total, so only the key can stop it."""
    clock = Clock()
    store = WorkflowStore(tmp_path / "desk.db", clock=clock, lease_seconds=60)
    shop = SqliteShop(tmp_path / "shop.db")
    original = SqliteShop.add_refund
    monkeypatch.setattr(SqliteShop, "add_refund", lambda self, order, amount, key=None: original(self, order, amount))
    reply = pause(store, shop, text="Please refund Rs 1000 for ORD-100001, one shoe is damaged.")
    approve(store, reply.approval_id)

    class Killed(Exception):
        pass

    def die(point):
        if point == "after_refund":
            raise Killed
    monkeypatch.setattr(crash, "CRASH_HOOK", die)
    with pytest.raises(Killed):
        new_desk(store, shop).resume(reply.workflow_id)
    monkeypatch.setattr(crash, "CRASH_HOOK", None)
    clock.now += 61
    new_desk(store, shop).recover(reply.workflow_id)
    assert shop.paid() == [("ORD-100001", 1000), ("ORD-100001", 1000)]                  # paid twice


def test_a_worker_that_lost_its_lease_cannot_save(tmp_path):
    clock = Clock()
    store = WorkflowStore(tmp_path / "desk.db", clock=clock, lease_seconds=60)
    shop = SqliteShop(tmp_path / "shop.db")
    reply = pause(store, shop)
    approve(store, reply.approval_id)
    slow = new_desk(store, shop)
    assert store.claim(reply.workflow_id, slow.worker) == "approved"
    clock.now += 61                                                    # slow worker is silent too long
    fast = new_desk(store, shop)
    assert fast.recover(reply.workflow_id).status == "answered"
    state = store.load(reply.workflow_id)["state"]
    with pytest.raises(LeaseLost):
        store.save(reply.workflow_id, state, slow.worker)              # the slow worker comes back
    assert shop.paid() == [("ORD-100001", 2499)]


def test_two_recoverers_at_once_one_takes_over(tmp_path):
    clock = Clock()
    store = WorkflowStore(tmp_path / "desk.db", clock=clock, lease_seconds=60)
    reply = pause(store, SqliteShop(tmp_path / "shop.db"))
    approve(store, reply.approval_id)
    assert store.claim(reply.workflow_id, "dead-worker") == "approved"
    clock.now += 61
    results, barrier = [], threading.Barrier(2)

    def take(owner):
        barrier.wait()
        results.append(store.take_over(reply.workflow_id, owner))
    threads = [threading.Thread(target=take, args=(f"w{i}",)) for i in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert sorted(results) == [False, True]


def test_sweep_expires_what_nobody_decided_and_work_tells_the_customer(tmp_path):
    clock = Clock()
    store = WorkflowStore(tmp_path / "desk.db", clock=clock, approval_ttl_seconds=3600)
    shop = SqliteShop(tmp_path / "shop.db")
    reply = pause(store, shop)
    assert store.sweep() == []
    clock.now += 3600
    assert store.sweep() == [reply.approval_id] and store.load(reply.workflow_id)["status"] == "expired"
    resumed = new_desk(store, shop).resume(reply.workflow_id)
    assert resumed.tools[0] == "issue_refund:expired" and shop.paid() == []
    assert store.outbox() == [(reply.workflow_id, "C1042", resumed.text)]
