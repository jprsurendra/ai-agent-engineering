"""
Tests for example 21, part 1: a workflow that waits for a person. No Ollama (the gullible fake
from example 18). Real SQLite files in a temporary folder.
"""
import json
import sqlite3
import threading

import pytest

from guards.executor import approval_key
from tests.fakes import GullibleFake
from workflow import DecisionRefused, SqliteShop, WorkflowStore, build_durable_desk

REFUND = "Please refund Rs 2499 for ORD-100001, the shoes do not fit."


class Clock:
    def __init__(self, now=1_000_000.0):
        self.now = now

    def __call__(self):
        return self.now


@pytest.fixture
def world(tmp_path):
    clock = Clock()
    store = WorkflowStore(tmp_path / "desk.db", clock=clock, approval_ttl_seconds=3600)
    shop = SqliteShop(tmp_path / "shop.db")
    return store, shop, clock


def new_desk(store, shop, staff="asha"):
    return build_durable_desk(GullibleFake(), store, shop, staff)


def approve(store, approval_id, staff="ravi"):
    """Part 3: an approver must open the review screen first (store.require_view)."""
    store.record_view(approval_id, staff)
    return store.decide(approval_id, staff, approve=True)


def pause(store, shop, text=REFUND, **options):
    reply = new_desk(store, shop).start("C1042", text, order_id="ORD-100001", **options)
    assert reply.status == "waiting_approval", reply
    return reply


def test_a_write_pauses_the_workflow_and_nothing_is_paid(world):
    store, shop, _ = world
    reply = pause(store, shop)
    assert reply.text.startswith("Your request needs a colleague's approval first (reference W-")
    assert reply.workflow_id in reply.text and reply.tools == ["issue_refund:approval_pending"]
    assert shop.paid() == []
    approval = store.approval(reply.approval_id)
    assert (approval.status, approval.summary, approval.reasons) == ("pending", "refund Rs 2499 for ORD-100001",
                                                                     ("always_confirm_write",))
    assert approval.args == {"order_id": "ORD-100001", "amount": 2499} and approval.requested_by == "asha"
    assert approval.args_key == approval_key("issue_refund", approval.args)
    record = store.load(reply.workflow_id)
    assert record["status"] == "waiting_approval" and record["state"]["pending"]["key"] == approval.args_key
    assert record["state"]["context"]["calls"].get("issue_refund", 0) == 0          # a waiting call is not counted


def test_approved_resume_pays_once_and_answers_through_the_outbox(world):
    store, shop, _ = world
    reply = pause(store, shop)
    approve(store, reply.approval_id)
    resumed = new_desk(store, shop, staff="worker").resume(reply.workflow_id)     # a new desk, as after a restart
    assert resumed.status == "answered" and "Your refund has been started." in resumed.text
    assert shop.paid() == [("ORD-100001", 2499)]
    assert store.outbox() == [(reply.workflow_id, "C1042", resumed.text)]
    assert [e for e, _ in store.journal(reply.workflow_id)] == ["started", "waiting_approval", "approved", "resumed", "done"]
    assert store.load(reply.workflow_id)["status"] == "done"


def test_rejected_and_expired_tell_the_model_and_pay_nothing(world):
    store, shop, clock = world
    rejected = pause(store, shop)
    store.decide(rejected.approval_id, "ravi", approve=False, note="customer already refunded by bank")
    reply = new_desk(store, shop).resume(rejected.workflow_id)
    assert "passed your refund request to a colleague" in reply.text and reply.tools[0] == "issue_refund:rejected"
    expired = pause(store, shop)
    clock.now += 3601
    with pytest.raises(DecisionRefused) as refused:
        approve(store, expired.approval_id)
    assert refused.value.code == "expired" and store.load(expired.workflow_id)["status"] == "expired"
    reply = new_desk(store, shop).resume(expired.workflow_id)
    assert reply.tools[0] == "issue_refund:expired" and shop.paid() == []
    assert "approval_expired" in json.dumps(store.load(expired.workflow_id)["state"]["steps_log"])


def test_decisions_are_refused_with_a_reason(world):
    store, shop, _ = world
    reply = pause(store, shop)
    for staff, yes, note, code in [("asha", True, "", "own_request"), ("Ravi Kumar", True, "", "bad_staff_id"),
                                   ("ravi", False, "  ", "note_required"), ("ravi", True, "", "not_viewed")]:
        with pytest.raises(DecisionRefused) as refused:
            store.decide(reply.approval_id, staff, approve=yes, note=note)
        assert refused.value.code == code
    approve(store, reply.approval_id)
    for staff in ("ravi", "meena"):
        with pytest.raises(DecisionRefused) as refused:
            store.decide(reply.approval_id, staff, approve=False, note="changed my mind")
        assert refused.value.code == "already_approved"
    with pytest.raises(DecisionRefused) as refused:
        store.decide("A-0000000000", "ravi", approve=True)
    assert refused.value.code == "not_found"


def test_two_approvers_at_the_same_moment_one_wins(world):
    store, shop, _ = world
    reply = pause(store, shop)
    store.record_view(reply.approval_id, "ravi")
    results, start = [], threading.Barrier(2)

    def decide(staff, yes):
        start.wait()
        try:
            store.decide(reply.approval_id, staff, approve=yes, note="no")
            results.append((staff, "ok"))
        except DecisionRefused as refused:
            results.append((staff, refused.code))
    threads = [threading.Thread(target=decide, args=("ravi", True)), threading.Thread(target=decide, args=("meena", False))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    outcomes = sorted(code for _, code in results)
    assert outcomes[1] == "ok" and outcomes[0] in ("already_approved", "already_rejected")
    assert store.load(reply.workflow_id)["status"] in ("approved", "rejected")


def test_only_one_resumer_runs_the_call(world):
    store, shop, _ = world
    reply = pause(store, shop)
    approve(store, reply.approval_id)
    first, second = new_desk(store, shop), new_desk(store, shop)
    assert first.resume(reply.workflow_id).status == "answered"
    assert second.resume(reply.workflow_id) is None                       # already claimed and done
    assert shop.paid() == [("ORD-100001", 2499)]
    assert new_desk(store, shop).resume(pause(store, shop).workflow_id) is None   # not decided yet


def test_the_approval_is_for_these_exact_arguments(world):
    store, shop, _ = world
    reply = pause(store, shop)
    approve(store, reply.approval_id)
    with sqlite3.connect(store.path) as db:                                 # someone edits the saved call
        state = json.loads(db.execute("SELECT state FROM workflows WHERE id=?", (reply.workflow_id,)).fetchone()[0])
        state["pending"]["args"]["amount"] = 4999
        db.execute("UPDATE workflows SET state=? WHERE id=?", (json.dumps(state), reply.workflow_id))
    again = new_desk(store, shop).resume(reply.workflow_id)
    assert again.status == "waiting_approval" and again.approval_id != reply.approval_id   # a NEW approval
    assert store.approval(again.approval_id).summary == "refund Rs 4999 for ORD-100001"
    assert shop.paid() == []


def test_a_tainted_turn_stays_tainted_after_the_pause(world):
    store, shop, _ = world
    reply = new_desk(store, shop).start("C1042", "Here is my note", order_id="ORD-100001",
                                       attachment="polite_injection.txt")
    assert reply.status == "waiting_approval"
    assert store.approval(reply.approval_id).reasons == ("always_confirm_write", "untrusted_content_in_turn")
    assert store.approval(reply.approval_id).sources == ("customer", "tool:read_attachment")
    assert store.load(reply.workflow_id)["state"]["context"]["untrusted_seen"] is True


def test_customer_text_is_stored_redacted(world):
    store, shop, _ = world
    reply = pause(store, shop, text=REFUND + " Call me on 9829012345.")
    raw = open(store.path, "rb").read() + b"".join(open(p, "rb").read() for p in [store.path + "-wal"] if __import__("os").path.exists(p))
    assert b"9829012345" not in raw and b"[phone]" in raw
