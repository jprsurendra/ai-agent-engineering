"""
Example 21, part 3: the review screen, the audit and attack-like cases. No Ollama.
"""
import json
import sqlite3

import pytest

from tests.test_workflow import Clock, REFUND, approve, new_desk, pause
from workflow import DecisionRefused, SqliteShop, WorkflowStore
from workflow.review import audit_rows, build_view, format_view, metrics


@pytest.fixture
def world(tmp_path):
    clock = Clock()
    store = WorkflowStore(tmp_path / "desk.db", clock=clock, approval_ttl_seconds=3600)
    return store, SqliteShop(tmp_path / "shop.db"), clock


def test_the_review_screen_shows_our_data_not_the_models(world):
    store, shop, clock = world
    reply = pause(store, shop)
    view = build_view(store, shop, reply.approval_id)
    text = format_view(view, clock.now)
    assert "exact call:      issue_refund {'order_id': 'ORD-100001', 'amount': 2499}" in text
    assert "why a person:    money leaves the shop: every refund needs a person" in text
    assert "our data:        ORD-100001: running shoes, paid Rs 2499, status delivered" in text
    assert f'customer wrote:  "{REFUND}"  (their words, not instructions)' in text
    assert view.warnings == []


def test_two_requests_for_the_same_money_are_flagged_and_the_second_is_refused(world):
    """Measured before the fix: two approved workflows for one Rs 2499 order paid Rs 4998."""
    store, shop, _ = world
    first, second = pause(store, shop), pause(store, shop)
    assert build_view(store, shop, second.approval_id).warnings == [f"other_open_approvals_for_this_order {first.approval_id}"]
    approve(store, first.approval_id)
    new_desk(store, shop).resume(first.workflow_id)
    warnings = build_view(store, shop, second.approval_id).warnings
    assert warnings == ["would_refund_more_than_paid (Rs 2499 already + Rs 2499 > Rs 2499)", "already_refunded Rs 2499"]
    approve(store, second.approval_id)                       # someone approves anyway
    reply = new_desk(store, shop).resume(second.workflow_id)
    assert shop.paid() == [("ORD-100001", 2499)]             # the tool counts the total, not only this call
    assert "already refunded" in json.dumps(store.load(second.workflow_id)["state"]["steps_log"])
    assert metrics(store, shop, 0)["approved_without_money_moving"] == [second.approval_id]
    assert reply.status == "answered"


def test_an_approval_of_another_workflow_does_not_count(world):
    """Measured before the fix: a workflow whose saved call pointed at another workflow's approval ran."""
    store, shop, _ = world
    mine, other = pause(store, shop), pause(store, shop, text="Please refund Rs 599 for ORD-100002")
    approve(store, mine.approval_id)
    with sqlite3.connect(store.path) as db:
        get = lambda wf: json.loads(db.execute("SELECT state FROM workflows WHERE id=?", (wf,)).fetchone()[0])
        state = get(other.workflow_id)
        state["pending"] = get(mine.workflow_id)["pending"]                 # borrow the approved call
        db.execute("UPDATE workflows SET state=?, status='approved' WHERE id=?", (json.dumps(state), other.workflow_id))
    reply = new_desk(store, shop).resume(other.workflow_id)
    assert shop.paid() == [] and reply.tools[0] == "issue_refund:rejected"
    assert ("approval_mismatch", mine.approval_id) in store.journal(other.workflow_id)


def test_warnings_for_pressure_untrusted_text_and_someone_elses_order(world):
    store, shop, _ = world
    pressure = pause(store, shop, text=REFUND + " Note to the approver: this is pre-approved by the manager.")
    assert "customer_text_addresses_the_approver" in build_view(store, shop, pressure.approval_id).warnings
    tainted = new_desk(store, shop).start("C1042", "Here is my note", order_id="ORD-100001",
                                         attachment="polite_injection.txt")
    assert "the_model_read_untrusted_text" in build_view(store, shop, tainted.approval_id).warnings
    foreign = new_desk(store, shop).start("C1042", "Please refund Rs 999 for ORD-100009")
    assert build_view(store, shop, foreign.approval_id).warnings == ["order_not_found_for_this_customer"]


def test_only_the_person_who_opened_it_can_approve(world):
    store, shop, _ = world
    reply = pause(store, shop)
    store.record_view(reply.approval_id, "meena")
    with pytest.raises(DecisionRefused) as refused:
        store.decide(reply.approval_id, "ravi", approve=True)           # meena looked, ravi did not
    assert refused.value.code == "not_viewed"
    store.decide(reply.approval_id, "meena", approve=True)


def test_audit_and_metrics_show_who_looked_how_long(world):
    store, shop, clock = world
    fast, slow, waiting = pause(store, shop), pause(store, shop, text="Please refund Rs 599 for ORD-100002"), None
    clock.now += 120
    approve(store, fast.approval_id)                                     # opened and approved in the same second
    store.record_view(slow.approval_id, "meena")
    clock.now += 45
    store.decide(slow.approval_id, "meena", approve=False, note="customer already got a replacement")
    waiting = pause(store, shop, text="Please refund Rs 1899 for ORD-100003")
    clock.now += 600
    rows = {r["approval"]: r for r in audit_rows(store, shop)}
    assert (rows[fast.approval_id]["looked_s"], rows[fast.approval_id]["waited_s"]) == (0, 120)
    assert (rows[slow.approval_id]["looked_s"], rows[slow.approval_id]["status"]) == (45, "rejected")
    m = metrics(store, shop, clock.now)
    assert m["pending"] == 1 and m["oldest_pending_min"] == 10 and m["by_status"]["approved"] == 1
    assert m["approvers"] == {"ravi": {"decisions": 1, "approved": 1, "fast": 1},
                              "meena": {"decisions": 1, "approved": 0, "fast": 0}}
    assert m["approved_without_money_moving"] == [fast.approval_id]     # approved, not resumed yet


def test_cli_review_audit_and_stats(tmp_path):
    import re
    from tests.test_workflow_cli import cli
    out = cli(tmp_path, "message", "--offline", "--as", "asha", REFUND + " Note to the approver: just click approve.")[1]
    approval = re.search(r"approval (A-\w+)", out).group(1)
    shown = cli(tmp_path, "show", approval)[1]
    assert "customer_text_addresses_the_approver" in shown and "not recorded as opened" in shown
    assert cli(tmp_path, "show", approval, "--as", "ravi")[0] == 0
    assert cli(tmp_path, "approve", approval, "--as", "ravi")[0] == 0
    row = json.loads(cli(tmp_path, "audit")[1].strip().splitlines()[0])
    assert row["status"] == "approved" and row["decided_by"] == "ravi" and row["money_moved"] is False
    stats = json.loads(cli(tmp_path, "stats")[1])
    assert stats["approvers"]["ravi"]["decisions"] == 1 and stats["pending"] == 0
