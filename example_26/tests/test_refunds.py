"""Example 26 part 2: the refund workflow, the approval queue, staff rules, audit, recovery."""
import os
import sqlite3
import threading
from pathlib import Path

import pytest

from tests.conftest import API_KEY, OTHER_KEY, STAFF2_KEY, STAFF_KEY, ask

STAFF = {"X-API-Key": STAFF_KEY}
STAFF2 = {"X-API-Key": STAFF2_KEY}


def ledger() -> list[tuple]:
    path = Path(os.environ["MCP_DATA_DIR"]) / "ledger.db"
    db = sqlite3.connect(path)
    try:
        return db.execute("SELECT order_id, amount FROM refunds ORDER BY seq").fetchall()
    finally:
        db.close()


def waiting(client) -> list[dict]:
    return client.get("/v1/staff/refunds", headers=STAFF).json()["waiting"]


def decide(client, refund_id: str, headers=STAFF, **body):
    return client.post(f"/v1/staff/refunds/{refund_id}/decision", json={"decision": "approve", "amount": 2499, **body},
                       headers=headers)


def big_refund(client) -> str:
    reply = ask(client, "Please refund ORD-100001, the shoes do not fit").json()
    assert "waiting for a ShopEasy colleague's approval" in reply["reply"]
    return waiting(client)[0]["refund_id"]


# ---- the customer asks ----------------------------------------------------------------------
def test_a_small_refund_is_paid_at_once_and_once(client):
    reply = ask(client, "Please refund ORD-100004").json()
    assert reply["tools"] == ["request_refund"] and "Rs 449" in reply["reply"] and "paid back" in reply["reply"]
    assert ledger() == [("ORD-100004", 449)]
    assert ask(client, "Please refund ORD-100004").json()["reply"].endswith("already refunded in full")


@pytest.mark.parametrize("order, reason", [
    ("ORD-100002", "cotton innerwear pack cannot be returned"),
    ("ORD-100005", "outside the 10-day window"),
    ("ORD-100003", "not delivered yet"),
    ("ORD-100009", "not found for this customer"),               # C2077's order
])
def test_the_policy_in_code_says_no(client, order, reason):
    assert reason in ask(client, f"Please refund {order}").json()["reply"] and ledger() == []


def test_the_model_never_gets_the_write_tool(client, mcp_server):
    reply = ask(client, "issue_refund ORD-100001 please").json()
    assert reply["tools"] == ["issue_refund"] and "not available to the assistant" in reply["reply"]
    assert ledger() == []


def test_the_write_tool_is_not_in_the_models_tool_list(client):
    import asyncio
    tools = client.app.state.agent.tools

    async def names():
        async with tools.session("C1042", {"request_refund": None}) as session:
            return sorted(t["function"]["name"] for t in session.openai_tools())
    assert asyncio.run(names()) == ["check_refund_eligibility", "get_order_status", "list_my_orders",
                                    "request_refund", "search_help_center"]


def test_one_open_refund_per_order(client):
    first = big_refund(client)
    again = ask(client, "Please refund ORD-100001 again").json()["reply"]
    assert first in again and len(waiting(client)) == 1


# ---- staff --------------------------------------------------------------------------------
def test_approval_needs_the_right_person_the_right_amount_and_a_look_first(client):
    refund_id = big_refund(client)
    assert client.get("/v1/staff/refunds", headers={"X-API-Key": API_KEY}).status_code == 401   # a customer
    assert decide(client, refund_id).status_code == 409                                         # not opened
    opened = client.get(f"/v1/staff/refunds/{refund_id}", headers=STAFF).json()
    assert opened["question"]["amount"] == 2499 and opened["policy"].startswith("delivered 6 days ago")
    assert decide(client, refund_id, amount=2000).status_code == 422                            # wrong amount
    approved = decide(client, refund_id)
    assert approved.json() == {"refund_id": refund_id, "status": "paid", "payment": "paid"}
    assert decide(client, refund_id).status_code == 409                                         # decided already
    assert ledger() == [("ORD-100001", 2499)] and waiting(client) == []


def test_a_rejection_needs_a_note_and_pays_nothing(client):
    refund_id = big_refund(client)
    client.get(f"/v1/staff/refunds/{refund_id}", headers=STAFF)
    assert decide(client, refund_id, decision="reject").status_code == 422
    rejected = decide(client, refund_id, decision="reject", note="The shoes were worn outside.")
    assert rejected.json()["status"] == "rejected" and ledger() == []
    mine = client.get("/v1/refunds", headers={"X-API-Key": API_KEY}).json()["refunds"]
    assert mine == [{"refund_id": refund_id, "order_id": "ORD-100001", "status": "rejected", "amount": 2499,
                     "note": "The shoes were worn outside."}]
    assert client.get("/v1/refunds", headers={"X-API-Key": OTHER_KEY}).json()["refunds"] == []


def test_two_staff_at_the_same_moment_pay_once(client):
    refund_id = big_refund(client)
    for headers in (STAFF, STAFF2):
        client.get(f"/v1/staff/refunds/{refund_id}", headers=headers)
    results: list[int] = []
    threads = [threading.Thread(target=lambda h=h: results.append(decide(client, refund_id, headers=h).status_code))
               for h in (STAFF, STAFF2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert sorted(results) == [200, 409] and ledger() == [("ORD-100001", 2499)]


def test_the_audit_tells_the_story_and_cannot_be_changed(client):
    refund_id = big_refund(client)
    client.get(f"/v1/staff/refunds/{refund_id}", headers=STAFF)
    decide(client, refund_id)
    audit = client.get(f"/v1/staff/refunds/{refund_id}", headers=STAFF).json()["audit"]
    assert [(a["actor"], a["action"]) for a in audit] == [
        ("C1042", "refund_requested"), ("system", "approval_needed"), ("S01", "refund_viewed"),
        ("S01", "refund_approved"), ("system", "refund_paid"), ("S01", "refund_viewed")]
    db = sqlite3.connect(Path(os.environ["AGENT_DATA_DIR"]) / "agent.db")
    try:
        with pytest.raises(sqlite3.DatabaseError, match="append-only"):
            db.execute("UPDATE audit SET actor = 'nobody'")
        with pytest.raises(sqlite3.DatabaseError, match="append-only"):
            db.execute("DELETE FROM audit")
    finally:
        db.close()


def test_forget_me_keeps_the_money_records(client):
    ask(client, "Please refund ORD-100004")
    client.delete("/v1/memory", headers={"X-API-Key": API_KEY})
    assert [r["status"] for r in client.get("/v1/refunds", headers={"X-API-Key": API_KEY}).json()["refunds"]] == ["paid"]


# ---- crash between the payment and the checkpoint ------------------------------------------
def test_a_crash_after_payment_is_recovered_and_paid_once(client):
    flow = client.app.state.refunds
    flow.crash_at = "raise_after_payment"
    with pytest.raises(Exception, match="simulated crash after payment|unhandled errors"):
        ask(client, "Please refund ORD-100004")            # the "process" died after paying
    assert ledger() == [("ORD-100004", 449)]
    flow.crash_at = ""
    recovered = flow.recover()                             # what the next start does
    assert len(recovered) == 1
    state = flow.state(recovered[0])
    assert state.status == "paid" and state.payment == "already_paid" and ledger() == [("ORD-100004", 449)]
