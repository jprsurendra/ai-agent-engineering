"""
Example 26 part 2: the refund workflow on the REAL stack, with a REAL crash.

agent-api runs with AGENT_CRASH_AT=after_payment: after mcp-server has PAID a new refund, the
process dies (os._exit 137) before the graph's checkpoint is written. The restart policy starts
it again; at start it continues the unfinished refund; the ledger must hold ONE payment.
"""
import json
import sqlite3
import time

import pytest

from tests.composekit import docker_ok, http, running_stack, wait_until
from tests.conftest import free_port

pytestmark = pytest.mark.docker


@pytest.fixture(scope="module")
def stack():
    if not docker_ok():
        pytest.skip("Docker is not available")
    with running_stack("e26refund", free_port(), AGENT_CRASH_AT="after_payment") as running:
        yield running


def ledger(stack) -> list:
    code = ("import sqlite3, json; print(json.dumps(sqlite3.connect('/data/ledger.db')"
            ".execute('SELECT order_id, amount, key FROM refunds').fetchall()))")
    return json.loads(stack.run("exec", "-T", "mcp-server", "python", "-c", code).stdout)


def test_crash_after_payment_restart_recover_paid_once(stack):
    before = stack.container("agent-api")["RestartCount"]
    status, _ = stack.ask("Please refund ORD-100004", timeout=20)
    assert status == 0                                        # the connection died with the process
    paid = ledger(stack)
    assert [row[:2] for row in paid] == [["ORD-100004", 449]]
    back = wait_until(lambda: stack.ready()[0] == 200, timeout=60)
    refunds = wait_until(lambda: http("GET", stack.url + "/v1/refunds", None, stack.key)[1].get("refunds", [{}])[0]
                         .get("status") == "paid", timeout=60)
    assert stack.container("agent-api")["RestartCount"] - before == 1
    assert ledger(stack) == paid                              # still ONE payment, same key
    logs = stack.run("logs", "--no-log-prefix", "agent-api").stdout
    assert "recovered unfinished refunds" in logs
    print(f"\n  crash -> ready again after {back:.1f}s; refund shown as paid {refunds:.1f}s later; payments: {len(paid)}")


def test_staff_approval_on_the_real_stack(stack):
    status, body = stack.ask("Please refund ORD-100001, the shoes do not fit")
    assert status == 200 and "waiting for a ShopEasy colleague's approval" in body["reply"]
    staff = stack.staff_key
    queue = http("GET", stack.url + "/v1/staff/refunds", None, staff)[1]["waiting"]
    refund_id = queue[0]["refund_id"]
    http("GET", f"{stack.url}/v1/staff/refunds/{refund_id}", None, staff)
    status, decided = http("POST", f"{stack.url}/v1/staff/refunds/{refund_id}/decision",
                           {"decision": "approve", "amount": 2499}, staff, timeout=20)
    # the crash point is armed in this stack: approving pays, then agent-api dies and recovers
    assert status in (200, 0)
    wait_until(lambda: stack.ready()[0] == 200, timeout=60)
    wait_until(lambda: any(r["status"] == "paid" and r["order_id"] == "ORD-100001" for r in
                           http("GET", stack.url + "/v1/refunds", None, stack.key)[1].get("refunds", [])), timeout=60)
    assert sorted(row[:2] for row in ledger(stack)) == [["ORD-100001", 2499], ["ORD-100004", 449]]
