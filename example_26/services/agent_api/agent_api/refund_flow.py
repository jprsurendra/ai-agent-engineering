"""
refund_flow.py: a refund as a GRAPH (example 20's graphkit) with a durable approval (example 21).

    START -> check ──not_eligible──► not_eligible ──► END
                   ├─auto (<= limit)──► pay ──► paid ──► END
                   └─needs_approval──► approval ──approved──► pay
                                       (interrupt:      └─rejected──► rejected ──► END
                                        a person decides, maybe tomorrow, in another process)

Who does what:
    the model       may only ASK (the request_refund tool). It never sees issue_refund.
    mcp-server      checks the policy (check_refund_eligibility) and pays (issue_refund) with the
                    idempotency key = refund_id: the same refund is paid once, crash or not.
    a person        approves above AGENT_REFUND_AUTO_LIMIT: must have VIEWED the refund first,
                    must confirm the AMOUNT shown, must give a NOTE when rejecting.
    this file       the graph, the queue, the audit lines, and recovery after a crash.

The graph runs in a worker thread (graphkit is synchronous); MCP calls from a node use their own
event loop (asyncio.run). Checkpoints are in the agent-api volume (refunds.db).
"""
import asyncio
import json
import logging
import operator
import os
import secrets
import time
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .graphkit import END, START, SqliteCheckpointer, StateGraph, ThreadStateError, interrupt
from .store import Store
from .tools import McpTools

log = logging.getLogger("agent_api.refunds")
Status = Literal["checking", "not_eligible", "waiting_approval", "paid", "rejected", "failed"]


class RefundState(BaseModel):
    model_config = ConfigDict(extra="forbid")
    refund_id: str
    customer_id: str = Field(pattern=r"^C\d{4}$")
    order_id: str = Field(pattern=r"^ORD-\d{6}$")
    reason: str = Field(default="", max_length=300)
    status: Status = "checking"
    amount: int = Field(default=0, ge=0)
    item: str = ""
    policy: str = ""                                   # the shop's reason, from check_refund_eligibility
    decision: Literal["approved", "rejected"] | None = None
    reviewer: str | None = None
    note: str = ""
    payment: str = ""                                  # paid | already_paid | refused: ...
    trail: list[str] = Field(default_factory=list)


class StaffDecision(BaseModel):
    """What a person answers. Validated BEFORE it reaches the graph (example 20's lesson)."""
    model_config = ConfigDict(extra="forbid")
    decision: Literal["approve", "reject"]
    amount: int = Field(gt=0)
    note: str = Field(default="", max_length=500)
    reviewer: str = Field(pattern=r"^S\d{2,4}$")

    @model_validator(mode="after")
    def note_on_reject(self):
        if self.decision == "reject" and len(self.note.strip()) < 5:
            raise ValueError("a rejection needs a note for the customer (at least 5 characters)")
        return self


class RefundFlow:
    def __init__(self, tools: McpTools, store: Store, checkpoints_path: str, auto_limit: int = 1000,
                 crash_at: str = ""):
        self.tools, self.store, self.auto_limit, self.crash_at = tools, store, auto_limit, crash_at
        graph = StateGraph(RefundState, reducers={"trail": operator.add})
        graph.add_node("check", self._check)
        graph.add_node("approval", self._approval)
        graph.add_node("pay", self._pay)
        graph.add_node("not_eligible", lambda s: {"status": "not_eligible", "trail": ["closed: not eligible"]})
        graph.add_node("rejected", lambda s: {"status": "rejected", "trail": [f"closed: rejected by {s.reviewer}"]})
        graph.add_edge(START, "check")
        graph.add_conditional_edges("check", self._after_check, {"not_eligible": "not_eligible", "auto": "pay",
                                                                 "needs_approval": "approval"})
        graph.add_conditional_edges("approval", lambda s: s.decision, {"approved": "pay", "rejected": "rejected"})
        graph.add_edge("pay", END)
        graph.add_edge("not_eligible", END)
        graph.add_edge("rejected", END)
        self.app = graph.compile(SqliteCheckpointer(checkpoints_path), max_steps=10)

    # ---- nodes (run in a worker thread) ----------------------------------------------------
    def _mcp(self, customer_id: str, tool: str, args: dict) -> dict:
        async def call() -> dict:
            async with self.tools.session(customer_id) as session:
                result = await session.client.call_tool(tool, args)
                text = "\n".join(b.text for b in result.content if getattr(b, "type", "") == "text")
                if result.is_error:
                    raise RuntimeError(f"{tool} failed: {text[:200]}")
                return json.loads(text)
        return asyncio.run(call())

    def _check(self, state: RefundState) -> dict:
        found = self._mcp(state.customer_id, "check_refund_eligibility", {"order_id": state.order_id})
        return {"amount": found["amount"], "item": found.get("item", ""), "policy": found["reason"],
                "status": "checking" if found["eligible"] else "not_eligible",
                "trail": [f"policy: {'eligible Rs ' + str(found['amount']) if found['eligible'] else found['reason']}"]}

    def _after_check(self, state: RefundState) -> str:
        if state.status == "not_eligible":
            return "not_eligible"
        return "auto" if state.amount <= self.auto_limit else "needs_approval"

    def _approval(self, state: RefundState) -> dict:
        # Everything above interrupt() runs again on resume: no side effects here.
        answer = StaffDecision.model_validate(interrupt({
            "refund_id": state.refund_id, "customer_id": state.customer_id, "order_id": state.order_id,
            "item": state.item, "amount": state.amount, "policy": state.policy, "reason": state.reason}))
        if answer.amount != state.amount:
            raise ValueError(f"the decision is for Rs {answer.amount}, the refund is Rs {state.amount}")
        verdict = "approved" if answer.decision == "approve" else "rejected"
        return {"decision": verdict, "reviewer": answer.reviewer, "note": answer.note,
                "status": "waiting_approval" if verdict == "approved" else "rejected",
                "trail": [f"approval: {verdict} by {answer.reviewer}"]}

    def _pay(self, state: RefundState) -> dict:
        paid = self._mcp(state.customer_id, "issue_refund", {"order_id": state.order_id, "amount": state.amount,
                                                             "idempotency_key": state.refund_id})
        if paid["status"] == "paid" and self.crash_at:  # TESTS: die AFTER the money left, BEFORE the checkpoint
            if self.crash_at == "after_payment":         # (only on a NEW payment: recovery must not crash again)
                os._exit(137)
            if self.crash_at == "raise_after_payment":   # the same, without killing a test process
                raise RuntimeError("simulated crash after payment")
        outcome = paid["status"] if paid["status"] != "refused" else f"refused: {paid.get('reason', '')}"
        return {"payment": outcome, "status": "paid" if paid["status"] in ("paid", "already_paid") else "failed",
                "trail": [f"payment: {outcome}"]}

    # ---- service (called from the API, in a worker thread) ---------------------------------
    def start(self, customer_id: str, order_id: str, reason: str) -> RefundState:
        for open_refund in self.store.refunds_of(customer_id, order_id):
            state = self.state(open_refund)
            if state and state.status in ("checking", "waiting_approval"):
                return state                            # one open refund per order: no duplicates
        refund_id = "R-" + secrets.token_hex(6)
        self.store.add_refund(refund_id, customer_id, order_id)
        self.store.audit(customer_id, "refund_requested", refund_id, order_id)
        result = self.app.invoke(RefundState(refund_id=refund_id, customer_id=customer_id, order_id=order_id,
                                             reason=reason[:300]).model_dump(), refund_id)
        if result.status == "interrupted":
            self.store.audit("system", "approval_needed", refund_id, f"Rs {result.state.amount}")
            return result.state.model_copy(update={"status": "waiting_approval"})
        self.store.audit("system", f"refund_{result.state.status}", refund_id, result.state.payment or result.state.policy)
        return result.state

    def state(self, refund_id: str) -> RefundState | None:
        latest = self.app.checkpointer.latest(refund_id)
        if latest is None:
            return None
        state = RefundState.model_validate_json(latest.state_json)
        return state.model_copy(update={"status": "waiting_approval"}) if latest.status == "interrupted" else state

    def waiting(self) -> list[dict]:
        return [{**c.interrupt, "since": c.created} for c in self.app.checkpointer.latest_by_status("interrupted")]

    def view(self, refund_id: str, staff_id: str) -> dict:
        latest = self.app.checkpointer.latest(refund_id)
        if latest is None:
            raise KeyError(refund_id)
        self.store.mark_viewed(refund_id, staff_id)
        self.store.audit(staff_id, "refund_viewed", refund_id, "")
        state = self.state(refund_id)
        return {**state.model_dump(), "question": latest.interrupt, "audit": self.store.audit_of(refund_id)}

    def decide(self, refund_id: str, staff_id: str, decision: dict) -> RefundState:
        answer = StaffDecision.model_validate({**decision, "reviewer": staff_id})     # 422 before the graph
        if not self.store.viewed(refund_id, staff_id):
            raise PermissionError("open the refund (GET) before deciding: you must see what you approve")
        latest = self.app.checkpointer.latest(refund_id)
        if latest is None or latest.status != "interrupted":
            raise ThreadStateError("this refund is not waiting for a decision")
        if answer.amount != latest.interrupt["amount"]:
            raise ValueError(f"the decision is for Rs {answer.amount}, the refund is Rs {latest.interrupt['amount']}")
        result = self.app.resume(refund_id, answer.model_dump())
        self.store.audit(staff_id, f"refund_{answer.decision}d", refund_id,
                         f"Rs {answer.amount}" + (f"; note: {answer.note}" if answer.note else ""))
        self.store.audit("system", f"refund_{result.state.status}", refund_id, result.state.payment)
        return result.state

    def recover(self) -> list[str]:
        """Runs a crash left unfinished (the last checkpoint says which node is next)."""
        done = []
        for unfinished in self.app.checkpointer.latest_by_status("running"):
            result = self.app.invoke(None, unfinished.thread_id)
            self.store.audit("system", "refund_recovered", unfinished.thread_id, result.state.payment or result.state.status)
            done.append(unfinished.thread_id)
        return done


def wait_and_recover(flow: RefundFlow, attempts: int = 12, every: float = 5.0) -> None:
    """At start: the MCP server may still be starting, so try a few times."""
    for _ in range(attempts):
        try:
            recovered = flow.recover()
            if recovered:
                log.info("recovered unfinished refunds", extra={"refunds": recovered})
            return
        except Exception as error:                          # noqa: BLE001 - logged, retried
            log.warning("recovery failed, will retry: %s", type(error).__name__)
            time.sleep(every)
