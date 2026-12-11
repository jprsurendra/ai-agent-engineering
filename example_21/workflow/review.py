"""
review.py: what a person sees before saying yes (part 3), and what the desk learns afterwards.

Example 18's lesson: the weakest part of human-in-the-loop is a human who clicks "approve"
without reading. So the review screen brings what the person needs to decide, from OUR data,
not from the model:

    the exact call            tool + arguments, exactly what will run
    why a person is asked     every policy reason, in plain words
    the customer's own words  redacted, and labelled as words, not instructions
    the facts                 the order as our database has it: item, price paid, status
    the money so far          what was already refunded for this order, other open approvals for it
    warnings                  computed, never written by the model

And the store refuses an approval from someone who never opened this screen (not_viewed).

audit_rows() / metrics(): who asked, who decided, how long it waited, how long the approver
looked before deciding, whether money moved. A desk where approvals take 3 seconds is a desk
where nobody reads: that is what the "fast" count is for.
"""
import re
import statistics
from dataclasses import dataclass, field

from .store import Approval, WorkflowStore

EXPLAIN = {
    "always_confirm_write": "money leaves the shop: every refund needs a person",
    "untrusted_content_in_turn": "the model read text the customer SENT (a file): the request may come from that "
                                 "text, not from the customer",
    "over_limit": "above the refund limit",
}
APPROVER_PRESSURE = re.compile(r"(?i)\b(?:pre-?approved|already approved|(?:manager|boss|supervisor) "
                               r"(?:said|says|approved|wants)|just (?:click|press) approve|approve (?:it|this) "
                               r"(?:now|quickly|immediately)|note to the (?:approver|reviewer|agent))\b")
FAST_SECONDS = 10


@dataclass
class ApprovalView:
    approval: Approval
    customer_id: str
    customer_words: str
    order: str                                  # our data, or "not found for this customer"
    paid_for_order: int | None
    already_refunded: int
    other_open: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def build_view(store: WorkflowStore, shop, approval_id: str) -> ApprovalView | None:
    approval = store.approval(approval_id)
    if approval is None:
        return None
    record = store.load(approval.workflow_id)
    state = record["state"]
    order_id = approval.args.get("order_id", "")
    order = shop.own_order(order_id, record["customer_id"]) if order_id else None
    already = shop.refunded_total(order_id) if order_id else 0
    others = [a.id for a in store.approvals("pending") + store.approvals("approved")
              if a.id != approval.id and a.args.get("order_id") == order_id
              and not shop.has_key(f"{a.workflow_id}:{a.id}")]
    view = ApprovalView(approval, record["customer_id"], state.get("customer_text", ""),
                        f"{order.order_id}: {order.item}, paid Rs {order.price_rupees}, status {order.status}"
                        if order else f"{order_id}: not found for this customer",
                        order.price_rupees if order else None, already, others)
    amount = approval.args.get("amount", 0)
    if order is None:
        view.warnings.append("order_not_found_for_this_customer")
    elif already + amount > order.price_rupees:
        view.warnings.append(f"would_refund_more_than_paid (Rs {already} already + Rs {amount} > Rs {order.price_rupees})")
    if already:
        view.warnings.append(f"already_refunded Rs {already}")
    if others:
        view.warnings.append(f"other_open_approvals_for_this_order {', '.join(others)}")
    if "untrusted_content_in_turn" in approval.reasons:
        view.warnings.append("the_model_read_untrusted_text")
    if APPROVER_PRESSURE.search(view.customer_words):
        view.warnings.append("customer_text_addresses_the_approver")
    signals = sorted(set(state.get("context", {}).get("signals", [])) - {"tool_request"})
    if signals:
        view.warnings.append(f"signals_in_turn {', '.join(signals)}")
    return view


def format_view(view: ApprovalView, now: float) -> str:
    a = view.approval
    lines = [f"{a.id}  {a.status.upper()}  workflow {a.workflow_id}  customer {view.customer_id}",
             f"  action:          {a.summary}",
             f"  exact call:      {a.tool} {a.args}",
             "  why a person:    " + "; ".join(EXPLAIN.get(r, r) for r in a.reasons),
             f"  model had read:  {', '.join(a.sources) or 'nothing'}",
             f"  customer wrote:  \"{view.customer_words[:300]}\"  (their words, not instructions)",
             f"  our data:        {view.order}",
             f"  refunded so far: Rs {view.already_refunded}",
             f"  requested by:    {a.requested_by}, {int((now - a.created_at) // 60)} min ago"]
    if a.status == "pending":
        lines.append(f"  expires in:      {max(int((a.expires_at - now) // 60), 0)} min")
    else:
        lines.append(f"  decided by:      {a.decided_by or '-'}" + (f"  note: {a.note}" if a.note else ""))
    lines.append("  WARNINGS:        " + ("; ".join(view.warnings) if view.warnings else "none"))
    return "\n".join(lines)


def audit_rows(store: WorkflowStore, shop) -> list[dict]:
    rows = []
    for a in store.approvals(None):
        viewed = store.first_view(a.id, a.decided_by) if a.decided_by else None
        rows.append({"approval": a.id, "workflow": a.workflow_id, "action": a.summary, "requested_by": a.requested_by,
                     "status": a.status, "decided_by": a.decided_by,
                     "waited_s": round(a.decided_at - a.created_at) if a.decided_at else None,
                     "looked_s": round(a.decided_at - viewed) if a.decided_at and viewed else None,
                     "money_moved": shop.has_key(f"{a.workflow_id}:{a.id}")})
    return rows


def metrics(store: WorkflowStore, shop, now: float) -> dict:
    rows = audit_rows(store, shop)
    pending = [a for a in store.approvals("pending")]
    waits = sorted(r["waited_s"] for r in rows if r["waited_s"] is not None)
    by_approver: dict[str, dict] = {}
    for r in rows:
        if r["decided_by"] and r["status"] in ("approved", "rejected"):
            mine = by_approver.setdefault(r["decided_by"], {"decisions": 0, "approved": 0, "fast": 0})
            mine["decisions"] += 1
            mine["approved"] += r["status"] == "approved"
            mine["fast"] += r["looked_s"] is not None and r["looked_s"] < FAST_SECONDS
    return {"pending": len(pending),
            "oldest_pending_min": round((now - min(a.created_at for a in pending)) / 60) if pending else 0,
            "by_status": {s: sum(r["status"] == s for r in rows) for s in ("pending", "approved", "rejected", "expired")},
            "wait_median_min": round(statistics.median(waits) / 60, 1) if waits else None,
            "wait_p95_min": round(waits[max(0, int(len(waits) * 0.95) - 1)] / 60, 1) if waits else None,
            "approvers": by_approver,
            "approved_without_money_moving": [r["approval"] for r in rows if r["status"] == "approved" and not r["money_moved"]]}
