"""
nodes.py: the nodes and routers of the ShopEasy support graph.

Only two nodes call the LLM (triage, answer). Every decision that costs money or must be
right is code: who owns the order, whether a refund is allowed, how much, who approves.

    triage        LLM sorts the message; code checks it; rules if the LLM fails
    lookup_order  the customer's OWN order only
    refund_check  code applies the return policy and computes the amount
    approval      interrupt(): a person approves refunds above the limit
    issue_refund  pays, with an idempotency key; checks again right before paying
    policy_search policy sections for a general question
    handoff       "other" goes to a person; no LLM reply
    answer        LLM writes the reply from the facts
    validate      code checks the reply (support/checks.py)
    safe_reply    after two bad replies: a plain reply built from the facts
"""
import logging
import os
import re
from collections.abc import Callable
from typing import Any, Protocol

from openai import OpenAIError
from pydantic import BaseModel, ValidationError, field_validator

from graphkit import interrupt
from llm.llm_json import json_object, strip_think
from shop.policies import PolicySearch
from shop.store import NOT_RETURNABLE, Shop

from .checks import reply_problems
from .prompts import ANSWER_SYSTEM, TRIAGE_SYSTEM, answer_message
from .state import ApprovalDecision, Intent, RefundPlan, SupportState

log = logging.getLogger("support")

RETURN_WINDOW_DAYS = 10
MAX_ANSWER_ATTEMPTS = 2
ORDER = re.compile(r"ORD-\d{6}")
REFUND_WORDS = re.compile(r"(?i)\b(refund|return|money back|paisa wapas|paise wapas|wapas|vapas)\b")
MODEL_ERRORS = (ConnectionError, TimeoutError, OSError, OpenAIError)   # a model that is down or slow
STATUS_WORDS = re.compile(r"(?i)\b(where|status|track|kab|kahan|deliver\w*|arrive|shipped)\b")


class ChatModel(Protocol):
    def send_prompt(self, system_prompt: str, user_message: str, temperature: float = 0.0) -> str: ...


class TriageReply(BaseModel):
    intent: Intent
    order_id: str | None = None

    @field_validator("order_id", mode="before")
    @classmethod
    def empty_is_none(cls, value):
        return None if value in ("", "null", "None") else value


def crash_point(name: str) -> None:
    """Tests kill the process here (EXAMPLE20_CRASH_AT=name) to prove crash recovery."""
    if os.environ.get("EXAMPLE20_CRASH_AT") == name:
        os._exit(137)


def refund_key(state: SupportState) -> str:
    """One refund per ticket: the idempotency key of the payment."""
    return f"{state.ticket_id}:refund"


def make_nodes(model: ChatModel, shop: Shop, policies: PolicySearch, refund_limit: int = 1000,
               ask_person: Callable[[Any], Any] = interrupt) -> dict[str, Callable]:
    """The node functions. ask_person is the engine's interrupt(): graphkit's (part 1) or
    LangGraph's (part 2). It is the ONLY engine-specific thing the nodes use."""

    def rule_triage(message: str) -> tuple[str, str | None]:
        order = ORDER.search(message)
        order_id = order.group(0) if order else None
        if REFUND_WORDS.search(message):
            return "refund", order_id
        if order_id or STATUS_WORDS.search(message):
            return "order_status", order_id
        return ("policy" if policies.search(message) else "other"), None

    def triage(state: SupportState) -> dict:
        try:
            raw = json_object(model.send_prompt(TRIAGE_SYSTEM, state.message))
            reply = TriageReply.model_validate(raw if raw is not None else {})
        except (ValidationError, *MODEL_ERRORS) as error:
            intent, order_id = rule_triage(state.message)
            log.warning("triage fell back to rules: %s", type(error).__name__)
            return {"intent": intent, "order_id": order_id, "trail": [f"triage: rules ({type(error).__name__})"]}
        order_id, note = reply.order_id, "llm"
        if order_id is not None and order_id not in state.message:          # an id the customer never wrote
            order_id, note = None, "llm, invented order id dropped"
        if order_id is None and reply.intent in ("order_status", "refund"):
            found = ORDER.search(state.message)                              # the model missed a real one
            order_id = found.group(0) if found else None
        return {"intent": reply.intent, "order_id": order_id, "trail": [f"triage: {note} -> {reply.intent}"]}

    def lookup_order(state: SupportState) -> dict:
        if state.order_id is None:                       # a general question: policy text helps the answer
            policy = [f"[{t}] {x}" for t, x in policies.search(state.message)]
            return {"facts": ["We need the order number (it starts with ORD- and has six digits) "
                              "to look at a specific order."] + policy,
                    "trail": [f"lookup_order: no order id, {len(policy)} policy sections"]}
        order = shop.own_order(state.order_id, state.customer_id)
        if order is None:
            return {"facts": [f"{state.order_id}: not found for this customer."], "trail": ["lookup_order: not found"]}
        return {"order_found": True, "facts": [order.describe() + "."], "trail": ["lookup_order: found"]}

    def refund_check(state: SupportState) -> dict:
        order = shop.own_order(state.order_id, state.customer_id)
        own = shop.paid_for_key(refund_key(state))
        if own is not None:          # THIS ticket already paid (the run is being repeated after a crash)
            plan = RefundPlan(order_id=order.order_id, amount=own, eligible=True,
                              reason="already paid for this ticket")
            return {"refund": plan, "trail": [f"refund_check: this ticket already paid Rs {own}"]}
        days = (state.today - order.delivered_on).days if order.delivered_on else None
        remaining = order.price_rupees - shop.refunded_total(order.order_id)
        if order.status != "delivered":
            reason, sections = f"the order is {order.status}, not delivered yet", "cancelling an order"
        elif any(word in order.item for word in NOT_RETURNABLE):
            reason, sections = f"{order.item} cannot be returned", "items that cannot be returned"
        elif days > RETURN_WINDOW_DAYS:
            reason, sections = (f"delivered {days} days ago, outside the {RETURN_WINDOW_DAYS}-day return window",
                                "return window")
        elif remaining <= 0:
            reason, sections = "this order is already fully refunded", "refund timeline"
        else:
            plan = RefundPlan(order_id=order.order_id, amount=remaining, eligible=True,
                              reason=f"delivered {days} days ago, within the {RETURN_WINDOW_DAYS}-day return window",
                              needs_approval=remaining > refund_limit)
            policy = [f"[{t}] {x}" for t, x in policies.search("refund timeline quality check", top=1)]
            return {"refund": plan, "facts": [f"A refund of Rs {plan.amount} for {order.order_id} is allowed: "
                                              f"{plan.reason}."] + policy,
                    "trail": [f"refund_check: eligible Rs {plan.amount}"
                              + (" (needs approval)" if plan.needs_approval else "")]}
        plan = RefundPlan(order_id=order.order_id, amount=0, eligible=False, reason=reason)
        policy = [f"[{t}] {x}" for t, x in policies.search(sections, top=1)]
        return {"refund": plan, "facts": [f"No refund for {order.order_id}: {reason}."] + policy,
                "trail": [f"refund_check: not eligible ({reason})"]}

    def approval(state: SupportState) -> dict:
        plan = state.refund
        # Everything ABOVE interrupt() runs again on resume: keep it free of side effects.
        answer = ask_person({"kind": "refund_approval", "ticket_id": state.ticket_id,
                            "customer_id": state.customer_id, "order_id": plan.order_id,
                            "amount": plan.amount, "reason": plan.reason})
        decision = ApprovalDecision.model_validate(answer)          # bad answer: the thread stays paused
        if decision.amount != plan.amount:
            raise ValueError(f"approval is for Rs {decision.amount}, but the refund is Rs {plan.amount}")
        verdict = "approved" if decision.decision == "approve" else "rejected"
        fact = ("A ShopEasy colleague approved the refund." if verdict == "approved"
                else "A ShopEasy colleague reviewed the request and did not approve the refund.")
        return {"decision": verdict, "reviewer": decision.reviewer, "facts": [fact],
                "trail": [f"approval: {verdict} by {decision.reviewer}"]}

    def issue_refund(state: SupportState) -> dict:
        plan, key = state.refund, refund_key(state)
        if shop.has_key(key):                                   # this node ran before (crash, retry)
            return {"refund_paid": True, "facts": [f"The refund of Rs {plan.amount} for {plan.order_id} has been started."],
                    "trail": ["issue_refund: already paid (same key), not paid twice"]}
        remaining = shop.own_order(plan.order_id, state.customer_id).price_rupees - shop.refunded_total(plan.order_id)
        if plan.amount > remaining:                             # something changed while we waited
            return {"facts": [f"The refund for {plan.order_id} could not be started; a colleague will check it."],
                    "trail": [f"issue_refund: refused, only Rs {remaining} left"]}
        shop.pay_refund(plan.order_id, plan.amount, key=key)
        crash_point("after_payment")
        return {"refund_paid": True, "facts": [f"The refund of Rs {plan.amount} for {plan.order_id} has been started."],
                "trail": ["issue_refund: paid"]}

    def policy_search(state: SupportState) -> dict:
        found = policies.search(state.message)
        facts = [f"[{title}] {text}" for title, text in found] or ["No ShopEasy policy section matches the question."]
        return {"facts": facts, "trail": [f"policy_search: {len(found)} sections"]}

    def handoff(state: SupportState) -> dict:
        return {"handed_off": True, "trail": ["handoff: to a person"],
                "reply": "Thank you for writing to ShopEasy. A member of our support team will read "
                         "your message and reply to you by email."}

    def answer(state: SupportState) -> dict:
        try:
            reply = strip_think(model.send_prompt(ANSWER_SYSTEM, answer_message(state.message, state.facts,
                                                                              state.problems), temperature=0.2))
        except MODEL_ERRORS as error:
            reply = ""
            log.warning("answer model failed: %s", type(error).__name__)
        return {"reply": reply, "attempts": state.attempts + 1, "trail": [f"answer: attempt {state.attempts + 1}"]}

    def validate(state: SupportState) -> dict:
        problems = reply_problems(state.reply, state.facts, state.message, state.order_id, state.refund_paid)
        return {"problems": problems, "trail": ["validate: ok" if not problems else "validate: " + "; ".join(problems)]}

    def safe_reply(state: SupportState) -> dict:
        lines = [fact for fact in state.facts if not fact.startswith("[")]       # policy text stays out
        text = "Thank you for contacting ShopEasy. " + " ".join(lines)
        return {"reply": text + " Please reply to this message if you need more help.",
                "trail": ["safe_reply: template after two rejected replies"]}

    return {"triage": triage, "lookup_order": lookup_order, "refund_check": refund_check, "approval": approval,
            "issue_refund": issue_refund, "policy_search": policy_search, "handoff": handoff,
            "answer": answer, "validate": validate, "safe_reply": safe_reply}


# ---- routers: read the state, return a label --------------------------------------------
def after_triage(state: SupportState) -> str:
    return state.intent


def after_lookup(state: SupportState) -> str:
    return "check_refund" if state.intent == "refund" and state.order_found else "answer"


def after_refund_check(state: SupportState) -> str:
    if not state.refund.eligible:
        return "not_eligible"
    return "needs_approval" if state.refund.needs_approval else "pay"


def after_approval(state: SupportState) -> str:
    return state.decision


def after_validate(state: SupportState) -> str:
    if not state.problems:
        return "ok"
    return "retry" if state.attempts < MAX_ANSWER_ATTEMPTS else "give_up"
