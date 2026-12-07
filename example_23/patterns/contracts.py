"""
contracts.py: the messages the agents of example 23 send to each other.

Example 10 taught it: the CONTRACT between agents matters more than any prompt. In a
writer-reviewer team the two agents talk through exactly two messages:

    Writer ──Draft──► Critic ──Critique──► Writer (next round) ... until "approve" or a limit

A Draft is a reply PLUS the policy sections it is based on (so the critic, and code,
can check them). A Critique is a verdict PLUS a list of issues, each with a severity,
so the writer knows what MUST change and what is only a suggestion.

Part 2 adds the messages of the other two patterns:
    handoff   Handoff: "this is not mine, it belongs to <agent>, here is what I found out"
    debate    Argument (one side's points) and Verdict (the judge's decision, based on both sides)
"""
from dataclasses import dataclass, field
from datetime import date
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class OrderFacts(BaseModel):
    """What the shop's systems know about the order (comes from code, never from the LLM)."""

    model_config = ConfigDict(extra="forbid")

    order_id: str
    item: str
    category: str                                   # e.g. "footwear", "innerwear", "electronics"
    delivered_on: date | None = None
    payment: Literal["upi", "card", "cod", "coins_and_upi"] = "upi"

    def days_since_delivery(self, today: date) -> int | None:
        return None if self.delivered_on is None else (today - self.delivered_on).days


class CustomerRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    request_id: str
    message: str = Field(min_length=1, max_length=2000)
    order: OrderFacts | None = None


class Draft(BaseModel):
    """The writer's reply. `sources` are policy sections, e.g. "Returns and Refunds Policy > Return window"."""

    reply: str
    sources: list[str] = Field(default_factory=list)


class Issue(BaseModel):
    severity: Literal["blocker", "minor"]
    rule: str                                       # e.g. "unsupported_number", "policy_contradiction"
    message: str
    found_by: Literal["code", "llm"] = "code"


class Critique(BaseModel):
    verdict: Literal["approve", "revise"]
    issues: list[Issue] = Field(default_factory=list)

    @property
    def blockers(self) -> list[Issue]:
        return [issue for issue in self.issues if issue.severity == "blocker"]

    def feedback(self) -> str:
        """The issues as the writer will read them next round."""
        return "\n".join(f"- [{i.severity}] {i.message}" for i in self.issues) or "- (no issues)"


@dataclass
class Round:
    number: int
    draft: Draft
    critique: Critique
    critic_used_llm: bool


@dataclass
class TeamResult:
    """What a pattern returns. Every pattern in example 23 returns this, so they can be compared."""

    pattern: str
    request: CustomerRequest
    status: Literal["approved", "not_approved", "needs_human", "failed"]
    reply: str                                      # what the customer actually sees
    stop_reason: str
    llm_calls: int = 0
    rounds: list[Round] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


class Handoff(BaseModel):
    """An agent gives the conversation to another agent. `note` is what the next agent needs to know."""

    model_config = ConfigDict(extra="forbid")

    handoff_to: str = Field(min_length=1)
    note: str = Field(default="", max_length=400)


class Argument(BaseModel):
    """One side's case in a debate."""

    side: Literal["customer", "policy"]
    points: list[str] = Field(min_length=1, max_length=4)
    sources: list[str] = Field(default_factory=list)


class Verdict(BaseModel):
    """The judge's decision. `recommend_exception` is never applied by the agents: a person decides."""

    decision: Literal["follow_policy", "recommend_exception"]
    reason: str = Field(min_length=5, max_length=400)
    based_on: list[Literal["customer", "policy"]] = Field(min_length=1)
    reply: str = ""
    sources: list[str] = Field(default_factory=list)
