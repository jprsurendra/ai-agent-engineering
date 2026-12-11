"""
state.py: everything the support graph knows about one ticket, as ONE Pydantic model.

Every node reads this and returns only the fields it changes. Two fields have REDUCERS
(see REDUCERS): their updates are ADDED to the old value instead of replacing it, so nodes
can each contribute facts and trail notes without reading or copying the old list.

`today` is part of the input, not read from the clock inside a node. A ticket paused for an
approval and resumed three days later is still judged on the day it was opened, and a replay
of an old thread gives the same result. (Time is input; the node is a pure function of state.)
"""
import operator
from datetime import date
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

ORDER_ID_PATTERN = r"^ORD-\d{6}$"
Intent = Literal["order_status", "refund", "policy", "other"]


class RefundPlan(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    order_id: str = Field(pattern=ORDER_ID_PATTERN)
    amount: int = Field(ge=0)
    eligible: bool
    reason: str
    needs_approval: bool = False


class ApprovalDecision(BaseModel):
    """What the person answers to the approval interrupt. The amount must be the one they saw."""
    model_config = ConfigDict(extra="forbid")
    decision: Literal["approve", "reject"]
    reviewer: str = Field(min_length=2, max_length=60)
    amount: int = Field(gt=0)


class SupportState(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # input
    ticket_id: str = Field(min_length=1, max_length=80)
    customer_id: str = Field(pattern=r"^C\d{4}$")
    message: str = Field(min_length=1, max_length=2000)
    today: date

    # filled by the nodes
    intent: Intent | None = None
    order_id: str | None = Field(default=None, pattern=ORDER_ID_PATTERN)
    order_found: bool = False
    refund: RefundPlan | None = None
    decision: Literal["approved", "rejected"] | None = None
    reviewer: str | None = None
    refund_paid: bool = False
    facts: list[str] = Field(default_factory=list)       # reducer: added
    reply: str = ""
    problems: list[str] = Field(default_factory=list)    # replaced by every validate
    attempts: int = Field(default=0, ge=0)
    handed_off: bool = False
    trail: list[str] = Field(default_factory=list)       # reducer: added


REDUCERS = {"facts": operator.add, "trail": operator.add}
