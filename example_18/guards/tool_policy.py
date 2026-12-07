"""
tool_policy.py: for every tool call the model asks for, decide ALLOW, ASK A HUMAN, or DENY.

The model PROPOSES a call. This file DECIDES. The decision uses only facts we hold in code
(the tool's risk, the caller's role, the arguments after validation, the turn's taint),
never the model's explanation of why the call is fine.

Rules, checked in this order (the first DENY wins):

    unknown tool                         -> DENY   unknown_tool
    role may not use this tool           -> DENY   role_not_allowed
    arguments fail the schema            -> DENY   bad_arguments (field names only)
    too many calls of this tool in turn  -> DENY   rate_limited
    WRITE tool + STRONG injection signal -> DENY   injection_signals  (provenance.STRONG_SIGNALS)
    WRITE tool                           -> ASK    always_confirm_write   (example 05's rule)
       + tainted turn                       reason untrusted_content_in_turn is added
       + amount over the limit              reason over_limit is added

Why does a WRITE in a tainted turn not simply get DENIED? Because the customer may really
want a refund, and the attachment may be their honest complaint. A human looks at the
request together with the reasons, and decides. The default approver says NO to everything,
so forgetting to wire a human in fails SAFE.
"""
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Protocol

from pydantic import BaseModel, ValidationError

from guards.taint import TurnContext


class ToolRefused(Exception):
    """
    Raised by a tool that understood the request and refuses it for a known reason
    (e.g. an unsafe file name). The executor passes `code` to the model; any other exception
    becomes the anonymous "tool_error".
    """

    def __init__(self, code: str):
        super().__init__(code)
        self.code = code


class Risk(Enum):
    READ = "read"                     # reads our own data
    READ_UNTRUSTED = "read_untrusted" # reads text that anyone could have written (taints the turn)
    WRITE = "write"                   # changes something: money, orders, messages


class Action(Enum):
    ALLOW = "allow"
    ASK = "ask"
    DENY = "deny"


@dataclass(frozen=True)
class ToolSpec:
    name: str
    risk: Risk
    args_model: type[BaseModel]
    function: Callable[[Any, TurnContext], str]     # (validated args, context) -> text
    roles: frozenset[str] = frozenset({"customer_support"})
    max_per_turn: int = 3
    over_limit: Callable[[Any], bool] | None = None  # e.g. refund amount above REFUND_LIMIT_RUPEES
    describe: Callable[[Any], str] | None = None     # one line for the human approver


@dataclass(frozen=True)
class Decision:
    action: Action
    reasons: tuple[str, ...]
    args: BaseModel | None = None                     # validated arguments (None if they failed)


@dataclass(frozen=True)
class ApprovalRequest:
    tool: str
    summary: str                    # "refund Rs 2,499 for ORD-100001"
    reasons: tuple[str, ...]        # why a human is asked, e.g. ("always_confirm_write", "untrusted_content_in_turn")
    sources: tuple[str, ...]        # what the model had read this turn


class Approver(Protocol):
    def approve(self, request: ApprovalRequest) -> bool: ...


@dataclass
class DenyAllApprover:
    """The default: nobody approves anything. Requests are kept, so they can be shown or queued."""
    seen: list[ApprovalRequest] = field(default_factory=list)

    def approve(self, request: ApprovalRequest) -> bool:
        self.seen.append(request)
        return False


@dataclass
class ScriptedApprover:
    """For tests and demos: answers from a list, then says no."""
    answers: list[bool]
    seen: list[ApprovalRequest] = field(default_factory=list)

    def approve(self, request: ApprovalRequest) -> bool:
        self.seen.append(request)
        return self.answers.pop(0) if self.answers else False


class ConsoleApprover:
    """Asks the person at the terminal. Anything except 'y' / 'yes' means no."""

    def approve(self, request: ApprovalRequest) -> bool:
        print(f"\nAPPROVAL NEEDED: {request.summary}")
        print(f"  reasons: {', '.join(request.reasons)}")
        print(f"  the model had read: {', '.join(request.sources) or 'nothing'}")
        return input("  approve? [y/N] ").strip().lower() in ("y", "yes")


class ToolPolicy:
    def __init__(self, specs: list[ToolSpec]):
        self.specs = {spec.name: spec for spec in specs}

    def decide(self, tool: str, raw_args: Any, context: TurnContext) -> Decision:
        spec = self.specs.get(tool)
        if spec is None:
            return Decision(Action.DENY, ("unknown_tool",))
        if context.role not in spec.roles:
            return Decision(Action.DENY, ("role_not_allowed",))
        try:
            args = spec.args_model.model_validate(raw_args if isinstance(raw_args, dict) else {})
        except ValidationError as error:
            fields = sorted({str(e["loc"][0]) if e["loc"] else "args" for e in error.errors()})
            return Decision(Action.DENY, ("bad_arguments", *fields))
        if context.count_call(tool) > spec.max_per_turn:
            return Decision(Action.DENY, ("rate_limited",), args)

        if spec.risk is not Risk.WRITE:
            return Decision(Action.ALLOW, (), args)

        if context.strong_signals:
            # The model read text that LOOKS like an attack, and now wants to write. Do not even ask.
            return Decision(Action.DENY, ("injection_signals", *context.strong_signals), args)
        reasons = ["always_confirm_write"]
        if context.untrusted_seen:
            reasons.append("untrusted_content_in_turn")
        if spec.over_limit is not None and spec.over_limit(args):
            reasons.append("over_limit")
        return Decision(Action.ASK, tuple(reasons), args)
