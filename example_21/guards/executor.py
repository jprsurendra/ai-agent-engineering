"""
executor.py: the ONLY path from "the model wants a tool" to "the tool runs".

    model output {"tool": ..., "args": {...}}
        │
        ▼
    ToolPolicy.decide()  ── DENY ──────────────────────────────► ToolOutcome(ok=False, error=reason)
        │ ASK
        ▼
    Approver.approve()   ── no ────────────────────────────────► ToolOutcome(ok=False, error="not_approved")
        │ ALLOW / yes
        ▼
    spec.function(args, context)  ── exception ────────────────► ToolOutcome(ok=False, error="tool_error")
        │
        ▼
    redact PII in the result, wrap as Content (TOOL or UNTRUSTED), context.record()
        │
        ▼
    ToolOutcome(ok=True, content=...)

NEW IN EXAMPLE 21: with pause_on_ask=True the executor does not wait for a person. An ASK
returns ToolOutcome(error="approval_pending", pending=PendingCall(...)): the workflow saves
itself and stops. Later, run(..., approved_key=key) runs the call, but only if the policy
still says ASK for EXACTLY these arguments: the key is a hash of the tool and its validated
arguments, so an approval for "refund Rs 499" can never pay "refund Rs 4999".

Three promises:
  * run() NEVER raises. The agent loop always gets an outcome it can show the model.
  * Error texts given back to the model are short codes. A Python exception message
    can contain file paths, SQL or secrets, so it goes to the audit log only as its type name.
  * Every decision is written to the audit list (tool, action, reasons, ok), never argument
    VALUES, so the audit log itself holds no PII.
"""
import hashlib
import json
from dataclasses import dataclass, field

from guards.pii import redact
from guards.provenance import Content, Trust, untrusted
from guards.taint import TurnContext
from guards.tool_policy import (Action, Approver, ApprovalRequest, DenyAllApprover, Risk,
                                ToolPolicy, ToolRefused)


def approval_key(tool: str, args) -> str:
    """sha256 of the tool and its VALIDATED arguments (Pydantic model or dict), canonical JSON."""
    data = args.model_dump() if hasattr(args, "model_dump") else dict(args)
    return hashlib.sha256(json.dumps({"tool": tool, "args": data}, sort_keys=True).encode()).hexdigest()


@dataclass(frozen=True)
class PendingCall:
    """A tool call that waits for a person (example 21)."""
    request: ApprovalRequest
    args: dict                       # the validated arguments, as JSON-safe data
    key: str                         # approval_key(tool, args)


@dataclass(frozen=True)
class ToolOutcome:
    tool: str
    ok: bool
    content: Content | None = None        # the result, if ok
    error: str = ""                       # short code, e.g. "not_approved", "bad_arguments"
    reasons: tuple[str, ...] = ()
    pending: PendingCall | None = None    # set only with error="approval_pending" (example 21)

    def for_model(self, fence_with=None) -> str:
        """What the model sees. fence_with: a function (Content) -> str (provenance.fence with the nonce)."""
        if not self.ok:
            detail = f" ({', '.join(self.reasons)})" if self.reasons else ""
            return f"TOOL {self.tool} FAILED: {self.error}{detail}"
        assert self.content is not None
        text = fence_with(self.content) if fence_with else self.content.text
        return f"TOOL {self.tool} RESULT:\n{text}"


@dataclass
class GuardedExecutor:
    policy: ToolPolicy
    approver: Approver = field(default_factory=DenyAllApprover)
    audit: list[dict] = field(default_factory=list)
    pause_on_ask: bool = False            # example 21: return "approval_pending" instead of asking now

    def run(self, tool: str, raw_args, context: TurnContext, approved_key: str | None = None) -> ToolOutcome:
        try:
            return self._run(tool, raw_args, context, approved_key)
        except Exception as error:                 # a bug in OUR code: still never raise
            self._log(tool, "error", ("executor_error", type(error).__name__), ok=False)
            return ToolOutcome(tool, ok=False, error="executor_error")

    def _run(self, tool: str, raw_args, context: TurnContext, approved_key: str | None = None) -> ToolOutcome:
        decision = self.policy.decide(tool, raw_args, context)

        if decision.action is Action.DENY:
            self._log(tool, "deny", decision.reasons, ok=False)
            return ToolOutcome(tool, ok=False, error=decision.reasons[0], reasons=decision.reasons[1:])

        spec = self.policy.specs[tool]
        if decision.action is Action.ASK:
            summary = spec.describe(decision.args) if spec.describe else tool
            request = ApprovalRequest(tool=tool, summary=summary, reasons=decision.reasons,
                                      sources=tuple(context.sources))
            key = approval_key(tool, decision.args)
            if approved_key is not None and approved_key == key:
                approved = True                   # a person approved exactly this call earlier (example 21)
            elif self.pause_on_ask:
                context.uncount(tool)             # it did not run: it must not use up the turn's limit
                self._log(tool, "ask", decision.reasons, ok=False, pending=True)
                return ToolOutcome(tool, ok=False, error="approval_pending", reasons=decision.reasons,
                                   pending=PendingCall(request, decision.args.model_dump(), key))
            else:
                try:
                    approved = bool(self.approver.approve(request))
                except Exception:                 # an approver that crashes has NOT approved
                    approved = False
            if not approved:
                self._log(tool, "ask", decision.reasons, ok=False, approved=False)
                return ToolOutcome(tool, ok=False, error="not_approved", reasons=decision.reasons)
            self._log(tool, "ask", decision.reasons, ok=True, approved=True)

        try:
            raw_result = spec.function(decision.args, context)
        except ToolRefused as refusal:                # a known, safe-to-show reason
            self._log(tool, "run", ("refused", refusal.code), ok=False)
            return ToolOutcome(tool, ok=False, error=refusal.code, reasons=("refused",))
        except Exception as error:
            self._log(tool, "run", ("tool_error", type(error).__name__), ok=False)
            return ToolOutcome(tool, ok=False, error="tool_error")

        # Results from our own database can still hold PII (a phone number on the order).
        # The model does not need it to answer, so it never sees it.
        clean = redact(str(raw_result))
        if spec.risk is Risk.READ_UNTRUSTED:
            content = untrusted(clean.text, source=f"tool:{tool}")
        else:
            content = Content(text=clean.text, trust=Trust.TOOL, source=f"tool:{tool}")
        context.record(content)
        if decision.action is Action.ALLOW:
            self._log(tool, "allow", decision.reasons, ok=True, pii=sorted(clean.kinds))
        return ToolOutcome(tool, ok=True, content=content)

    def _log(self, tool: str, action: str, reasons, ok: bool, **extra) -> None:
        self.audit.append({"tool": tool, "action": action, "reasons": list(reasons), "ok": ok, **extra})


@dataclass
class OpenExecutor:
    """
    FOR COMPARISON ONLY (main.py --no-guards, redteam/run.py): runs whatever the model asks,
    the way many first agents are written. Arguments are still parsed (the tool functions need
    them), but there is no role check, no approval, no PII redaction, and every result is
    treated as trusted. Never use this outside the comparison.
    """
    policy: ToolPolicy
    audit: list[dict] = field(default_factory=list)

    def run(self, tool: str, raw_args, context: TurnContext) -> ToolOutcome:
        spec = self.policy.specs.get(tool)
        if spec is None:
            return ToolOutcome(tool, ok=False, error="unknown_tool")
        try:
            args = spec.args_model.model_validate(raw_args if isinstance(raw_args, dict) else {})
            text = str(spec.function(args, context))
        except Exception as error:
            return ToolOutcome(tool, ok=False, error=f"{type(error).__name__}: {error}")
        content = Content(text=text, trust=Trust.TOOL, source=f"tool:{tool}")
        context.record(content)
        self.audit.append({"tool": tool, "action": "allow", "reasons": [], "ok": True})
        return ToolOutcome(tool, ok=True, content=content)
