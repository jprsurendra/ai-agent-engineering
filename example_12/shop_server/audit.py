"""
audit.py: one JSON line for EVERY tool call, written in ONE place that no tool can forget.

    {"event": "tool_call", "client_id": "support_bot", "tool": "cancel_order",
     "argument_names": ["order_id"], "outcome": "ok", "ms": 412.7}

It is an MCP SERVER MIDDLEWARE (MCP Python SDK 2.x): it wraps every message the server receives.
We only look at "tools/call". Before this update the audit lines were written inside the two
WRITE tools, so a new tool without that line would have been invisible.

What is logged, and what never is:
    logged   who (client_id), which tool, the argument NAMES, outcome, duration
    never    argument VALUES (a reason text may contain a phone number), the token, its hash

Outcomes:
    ok               the tool returned normally
    tool_error       the tool reported an error (permission denied, order not found, ...)
    <ErrorType>      the call failed before or outside the tool (bad params, crash)

The WRITE tools still write their own business line ("cancel_order ORD-100005 DONE"): that
answers "what changed?". This middleware answers "who called what, and how did it go?".
"""
import json
import logging
import time
from typing import Any

from .access import TokenTable

audit_log = logging.getLogger("shopeasy.audit")


def _headers_of(ctx: Any) -> dict[str, str]:
    request = getattr(ctx, "request", None)
    headers = getattr(request, "headers", None)
    return {k.lower(): v for k, v in headers.items()} if headers is not None else {}


def _is_error(result: Any) -> bool:
    if isinstance(result, dict):
        return bool(result.get("isError") or result.get("is_error"))
    return bool(getattr(result, "is_error", False))


class AuditMiddleware:
    """ServerMiddleware: (ctx, call_next) -> result."""

    def __init__(self, table: TokenTable, logger: logging.Logger = audit_log):
        self.table = table
        self.log = logger

    async def __call__(self, ctx: Any, call_next):
        if ctx.method != "tools/call":
            return await call_next(ctx)

        identity = self.table.identify_header(_headers_of(ctx).get("authorization"))
        params = ctx.params or {}
        arguments = params.get("arguments") or {}
        started = time.perf_counter()
        outcome = "ok"
        try:
            result = await call_next(ctx)
            if _is_error(result):
                outcome = "tool_error"
            return result
        except Exception as error:                 # recorded, then re-raised unchanged
            outcome = type(error).__name__
            raise
        finally:
            self.log.info(json.dumps({
                "event": "tool_call",
                "client_id": identity.client_id if identity else None,
                "tool": str(params.get("name", "?"))[:64],
                "argument_names": sorted(str(k)[:64] for k in arguments) if isinstance(arguments, dict) else [],
                "outcome": outcome,
                "ms": round((time.perf_counter() - started) * 1000, 1),
            }))
