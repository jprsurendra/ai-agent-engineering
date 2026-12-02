"""
server.py: the ShopEasy MCP server, now with WRITE tools, roles and human confirmation.

Compared with example 11:

    example 11                          example 12
    ------------------------------      ----------------------------------------------
    stdio (child process, local only)   streamable-http (a real network service)
    anyone who can start it may use it  bearer token per caller -> role -> permissions
    read-only tools                     + cancel_order, request_return (WRITE)
    -                                   the SERVER asks the human to confirm every write

Every tool starts with require_permission(). Every WRITE tool also has a
confirmation step built with MCP ELICITATION:

    client calls cancel_order("ORD-100005")
        │
        ▼
    resolver ask_to_confirm_cancel():  permission? order exists? can it be cancelled?
        │  (all checks BEFORE asking, so we never ask "Cancel X?" when X cannot be cancelled)
        ▼
    Elicit("Cancel ORD-100005 (Steel water bottle)?")  ──► the CLIENT shows it to the human
        │                                                   human answers yes / no
        ▼
    tool body: only if the human accepted -> shop_data.cancel_order()

Why the server, and not the client, asks: the server owns the data, so it is the
one place that cannot be skipped. A client that cannot show a question to a human
(no elicitation support) cannot use the WRITE tools at all: it fails closed.

The resolver may run more than once for one call (the protocol can retry), so it
only CHECKS; it never changes anything.
"""
import logging
from collections.abc import Mapping
from typing import Annotated

from mcp.server.elicitation import AcceptedElicitation, ElicitationResult
from mcp.server.mcpserver import Context, MCPServer, Resolve
from mcp.server.mcpserver.exceptions import ToolError
from mcp.server.mcpserver.resolve import Elicit
from mcp.types import ToolAnnotations
from pydantic import BaseModel, Field

from . import shop_data
from .access import require_permission

audit_log = logging.getLogger("shopeasy.audit")

READ_ONLY = ToolAnnotations(read_only_hint=True, destructive_hint=False, idempotent_hint=True)
WRITE = ToolAnnotations(read_only_hint=False, destructive_hint=True, idempotent_hint=True)


class ConfirmAction(BaseModel):
    """The form the human fills in: one yes/no field."""

    confirm: bool = Field(description="true = go ahead, false = do not do it")


def run_safely(function, *arguments):
    """Business errors (ValueError, LookupError) -> ToolError with a clean message."""
    try:
        return function(*arguments)
    except (ValueError, LookupError) as error:
        raise ToolError(str(error)) from error


def human_said_yes(answer: ElicitationResult[ConfirmAction]) -> bool:
    return isinstance(answer, AcceptedElicitation) and answer.data.confirm is True


def create_server(tokens: Mapping[str, str]) -> MCPServer:
    """Build the server for a given {token: role} map (from access.load_tokens(), or test tokens)."""
    server = MCPServer(
        "shopeasy",
        instructions="ShopEasy customer service tools. WRITE tools ask the human to confirm first.",
        log_level="ERROR",
    )

    def allowed(ctx: Context, permission: str) -> str:
        return require_permission(ctx.headers, permission, tokens)

    # ------------------------------------------------ READ tools
    @server.tool(annotations=READ_ONLY)
    def get_order_status(order_id: str, ctx: Context) -> str:
        """Status and delivery date of ONE order. order_id looks like ORD-100001."""
        allowed(ctx, "orders:read")
        return run_safely(shop_data.order_status_text, order_id)

    @server.tool(annotations=READ_ONLY)
    def check_refund_eligibility(order_id: str, ctx: Context) -> str:
        """Whether ONE order can be returned/refunded now, and until which date."""
        allowed(ctx, "orders:read")
        return run_safely(shop_data.refund_eligibility_text, order_id)

    @server.tool(annotations=READ_ONLY)
    def sales_summary(days: int, ctx: Context) -> str:
        """Shop totals for the last N days (1-365): number of sales, units and revenue."""
        allowed(ctx, "sales:read")
        return run_safely(shop_data.sales_summary_text, days)

    @server.tool(annotations=READ_ONLY)
    def top_products(days: int, ctx: Context, limit: int = 3) -> str:
        """Best-selling products by units in the last N days (1-365). limit = how many (1-10)."""
        allowed(ctx, "sales:read")
        return run_safely(shop_data.top_products_text, days, limit)

    @server.tool(annotations=READ_ONLY)
    def search_policies(query: str, ctx: Context) -> str:
        """Search the shop's rules (returns, refunds, shipping, coins, warranty, GST invoices) with keywords."""
        allowed(ctx, "policies:read")
        return run_safely(shop_data.search_policies_text, query)

    # ------------------------------------------------ WRITE tool 1: cancel_order
    def ask_to_confirm_cancel(order_id: str, ctx: Context) -> Elicit[ConfirmAction]:
        allowed(ctx, "orders:write")
        clean_id, order = run_safely(shop_data.check_can_cancel, order_id)
        return Elicit(f"Cancel order {clean_id} ({order['product']})? This cannot be undone.", ConfirmAction)

    @server.tool(annotations=WRITE)
    def cancel_order(order_id: str, ctx: Context,
                     answer: Annotated[ElicitationResult[ConfirmAction], Resolve(ask_to_confirm_cancel)]) -> str:
        """WRITE: cancel ONE order that has not been shipped yet. The customer is asked to confirm first.
        Use only when the customer clearly asks to cancel."""
        role = allowed(ctx, "orders:write")
        if not human_said_yes(answer):
            audit_log.info("cancel_order %s NOT confirmed (role=%s)", order_id, role)
            return "Not done: the customer did not confirm the cancellation."
        result = run_safely(shop_data.cancel_order, order_id)
        audit_log.info("cancel_order %s DONE (role=%s): %s", order_id, role, result)
        return result

    # ------------------------------------------------ WRITE tool 2: request_return
    def ask_to_confirm_return(order_id: str, reason: str, ctx: Context) -> Elicit[ConfirmAction]:
        allowed(ctx, "orders:write")
        clean_id, order, clean_reason = run_safely(shop_data.check_can_return, order_id, reason)
        return Elicit(f"Create a return for {clean_id} ({order['product']}) with reason \"{clean_reason[:80]}\"?",
                      ConfirmAction)

    @server.tool(annotations=WRITE)
    def request_return(order_id: str, reason: str, ctx: Context,
                       answer: Annotated[ElicitationResult[ConfirmAction], Resolve(ask_to_confirm_return)]) -> str:
        """WRITE: create a return for ONE delivered order inside the return window. reason: 5-200 characters,
        in the customer's words. The customer is asked to confirm first. Use only when the customer asks to return."""
        role = allowed(ctx, "orders:write")
        if not human_said_yes(answer):
            audit_log.info("request_return %s NOT confirmed (role=%s)", order_id, role)
            return "Not done: the customer did not confirm the return."
        result = run_safely(shop_data.request_return, order_id, reason)
        audit_log.info("request_return %s DONE (role=%s): %s", order_id, role, result)
        return result

    return server
