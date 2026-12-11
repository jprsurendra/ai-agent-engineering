"""
app.py: the ShopEasy MCP server of the platform (example 25's server, with customer-scoped tools).

    tools           get_order_status, list_my_orders (the customer's OWN orders only, from the
                    X-Customer-ID header agent-api sends), search_help_center (BM25, cited),
                    check_refund_eligibility (policy in code), issue_refund (WRITE: the workflow
                    only; ledger with a UNIQUE idempotency key, refunds.py)
    /mcp            MCP streamable-http, STATELESS: any replica can answer any request, so
                    compose (or Kubernetes) can run several without sticky sessions
    /health/live    the process answers (no token)
    /health/ready   the server can serve: data loaded, settings valid (no token)

Every /mcp request needs "Authorization: Bearer <token>". The token is the shared secret
between agent-api and this server (compose gives both the same secret FILE). The check is
constant-time, and the token never appears in a log line.
"""
import hmac
import json
import logging
import re
import time
import uuid
from datetime import date
from pathlib import Path

from mcp.server.mcpserver import Context, MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.server.transport_security import TransportSecuritySettings
from mcp.types import ToolAnnotations

from . import refunds, shop_data
from .logs import REQUEST_ID, request_id_from
from .settings import Settings

log = logging.getLogger("mcp_server")
READ_ONLY = ToolAnnotations(read_only_hint=True)
WRITE = ToolAnnotations(read_only_hint=False, destructive_hint=False, idempotent_hint=True)
HEALTH = {"/health/live", "/health/ready"}


CUSTOMER_ID = re.compile(r"^C\d{4}$")


def customer_of(ctx: Context) -> str:
    """The customer agent-api AUTHENTICATED, from the X-Customer-ID header. Only a holder of the
    MCP token can call this server, so the header is trusted; the MODEL never sets it."""
    customer = (ctx.headers or {}).get("x-customer-id", "")
    if not CUSTOMER_ID.match(customer):
        raise ToolError("no customer for this request")
    return customer


def create_server(ledger: refunds.Ledger, today=None, help_center: shop_data.HelpCenter | None = None) -> MCPServer:
    server = MCPServer("shopeasy-platform")
    help_center = help_center or shop_data.HelpCenter()

    def current_day():
        return today or date.today()

    @server.tool(annotations=READ_ONLY)
    def get_order_status(order_id: str, ctx: Context) -> str:
        """Status, item, price and delivery date of ONE of the customer's orders, e.g. ORD-100003."""
        log.info("tool", extra={"tool": "get_order_status"})
        customer = customer_of(ctx)
        try:
            return shop_data.order_status(order_id, customer)
        except ValueError as error:          # a message the model can act on; other errors stay generic
            raise ToolError(str(error)) from None

    @server.tool(annotations=READ_ONLY)
    def list_my_orders(ctx: Context) -> str:
        """All orders of the customer in this conversation (use when they do not know the order number)."""
        log.info("tool", extra={"tool": "list_my_orders"})
        return shop_data.my_orders(customer_of(ctx))

    @server.tool(annotations=READ_ONLY)
    def search_help_center(query: str) -> str:
        """ShopEasy help-center text: returns, refunds, delivery, payments and error codes (PAY-...),
        warranty, installation, gift cards, invoices, coins, privacy. Cite the [source > section]."""
        log.info("tool", extra={"tool": "search_help_center"})
        return help_center.search(query[:300])

    @server.tool(annotations=READ_ONLY)
    def check_refund_eligibility(order_id: str, ctx: Context) -> str:
        """Whether ONE of the customer's orders can be refunded now, and how much (JSON)."""
        log.info("tool", extra={"tool": "check_refund_eligibility"})
        try:
            return refunds.as_text(refunds.eligibility(order_id, customer_of(ctx), ledger, current_day()))
        except ValueError as error:
            raise ToolError(str(error)) from None

    @server.tool(annotations=WRITE)
    def issue_refund(order_id: str, amount: int, idempotency_key: str, ctx: Context) -> str:
        """WRITE: pays a refund. Called by agent-api's refund WORKFLOW only, never offered to a model.
        The same idempotency_key is paid once."""
        log.info("tool", extra={"tool": "issue_refund"})
        if not 8 <= len(idempotency_key) <= 80:
            raise ToolError("idempotency_key must be 8-80 characters")
        return refunds.as_text(refunds.issue(order_id, amount, idempotency_key, customer_of(ctx), ledger))

    return server


class TokenGate:
    """ASGI wrapper: health checks are open, everything else needs the bearer token."""

    def __init__(self, app, token: str):
        self.app = app
        self.expected = f"Bearer {token}".encode()

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)          # lifespan: start the MCP session manager
        if scope["path"] in HEALTH:
            return await self.json(send, 200, {"status": "ok", "service": "mcp-server"})
        headers = dict(scope.get("headers") or [])
        token = REQUEST_ID.set(request_id_from(headers.get(b"x-request-id", b"").decode("latin-1"),
                                               uuid.uuid4().hex[:16]))
        start, seen = time.perf_counter(), {"status": 500}

        async def send_and_remember(message):
            if message["type"] == "http.response.start":
                seen["status"] = message["status"]
            await send(message)
        try:
            if not hmac.compare_digest(headers.get(b"authorization", b""), self.expected):
                log.warning("refused request without a valid token")
                return await self.json(send_and_remember, 401, {"error": "missing or wrong token"})
            return await self.app(scope, receive, send_and_remember)
        finally:
            log.info("request", extra={"method": scope["method"], "path": scope["path"], "status": seen["status"],
                                       "duration_ms": round((time.perf_counter() - start) * 1000, 1)})
            REQUEST_ID.reset(token)

    @staticmethod
    async def json(send, status: int, body: dict) -> None:
        data = json.dumps(body).encode()
        await send({"type": "http.response.start", "status": status,
                    "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(data)).encode())]})
        await send({"type": "http.response.body", "body": data})


def create_app(settings: Settings):
    security = TransportSecuritySettings(enable_dns_rebinding_protection=True,
                                         allowed_hosts=settings.host_list(), allowed_origins=[])
    ledger = refunds.Ledger(Path(settings.data_dir) / "ledger.db")
    app = create_server(ledger, settings.today).streamable_http_app(streamable_http_path="/mcp", stateless_http=True, json_response=True,
                                              transport_security=security, host=settings.host)
    return TokenGate(app, settings.token.get_secret_value())
