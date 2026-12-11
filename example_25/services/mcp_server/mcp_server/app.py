"""
app.py: the ShopEasy MCP server as a network service.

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
import time
import uuid

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.server.transport_security import TransportSecuritySettings
from mcp.types import ToolAnnotations

from . import shop_data
from .logs import REQUEST_ID, request_id_from
from .settings import Settings

log = logging.getLogger("mcp_server")
READ_ONLY = ToolAnnotations(read_only_hint=True)
HEALTH = {"/health/live", "/health/ready"}


def create_server() -> MCPServer:
    server = MCPServer("shopeasy-orders")

    @server.tool(annotations=READ_ONLY)
    def get_order_status(order_id: str) -> str:
        """Status, item, price and delivery date of one order, e.g. ORD-100003."""
        log.info("tool", extra={"tool": "get_order_status"})
        try:
            return shop_data.order_status(order_id)
        except ValueError as error:          # a message the model can act on; other errors stay generic
            raise ToolError(str(error)) from None

    @server.tool(annotations=READ_ONLY)
    def search_policies(query: str) -> str:
        """ShopEasy policy text about returns, refunds, delivery and shipping."""
        log.info("tool", extra={"tool": "search_policies"})
        return shop_data.search_policies(query)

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
    app = create_server().streamable_http_app(streamable_http_path="/mcp", stateless_http=True, json_response=True,
                                              transport_security=security, host=settings.host)
    return TokenGate(app, settings.token.get_secret_value())
