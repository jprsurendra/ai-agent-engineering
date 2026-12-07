"""
http_app.py: turn the MCP server into a web app (ASGI) with the HTTP-level protections in front.

    request ──► SecureFront ─┬─ GET /health          -> 200 {"status": "ok"}   (no token: for the load balancer)
                             ├─ no / bad / expired token -> 401, the MCP server never sees the request
                             └─► MCP streamable-http app (/mcp)
                                   Host / Origin check   (TransportSecuritySettings)   -> 421 / 403
                                   body size limit       (64 KiB)                      -> 413
                                   AuditMiddleware       (one line per tool call)

UPDATED (book chapter 13):
  * Host / Origin checks are ALWAYS configured. The MCP spec says servers MUST validate Origin
    (DNS-rebinding: a web page in the user's browser calling http://127.0.0.1:8765). The SDK
    switches the check on by itself only when host is 127.0.0.1 / localhost; bind to 0.0.0.0
    (Docker, a VM) and it would be OFF. Here it is never off, and run_server.py refuses a
    non-local bind without an explicit SHOP_ALLOWED_HOSTS.
  * /health answers without a token and says nothing else ({"status": "ok"}).
  * Tokens are checked against hashes with expiry (access.TokenTable).

This is AUTHENTICATION (who are you?). AUTHORIZATION (may you use this tool?) happens inside
each tool, see access.require_scope().

Still true for a real deployment: put HTTPS (nginx, Caddy) in front. A bearer token sent over
plain http:// on a network can be read by anyone in between.
"""
from collections.abc import Sequence

from mcp.server.transport_security import TransportSecuritySettings
from starlette.responses import JSONResponse

from .access import TokenTable
from .server import create_server

MCP_PATH = "/mcp"
HEALTH_PATH = "/health"
MAX_BODY_BYTES = 64 * 1024            # a tool call is a few hundred bytes; 4 MiB (SDK default) is far too much
LOCAL_HOSTS = ("127.0.0.1:*", "localhost:*", "[::1]:*")
LOCAL_ORIGINS = ("http://127.0.0.1:*", "http://localhost:*", "http://[::1]:*")


class SecureFront:
    """Plain ASGI (not BaseHTTPMiddleware) so streaming responses keep working."""

    def __init__(self, app, table: TokenTable):
        self.app = app
        self.table = table

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http":
            if scope["path"] == HEALTH_PATH and scope["method"] == "GET":
                await JSONResponse({"status": "ok"})(scope, receive, send)
                return
            headers = {key.decode("latin-1").lower(): value.decode("latin-1") for key, value in scope["headers"]}
            if self.table.identify_header(headers.get("authorization")) is None:
                response = JSONResponse({"error": "missing, invalid or expired token"}, status_code=401,
                                        headers={"WWW-Authenticate": "Bearer"})
                await response(scope, receive, send)
                return
        await self.app(scope, receive, send)    # "lifespan" and authorised "http" pass through


def build_app(table: TokenTable, host: str = "127.0.0.1", allowed_hosts: Sequence[str] = (),
              allowed_origins: Sequence[str] = ()):
    """
    allowed_hosts   : Host header values the server answers to, e.g. ["shop-mcp.example.in"].
                      Empty = local only (127.0.0.1 / localhost / ::1, any port).
    allowed_origins : browser origins allowed to call, e.g. ["https://support.example.in"].
                      Empty = local origins only. Clients without an Origin header (scripts,
                      agents) are not affected: the check is aimed at browsers.
    """
    security = TransportSecuritySettings(
        enable_dns_rebinding_protection=True,
        allowed_hosts=list(allowed_hosts) or list(LOCAL_HOSTS),
        allowed_origins=list(allowed_origins) or list(LOCAL_ORIGINS),
    )
    server = create_server(table)
    app = server.streamable_http_app(streamable_http_path=MCP_PATH, host=host, transport_security=security,
                                     max_request_body_size=MAX_BODY_BYTES)
    return SecureFront(app, table)
