"""
http_app.py: turn the MCP server into a web app (ASGI) with token authentication in front.

    request ──► BearerTokenMiddleware ──► MCP streamable-http app (/mcp)
                  no / wrong token -> 401, the MCP server never sees the request

This is AUTHENTICATION (who are you?). AUTHORIZATION (may you use this tool?)
happens inside each tool, see access.py.

The middleware checks EVERY HTTP request, not only the first one: streamable-http
sends one HTTP request per MCP message.

Security notes for a real deployment:
    - bind to 127.0.0.1 (default here); put HTTPS (nginx, Caddy) in front if other machines connect
    - a bearer token sent over plain http:// on a network can be read by anyone in between
    - for many users, use OAuth instead of shared tokens (the MCP SDK supports it)
"""
from collections.abc import Mapping

from starlette.responses import JSONResponse

from .access import role_for_authorization_header
from .server import create_server

MCP_PATH = "/mcp"


class BearerTokenMiddleware:
    """A tiny ASGI middleware. Plain ASGI (not BaseHTTPMiddleware) so streaming responses keep working."""

    def __init__(self, app, tokens: Mapping[str, str]):
        self.app = app
        self.tokens = tokens

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http":
            headers = {key.decode("latin-1").lower(): value.decode("latin-1") for key, value in scope["headers"]}
            if role_for_authorization_header(headers.get("authorization"), self.tokens) is None:
                response = JSONResponse({"error": "missing or invalid token"}, status_code=401,
                                        headers={"WWW-Authenticate": "Bearer"})
                await response(scope, receive, send)
                return
        await self.app(scope, receive, send)    # "lifespan" and authorised "http" pass through


def build_app(tokens: Mapping[str, str], host: str = "127.0.0.1"):
    server = create_server(tokens)
    return BearerTokenMiddleware(server.streamable_http_app(streamable_http_path=MCP_PATH, host=host), tokens)
