"""
access.py: WHO is calling, and WHAT may they do?

Two separate questions:
    AUTHENTICATION  is this a known caller?            -> BearerTokenMiddleware (http_app.py), HTTP 401 if not
    AUTHORIZATION   may this caller use THIS tool?     -> require_permission() inside every tool

Each caller gets a secret token. A token maps to a ROLE, a role to a set of PERMISSIONS:

    support  ->  orders:read, orders:write, policies:read
    analyst  ->  sales:read, policies:read

The tokens come from environment variables (.env), never from code:
    SHOP_SUPPORT_TOKEN=...
    SHOP_ANALYST_TOKEN=...
Make one with:  python3 -c "import secrets; print(secrets.token_urlsafe(24))"
"""
import hmac
import os
from collections.abc import Mapping

from mcp.server.mcpserver.exceptions import ToolError

PERMISSIONS: dict[str, set[str]] = {
    "support": {"orders:read", "orders:write", "policies:read"},
    "analyst": {"sales:read", "policies:read"},
}
TOKEN_VARIABLES = {"support": "SHOP_SUPPORT_TOKEN", "analyst": "SHOP_ANALYST_TOKEN"}
MIN_TOKEN_LENGTH = 16


class AccessConfigError(RuntimeError):
    """The server must not start with missing or weak tokens."""


def load_tokens() -> dict[str, str]:
    """{token: role} from the environment. Fails if a token is missing, short, or shared by two roles."""
    tokens = {}
    for role, variable in TOKEN_VARIABLES.items():
        token = os.environ.get(variable, "").strip()
        if len(token) < MIN_TOKEN_LENGTH:
            raise AccessConfigError(f"{variable} must be set to a secret of at least {MIN_TOKEN_LENGTH} characters")
        if token in tokens:
            raise AccessConfigError("every role needs its own token")
        tokens[token] = role
    return tokens


def role_for_authorization_header(header: str | None, tokens: Mapping[str, str]) -> str | None:
    """'Bearer <token>' -> 'support' / 'analyst', or None. Constant-time comparison (no timing leaks)."""
    if not header or not header.startswith("Bearer "):
        return None
    presented = header.removeprefix("Bearer ").strip()
    for token, role in tokens.items():
        if hmac.compare_digest(presented.encode(), token.encode()):
            return role
    return None


def require_permission(headers: Mapping[str, str] | None, permission: str, tokens: Mapping[str, str]) -> str:
    """Return the caller's role, or raise ToolError. Called at the START of every tool."""
    role = role_for_authorization_header((headers or {}).get("authorization"), tokens)
    if role is None:
        raise ToolError("not authenticated")
    if permission not in PERMISSIONS.get(role, set()):
        raise ToolError(f"permission denied: the '{role}' role may not do this ({permission} is needed)")
    return role
