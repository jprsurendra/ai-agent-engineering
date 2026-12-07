"""
access.py: WHO is calling, and WHAT may they do?

Two separate questions:
    AUTHENTICATION  is this a known, unexpired token?      -> http_app.py, HTTP 401 if not
    AUTHORIZATION   does this token have the SCOPE for     -> require_scope() inside every tool
                    THIS tool?

UPDATED (book chapter 13, "secure_http"): the server no longer keeps the tokens themselves.

    before                                         now
    ---------------------------------------------  ---------------------------------------------------
    SHOP_SUPPORT_TOKEN=<token> in the SERVER .env  server_tokens.json holds sha256(token) only
    one token per ROLE, role -> permissions        one token per CLIENT, with its own scopes
    tokens never expire                            every token has an expiry date
    16 characters minimum                          32 characters minimum (make_token makes 43)
    first match ends the search                    every entry compared (no early exit)

Why hashes? If the server's config file or a backup leaks, an attacker gets hashes, not tokens.
A SHA-256 of a long random token cannot be turned back into the token. (Passwords need slow
hashes like bcrypt because people choose short ones; random 256-bit tokens do not.)

The token table file (git-ignored, made by `python3 -m shop_server.make_token`):

    {
      "3b1f...64 hex...": {"client_id": "support_bot",
                           "scopes": ["orders:read", "orders:write", "policies:read"],
                           "expires_at": 1798000000}
    }

The CLIENT keeps its own raw token (SHOP_SUPPORT_TOKEN in the client's .env). The server never
sees it at rest, only in the Authorization header of each request.
"""
import hashlib
import hmac
import json
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

from mcp.server.mcpserver.exceptions import ToolError

MIN_TOKEN_LENGTH = 32

# Ready-made scope sets for make_token --preset. A client may also get any other combination.
PRESETS: dict[str, tuple[str, ...]] = {
    "support": ("orders:read", "orders:write", "policies:read"),
    "analyst": ("sales:read", "policies:read"),
}
KNOWN_SCOPES = frozenset({"orders:read", "orders:write", "sales:read", "policies:read"})


class AccessConfigError(RuntimeError):
    """The server must not start with a missing, empty or malformed token table."""


def token_hash(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class TokenRecord:
    client_id: str
    scopes: frozenset[str]
    expires_at: float | None        # unix time; None = never (refused by load_token_table)


@dataclass(frozen=True)
class Identity:
    """Who is calling. Safe to log: no token, no hash."""
    client_id: str
    scopes: frozenset[str]


class TokenTable:
    """{sha256(token): TokenRecord}. Checks a presented token without ever storing it."""

    def __init__(self, records: Mapping[str, TokenRecord], clock: Callable[[], float] = time.time):
        if not records:
            raise AccessConfigError("no tokens configured: refusing to start an open server")   # fail CLOSED
        for digest in records:
            if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
                raise AccessConfigError("token table keys must be SHA-256 hex digests, never tokens")
        self._records = dict(records)
        self._clock = clock

    def identify(self, token: str | None) -> Identity | None:
        """The caller's Identity, or None for a missing / short / unknown / expired token."""
        if not token or len(token) < MIN_TOKEN_LENGTH:
            return None
        presented = token_hash(token)
        match: TokenRecord | None = None
        for digest, record in self._records.items():   # compare with EVERY entry: no early exit
            if hmac.compare_digest(digest, presented):
                match = record
        if match is None:
            return None
        if match.expires_at is not None and self._clock() >= match.expires_at:
            return None
        return Identity(match.client_id, match.scopes)

    def identify_header(self, header: str | None) -> Identity | None:
        """'Bearer <token>' -> Identity or None."""
        if not header or not header.startswith("Bearer "):
            return None
        return self.identify(header.removeprefix("Bearer ").strip())


def load_token_table(path: str | Path, clock: Callable[[], float] = time.time) -> TokenTable:
    """Read the token table file. Every problem is an AccessConfigError: the server will not start."""
    path = Path(path)
    if not path.exists():
        raise AccessConfigError(f"{path.name} not found. Make a token: python3 -m shop_server.make_token "
                                f"--client support_bot --preset support")
    try:
        table = json.loads(path.read_text(encoding="utf-8") or "{}")
    except ValueError:
        raise AccessConfigError(f"{path.name} is not valid JSON") from None
    if not isinstance(table, dict):
        raise AccessConfigError(f"{path.name} must hold a JSON object")
    records = {}
    for digest, entry in table.items():
        try:
            scopes = frozenset(entry["scopes"])
            client_id = str(entry["client_id"])
            expires_at = entry["expires_at"]
        except (KeyError, TypeError):
            raise AccessConfigError("every entry needs client_id, scopes and expires_at") from None
        if not isinstance(expires_at, (int, float)):
            raise AccessConfigError(f"client '{client_id}': expires_at must be a unix time (no endless tokens)")
        if not scopes or not scopes <= KNOWN_SCOPES:
            raise AccessConfigError(f"client '{client_id}': unknown or empty scopes")
        records[digest] = TokenRecord(client_id, scopes, float(expires_at))
    return TokenTable(records, clock=clock)


def require_scope(headers: Mapping[str, str] | None, scope: str, table: TokenTable) -> Identity:
    """
    Return the caller's Identity, or raise ToolError. Called at the START of every tool.
    The HTTP layer has already checked the token; checking again here costs microseconds and
    means a tool stays safe even if it is ever served without that layer (defence in depth).
    """
    identity = table.identify_header((headers or {}).get("authorization"))
    if identity is None:
        raise ToolError("not authenticated")
    if scope not in identity.scopes:
        raise ToolError(f"permission denied: client '{identity.client_id}' has no '{scope}' scope")
    return identity
