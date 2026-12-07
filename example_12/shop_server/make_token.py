"""
make_token.py: create a token for ONE client and store only its hash in the server's table.

    cd example_12
    python3 -m shop_server.make_token --client support_bot --preset support
    python3 -m shop_server.make_token --client analyst_bot --preset analyst --days 30
    python3 -m shop_server.make_token --client nightly_report --scopes sales:read --days 7
    python3 -m shop_server.make_token --revoke support_bot

It prints the token ONCE. Copy it into the CLIENT's .env (e.g. SHOP_SUPPORT_TOKEN=...).
It cannot be shown again: the server keeps only sha256(token). Lost it? Make a new one;
the old entry of the same client is replaced (that is also how you ROTATE a token).
"""
import argparse
import json
import os
import secrets
import sys
import time
from pathlib import Path

from .access import KNOWN_SCOPES, PRESETS, token_hash

DEFAULT_FILE = Path(__file__).resolve().parent.parent / "server_tokens.json"


def read_table(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def write_table(path: Path, table: dict) -> None:
    """Write atomically (temp file + rename) and readable by the owner only."""
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(table, indent=2) + "\n", encoding="utf-8")
    os.chmod(temporary, 0o600)
    temporary.replace(path)


def add_client(path: Path, client_id: str, scopes: tuple[str, ...], days: int,
               now: float | None = None) -> str:
    """Make a token, store its hash (replacing this client's old entry), return the token."""
    unknown = set(scopes) - KNOWN_SCOPES
    if unknown or not scopes:
        raise ValueError(f"unknown or empty scopes: {sorted(unknown)}; known: {sorted(KNOWN_SCOPES)}")
    if not 1 <= days <= 365:
        raise ValueError("days must be 1-365")
    token = secrets.token_urlsafe(32)                       # 43 characters, 256 random bits
    table = {d: e for d, e in read_table(path).items() if e.get("client_id") != client_id}
    table[token_hash(token)] = {"client_id": client_id, "scopes": sorted(scopes),
                                "expires_at": int((now or time.time()) + days * 86400)}
    write_table(path, table)
    return token


def revoke_client(path: Path, client_id: str) -> int:
    table = read_table(path)
    kept = {d: e for d, e in table.items() if e.get("client_id") != client_id}
    write_table(path, kept)
    return len(table) - len(kept)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Create or revoke a client token (only the hash is stored)")
    parser.add_argument("--client", help="a name for the client, e.g. support_bot")
    parser.add_argument("--preset", choices=sorted(PRESETS))
    parser.add_argument("--scopes", help="comma-separated, e.g. orders:read,policies:read")
    parser.add_argument("--days", type=int, default=90, help="valid for N days (1-365, default 90)")
    parser.add_argument("--revoke", metavar="CLIENT", help="remove every token of this client")
    parser.add_argument("--file", type=Path, default=Path(os.environ.get("SHOP_TOKENS_FILE", DEFAULT_FILE)))
    options = parser.parse_args(argv)

    if options.revoke:
        print(f"removed {revoke_client(options.file, options.revoke)} token(s) of '{options.revoke}'")
        return 0
    if not options.client or bool(options.preset) == bool(options.scopes):
        parser.error("give --client and exactly one of --preset / --scopes")
    scopes = PRESETS[options.preset] if options.preset else tuple(s.strip() for s in options.scopes.split(","))
    try:
        token = add_client(options.file, options.client, scopes, options.days)
    except ValueError as error:
        parser.error(str(error))
    print(f"client  : {options.client}\nscopes  : {', '.join(sorted(scopes))}\nexpires : in {options.days} days")
    print(f"stored  : sha256 only, in {options.file.name}\n")
    print("TOKEN (shown once; put it in the CLIENT's .env, never in git):")
    print(token)
    return 0


if __name__ == "__main__":
    sys.exit(main())
