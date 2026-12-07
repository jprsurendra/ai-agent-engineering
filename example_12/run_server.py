"""
run_server.py: start the ShopEasy MCP server as an HTTP service.

    cd example_12
    python3 -m shop_server.make_token --client support_bot --preset support   # once: makes a token
    python3 run_server.py                 # http://127.0.0.1:8765/mcp   (health: /health)
    python3 run_server.py --port 9000

Server settings (.env of the SERVER):
    SHOP_TOKENS_FILE      token table with sha256 hashes (default: server_tokens.json, git-ignored)
    SHOP_ALLOWED_HOSTS    comma-separated Host values, REQUIRED when --host is not local
    SHOP_ALLOWED_ORIGINS  comma-separated browser origins (default: local origins only)

The server refuses to start with no tokens, a malformed table, or a public bind without
SHOP_ALLOWED_HOSTS: it fails CLOSED, never open.
Audit lines (one JSON line per tool call) go to stderr.
"""
import argparse
import logging
import os
import sys
from pathlib import Path

import uvicorn
from dotenv import load_dotenv

from shop_server import MCP_PATH, AccessConfigError, build_app, load_token_table

HERE = Path(__file__).resolve().parent
LOCAL_BINDS = {"127.0.0.1", "localhost", "::1"}


def split(value: str) -> list[str]:
    return [part.strip() for part in value.split(",") if part.strip()]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ShopEasy MCP server (streamable-http)")
    parser.add_argument("--host", default="127.0.0.1", help="127.0.0.1 = this computer only (safest)")
    parser.add_argument("--port", type=int, default=8765)
    options = parser.parse_args()

    load_dotenv(HERE / ".env")
    allowed_hosts = split(os.environ.get("SHOP_ALLOWED_HOSTS", ""))
    allowed_origins = split(os.environ.get("SHOP_ALLOWED_ORIGINS", ""))
    if options.host not in LOCAL_BINDS and not allowed_hosts:
        sys.exit(f"Cannot start: --host {options.host} is reachable from other machines. "
                 f"Set SHOP_ALLOWED_HOSTS (e.g. shop-mcp.example.in) so the Host check stays on.")
    try:
        table = load_token_table(os.environ.get("SHOP_TOKENS_FILE", HERE / "server_tokens.json"))
    except AccessConfigError as error:
        sys.exit(f"Cannot start: {error}")

    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(name)s %(message)s", stream=sys.stderr)
    logging.getLogger("shopeasy.audit").setLevel(logging.INFO)
    print(f"ShopEasy MCP server on http://{options.host}:{options.port}{MCP_PATH}  (Ctrl+C to stop)",
          file=sys.stderr)
    uvicorn.run(build_app(table, host=options.host, allowed_hosts=allowed_hosts, allowed_origins=allowed_origins),
                host=options.host, port=options.port, log_level="warning")
