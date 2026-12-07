"""
Tests for the chapter 13 update: hashed tokens with expiry, scopes, make_token, audit middleware,
/health, Host / Origin checks, body limit, and the refusal to start open. No Ollama needed.
"""
import json
import logging
import os
import stat
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace

import anyio
import pytest

from shop_server.access import (MIN_TOKEN_LENGTH, AccessConfigError, TokenRecord, TokenTable, load_token_table,
                                require_scope, token_hash)
from shop_server.audit import AuditMiddleware
from shop_server.make_token import add_client, main as make_token_main, read_table, revoke_client
from tests.test_remote_mcp import ANALYST, EXPIRED, FOLDER, SUPPORT, running_server

TOKEN = "x" * 40


def table_with(expires_at=2_000_000_000.0, scopes=("orders:read",), clock=lambda: 1_000_000_000.0):
    return TokenTable({token_hash(TOKEN): TokenRecord("bot", frozenset(scopes), expires_at)}, clock=clock)


# ---------------- TokenTable ----------------

def test_known_token_gives_an_identity_without_the_token():
    identity = table_with().identify(TOKEN)
    assert identity.client_id == "bot" and identity.scopes == {"orders:read"}
    assert TOKEN not in repr(identity) and token_hash(TOKEN) not in repr(identity)


@pytest.mark.parametrize("token", [None, "", "y" * 40, TOKEN[:MIN_TOKEN_LENGTH - 1]])
def test_unknown_or_short_tokens_are_refused(token):
    assert table_with().identify(token) is None


def test_expiry_uses_the_clock():
    now = [100.0]
    table = table_with(expires_at=200.0, clock=lambda: now[0])
    assert table.identify(TOKEN) is not None
    now[0] = 200.0
    assert table.identify(TOKEN) is None                    # exactly at expiry: refused


def test_header_must_be_bearer():
    table = table_with()
    assert table.identify_header(f"Bearer {TOKEN}") is not None
    assert table.identify_header(f"Basic {TOKEN}") is None
    assert table.identify_header(TOKEN) is None


def test_empty_table_and_raw_tokens_as_keys_refuse_to_start():
    with pytest.raises(AccessConfigError, match="open server"):
        TokenTable({})
    with pytest.raises(AccessConfigError, match="digests"):
        TokenTable({TOKEN: TokenRecord("bot", frozenset({"orders:read"}), None)})


@pytest.mark.parametrize("content, message", [
    ("not json", "not valid JSON"),
    ("[]", "JSON object"),
    ("{}", "open server"),
    (json.dumps({"a" * 64: {"client_id": "bot", "scopes": ["orders:read"]}}), "client_id, scopes and expires_at"),
    (json.dumps({"a" * 64: {"client_id": "bot", "scopes": ["orders:read"], "expires_at": None}}), "no endless"),
    (json.dumps({"a" * 64: {"client_id": "bot", "scopes": ["admin:all"], "expires_at": 1}}), "unknown or empty"),
])
def test_bad_token_files(tmp_path, content, message):
    path = tmp_path / "server_tokens.json"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(AccessConfigError, match=message):
        load_token_table(path)


def test_missing_token_file_says_how_to_make_one(tmp_path):
    with pytest.raises(AccessConfigError, match="make_token"):
        load_token_table(tmp_path / "nope.json")


def test_require_scope():
    from mcp.server.mcpserver.exceptions import ToolError
    table = table_with()
    assert require_scope({"authorization": f"Bearer {TOKEN}"}, "orders:read", table).client_id == "bot"
    with pytest.raises(ToolError, match="has no 'orders:write' scope"):
        require_scope({"authorization": f"Bearer {TOKEN}"}, "orders:write", table)
    with pytest.raises(ToolError, match="not authenticated"):
        require_scope({}, "orders:read", table)


# ---------------- make_token ----------------

def test_make_token_stores_only_the_hash(tmp_path):
    path = tmp_path / "server_tokens.json"
    token = add_client(path, "support_bot", ("orders:read", "policies:read"), days=30, now=1000.0)
    text = path.read_text(encoding="utf-8")
    assert token not in text and token_hash(token) in text
    assert len(token) >= MIN_TOKEN_LENGTH
    assert stat.S_IMODE(os.stat(path).st_mode) == 0o600             # owner only
    entry = read_table(path)[token_hash(token)]
    assert entry == {"client_id": "support_bot", "scopes": ["orders:read", "policies:read"],
                     "expires_at": 1000 + 30 * 86400}
    assert load_token_table(path, clock=lambda: 2000.0).identify(token).client_id == "support_bot"


def test_make_token_rotates_and_revokes(tmp_path):
    path = tmp_path / "server_tokens.json"
    old = add_client(path, "support_bot", ("orders:read",), days=30)
    add_client(path, "analyst_bot", ("sales:read",), days=30)
    new = add_client(path, "support_bot", ("orders:read",), days=30)     # rotation
    table = load_token_table(path)
    assert table.identify(old) is None and table.identify(new) is not None
    assert revoke_client(path, "support_bot") == 1
    assert load_token_table(path).identify(new) is None


def test_make_token_rejects_unknown_scopes_and_bad_days(tmp_path):
    with pytest.raises(ValueError):
        add_client(tmp_path / "t.json", "bot", ("admin:all",), days=30)
    with pytest.raises(ValueError):
        add_client(tmp_path / "t.json", "bot", ("orders:read",), days=0)


def test_make_token_cli_prints_the_token_once(tmp_path, capsys):
    path = tmp_path / "server_tokens.json"
    assert make_token_main(["--client", "support_bot", "--preset", "support", "--file", str(path)]) == 0
    token = capsys.readouterr().out.strip().splitlines()[-1]
    assert load_token_table(path).identify(token).client_id == "support_bot"


# ---------------- AuditMiddleware ----------------

class ListHandler(logging.Handler):
    def __init__(self):
        super().__init__()
        self.lines: list[dict] = []

    def emit(self, record):
        self.lines.append(json.loads(record.getMessage()))


def run_middleware(method, params, result=None, error=None, headers=None):
    handler = ListHandler()
    logger = logging.getLogger("test.audit")
    logger.handlers, logger.level, logger.propagate = [handler], logging.INFO, False
    middleware = AuditMiddleware(table_with(), logger=logger)
    ctx = SimpleNamespace(method=method, params=params,
                          request=SimpleNamespace(headers=headers if headers is not None
                                                                  else {"Authorization": f"Bearer {TOKEN}"}))

    async def call_next(_):
        if error:
            raise error
        return result

    async def go():
        return await middleware(ctx, call_next)
    try:
        outcome = anyio.run(go)
    except Exception as raised:              # noqa: BLE001
        outcome = raised
    return outcome, handler.lines


def test_audit_logs_names_not_values():
    _, lines = run_middleware("tools/call", {"name": "request_return",
                                             "arguments": {"order_id": "ORD-100002", "reason": "call 9829012345"}},
                              result={"content": [], "isError": False})
    line = lines[0]
    assert line["client_id"] == "bot" and line["tool"] == "request_return" and line["outcome"] == "ok"
    assert line["argument_names"] == ["order_id", "reason"]
    text = json.dumps(lines)
    assert "9829012345" not in text and "ORD-100002" not in text and TOKEN not in text


def test_audit_outcomes():
    _, lines = run_middleware("tools/call", {"name": "x", "arguments": {}}, result=SimpleNamespace(is_error=True))
    assert lines[0]["outcome"] == "tool_error"
    raised, lines = run_middleware("tools/call", {"name": "x"}, error=ValueError("boom"))
    assert isinstance(raised, ValueError) and lines[0]["outcome"] == "ValueError"
    _, lines = run_middleware("tools/call", {"name": "x"}, result={}, headers={})
    assert lines[0]["client_id"] is None


def test_audit_ignores_other_methods():
    _, lines = run_middleware("tools/list", {}, result={"tools": []})
    assert lines == []


# ---------------- the running server ----------------

def http(url, headers=None, data=None, method=None):
    request = urllib.request.Request(url, data=data, headers=headers or {}, method=method)
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            return response.status, response.read().decode()
    except urllib.error.HTTPError as error:
        return error.code, error.read().decode()


INIT = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize",
                   "params": {"protocolVersion": "2025-06-18", "capabilities": {},
                              "clientInfo": {"name": "t", "version": "1"}}}).encode()
MCP_HEADERS = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream"}


@pytest.fixture(scope="module")
def server():
    with tempfile.TemporaryFile("w+") as stderr, running_server(stderr_file=stderr) as url:
        yield url, stderr


def test_health_needs_no_token_and_says_nothing_else(server):
    url, _ = server
    assert http(url.replace("/mcp", "/health")) == (200, '{"status":"ok"}')


def test_no_token_and_expired_token_get_401(server):
    url, _ = server
    assert http(url, MCP_HEADERS, INIT)[0] == 401
    assert http(url, {**MCP_HEADERS, "Authorization": f"Bearer {EXPIRED}"}, INIT)[0] == 401


def test_good_token_can_initialize(server):
    url, _ = server
    assert http(url, {**MCP_HEADERS, "Authorization": f"Bearer {SUPPORT}"}, INIT)[0] == 200


def test_foreign_origin_is_refused(server):
    # DNS rebinding / a web page in the user's browser calling the local server.
    url, _ = server
    headers = {**MCP_HEADERS, "Authorization": f"Bearer {SUPPORT}", "Origin": "https://evil.example"}
    assert http(url, headers, INIT)[0] == 403


def test_foreign_host_is_refused(server):
    url, _ = server
    headers = {**MCP_HEADERS, "Authorization": f"Bearer {SUPPORT}", "Host": "evil.example"}
    assert http(url, headers, INIT)[0] == 421


def test_huge_body_is_refused(server):
    url, _ = server
    big = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"x": "a" * 100_000}}).encode()
    assert http(url, {**MCP_HEADERS, "Authorization": f"Bearer {SUPPORT}"}, big)[0] == 413


def test_audit_lines_from_the_real_server(server):
    from tests.test_remote_mcp import call, using
    url, stderr = server
    using(url, ANALYST, call("get_order_status", order_id="ORD-100001"))          # no scope -> tool_error
    using(url, SUPPORT, call("get_order_status", order_id="ORD-100001"))
    stderr.seek(0)
    lines = [json.loads(line.split("shopeasy.audit ", 1)[1]) for line in stderr if "shopeasy.audit {" in line]
    calls = [(line["client_id"], line["tool"], line["outcome"]) for line in lines]
    assert ("analyst_bot", "get_order_status", "tool_error") in calls
    assert ("support_bot", "get_order_status", "ok") in calls
    stderr.seek(0)
    everything = stderr.read()
    assert SUPPORT not in everything and ANALYST not in everything and "ORD-100001\"" not in everything


def test_public_bind_without_allowed_hosts_refuses_to_start(tmp_path):
    result = subprocess.run([sys.executable, "run_server.py", "--host", "0.0.0.0", "--port", "1"], cwd=FOLDER,
                            env={**os.environ, "SHOP_ALLOWED_HOSTS": "", "SHOP_TOKENS_FILE": str(tmp_path / "t")},
                            capture_output=True, text=True, timeout=30)
    assert result.returncode != 0 and "SHOP_ALLOWED_HOSTS" in result.stderr


def test_missing_token_table_refuses_to_start(tmp_path):
    result = subprocess.run([sys.executable, "run_server.py", "--port", "1"], cwd=FOLDER,
                            env={**os.environ, "SHOP_TOKENS_FILE": str(tmp_path / "none.json")},
                            capture_output=True, text=True, timeout=30)
    assert result.returncode != 0 and "make_token" in result.stderr
