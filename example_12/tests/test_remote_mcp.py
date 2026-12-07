"""
Tests for example 12 (remote MCP server with tokens, scopes and confirmation). No Ollama needed.

The tests start the REAL server (run_server.py) on a free port with a test token table,
and talk to it over HTTP, exactly like main.py does. Tests that change data get
their own fresh server, because the data lives in the server's memory.

Run from inside the example_12 folder:
    python3 -m pytest -q
"""
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

import anyio
import pytest

from agent import McpToolAgent
from mcp_client import McpToolbox, ServerConnectionError
from shop_server.access import PRESETS, token_hash

FOLDER = Path(__file__).resolve().parent.parent
# Test tokens: 32+ characters, as the server requires. Never real tokens.
SUPPORT = "test-support-token-0001-aaaaaaaaaaaa"   # secret-scan: ignore
ANALYST = "test-analyst-token-0001-bbbbbbbbbbbb"   # secret-scan: ignore
EXPIRED = "test-expired-token-0001-cccccccccccc"   # secret-scan: ignore


def make_table(now: float | None = None) -> dict:
    """The server's token table for the tests: hashes only, like the real server_tokens.json."""
    now = now or time.time()
    return {
        token_hash(SUPPORT): {"client_id": "support_bot", "scopes": list(PRESETS["support"]), "expires_at": now + 3600},
        token_hash(ANALYST): {"client_id": "analyst_bot", "scopes": list(PRESETS["analyst"]), "expires_at": now + 3600},
        token_hash(EXPIRED): {"client_id": "old_bot", "scopes": list(PRESETS["support"]), "expires_at": now - 60},
    }


@contextmanager
def running_server(extra_env: dict | None = None, stderr_file=None):
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    with tempfile.TemporaryDirectory() as folder:
        table_file = Path(folder) / "server_tokens.json"
        table_file.write_text(json.dumps(make_table()), encoding="utf-8")
        environment = {**os.environ, "SHOP_TOKENS_FILE": str(table_file), **(extra_env or {})}
        process = subprocess.Popen([sys.executable, "run_server.py", "--port", str(port)], cwd=FOLDER,
                                   env=environment, stdout=subprocess.DEVNULL,
                                   stderr=stderr_file or subprocess.DEVNULL)
        try:
            for _ in range(100):                       # wait up to 10 s for the port to open
                with socket.socket() as connection:
                    if connection.connect_ex(("127.0.0.1", port)) == 0:
                        break
                time.sleep(0.1)
            yield f"http://127.0.0.1:{port}/mcp"
        finally:
            process.terminate()
            process.wait(timeout=10)


@pytest.fixture(scope="module")
def shared_url():
    """One server for tests that only READ."""
    with running_server() as url:
        yield url


@pytest.fixture
def fresh_url():
    """A new server (fresh data) for tests that WRITE."""
    with running_server() as url:
        yield url


class Human:
    """Stands in for the person at the keyboard: answers yes or no, and remembers the questions."""

    def __init__(self, answer: bool):
        self.answer = answer
        self.questions: list[str] = []

    async def __call__(self, question: str) -> bool:
        self.questions.append(question)
        return self.answer


def using(url, token, body, confirm=None):
    async def runner():
        options = {"confirm": confirm} if confirm else {}
        async with McpToolbox(url, token, **options) as toolbox:
            return await body(toolbox)
    return anyio.run(runner)


def call(name, **arguments):
    return lambda toolbox: toolbox.call_tool(name, arguments)


# ---------------- Authentication ----------------

def test_wrong_token_is_refused_with_a_clear_message(shared_url):
    with pytest.raises(ServerConnectionError, match="401"):
        using(shared_url, "not-a-real-token-123-xxxxxxxxxxxxxxxx", call("get_order_status", order_id="ORD-100001"))


def test_expired_token_is_refused(shared_url):
    with pytest.raises(ServerConnectionError, match="expired"):
        using(shared_url, EXPIRED, call("get_order_status", order_id="ORD-100001"))


# ---------------- Authorization (scopes) ----------------

def test_tools_are_listed_and_write_tools_are_marked(shared_url):
    async def body(toolbox):
        return toolbox.build_tool_menu_for_llm()
    menu = using(shared_url, SUPPORT, body)
    assert "- cancel_order [WRITE]" in menu and "- get_order_status [read]" in menu
    assert '"answer"' not in menu          # the confirmation is not an argument the LLM can fill in


def test_each_client_can_use_only_its_own_scopes(shared_url):
    assert using(shared_url, SUPPORT, call("get_order_status", order_id="ORD-100001")).ok
    denied = using(shared_url, SUPPORT, call("sales_summary", days=30))
    assert not denied.ok and "permission denied: client 'support_bot' has no 'sales:read' scope" in denied.text

    assert using(shared_url, ANALYST, call("sales_summary", days=30)).ok
    assert not using(shared_url, ANALYST, call("get_order_status", order_id="ORD-100001")).ok
    assert using(shared_url, ANALYST, call("search_policies", query="return window")).ok   # both roles


# ---------------- WRITE tools with human confirmation ----------------

def test_cancel_happens_only_after_the_human_says_yes(fresh_url):
    human = Human(answer=True)
    done = using(fresh_url, SUPPORT, call("cancel_order", order_id="ORD-100005"), confirm=human)
    assert done.ok and "ORD-100005 (Steel water bottle) is now cancelled" in done.text
    assert human.questions == ["Cancel order ORD-100005 (Steel water bottle)? This cannot be undone."]
    status = using(fresh_url, SUPPORT, call("get_order_status", order_id="ORD-100005"))
    assert "cancelled" in status.text
    again = using(fresh_url, SUPPORT, call("cancel_order", order_id="ORD-100005"), confirm=Human(True))
    assert "already cancelled; nothing changed" in again.text                # idempotent


def test_human_says_no_and_nothing_changes(fresh_url):
    result = using(fresh_url, SUPPORT, call("cancel_order", order_id="ORD-100005"), confirm=Human(False))
    assert result.ok and result.text.startswith("Not done")
    assert "placed" in using(fresh_url, SUPPORT, call("get_order_status", order_id="ORD-100005")).text


def test_client_without_a_human_can_never_write(fresh_url):
    result = using(fresh_url, SUPPORT, call("cancel_order", order_id="ORD-100005"))   # default: never_confirm
    assert result.text.startswith("Not done")


def test_rules_and_permissions_are_checked_before_the_human_is_asked(shared_url):
    human = Human(answer=True)
    shipped = using(shared_url, SUPPORT, call("cancel_order", order_id="ORD-100001"), confirm=human)
    assert not shipped.ok and "already shipped" in shipped.text
    analyst = using(shared_url, ANALYST, call("cancel_order", order_id="ORD-100005"), confirm=human)
    assert not analyst.ok and "permission denied" in analyst.text
    late = using(shared_url, SUPPORT, call("request_return", order_id="ORD-100003", reason="chair is broken"),
                 confirm=human)
    assert not late.ok and "return window" in late.text
    assert human.questions == []                                             # never asked in vain


def test_return_is_created_once(fresh_url):
    first = using(fresh_url, SUPPORT, call("request_return", order_id="ORD-100002", reason="wrong colour"),
                  confirm=Human(True))
    assert first.ok and "Return RET-100002 created" in first.text
    second = using(fresh_url, SUPPORT, call("request_return", order_id="ORD-100002", reason="wrong colour"),
                   confirm=Human(True))
    assert "already exists: RET-100002" in second.text


# ---------------- The agent, unchanged, over HTTP ----------------

class FakeLLMClient:
    def __init__(self, *scripted_replies: str):
        self.scripted_replies = list(scripted_replies)
        self.calls = []

    def send_prompt(self, system_prompt, user_message, temperature=0.0, conversation_history=None):
        self.calls.append({"system": system_prompt, "user": user_message})
        return self.scripted_replies.pop(0)


def test_agent_cancels_after_confirmation(fresh_url):
    llm = FakeLLMClient(json.dumps({"tool": "cancel_order", "arguments": {"order_id": "ORD-100005"}}),
                        json.dumps({"answer": "Your order ORD-100005 is cancelled."}))
    human = Human(answer=True)

    async def body(toolbox):
        return await McpToolAgent(llm, toolbox).ask("Cancel ORD-100005 please")
    run = using(fresh_url, SUPPORT, body, confirm=human)
    assert run.answer == "Your order ORD-100005 is cancelled." and len(human.questions) == 1
    assert "Tool result of cancel_order: ORD-100005 (Steel water bottle) is now cancelled" in llm.calls[1]["user"]
