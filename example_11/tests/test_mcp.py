"""
Tests for example 11 (MCP Server + Client). They run WITHOUT Ollama.

Most tests run the server IN MEMORY (McpToolbox(server)): fast, same protocol.
One test starts the real server process over stdio, exactly like main.py does.

Run from inside the example_11 folder:
    python3 -m pytest -q
"""
import json

import anyio

from agent import McpToolAgent
from main import SHOP_SERVER
from mcp_client import McpToolbox
from shop_server import server


class FakeLLMClient:
    """Same send_prompt() as LLMClient. Returns scripted replies and records every call."""

    def __init__(self, *scripted_replies: str):
        self.scripted_replies = list(scripted_replies)
        self.calls = []

    def send_prompt(self, system_prompt, user_message, temperature=0.0, conversation_history=None):
        self.calls.append({"system": system_prompt, "user": user_message})
        return self.scripted_replies.pop(0)


def call(tool: str, **arguments) -> str:
    return json.dumps({"tool": tool, "arguments": arguments})


def answer(text: str) -> str:
    return json.dumps({"answer": text})


def with_toolbox(test_body, target=server, **toolbox_options):
    """Run an async test body with a connected toolbox."""
    async def runner():
        async with McpToolbox(target, **toolbox_options) as toolbox:
            return await test_body(toolbox)
    return anyio.run(runner)


# ---------------- Server: what it offers ----------------

def test_tools_are_discovered_with_schema_and_read_only_hint():
    async def body(toolbox):
        assert toolbox.server_name == "shopeasy"
        assert toolbox.tool_names == ["check_refund_eligibility", "get_order_status", "sales_summary",
                                      "search_policies", "top_products"]
        assert all(tool.annotations.read_only_hint for tool in toolbox.tools.values())
        menu = toolbox.build_tool_menu_for_llm()
        assert '"days": integer (required), "limit": integer (default 3)' in menu
    with_toolbox(body)


def test_tool_results_and_clean_error_messages():
    async def body(toolbox):
        ok = await toolbox.call_tool("check_refund_eligibility", {"order_id": "ord-100002"})
        assert ok.ok and ok.text.startswith("ORD-100002: refund allowed until")
        missing = await toolbox.call_tool("get_order_status", {"order_id": "ORD-999999"})
        assert not missing.ok and missing.text == "there is no order ORD-999999"
        wrong_type = await toolbox.call_tool("sales_summary", {"days": "many"})   # schema check by the SDK
        assert not wrong_type.ok and "valid integer" in wrong_type.text
    with_toolbox(body)


def test_resources_and_no_path_tricks():
    async def body(toolbox):
        assert "policy://{name}" in await toolbox.list_resources()
        assert "Furniture" in await toolbox.read_resource("policy://warranty_policy")
        try:
            await toolbox.read_resource("policy://..%2F..%2F.env")
            raise AssertionError("must not be readable")
        except Exception as error:
            assert "Unknown resource" in str(error) or "no policy" in str(error)
    with_toolbox(body)


# ---------------- Client-side safety ----------------

def test_unknown_tool_is_refused_without_asking_the_server():
    async def body(toolbox):
        outcome = await toolbox.call_tool("drop_database", {})
        assert not outcome.ok and "unknown tool" in outcome.text
    with_toolbox(body)


def test_client_allowlist_hides_tools_the_server_offers():
    async def body(toolbox):
        assert toolbox.tool_names == ["get_order_status"]
        outcome = await toolbox.call_tool("sales_summary", {"days": 30})
        assert not outcome.ok
    with_toolbox(body, allowed_tools={"get_order_status"})


# ---------------- Agent loop ----------------

def test_agent_calls_a_tool_then_answers():
    llm = FakeLLMClient(call("get_order_status", order_id="ORD-100001"), answer("It is shipped."))

    async def body(toolbox):
        return await McpToolAgent(llm, toolbox).ask("Where is ORD-100001?")
    run = with_toolbox(body)
    assert run.answer == "It is shipped." and run.stopped_reason == "answered"
    assert "Tool result of get_order_status: ORD-100001 (Bluetooth headphones): shipped" in llm.calls[1]["user"]
    assert "- get_order_status:" in llm.calls[0]["system"]          # menu came from the server


def test_agent_sees_tool_errors_and_can_recover():
    llm = FakeLLMClient(call("get_order_status", order_id="100001"), call("get_order_status", order_id="ORD-100001"),
                        answer("Shipped."))

    async def body(toolbox):
        return await McpToolAgent(llm, toolbox).ask("Where is order 100001?")
    run = with_toolbox(body)
    assert "returned an ERROR: order_id must look like ORD-100001" in llm.calls[1]["user"]
    assert run.tool_calls[1].endswith("-> OK") and run.answer == "Shipped."


def test_same_call_twice_stops_the_loop():
    llm = FakeLLMClient(call("sales_summary", days=30), call("sales_summary", days=30))

    async def body(toolbox):
        return await McpToolAgent(llm, toolbox).ask("sales?")
    run = with_toolbox(body)
    assert run.stopped_reason == "repeated_call" and len(run.tool_calls) == 1


def test_max_steps_is_enforced_by_code():
    llm = FakeLLMClient(*[call("sales_summary", days=n) for n in range(1, 10)])

    async def body(toolbox):
        return await McpToolAgent(llm, toolbox, max_steps=3).ask("sales?")
    run = with_toolbox(body)
    assert run.stopped_reason == "max_steps" and len(run.tool_calls) == 3


def test_reply_that_is_not_json_gets_one_more_chance():
    llm = FakeLLMClient("Sure! Let me check.", answer("I can only help with orders, sales and shop policies."))

    async def body(toolbox):
        return await McpToolAgent(llm, toolbox).ask("Book a flight")
    run = with_toolbox(body)
    assert run.stopped_reason == "answered" and run.tool_calls == []


# ---------------- Real server process over stdio ----------------

def test_real_server_process_over_stdio():
    async def body(toolbox):
        outcome = await toolbox.call_tool("search_policies", {"query": "furniture warranty"})
        return toolbox.tool_names, outcome
    names, outcome = with_toolbox(body, target=SHOP_SERVER)
    assert "top_products" in names
    assert outcome.ok and "[warranty_policy > Furniture]" in outcome.text
