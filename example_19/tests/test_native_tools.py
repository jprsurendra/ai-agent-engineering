"""
Tests for example 19, part 1: native function calling. They run WITHOUT Ollama:
the openai library talks over real HTTP to tests/fake_openai.py, and the tools run on
the real ShopEasy MCP server (in memory).

Run from inside the example_19 folder:
    python3 -m pytest -q
"""
import json

import anyio

from agent import McpToolAgent, NativeToolAgent
from agent.native_agent import RETRY_TEXT, looks_like_a_tool_call, parse_arguments
from llm import LLMClient
from mcp_client import McpToolbox, openai_tools
from observability import TracedLLMClient, Tracer
from shop_server import server
from tests.fake_openai import FakeOpenAI, last_tool_result, script


def client(fake):
    return LLMClient(base_url=fake.url, api_key="test", model_name="qwen2.5:3b")


def ask(agent_class, fake, question, **options):
    async def body():
        async with McpToolbox(server) as toolbox:
            agent = agent_class(client(fake), toolbox, verbose=False, **options)
            return await agent.ask(question)
    return anyio.run(body)


def calls(*pairs):
    return {"calls": [(name, json.dumps(args) if isinstance(args, dict) else args) for name, args in pairs]}


# ---------------- the tools field ----------------

def test_mcp_tools_become_openai_tools_without_titles():
    async def body():
        async with McpToolbox(server) as toolbox:
            return openai_tools(toolbox)
    tools = anyio.run(body)
    names = [t["function"]["name"] for t in tools]
    assert names == ["check_refund_eligibility", "get_order_status", "sales_summary", "search_policies", "top_products"]
    status = tools[1]["function"]["parameters"]
    assert status == {"type": "object", "properties": {"order_id": {"type": "string"}}, "required": ["order_id"]}
    top = tools[4]["function"]["parameters"]
    assert top["properties"]["limit"] == {"type": "integer", "default": 3} and top["required"] == ["days"]
    assert "title" not in json.dumps(tools)


def test_chat_sends_tools_and_reads_tool_calls_over_http():
    with FakeOpenAI(script(calls(("get_order_status", {"order_id": "ORD-100001"})))) as fake:
        reply = client(fake).chat([{"role": "user", "content": "Where is ORD-100001?"}],
                                  tools=[{"type": "function", "function": {"name": "get_order_status",
                                                                           "parameters": {"type": "object"}}}])
        sent = fake.requests[0]
    assert sent["tools"][0]["function"]["name"] == "get_order_status" and sent["temperature"] == 0.0
    assert reply.content == "" and reply.finish_reason == "tool_calls"
    assert [(c.name, c.arguments) for c in reply.tool_calls] == [("get_order_status", '{"order_id": "ORD-100001"}')]
    assert reply.usage["completion_tokens"] == 20


# ---------------- the agent ----------------

def test_native_agent_calls_a_tool_and_answers_from_its_result():
    steps = script(calls(("get_order_status", {"order_id": "ORD-100001"})),
                   lambda body: f"Your order: {last_tool_result(body)}")
    with FakeOpenAI(steps) as fake:
        run = ask(NativeToolAgent, fake, "Where is my order ORD-100001?")
        second = fake.requests[1]["messages"]
    assert run.stopped_reason == "answered" and "shipped" in run.answer.lower()
    assert run.tool_calls == ["get_order_status({'order_id': 'ORD-100001'}) -> OK"]
    assistant, tool = second[-2], second[-1]
    assert assistant["role"] == "assistant" and assistant["tool_calls"][0]["id"] == "call_1_0"
    assert tool["role"] == "tool" and tool["tool_call_id"] == "call_1_0" and "shipped" in tool["content"].lower()
    assert "tools" in fake.requests[0] and "{tool_menu}" not in second[0]["content"]


def test_two_tool_calls_in_one_reply_both_run_in_order():
    steps = script(calls(("get_order_status", {"order_id": "ORD-100001"}),
                         ("check_refund_eligibility", {"order_id": "ORD-100003"})),
                   "ORD-100001 is on its way; ORD-100003 can no longer be returned.")
    with FakeOpenAI(steps) as fake:
        run = ask(NativeToolAgent, fake, "Where is ORD-100001, and can I return ORD-100003?")
        tool_messages = [m for m in fake.requests[1]["messages"] if m["role"] == "tool"]
    assert [m["tool_call_id"] for m in tool_messages] == ["call_1_0", "call_1_1"]
    assert len(run.tool_calls) == 2 and len(fake.requests) == 2           # 1 call for both tools, 1 to answer


def test_json_prompting_needs_one_llm_call_per_tool():
    steps = script('{"tool": "get_order_status", "arguments": {"order_id": "ORD-100001"}}',
                   '{"tool": "check_refund_eligibility", "arguments": {"order_id": "ORD-100003"}}',
                   '{"answer": "ORD-100001 is on its way; ORD-100003 can no longer be returned."}')
    with FakeOpenAI(steps) as fake:
        run = ask(McpToolAgent, fake, "Where is ORD-100001, and can I return ORD-100003?")
        requests = fake.requests
    assert len(run.tool_calls) == 2 and len(requests) == 3
    assert "tools" not in requests[0] and "get_order_status" in requests[0]["messages"][0]["content"]   # menu as text
    assert requests[1]["messages"][-1]["role"] == "user"                                          # result as a user message
    assert requests[1]["messages"][-1]["content"].startswith("Tool result of get_order_status:")


def test_invalid_arguments_are_not_sent_to_the_server():
    steps = script(calls(("get_order_status", '{"order_id": "ORD-100001"')),          # cut off
                   calls(("get_order_status", {"order_id": "ORD-100001"})),
                   "It is on its way.")
    with FakeOpenAI(steps) as fake:
        run = ask(NativeToolAgent, fake, "Where is ORD-100001?")
        error = [m for m in fake.requests[1]["messages"] if m["role"] == "tool"][0]["content"]
    assert run.malformed == ["bad_arguments:get_order_status"]
    assert run.tool_calls[0] == "get_order_status(<invalid arguments>) -> NOT RUN"
    assert error.startswith("ERROR: the arguments were not valid JSON") and run.stopped_reason == "answered"


def test_a_tool_call_written_as_text_is_not_run_and_the_model_is_reminded():
    leaked = '{"name": "get_order_status", "arguments": {"order_id": "ORD-100001"}}'
    steps = script(leaked, calls(("get_order_status", {"order_id": "ORD-100001"})), "It is on its way.")
    with FakeOpenAI(steps) as fake:
        run = ask(NativeToolAgent, fake, "Where is ORD-100001?")
        reminder = fake.requests[1]["messages"][-1]
    assert run.malformed == ["tool_call_as_text"] and reminder == {"role": "user", "content": RETRY_TEXT}
    assert run.tool_calls == ["get_order_status({'order_id': 'ORD-100001'}) -> OK"]      # run once, properly
    assert run.answer == "It is on its way."


def test_unknown_tools_and_wrong_types_come_back_as_errors():
    steps = script(calls(("delete_order", {"order_id": "ORD-100001"}), ("sales_summary", {"days": "thirty"})),
                   "I cannot do that.")
    with FakeOpenAI(steps) as fake:
        run = ask(NativeToolAgent, fake, "Delete ORD-100001 and show sales")
        tool_messages = [m["content"] for m in fake.requests[1]["messages"] if m["role"] == "tool"]
    assert run.tool_calls == ["delete_order({'order_id': 'ORD-100001'}) -> ERROR",
                              "sales_summary({'days': 'thirty'}) -> ERROR"]
    assert tool_messages[0].startswith("ERROR: unknown tool 'delete_order'")
    assert tool_messages[1].startswith("ERROR:")                                         # the server's validation


def test_limits_still_hold():
    with FakeOpenAI(script("")) as fake:                                                # always empty
        run = ask(NativeToolAgent, fake, "Hello?")
        assert run.stopped_reason == "no_valid_reply" and run.malformed == ["empty_reply"] * 3
        assert len(fake.requests) == 3                                                  # 1 + max_retries
    same = calls(("get_order_status", {"order_id": "ORD-100001"}))
    with FakeOpenAI(script(same)) as fake:
        assert ask(NativeToolAgent, fake, "Where is ORD-100001?").stopped_reason == "repeated_call"
    six = calls(*[("sales_summary", {"days": d}) for d in range(1, 7)])
    with FakeOpenAI(script(six)) as fake:
        run = ask(NativeToolAgent, fake, "Sales?")
    assert run.stopped_reason == "max_steps" and len(run.tool_calls) == 5


def test_helpers():
    assert looks_like_a_tool_call('Sure! {"tool": "x", "arguments": {}}')
    assert looks_like_a_tool_call('{"name": "x", "parameters": {"a": 1}}')
    assert not looks_like_a_tool_call('Your order {ORD-100001} is on its way.')
    assert not looks_like_a_tool_call('{"answer": "hi"}')
    assert parse_arguments("") == ({}, "") and parse_arguments("[1]")[0] is None and parse_arguments("{bad")[0] is None


def test_chat_is_traced_with_its_tool_calls():
    tracer = Tracer()
    with FakeOpenAI(script(calls(("get_order_status", {"order_id": "ORD-100001"})))) as fake:
        traced = TracedLLMClient(client(fake), tracer)
        with tracer.span("agent", "t") as root:
            traced.chat([{"role": "user", "content": "q"}], tools=[{"type": "function", "function": {"name": "x"}}])
    span = [s for s in tracer.spans(root.trace_id) if s.kind == "llm"][0]
    assert span.name == "chat" and span.attributes["tools"] == 1
    assert span.attributes["tool_calls"] == 'get_order_status({"order_id": "ORD-100001"})'
    assert span.attributes["prompt_tokens"] > 100


def test_main_runs_both_agents_on_the_samples():
    import os
    import subprocess
    import sys
    from pathlib import Path
    folder = Path(__file__).resolve().parent.parent

    def reply(body):
        return "Native answer." if "tools" in body else '{"answer": "JSON answer."}'
    with FakeOpenAI(reply) as fake:
        env = {**os.environ, "BASE_URL": fake.url, "API_KEY": "test", "MODEL": "qwen2.5:3b"}
        out = subprocess.run([sys.executable, "main.py"], cwd=folder, env=env, capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    assert out.stdout.count("answer (answered): Native answer.") == 4
    assert out.stdout.count("answer (answered): JSON answer.") == 4
