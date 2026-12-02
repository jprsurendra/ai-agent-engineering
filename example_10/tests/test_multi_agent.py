"""
Tests for example 10 (Multi-Agent Supervisor). They run WITHOUT Ollama.

Run from inside the example_10 folder:
    python3 -m pytest -q
"""
import json

import pytest

from agents import (AgentTask, OrderSupportAgent, PolicyAgent, SalesAnalyticsAgent, SpecialistAgent,
                    SupervisorAgent)
from agents.prompts import NO_SPECIALIST_REPLY
from tools import ToolRegistry


class FakeLLMClient:
    """Same send_prompt() as LLMClient. Returns scripted replies and records every call."""

    def __init__(self, *scripted_replies: str):
        self.scripted_replies = list(scripted_replies)
        self.calls = []

    def send_prompt(self, system_prompt, user_message, temperature=0.0, conversation_history=None):
        self.calls.append({"system": system_prompt, "user": user_message})
        return self.scripted_replies.pop(0)


def routing(*tasks: tuple[str, str]) -> str:
    return json.dumps({"tasks": [{"agent": agent, "instruction": text} for agent, text in tasks]})


def call(tool: str, **arguments) -> str:
    return json.dumps({"tool": tool, "arguments": arguments})


def make_supervisor(llm) -> SupervisorAgent:
    return SupervisorAgent(llm, [OrderSupportAgent(llm), SalesAnalyticsAgent(llm), PolicyAgent(llm)])


# ---------------- Least privilege ----------------

def test_each_specialist_sees_only_its_own_tools():
    llm = FakeLLMClient()
    assert set(OrderSupportAgent(llm).tool_registry.registered_tools) == {"get_order_status", "check_refund_eligibility"}
    assert set(SalesAnalyticsAgent(llm).tool_registry.registered_tools) == {"sales_summary", "top_products"}
    assert set(PolicyAgent(llm).tool_registry.registered_tools) == {"search_policies"}


def test_specialist_refuses_a_tool_that_belongs_to_another_agent():
    llm = FakeLLMClient(call("sales_summary", days=30))
    report = OrderSupportAgent(llm).handle(AgentTask("order_support", "show sales", "show sales"))
    assert not report.succeeded and report.tool_calls == []


def test_specialist_must_describe_itself():
    class Nameless(SpecialistAgent):
        pass

    with pytest.raises(ValueError):
        Nameless(FakeLLMClient(), ToolRegistry())


# ---------------- Specialists ----------------

def test_specialist_answers_from_its_tool_result():
    llm = FakeLLMClient(call("get_order_status", order_id="ORD-100001"), "It is shipped.")
    report = OrderSupportAgent(llm).handle(AgentTask("order_support", "status of ORD-100001", "where is it?"))
    assert report.succeeded and report.answer == "It is shipped."
    assert "Tool result: ORD-100001 (Bluetooth headphones): shipped" in llm.calls[1]["user"]


def test_not_found_is_a_real_answer_and_bad_arguments_are_a_failure():
    missing = OrderSupportAgent(FakeLLMClient(call("get_order_status", order_id="ORD-999999"))).handle(
        AgentTask("order_support", "status", "status"))
    assert missing.succeeded and missing.answer == "there is no order ORD-999999"

    bad = OrderSupportAgent(FakeLLMClient(call("get_order_status", order_id="12345"))).handle(
        AgentTask("order_support", "status", "status"))
    assert not bad.succeeded and "ORD-100001" in bad.answer


def test_policy_search_finds_the_right_section():
    llm = FakeLLMClient(call("search_policies", query="return window days"), "10 days.")
    PolicyAgent(llm).handle(AgentTask("policy", "return window", "return window"))
    assert "[returns_and_refunds.md > Return window]" in llm.calls[1]["user"]


# ---------------- Supervisor ----------------

def test_supervisor_splits_work_and_combines_reports():
    llm = FakeLLMClient(
        routing(("order_support", "status of ORD-100001"), ("policy", "how many days to return an item")),
        call("get_order_status", order_id="ORD-100001"), "ORD-100001 is shipped.",
        call("search_policies", query="return window"), "Returns are allowed for 10 days.",
        "Your order is on the way, and you can return it within 10 days of delivery.",
    )
    result = make_supervisor(llm).handle("Where is ORD-100001 and how long can I return it?")
    assert [report.agent for report in result.reports] == ["order_support", "policy"]
    synthesis = llm.calls[-1]["system"]
    assert "[order_support] (OK)" in synthesis and "[policy] (OK)" in synthesis
    assert result.answer.startswith("Your order is on the way")


def test_unknown_agent_is_dropped_and_others_still_run():
    llm = FakeLLMClient(routing(("flight_booking", "book a flight"), ("sales_analytics", "revenue last 30 days")),
                        call("sales_summary", days=30), "Revenue was good.", "Here are the sales.")
    result = make_supervisor(llm).handle("Book a flight and show sales")
    assert result.dropped_tasks == ["flight_booking: book a flight"]
    assert [report.agent for report in result.reports] == ["sales_analytics"]


def test_one_failing_specialist_does_not_stop_the_others():
    llm = FakeLLMClient(routing(("order_support", "status of order 12345"), ("policy", "refund time")),
                        call("get_order_status", order_id="12345"),
                        call("search_policies", query="refund timeline"), "5-7 working days.",
                        "Refunds take 5-7 working days; I could not find order 12345.")
    result = make_supervisor(llm).handle("Where is order 12345 and how long do refunds take?")
    assert [report.succeeded for report in result.reports] == [False, True]
    assert "[order_support] (COULD NOT COMPLETE)" in llm.calls[-1]["system"]


def test_nothing_to_route_gives_a_fixed_reply_without_more_llm_calls():
    llm = FakeLLMClient(routing())
    result = make_supervisor(llm).handle("Book me a flight to Goa")
    assert result.answer == NO_SPECIALIST_REPLY and len(llm.calls) == 1


def test_unusable_routing_is_retried_once():
    llm = FakeLLMClient("I think the order agent", routing(("sales_analytics", "top 3 products in 30 days")),
                        call("top_products", days=30, limit=3), "Chargers sold most.", "Top sellers: ...")
    result = make_supervisor(llm).handle("Top products?")
    assert [report.agent for report in result.reports] == ["sales_analytics"]


def test_routing_plan_is_limited_to_four_tasks():
    llm = FakeLLMClient(routing(*[("policy", f"question number {n}") for n in range(5)]),
                        routing(*[("policy", f"question number {n}") for n in range(5)]))
    result = make_supervisor(llm).handle("five things")
    assert result.tasks == [] and result.answer == NO_SPECIALIST_REPLY
