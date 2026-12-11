"""
Tests for example_04 (the agents of examples 01-03). They run WITHOUT Ollama: a fake LLM returns scripted replies.

Run from inside the example_04 folder:
    python3 -m pytest -q
"""
from datetime import date

import pytest

from agents import BaseAgent, MultiStepAgent, SingleToolAgent, ToolWithArgumentsAgent
from tools import AVAILABLE_TOOLS, ToolRegistry, select_tools
from tools.safe_calculator import calculate_safely


class FakeLLMClient:
    """
    Has the same send_prompt() method as LLMClient, so the agents accept it.
    Returns the scripted replies in order and remembers every user message.
    """

    def __init__(self, *scripted_replies: str):
        self.scripted_replies = list(scripted_replies)
        self.received_messages = []

    def send_prompt(self, system_prompt: str, user_message: str, temperature: float = 0.0) -> str:
        self.received_messages.append(user_message)
        return self.scripted_replies.pop(0)


def all_tools():
    """The same registry main.py gives to every agent."""
    return ToolRegistry(*AVAILABLE_TOOLS)


# ---------------- Tools and registry ----------------

def test_every_tool_name_is_unique():
    names = [tool["tool_name"] for tool in AVAILABLE_TOOLS]
    assert len(names) == len(set(names))


def test_all_tools_fit_in_one_registry():
    assert len(ToolRegistry(*AVAILABLE_TOOLS).registered_tools) == len(AVAILABLE_TOOLS)


def test_select_tools_rejects_typos():
    with pytest.raises(ValueError):
        select_tools("flip_a_coin", "flip_coin")


def test_menu_hides_arguments_for_tools_without_input():
    menu = ToolRegistry(*AVAILABLE_TOOLS).build_tool_menu_for_llm()
    assert "- flip_a_coin: use when the user wants a coin toss (heads or tails)\n" in menu
    assert '"number_of_digits"' in menu


def test_today_date_has_no_time_part():
    assert ToolRegistry(*AVAILABLE_TOOLS).execute_tool("get_today_date").startswith(date.today().isoformat() + " (")


def test_base_agent_is_abstract():
    with pytest.raises(TypeError):
        BaseAgent(FakeLLMClient(), all_tools())


# ---------------- Example 01 ----------------

def test_example1_runs_the_tool_the_llm_chose():
    llm = FakeLLMClient("`Flip_A_Coin`.", "It is Heads!")
    assert SingleToolAgent(llm, all_tools()).answer_question("Toss a coin") == "It is Heads!"
    assert "(Tool result: " in llm.received_messages[-1]


def test_example1_menu_shows_only_tools_without_arguments():
    menu = all_tools().build_tool_menu_for_llm(include_arguments=False, only_tools_without_arguments=True)
    assert "flip_a_coin" in menu and "get_today_date" in menu
    assert "calculate_expression" not in menu and "generate_otp" not in menu


def test_example1_refuses_tools_that_need_arguments():
    llm = FakeLLMClient("calculate_expression", "I can't do that.")  # exists, but needs input
    SingleToolAgent(llm, all_tools()).answer_question("2+2?")
    assert "(Tool result: " not in llm.received_messages[-1]


def test_example1_ignores_unknown_tools():
    llm = FakeLLMClient("delete_all_files", "No.")
    SingleToolAgent(llm, all_tools()).answer_question("Delete everything")
    assert "(Tool result: " not in llm.received_messages[-1]


# ---------------- Example 02 ----------------

def test_example2_passes_arguments_to_the_tool():
    llm = FakeLLMClient('Sure! {"tool": "calculate_expression", "arguments": {"expression": "345×876"}}', "ok")
    ToolWithArgumentsAgent(llm, all_tools()).answer_question("345 × 876?")
    assert "(Tool result: 302220)" in llm.received_messages[-1]


def test_example2_turns_bad_arguments_into_an_error_message():
    llm = FakeLLMClient('{"tool": "generate_otp", "arguments": {"number_of_digits": 50}}', "ok")
    ToolWithArgumentsAgent(llm, all_tools()).answer_question("50 digit OTP")
    assert "between 4 and 10" in llm.received_messages[-1]


# ---------------- Example 03 ----------------

def test_example3_chains_tools_and_recovers_from_errors():
    today = date.today().isoformat()
    llm = FakeLLMClient(
        '{"tool": "get_today_date", "arguments": {}}',
        f'{{"tool": "days_between_dates", "arguments": {{"start_date": "{today}", "end_date": "25 Dec"}}}}',
        f'{{"tool": "days_between_dates", "arguments": {{"start_date": "{today}", "end_date": "{today}"}}}}',
        '{"tool": "finish", "arguments": {}}',
        "0 days.",
    )
    MultiStepAgent(llm, all_tools()).answer_question("How many days until today?")
    final_message = llm.received_messages[-1]
    assert "Error: dates must look like" in final_message
    assert final_message.strip().endswith("-> 0")


def test_example3_stops_on_repeated_call():
    same_call = '{"tool": "get_today_date", "arguments": {}}'
    llm = FakeLLMClient(same_call, same_call, "answer")
    MultiStepAgent(llm, all_tools()).answer_question("date?")
    assert llm.scripted_replies == []


def test_example3_stops_at_max_steps():
    replies = [f'{{"tool": "calculate_expression", "arguments": {{"expression": "{n}+1"}}}}' for n in range(3)]
    llm = FakeLLMClient(*replies, "answer")
    MultiStepAgent(llm, all_tools(), max_steps=3).answer_question("keep going")
    assert "stopped before it was complete" in llm.received_messages[-1]


def test_safe_calculator_blocks_code():
    assert calculate_safely("12*(3+4)") == "84"
    assert calculate_safely("__import__('os')").startswith("Error")
    assert calculate_safely("9**9**9") == "Error: exponent too large"
