"""
Tests for example 09 (Planner-Executor). They run WITHOUT Ollama.

Run from inside the example_09 folder:
    python3 -m pytest -q
"""
import json

import pytest
from pydantic import ValidationError

from planning import Plan, PlanExecuteAgent, Planner, PlanningFailed, Replanner, StepExecutor, StepRecord
from tools import AVAILABLE_TOOLS, NoResultsFound, ToolRegistry

REGISTRY = ToolRegistry(*AVAILABLE_TOOLS)


class FakeLLMClient:
    """Same send_prompt() as LLMClient. Returns scripted replies and records every call."""

    def __init__(self, *scripted_replies: str):
        self.scripted_replies = list(scripted_replies)
        self.calls = []

    def send_prompt(self, system_prompt, user_message, temperature=0.0, conversation_history=None):
        self.calls.append({"system": system_prompt, "user": user_message, "history": conversation_history or []})
        return self.scripted_replies.pop(0)


def plan(*steps: str) -> str:
    return json.dumps({"steps": list(steps)})


def call(tool: str, **arguments) -> str:
    return json.dumps({"tool": tool, "arguments": arguments})


# ---------------- Tools ----------------

def test_hotel_search_explains_what_exists_when_nothing_matches():
    with pytest.raises(NoResultsFound, match="Cheapest available: Hotel Pink Pearl at Rs. 1400"):
        REGISTRY.execute_tool("find_hotels", {"city": "Jaipur", "max_price_per_night": 1000})


def test_unknown_city_is_a_clear_error():
    with pytest.raises(ValueError, match="Known cities"):
        REGISTRY.execute_tool("list_attractions", {"city": "Goa"})


# ---------------- Plan model and planners ----------------

def test_plan_model_limits():
    with pytest.raises(ValidationError):
        Plan.model_validate({"steps": []})
    with pytest.raises(ValidationError):
        Plan.model_validate({"steps": ["step number one"] * 7})
    assert Plan.model_validate({"steps": ["  Find   hotels in Jaipur "]}).steps == ["Find hotels in Jaipur"]


def test_planner_asks_once_more_after_a_bad_plan():
    llm = FakeLLMClient("Sure, here is my plan: first travel, then hotel.", plan("Find travel options"))
    assert Planner(llm, REGISTRY).make_plan("trip").steps == ["Find travel options"]
    assert llm.calls[1]["history"][-1]["role"] == "assistant"


def test_planner_gives_up_after_two_bad_plans():
    with pytest.raises(PlanningFailed):
        Planner(FakeLLMClient("no", "still no"), REGISTRY).make_plan("trip")


def test_replanner_sees_the_failed_step():
    llm = FakeLLMClient(plan("Find hotels in Jaipur under Rs. 1500 per night"))
    failed = StepRecord("Find hotels under 1000", "find_hotels", {"city": "Jaipur"}, "Cheapest: Rs. 1400", False)
    Replanner(llm, REGISTRY).make_plan("trip", [failed])
    assert "FAILED: Cheapest: Rs. 1400" in llm.calls[0]["system"]


# ---------------- Step executor ----------------

def test_executor_runs_the_chosen_tool():
    record = StepExecutor(FakeLLMClient(call("list_attractions", city="Jaipur")), REGISTRY).execute("List attractions", [])
    assert record.succeeded and "Amber Fort" in record.result


@pytest.mark.parametrize("reply, reason", [
    ("not json", "not valid JSON"),
    (call("none"), "no suitable tool"),
    (call("book_hotel", city="Jaipur"), "no suitable tool"),
    (call("find_hotels", city="Jaipur", max_price_per_night=1000), "no hotel in Jaipur"),
    (call("find_hotels", town="Jaipur"), "bad arguments"),
])
def test_executor_turns_problems_into_failed_steps(reply, reason):
    record = StepExecutor(FakeLLMClient(reply), REGISTRY).execute("a step", [])
    assert not record.succeeded and reason in record.result


def test_executor_sees_earlier_results():
    llm = FakeLLMClient(call("calculate_expression", expression="2*900"))
    earlier = [StepRecord("Find travel", "get_travel_options", {}, "Shatabdi: Rs. 900 per person", True)]
    StepExecutor(llm, REGISTRY).execute("Add up the cost", earlier)
    assert "Shatabdi: Rs. 900 per person" in llm.calls[0]["system"]


# ---------------- The whole agent ----------------

def test_plan_runs_to_completion():
    llm = FakeLLMClient(
        plan("Find train options from Delhi to Jaipur", "Add up the train cost for 2 people both ways"),
        call("get_travel_options", from_city="Delhi", to_city="Jaipur"),
        call("calculate_expression", expression="900*2*2"),
        "Train for two, both ways: Rs. 3600.",
    )
    result = PlanExecuteAgent(llm, REGISTRY).run("trip cost")
    assert result.stop_reason == "completed" and len(result.plans) == 1
    assert [r.succeeded for r in result.records] == [True, True] and result.records[1].result == "3600"
    assert result.answer == "Train for two, both ways: Rs. 3600."


def test_failed_step_triggers_a_new_plan_that_uses_what_was_learnt():
    llm = FakeLLMClient(
        plan("Find hotels in Jaipur under Rs. 1000 per night", "Add up the hotel cost for 2 nights"),
        call("find_hotels", city="Jaipur", max_price_per_night=1000),                 # fails
        plan("Find hotels in Jaipur under Rs. 1500 per night (budget raised)", "Add up 2 nights"),
        call("find_hotels", city="Jaipur", max_price_per_night=1500),                 # succeeds
        call("calculate_expression", expression="1400*2"),
        "Cheapest hotel is Rs. 1400; your Rs. 1000 limit was raised.",
    )
    result = PlanExecuteAgent(llm, REGISTRY).run("cheap trip")
    assert result.stop_reason == "completed" and len(result.plans) == 2
    assert [r.succeeded for r in result.records] == [False, True, True]
    assert "Cheapest available: Hotel Pink Pearl" in llm.calls[2]["system"]     # re-planner saw the failure


def test_replanning_is_limited():
    always_fails = call("find_hotels", city="Jaipur", max_price_per_night=500)
    llm = FakeLLMClient(plan("Find hotels under 500"), always_fails,
                        plan("Find hotels under 600"), always_fails,
                        "Could not find a hotel.")
    result = PlanExecuteAgent(llm, REGISTRY, max_replans=1).run("very cheap trip")
    assert result.stop_reason == "max_replans" and len(result.plans) == 2
    assert "stopped early: max_replans" in llm.calls[-1]["system"]


def test_total_steps_are_limited():
    steps = [f"List attractions in Jaipur, pass {n}" for n in range(6)]
    replies = [plan(*steps)] + [call("list_attractions", city="Jaipur")] * 3 + ["report"]
    result = PlanExecuteAgent(FakeLLMClient(*replies), REGISTRY, max_total_steps=3).run("loop")
    assert result.stop_reason == "max_total_steps" and len(result.records) == 3
