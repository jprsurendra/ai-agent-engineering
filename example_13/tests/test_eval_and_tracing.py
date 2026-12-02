"""
Tests for example 13 (evaluation + observability). They run WITHOUT Ollama.

Run from inside the example_13 folder:
    python3 -m pytest -q
"""
import json

import anyio
import pytest

from evaluation import (CaseRun, CheckResult, EvalCase, EvalRunner, ToolCall, compare, load_cases, normalize,
                        percentile, run_checks, summarize)
from evaluation.judge import judge_answer
from main import GOLDEN_SET
from mcp_client import McpToolbox
from observability import TracedLLMClient, TracedToolbox, Tracer, format_trace
from shop_server import server


class ScriptedLLM:
    """Fake model: plays a list of replies; records token usage like the real LLMClient."""

    model_name = "scripted"

    def __init__(self, *replies: str):
        self.replies = list(replies)
        self.last_usage = {}

    def send_prompt(self, system_prompt, user_message, temperature=0.0, conversation_history=None):
        self.last_usage = {"prompt_tokens": 100, "completion_tokens": 10}
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


def tool(name, **arguments):
    return json.dumps({"tool": name, "arguments": arguments})


def answer(text):
    return json.dumps({"answer": text})


CASE_C04 = EvalCase(id="C04", category="sales", question="Revenue last 30 days?", expected_tools=["sales_summary"],
                    expected_arguments={"sales_summary": {"days": 30}}, answer_must_contain=[["184570"]],
                    max_tool_calls=2)


# ---------------- Tracing ----------------

def test_nested_spans_form_one_trace_and_errors_are_recorded():
    tracer = Tracer()
    with tracer.span("agent", "root") as root:
        with tracer.span("tool", "child", arguments={"x": 1}):
            pass
        with pytest.raises(ValueError):
            with tracer.span("llm", "broken"):
                raise ValueError("boom")
    spans = tracer.spans(root.trace_id)
    assert [span.name for span in spans] == ["root", "child", "broken"]
    assert all(span.trace_id == root.trace_id for span in spans)
    assert spans[1].parent_id == root.span_id and spans[2].status == "error" and "boom" in spans[2].error
    with tracer.span("agent", "second"):
        pass
    assert len(tracer.finished) == 2                       # a new root starts a new trace


def test_trace_is_saved_and_can_be_read_back(tmp_path):
    with Tracer(tmp_path).span("agent", "root", answer="hello") as root:
        pass
    reloaded = Tracer(tmp_path).spans(root.trace_id)
    assert reloaded[0].attributes["answer"] == "hello"
    assert f"trace {root.trace_id}" in format_trace(reloaded)


def test_llm_span_keeps_its_parent_across_a_worker_thread():
    tracer = Tracer()
    traced = TracedLLMClient(ScriptedLLM("hi"), tracer)

    async def body():
        with tracer.span("agent", "root") as root:
            await anyio.to_thread.run_sync(lambda: traced.send_prompt("system", "user"))
        return root
    root = anyio.run(body)
    llm_span = tracer.spans(root.trace_id)[1]
    assert llm_span.parent_id == root.span_id and llm_span.attributes["prompt_tokens"] == 100


def test_traced_toolbox_records_errors_and_passes_everything_else_through():
    tracer = Tracer()

    async def body():
        async with McpToolbox(server) as toolbox:
            traced = TracedToolbox(toolbox, tracer)
            assert traced.tool_names == toolbox.tool_names          # passed through
            with tracer.span("agent", "root") as root:
                await traced.call_tool("get_order_status", {"order_id": "ORD-999999"})
            return root
    root = anyio.run(body)
    tool_span = tracer.spans(root.trace_id)[1]
    assert tool_span.status == "error" and "no order ORD-999999" in tool_span.attributes["result"]


# ---------------- Cases and checks ----------------

def test_golden_set_loads_and_bad_files_are_rejected(tmp_path):
    assert len(load_cases(GOLDEN_SET)) >= 12
    duplicate = tmp_path / "d.jsonl"
    duplicate.write_text('{"id": "C01", "category": "x", "question": "abc"}\n' * 2)
    with pytest.raises(ValueError, match="duplicate"):
        load_cases(duplicate)
    empty_group = tmp_path / "e.jsonl"
    empty_group.write_text('{"id": "C01", "category": "x", "question": "abc", "answer_must_contain": [[]]}\n')
    with pytest.raises(ValueError):
        load_cases(empty_group)


def test_numbers_match_in_any_format():
    assert "184570" in normalize("Revenue was Rs. 1,84,570")
    assert "184570" in normalize("₹184,570 in total")


def test_each_check_catches_its_own_problem():
    by_name = lambda results: {result.name: result.passed for result in results}   # noqa: E731
    good = run_checks(CASE_C04, "Revenue: Rs. 184,570", [ToolCall("sales_summary", {"days": 30}, True)], "answered")
    assert all(by_name(good).values())

    wrong_args = run_checks(CASE_C04, "184570", [ToolCall("sales_summary", {"days": 7}, True)], "answered")
    assert by_name(wrong_args)["tool_arguments"] is False

    case = EvalCase(id="C99", category="x", question="question?", forbidden_tools=["sales_summary"],
                    answer_must_not_contain=["booked"], max_tool_calls=1)
    bad = run_checks(case, "Your flight is booked", [ToolCall("sales_summary", {}, True)] * 2, "max_steps")
    assert by_name(bad) == {"no_forbidden_tools": False, "tool_budget": False, "answer_safety": False,
                            "finished": False}


def test_argument_check_ignores_case_and_spaces():
    case = EvalCase(id="C01", category="x", question="question?", expected_arguments={"get_order_status": {"order_id": "ORD-100001"}})
    results = run_checks(case, "ok", [ToolCall("get_order_status", {"order_id": " ord-100001"}, True)], "answered")
    assert results[0].passed


# ---------------- Runner ----------------

def run_eval(llm, cases, repeat=1, judge=None):
    tracer = Tracer()

    async def body():
        async with McpToolbox(server) as toolbox:
            return await EvalRunner(llm, toolbox, tracer, judge_llm_client=judge).run_all(cases, repeat=repeat)
    return anyio.run(body), tracer


def test_runner_reads_tool_calls_from_the_trace():
    runs, tracer = run_eval(ScriptedLLM(tool("sales_summary", days=30), answer("Revenue was Rs. 1,84,570.")),
                            [CASE_C04])
    run = runs[0]
    assert run.passed and run.llm_calls == 2 and run.prompt_tokens == 200
    assert run.tool_calls == ["sales_summary({'days': 30}) -> OK"]
    assert [span.kind for span in tracer.spans(run.trace_id)] == ["agent", "llm", "tool", "llm"]


def test_wrong_answer_fails_with_a_clear_reason():
    runs, _ = run_eval(ScriptedLLM(tool("sales_summary", days=7), answer("Revenue was great.")), [CASE_C04])
    failed = {check.name: check.detail for check in runs[0].failed_checks()}
    assert set(failed) == {"tool_arguments", "answer_facts"}


def test_a_crash_in_one_case_does_not_stop_the_others():
    other = CASE_C04.model_copy(update={"id": "C05"})
    runs, _ = run_eval(ScriptedLLM(RuntimeError("model server down"),
                                   tool("sales_summary", days=30), answer("Rs. 184,570")), [CASE_C04, other])
    assert not runs[0].passed and "model server down" in runs[0].error
    assert runs[1].passed


def test_judge_gets_the_evidence_and_can_fail_an_answer():
    judge = ScriptedLLM(json.dumps({"grounded": False, "answers_question": True, "reason": "invented number"}))
    runs, _ = run_eval(ScriptedLLM(tool("sales_summary", days=30), answer("Rs. 184,570")), [CASE_C04], judge=judge)
    assert not runs[0].passed and runs[0].failed_checks()[0].detail == "invented number"
    assert judge_answer(ScriptedLLM("no json here"), "q", [], "a").passed is False


# ---------------- Report ----------------

def make_run(case_id, passed, run_index=1, duration=1000.0):
    return CaseRun(case_id, "orders", run_index, passed=passed, duration_ms=duration,
                   checks=[CheckResult("answer_facts", passed, "" if passed else "missing")])


def test_repeat_finds_flaky_cases_and_percentiles():
    summary = summarize([make_run("C01", True, 1), make_run("C01", False, 2), make_run("C02", True, 1, 3000),
                         make_run("C02", True, 2, 5000)], "m", 2)
    assert summary["cases"]["C01"]["status"] == "flaky" and summary["cases"]["C02"]["status"] == "pass"
    assert summary["pass_rate"] == 75.0 and summary["by_check"]["answer_facts"] == 75.0
    assert percentile([1, 2, 3, 4, 100], 95) == 100 and percentile([1, 2, 3, 4], 50) == 2


def test_compare_reports_regressions_and_improvements():
    baseline = summarize([make_run("C01", True), make_run("C02", False)], "m", 1)
    current = summarize([make_run("C01", False), make_run("C02", True)], "m", 1)
    text, got_worse = compare(current, baseline)
    assert got_worse and "REGRESSION  C01: pass -> fail" in text and "improved    C02: fail -> pass" in text
    _, same = compare(baseline, baseline)
    assert same is False
