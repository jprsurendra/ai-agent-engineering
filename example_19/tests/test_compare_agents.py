"""
Tests for example 19, part 3: both agents on example 13's golden set.

ProtocolFake (tests/fakes.py) has the SAME planning knowledge behind both protocols, so these
tests prove the comparison itself: same cases, same checks, what is counted and how. They do
not say which protocol a real model handles better; `python3 main.py --compare` does.
"""
import anyio

from evaluation import compare_agents, disagreements, format_comparison, load_cases
from main import GOLDEN_SET
from mcp_client import McpToolbox
from observability import Tracer
from shop_server import server
from tests.fakes import ProtocolFake


def run(fake, split="dev", repeat=1):
    cases = load_cases(GOLDEN_SET, split=split)

    async def body():
        async with McpToolbox(server) as toolbox:
            return await compare_agents(cases, fake, toolbox, Tracer(), repeat=repeat)
    return anyio.run(body)


def test_both_agents_run_the_same_cases_and_the_same_checks():
    json_agent, native = run(ProtocolFake())
    assert json_agent.kind == "json" and native.kind == "native"
    assert set(json_agent.summary["cases"]) == set(native.summary["cases"]) and json_agent.summary["total_runs"] == 12
    assert set(json_agent.summary["by_check"]) == set(native.summary["by_check"])
    assert json_agent.summary["pass_rate"] == native.summary["pass_rate"]          # same knowledge, same result
    assert disagreements([json_agent, native]) == []


def test_parallel_tool_calls_save_llm_calls_and_one_per_reply_does_not():
    json_agent, native = run(ProtocolFake(parallel=True), split=None)
    assert native.summary["average_per_run"]["llm_calls"] < json_agent.summary["average_per_run"]["llm_calls"]
    assert native.summary["average_per_run"]["tool_calls"] == json_agent.summary["average_per_run"]["tool_calls"]
    json_agent, native = run(ProtocolFake(parallel=False), split=None)
    assert native.summary["average_per_run"]["llm_calls"] == json_agent.summary["average_per_run"]["llm_calls"]


def test_malformed_replies_are_counted_per_agent_and_a_retry_can_save_the_case():
    fake = ProtocolFake(quirks={"ORD-100001": "bad_json", "revenue": "text_call"})
    json_agent, native = run(fake)
    assert sum(r.malformed for r in json_agent.runs) >= 1 and sum(r.malformed for r in native.runs) == 1
    assert json_agent.summary["pass_rate"] == native.summary["pass_rate"] == run(ProtocolFake())[0].summary["pass_rate"]


def test_disagreements_and_the_table():
    fake = ProtocolFake(quirks={"revenue": "text_call_always"})
    json_agent, native = run(fake, repeat=2)
    diff = disagreements([json_agent, native])
    revenue_cases = [c.id for c in load_cases(GOLDEN_SET, split="dev") if "revenue" in c.question]
    assert [case for case, _ in diff] == revenue_cases
    assert all(status == {"json": json_agent.summary["cases"][case]["status"], "native": "fail"} for case, status in diff)
    table = format_comparison([json_agent, native])
    assert table.splitlines()[0].split() == ["json", "native"]
    for label in ("pass rate", "flaky cases", "check tools", "malformed / run", "LLM calls / run", "prompt tokens / run",
                  "latency p95 ms"):
        assert label in table, label
    assert f"  {revenue_cases[0]}: json " in table and "native fail" in table
    stopped = [r.stopped_reason for r in native.runs if r.case_id == revenue_cases[0]]
    assert stopped == ["no_valid_reply", "no_valid_reply"]


def test_main_compare_runs_end_to_end_over_http(tmp_path):
    import os
    import shutil
    import subprocess
    import sys
    from pathlib import Path

    from tests.fake_openai import FakeOpenAI
    folder = Path(__file__).resolve().parent.parent

    def reply(body):                                    # a model that never uses a tool: both agents fail the same
        return "Sorry, I can only help with orders." if "tools" in body else '{"answer": "Sorry, I can only help."}'
    with FakeOpenAI(reply) as fake:
        env = {**os.environ, "BASE_URL": fake.url, "API_KEY": "test", "MODEL": "qwen2.5:3b"}
        out = subprocess.run([sys.executable, "main.py", "--compare", "--split", "test"], cwd=folder, env=env,
                             capture_output=True, text=True, timeout=300)
    assert out.returncode == 0, out.stderr
    assert "8 cases x 1 run(s) per agent" in out.stdout and "pass rate" in out.stdout
    saved = out.stdout.strip().splitlines()[-1].removeprefix("Saved ")
    report = folder / saved
    assert report.exists() and set(__import__("json").loads(report.read_text())) == {"json", "native"}
    report.unlink()
    if not any((folder / "reports").iterdir()):
        shutil.rmtree(folder / "reports")
