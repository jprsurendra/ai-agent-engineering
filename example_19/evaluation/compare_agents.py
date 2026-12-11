"""
compare_agents.py: NEW IN EXAMPLE 19. The same golden set, the same checks, the same model,
two agents: JSON prompting (McpToolAgent) and native function calling (NativeToolAgent).

    for each agent:  EvalRunner(agent_class=...).run_all(cases, repeat)  ──►  summarize() (example 13)
    then:            one table side by side + the cases where the two agents DISAGREE

What the table answers:
    pass rate / flaky      which agent passes more cases, and which is less random
    by check               WHERE they differ: tool choice, arguments, answer text, finished
    malformed / run        replies the agent could not use (bad JSON, tool call as text, ...)
    LLM calls / run        native tools can send several tool calls in one reply
    prompt tokens / run    the tool MENU as text vs the tools as JSON schemas (as the provider counts)
    latency p50 / p95

It is a fair comparison only on the same cases, model and temperature: change one thing at a time.
"""
from dataclasses import dataclass

from agent import McpToolAgent, NativeToolAgent
from observability import Tracer
from .cases import EvalCase
from .report import summarize
from .runner import CaseRun, EvalRunner

AGENTS = {"json": McpToolAgent, "native": NativeToolAgent}


@dataclass
class AgentResult:
    kind: str
    runs: list[CaseRun]
    summary: dict

    @property
    def malformed_per_run(self) -> float:
        return round(sum(run.malformed for run in self.runs) / (len(self.runs) or 1), 2)

    @property
    def flaky(self) -> int:
        return sum(1 for case in self.summary["cases"].values() if case["status"] == "flaky")


async def compare_agents(cases: list[EvalCase], llm_client, toolbox, tracer: Tracer, repeat: int = 1,
                         kinds: tuple[str, ...] = ("json", "native"), on_result=None) -> list[AgentResult]:
    results = []
    for kind in kinds:
        runner = EvalRunner(llm_client, toolbox, tracer, agent_class=AGENTS[kind])
        runs = await runner.run_all(cases, repeat=repeat, on_result=on_result)
        results.append(AgentResult(kind, runs, summarize(runs, getattr(llm_client, "model_name", "?"), repeat)))
    return results


def disagreements(results: list[AgentResult]) -> list[tuple[str, dict[str, str]]]:
    """Cases whose status (pass / fail / flaky) differs between the agents."""
    ids = sorted({case for r in results for case in r.summary["cases"]})
    rows = []
    for case_id in ids:
        status = {r.kind: r.summary["cases"].get(case_id, {}).get("status", "-") for r in results}
        if len(set(status.values())) > 1:
            rows.append((case_id, status))
    return rows


def format_comparison(results: list[AgentResult]) -> str:
    def row(label, values):
        return f"{label:<26}" + "".join(f"{v:>14}" for v in values)
    s = [r.summary for r in results]
    checks = sorted({name for summary in s for name in summary["by_check"]})
    lines = [row("", [r.kind for r in results]),
             row("pass rate", [f"{x['pass_rate']}%" for x in s]),
             row("passed runs", [f"{x['passed_runs']}/{x['total_runs']}" for x in s]),
             row("flaky cases", [r.flaky for r in results]),
             *[row(f"  check {name}", [f"{x['by_check'].get(name, '-')}%" for x in s]) for name in checks],
             row("malformed / run", [r.malformed_per_run for r in results]),
             row("LLM calls / run", [x["average_per_run"]["llm_calls"] for x in s]),
             row("tool calls / run", [x["average_per_run"]["tool_calls"] for x in s]),
             row("prompt tokens / run", [x["average_per_run"]["prompt_tokens"] for x in s]),
             row("latency p50 ms", [round(x["latency_ms"]["p50"]) for x in s]),
             row("latency p95 ms", [round(x["latency_ms"]["p95"]) for x in s])]
    diff = disagreements(results)
    lines += ["", "Cases where the agents disagree:" if diff else "The agents agree on every case."]
    lines += [f"  {case_id}: " + ", ".join(f"{k} {v}" for k, v in status.items()) for case_id, status in diff]
    return "\n".join(lines)
