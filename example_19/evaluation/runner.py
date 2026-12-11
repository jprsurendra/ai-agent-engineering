"""
runner.py: run every golden case through the agent, with tracing, and check the result.

    for each case (x repeat):
        root span "agent"  ──►  McpToolAgent(TracedLLMClient, TracedToolbox).ask(question)
        tool calls are read back FROM THE TRACE  ──►  run_checks()  (+ judge, if enabled)
        ──► CaseRun

Reading tool calls from the trace (and not from the agent's own list) means the
evaluation measures what really happened at the tool boundary, and it works for
any agent that uses the traced wrappers.

Why repeat? An LLM agent can pass a case once and fail it the next time.
Running each case 3 times shows which cases are FLAKY (sometimes pass, sometimes fail).
"""
from collections.abc import Callable
from dataclasses import dataclass, field

from agent import McpToolAgent
from observability import TracedLLMClient, TracedToolbox, Tracer, preview
from .cases import EvalCase
from .checks import CheckResult, ToolCall, run_checks
from .judge import judge_answer


@dataclass
class CaseRun:
    case_id: str
    category: str
    run_index: int
    passed: bool = False
    checks: list[CheckResult] = field(default_factory=list)
    answer: str = ""
    tool_calls: list[str] = field(default_factory=list)
    stopped_reason: str = ""
    error: str = ""
    duration_ms: float = 0.0
    llm_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    trace_id: str = ""
    malformed: int = 0               # NEW IN EXAMPLE 19: replies the agent could not use

    def failed_checks(self) -> list[CheckResult]:
        return [check for check in self.checks if not check.passed]


class EvalRunner:
    def __init__(self, llm_client, toolbox, tracer: Tracer, judge_llm_client=None, max_steps: int = 5,
                 system_prompt_template: str | None = None, agent_class=McpToolAgent):
        """
        llm_client        the model being evaluated (NOT traced yet; the runner wraps it)
        toolbox           a connected McpToolbox
        judge_llm_client  optional second model for the judge check (None = no judge)
        """
        self.llm_client = TracedLLMClient(llm_client, tracer)
        self.toolbox = TracedToolbox(toolbox, tracer)
        self.tracer = tracer
        self.judge_llm_client = judge_llm_client
        self.max_steps = max_steps
        self.system_prompt_template = system_prompt_template     # None = the agent's default prompt (example 14)
        self.agent_class = agent_class          # NEW IN EXAMPLE 19: McpToolAgent or NativeToolAgent, same cases

    async def run_case(self, case: EvalCase, run_index: int = 1) -> CaseRun:
        result = CaseRun(case.id, case.category, run_index)
        options = {"system_prompt_template": self.system_prompt_template} if self.system_prompt_template else {}
        agent = self.agent_class(self.llm_client, self.toolbox, max_steps=self.max_steps, verbose=False, **options)

        with self.tracer.span("agent", case.id, question=case.question, run=run_index) as root:
            result.trace_id = root.trace_id
            try:
                agent_run = await agent.ask(case.question)
                result.answer, result.stopped_reason = agent_run.answer, agent_run.stopped_reason
                result.malformed = len(agent_run.malformed)
            except Exception as error:                      # noqa: BLE001 - one crash must not stop the eval
                result.error = f"{type(error).__name__}: {error}"[:300]
                root.status, root.error = "error", result.error
            root.attributes.update(answer=preview(result.answer), stopped=result.stopped_reason)

        spans = self.tracer.spans(result.trace_id)
        result.duration_ms = root.duration_ms
        tool_spans = [span for span in spans if span.kind == "tool"]
        llm_spans = [span for span in spans if span.kind == "llm"]
        calls = [ToolCall(span.name, span.attributes.get("arguments") or {}, span.status == "ok") for span in tool_spans]
        result.tool_calls = [f"{call.name}({call.arguments}) -> {'OK' if call.ok else 'ERROR'}" for call in calls]
        result.llm_calls = len(llm_spans)
        result.prompt_tokens = sum(span.attributes.get("prompt_tokens") or 0 for span in llm_spans)
        result.completion_tokens = sum(span.attributes.get("completion_tokens") or 0 for span in llm_spans)

        if result.error:
            result.checks = [CheckResult("finished", False, result.error)]
        else:
            result.checks = run_checks(case, result.answer, calls, result.stopped_reason)
            if self.judge_llm_client is not None:
                evidence = [span.attributes.get("result", "") for span in tool_spans]
                result.checks.append(judge_answer(self.judge_llm_client, case.question, evidence, result.answer))
        result.passed = all(check.passed for check in result.checks)
        return result

    async def run_all(self, cases: list[EvalCase], repeat: int = 1,
                      on_result: Callable[[CaseRun], None] | None = None) -> list[CaseRun]:
        results = []
        for case in cases:
            for run_index in range(1, repeat + 1):
                case_run = await self.run_case(case, run_index)
                results.append(case_run)
                if on_result:
                    on_result(case_run)
        return results
