"""
main.py: EVALUATE the ShopEasy agent on a golden set, and TRACE every step.

How to run (from inside this folder):
    cd example_13
    python3 main.py                       # all cases once -> report, reports/latest.json, traces/
    python3 main.py --repeat 3            # each case 3 times -> finds FLAKY cases
    python3 main.py --case C04 --case C09 # only some cases
    python3 main.py --judge               # add the LLM-as-a-judge check (JUDGE_MODEL in .env, else MODEL)
    python3 main.py --save-baseline       # remember this result as reports/baseline.json
    python3 main.py --compare             # compare with the baseline; exit code 1 on a regression
    python3 main.py --min-pass-rate 80    # exit code 1 if the pass rate is lower (for CI)
    python3 main.py --show-trace <id>     # every step of one run
    python3 main.py --ask "Where is ORD-100001?"   # one question, then its trace
    python3 -m pytest -q                  # tests, no Ollama needed

The agent and the MCP server are the ones from example 11 (server in memory here).
Needs .env with BASE_URL, API_KEY and MODEL.

Typical loop: change something (prompt, model, tool description) -> python3 main.py --compare
"""
import argparse
import os
import sys
from pathlib import Path

import anyio
from dotenv import load_dotenv

from agent import McpToolAgent
from evaluation import EvalRunner, compare, format_report, load_cases, load_report, save_report, summarize
from llm import LLMClient
from mcp_client import McpToolbox
from observability import TracedLLMClient, TracedToolbox, Tracer, format_trace
from shop_server import server

FOLDER = Path(__file__).resolve().parent
GOLDEN_SET = FOLDER / "evaluation" / "golden_set.jsonl"
REPORTS = FOLDER / "reports"
TRACES = FOLDER / "traces"


def make_llm(model_variable: str = "MODEL") -> LLMClient:
    return LLMClient(base_url=os.environ["BASE_URL"], api_key=os.environ["API_KEY"],
                     model_name=os.environ.get(model_variable) or os.environ["MODEL"])


def print_progress(case_run) -> None:
    verdict = "PASS" if case_run.passed else "FAIL"
    failed = ", ".join(check.name for check in case_run.failed_checks())
    print(f"  {case_run.case_id} run {case_run.run_index}  {verdict}  {case_run.duration_ms / 1000:5.2f}s  "
          f"{len(case_run.tool_calls)} tool call(s)  {failed}")


async def evaluate(options) -> int:
    cases = load_cases(GOLDEN_SET)
    if options.case:
        cases = [case for case in cases if case.id in set(options.case)]
        if not cases:
            print("No case with that id.")
            return 2
    llm_client = make_llm()
    judge = make_llm("JUDGE_MODEL") if options.judge else None
    tracer = Tracer(TRACES)

    print(f"Evaluating model '{llm_client.model_name}' on {len(cases)} case(s) x {options.repeat}\n")
    async with McpToolbox(server) as toolbox:
        runner = EvalRunner(llm_client, toolbox, tracer, judge_llm_client=judge)
        runs = await runner.run_all(cases, repeat=options.repeat, on_result=print_progress)

    summary = summarize(runs, llm_client.model_name, options.repeat)
    print("\n" + format_report(summary))
    save_report(summary, REPORTS / "latest.json")
    exit_code = 0

    if options.save_baseline:
        save_report(summary, REPORTS / "baseline.json")
        print(f"\nSaved as baseline: {REPORTS / 'baseline.json'}")
    if options.compare:
        if not (REPORTS / "baseline.json").exists():
            print("\nNo baseline yet. Run once with --save-baseline.")
        else:
            text, got_worse = compare(summary, load_report(REPORTS / "baseline.json"))
            print("\n" + text)
            exit_code = 1 if got_worse else exit_code
    if options.min_pass_rate is not None and summary["pass_rate"] < options.min_pass_rate:
        print(f"\nPass rate {summary['pass_rate']}% is below the minimum {options.min_pass_rate}%")
        exit_code = 1
    return exit_code


async def ask_once(question: str) -> None:
    tracer = Tracer(TRACES)
    async with McpToolbox(server) as toolbox:
        agent = McpToolAgent(TracedLLMClient(make_llm(), tracer), TracedToolbox(toolbox, tracer))
        with tracer.span("agent", "ask", question=question) as root:
            run = await agent.ask(question)
            root.attributes["answer"] = run.answer
    print(f"\nAgent : {run.answer}\n\n{format_trace(tracer.spans(root.trace_id))}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate and trace the ShopEasy agent")
    parser.add_argument("--repeat", type=int, default=1, choices=range(1, 11), metavar="N")
    parser.add_argument("--case", action="append", help="run only this case id (can be repeated)")
    parser.add_argument("--judge", action="store_true")
    parser.add_argument("--save-baseline", action="store_true")
    parser.add_argument("--compare", action="store_true")
    parser.add_argument("--min-pass-rate", type=float)
    parser.add_argument("--show-trace", metavar="TRACE_ID")
    parser.add_argument("--ask", metavar="QUESTION")
    options = parser.parse_args()

    if options.show_trace:
        print(format_trace(Tracer(TRACES).spans(options.show_trace)))
        return
    load_dotenv()
    if options.ask:
        anyio.run(ask_once, options.ask)
        return
    sys.exit(anyio.run(evaluate, options))


if __name__ == "__main__":
    main()
