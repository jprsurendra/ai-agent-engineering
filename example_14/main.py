"""
main.py: improve the agent with EXPERIMENTS: try prompt and tool-description variants,
measure each one with the eval from example 13, and keep only what really helps.

How to run (from inside this folder):
    cd example_14
    python3 main.py --list                         # the variants in experiments/variants/
    python3 main.py                                # all variants on the DEV split -> leaderboard + error analysis
    python3 main.py --repeat 3                     # more reliable numbers (finds flaky cases)
    python3 main.py --variant v0_baseline --variant v3_combined
    python3 main.py --confirm                      # also run baseline + winner on the held-out TEST split
    python3 main.py --suggest                      # an LLM proposes a new variant from the baseline's failures
    python3 main.py --show-trace <trace_id>
    python3 -m pytest -q                           # tests, no Ollama needed

Needs .env with BASE_URL, API_KEY and MODEL (optional SUGGEST_MODEL for --suggest).

The workflow:
    1. run all variants on dev      -> which variant is best, and WHY do the others fail?
    2. write a new variant          -> a folder with prompt.txt (+ variant.json)
    3. run again                    -> did it help?
    4. --confirm                    -> does it also help on cases we never tuned on?
    5. adopt the winner             -> copy its prompt to agent/prompts.py and its
                                       descriptions to shop_server/server.py docstrings
"""
import argparse
import json
import os
import sys
from pathlib import Path

import anyio
from dotenv import load_dotenv

from evaluation import load_cases
from experiments import (format_analysis, format_confirmation, format_leaderboard, load_variants, pick_winner,
                         run_variant, suggest_variant)
from llm import LLMClient
from mcp_client import McpToolbox
from observability import Tracer, format_trace
from shop_server import server

FOLDER = Path(__file__).resolve().parent
GOLDEN_SET = FOLDER / "evaluation" / "golden_set.jsonl"
REPORTS = FOLDER / "reports"
TRACES = FOLDER / "traces"
BASELINE_VARIANT = "v0_baseline"


def make_llm(model_variable: str = "MODEL") -> LLMClient:
    return LLMClient(base_url=os.environ["BASE_URL"], api_key=os.environ["API_KEY"],
                     model_name=os.environ.get(model_variable) or os.environ["MODEL"])


def dot(case_run) -> None:
    print("." if case_run.passed else "F", end="", flush=True)


async def run_experiments(options) -> int:
    names = options.variant or None
    if names and BASELINE_VARIANT not in names:
        names = [BASELINE_VARIANT] + names          # always compare against the baseline
    variants = load_variants(names)
    dev_cases = load_cases(GOLDEN_SET, split="dev")
    llm_client = make_llm()
    tracer = Tracer(TRACES)
    print(f"Model '{llm_client.model_name}', {len(dev_cases)} dev cases x {options.repeat}, "
          f"{len(variants)} variants\n")

    async with McpToolbox(server) as toolbox:
        results = []
        for variant in variants:
            print(f"  {variant.name:<24} ", end="")
            results.append(await run_variant(variant, dev_cases, "dev", llm_client, toolbox, tracer,
                                             repeat=options.repeat, on_result=dot))
            print(f"  {results[-1].summary['pass_rate']}%")

        print("\nDEV LEADERBOARD\n" + format_leaderboard(results, BASELINE_VARIANT))
        baseline = next(result for result in results if result.variant.name == BASELINE_VARIANT)
        winner = pick_winner(results)
        print(f"\nWinner on dev: {winner.variant.name}  ({winner.variant.description})")

        for result in (baseline, winner) if winner is not baseline else (baseline,):
            print(f"\nWHY {result.variant.name} FAILS (dev):\n{format_analysis(result.failures)}")
            for failure in result.failures[:5]:
                print(f"    {failure.case_id} run {failure.run_index}: {failure.detail[:90]}  [trace {failure.trace_id}]")

        exit_code = 0
        if options.confirm and winner is not baseline:
            test_cases = load_cases(GOLDEN_SET, split="test")
            print(f"\nConfirming on {len(test_cases)} held-out TEST cases ", end="")
            test_results = [await run_variant(result.variant, test_cases, "test", llm_client, toolbox, tracer,
                                              repeat=options.repeat, on_result=dot) for result in (baseline, winner)]
            text, holds = format_confirmation(*test_results)
            print("\n" + text)
            exit_code = 0 if holds else 1
        elif options.confirm:
            print("\nThe baseline is already the best on dev; nothing to confirm.")

        if options.suggest:
            try:
                path = suggest_variant(make_llm("SUGGEST_MODEL"), baseline.variant, baseline.failures)
                print(f"\nNew suggestion written to {path.relative_to(FOLDER)}  (review it, then run it with --variant)")
            except ValueError as error:
                print(f"\nSuggestion rejected: {error}")

    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "experiments_latest.json").write_text(
        json.dumps([result.summary for result in results], indent=2, ensure_ascii=False), encoding="utf-8")
    return exit_code


def main() -> None:
    parser = argparse.ArgumentParser(description="Prompt and tool-description experiments")
    parser.add_argument("--variant", action="append", help="run only this variant (repeatable)")
    parser.add_argument("--repeat", type=int, default=1, choices=range(1, 11), metavar="N")
    parser.add_argument("--confirm", action="store_true", help="check the winner on the held-out test split")
    parser.add_argument("--suggest", action="store_true", help="let an LLM propose a new variant")
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--show-trace", metavar="TRACE_ID")
    options = parser.parse_args()

    if options.list:
        for variant in load_variants():
            changed = f"  (descriptions for {len(variant.tool_descriptions)} tools)" if variant.tool_descriptions else ""
            print(f"{variant.name:<24} {variant.description}{changed}")
        return
    if options.show_trace:
        print(format_trace(Tracer(TRACES).spans(options.show_trace)))
        return
    load_dotenv()
    sys.exit(anyio.run(run_experiments, options))


if __name__ == "__main__":
    main()
