"""
main.py: the ShopEasy agent with NATIVE function calling (example 19), next to the
JSON-prompting agent of examples 11-14, on the same MCP server.

How to run (from inside this folder):
    cd example_19
    python3 main.py "Where is my order ORD-100001?"            # native tools (default)
    python3 main.py --json "Where is my order ORD-100001?"     # JSON prompting, for comparison
    python3 main.py --tools                                    # the `tools` field the model receives
    python3 main.py                                            # a few sample questions with both agents
    python3 main.py --triage                                   # part 2: JSON prompting vs structured output
    python3 main.py --compare                                  # part 3: both agents on example 13's golden set
    python3 main.py --compare --split test --repeat 3          # held-out cases, 3 runs each (finds flaky cases)
    python3 -m pytest -q                                       # tests, no Ollama needed

Needs .env with BASE_URL, API_KEY and MODEL (see .env_sample). The model must support tools
in Ollama (qwen2.5 does; check `ollama show <model>` for "tools" under Capabilities).
"""
import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path

import anyio
from dotenv import load_dotenv

from agent import McpToolAgent, NativeToolAgent
from evaluation import compare_agents, format_comparison, load_cases
from observability import Tracer
from llm import LLMClient
from mcp_client import McpToolbox, openai_tools
from shop_server import server

FOLDER = Path(__file__).resolve().parent
GOLDEN_SET = FOLDER / "evaluation" / "golden_set.jsonl"
REPORTS = FOLDER / "reports"

SAMPLES = ["Where is my order ORD-100001?",
           "Where is ORD-100001, and can I return ORD-100003?",
           "What was our revenue in the last 30 days?",
           "How many days do I have to return an item?"]


def make_llm() -> LLMClient:
    missing = [name for name in ("BASE_URL", "API_KEY", "MODEL") if not os.environ.get(name)]
    if missing:
        sys.exit(f"Missing in .env: {', '.join(missing)} (copy .env_sample to .env)")
    return LLMClient(base_url=os.environ["BASE_URL"], api_key=os.environ["API_KEY"], model_name=os.environ["MODEL"])


async def run(options) -> None:
    if options.triage:
        from triage.measure import compare as compare_triage, format_comparison as format_triage
        print(format_triage(compare_triage(make_llm())))
        return
    async with McpToolbox(server) as toolbox:
        if options.compare:
            llm = make_llm()
            cases = load_cases(GOLDEN_SET, split=None if options.split == "all" else options.split)
            print(f"{len(cases)} cases x {options.repeat} run(s) per agent, model {llm.model_name}")
            results = await compare_agents(cases, llm, toolbox, Tracer(), repeat=options.repeat,
                                           on_result=lambda run: print("." if run.passed else "F", end="", flush=True))
            print("\n" + format_comparison(results))
            REPORTS.mkdir(exist_ok=True)
            path = REPORTS / f"agents_{datetime.now():%Y%m%d_%H%M%S}.json"
            path.write_text(json.dumps({r.kind: r.summary for r in results}, indent=2))
            print(f"\nSaved {path.relative_to(FOLDER)}")
            return
        if options.tools:
            print(json.dumps(openai_tools(toolbox), indent=2))
            return
        llm = make_llm()
        kinds = ["json"] if options.json else ["native"] if options.question else ["native", "json"]
        for question in options.question or SAMPLES:
            for kind in kinds:
                agent_class = McpToolAgent if kind == "json" else NativeToolAgent
                print(f"\n[{kind}] {question}")
                result = await agent_class(llm, toolbox, verbose=True).ask(question)
                extra = f", malformed: {result.malformed}" if getattr(result, "malformed", None) else ""
                print(f"   answer ({result.stopped_reason}{extra}): {result.answer}")


def main() -> None:
    parser = argparse.ArgumentParser(description="ShopEasy agent: native function calling vs JSON prompting")
    parser.add_argument("question", nargs="*")
    parser.add_argument("--json", action="store_true", help="use the JSON-prompting agent (examples 11-14)")
    parser.add_argument("--tools", action="store_true", help="print the tools field and exit")
    parser.add_argument("--triage", action="store_true", help="compare JSON prompting and structured output")
    parser.add_argument("--compare", action="store_true", help="both agents on the golden set")
    parser.add_argument("--split", choices=["dev", "test", "all"], default="dev")
    parser.add_argument("--repeat", type=int, default=1, choices=range(1, 11), metavar="N")
    options = parser.parse_args()
    options.question = [" ".join(options.question)] if options.question else []
    load_dotenv()
    anyio.run(run, options)


if __name__ == "__main__":
    main()
