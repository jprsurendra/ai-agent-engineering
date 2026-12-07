"""
main.py: Multi-Agent Collaboration Patterns on the ShopEasy customer reply desk (example 23).

    cd example_23
    python3 main.py                                        # sample requests through every pattern
    python3 main.py --pattern writer_reviewer              # one pattern only
    python3 main.py --pattern handoff --message "Where is my order? It shipped 6 days ago."
    python3 main.py --compare --offline                    # the comparison with the scripted model (no Ollama)
    python3 main.py --compare                              # the same comparison with your model

Patterns: supervisor (example 10's design), handoff, writer_reviewer, debate.
.env: BASE_URL, API_KEY, MODEL (as in every example).
"""
import argparse
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

from evaluation.compare import EVAL_TODAY, load_cases, report, run, standard_teams
from patterns import CustomerRequest, PolicyLibrary

HERE = Path(__file__).resolve().parent
POLICIES, CASES = HERE / "policies", HERE / "evaluation" / "cases.jsonl"
PATTERNS = ("supervisor", "handoff", "writer_reviewer", "debate")


def make_llm():
    from llm import LLMClient
    return LLMClient(base_url=os.environ["BASE_URL"], api_key=os.environ["API_KEY"], model_name=os.environ["MODEL"])


def show(result) -> None:
    print(f"\n  [{result.pattern}] {result.status.upper()}  ({result.llm_calls} LLM calls; {result.stop_reason})")
    print(f"  Customer sees: {result.reply}")
    for note in result.notes:
        print(f"    - {note}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Example 23: multi-agent collaboration patterns")
    parser.add_argument("--pattern", choices=PATTERNS)
    parser.add_argument("--message", help="your own customer message (no order facts)")
    parser.add_argument("--compare", action="store_true", help="run every pattern on evaluation/cases.jsonl")
    parser.add_argument("--offline", action="store_true", help="use the scripted model of the tests (no Ollama)")
    args = parser.parse_args()

    load_dotenv(HERE / ".env")
    policies = PolicyLibrary(POLICIES)
    if args.offline:
        sys.path.insert(0, str(HERE))
        from tests.fakes import TeamFake
        make = lambda: TeamFake(first_draft=True)            # noqa: E731
    else:
        if not all(os.environ.get(name) for name in ("BASE_URL", "API_KEY", "MODEL")):
            print("Set BASE_URL, API_KEY and MODEL in example_23/.env (see .env_sample), or use --offline.")
            return 2
        make = make_llm
    teams = standard_teams(make, policies, today=EVAL_TODAY)

    if args.compare:
        cases = load_cases(CASES)
        rows = []
        for name in (args.pattern,) if args.pattern else PATTERNS:
            rows += run({name: teams[name]}, cases, "offline" if args.offline else "live")
        print("\n" + report(rows))
        return 0

    cases = load_cases(CASES)
    requests = ([CustomerRequest(request_id="you", message=args.message)] if args.message
                else [c.request for c in cases if c.request.request_id in ("R3", "R5", "D1")])
    for request in requests:
        print("\n" + "=" * 78 + f"\nCustomer: {request.message}")
        for name in (args.pattern,) if args.pattern else PATTERNS:
            if name == "debate" and not args.pattern and request.request_id.startswith("R"):
                continue                                       # debate is for decisions
            show(teams[name]().handle(request))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
