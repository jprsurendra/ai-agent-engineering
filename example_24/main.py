"""
main.py: Example 24: a data agent that writes pandas code and runs it outside our process.

    python3 main.py --offline ask "Which category had the highest revenue?"
    python3 main.py --offline eval                 # the 20 golden questions
    python3 main.py --offline eval --naive --no-checks   # plausible wrong code, nothing stops it
    python3 main.py --offline eval --naive         # ... the result checks refuse it
    python3 main.py --offline eval --naive --learns    # ... and the analyst fixes it after the feedback
    python3 main.py --offline eval --holdout --naive --learns   # new kinds of mistakes: checks miss them
    python3 main.py schema                         # what the model is told about the data
    python3 main.py levels                         # which sandbox levels work here
    python3 main.py --sandbox limits --offline ask "..."   # a weaker level, chosen on purpose

--offline uses the scripted analyst (agent/fake_model.py), so no Ollama is needed.
Without it, BASE_URL, API_KEY and MODEL come from .env (see .env_sample).
"""
import argparse
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

from agent.data_agent import DataAgent
from agent.answer_check import render
from agent.runner import LEVELS, SandboxRunner, SandboxUnavailable, available_levels
from agent.result_checks import ResultChecks
from agent.schema_card import load, schema_card
from evaluation.golden import GOLDEN, HOLDOUT
from evaluation.run_eval import report, run_eval

HERE = Path(__file__).resolve().parent
DATA = HERE / "dataset" / "orders.csv"


def make_model(offline: bool, naive: bool, learns: bool):
    if offline:
        from agent.fake_model import ScriptedAnalyst
        return ScriptedAnalyst(naive=naive, learns=learns)
    missing = [name for name in ("BASE_URL", "API_KEY", "MODEL") if not os.environ.get(name)]
    if missing:
        sys.exit(f"Set {', '.join(missing)} in example_24/.env (see .env_sample), or use --offline.")
    from llm import LLMClient
    return LLMClient(base_url=os.environ["BASE_URL"], api_key=os.environ["API_KEY"], model_name=os.environ["MODEL"])


def main() -> int:
    load_dotenv(HERE / ".env")
    parser = argparse.ArgumentParser(description="Example 24: code-executing data agent")
    parser.add_argument("--offline", action="store_true", help="scripted analyst, no Ollama")
    parser.add_argument("--naive", action="store_true", help="offline only: write plausible but wrong code")
    parser.add_argument("--learns", action="store_true", help="offline, with --naive: fix the code after feedback")
    parser.add_argument("--no-checks", action="store_true", help="switch off the business-rule result checks")
    parser.add_argument("--timeout", type=float, default=float(os.environ.get("CODE_TIMEOUT_SECONDS", "10")))
    parser.add_argument("--sandbox", choices=LEVELS, default=os.environ.get("SANDBOX_LEVEL", "docker"),
                        help="isolation level for the model's code (default docker; see redteam/run.py)")
    commands = parser.add_subparsers(dest="command", required=True)
    ask = commands.add_parser("ask")
    ask.add_argument("question")
    run = commands.add_parser("eval")
    run.add_argument("--only", nargs="*", help="golden ids, e.g. total_revenue aov")
    run.add_argument("--holdout", action="store_true", help="the 3 holdout questions instead of the 20")
    commands.add_parser("schema")
    commands.add_parser("levels", help="which sandbox levels work on this machine")
    options = parser.parse_args()

    card = schema_card(DATA)
    if options.command == "schema":
        print(card)
        return 0
    if options.command == "levels":
        print("available here: " + ", ".join(available_levels()))
        return 0
    try:
        runner = SandboxRunner(DATA, options.sandbox, options.timeout)
    except SandboxUnavailable as error:
        print(f"{error}\nBuild the image (docker build -t agent24-sandbox sandbox/), or choose a weaker level "
              f"ON PURPOSE with --sandbox (available: {', '.join(available_levels())}).", file=sys.stderr)
        return 2
    df = load(DATA)
    agent = DataAgent(make_model(options.offline, options.naive, options.learns), runner, card,
                      checks=None if options.no_checks else ResultChecks(df))
    if options.command == "eval":
        print(report(run_eval(agent, df, options.only, HOLDOUT if options.holdout else GOLDEN)))
        return 0
    answer = agent.ask(options.question)
    print(f"ANSWER ({answer.status}):\n{answer.answer}\n")
    if answer.code:
        print("CODE:\n" + answer.code + "\n")
    if answer.result and answer.status == "answered":
        print("RESULT:\n" + render(answer.result) + "\n")
    print("TRAIL:\n  " + "\n  ".join(answer.trail))
    return 0 if answer.status != "failed" else 1


if __name__ == "__main__":
    sys.exit(main())
