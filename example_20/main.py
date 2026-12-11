"""
main.py: Example 20: the ShopEasy support flow as a graph, on two engines.

    --engine graphkit   (default) part 1: the engine written by hand
    --engine langgraph  part 2: the same nodes and wiring on LangGraph
                        (needs: pip install -r requirements-langgraph.txt)

    python3 main.py --offline ask "Please refund ORD-100001, the shoes do not fit" --ticket T1
    python3 main.py --offline resume T1 --approve --reviewer Meera --amount 2499
    python3 main.py history T1
    python3 main.py --offline continue T1          # after a crash: run the unfinished node again
    python3 main.py graph                          # the graph as Mermaid

--offline uses the scripted model (support/fake_model.py), so no Ollama is needed.
Without it, BASE_URL, API_KEY and MODEL come from .env (see .env_sample).
State lives in data/ (git-ignored): checkpoints.db (the graph) and shop.db (the refunds).
"""
import argparse
import json
import os
import sys
import uuid
from datetime import date
from pathlib import Path

from dotenv import load_dotenv

from graphkit import ThreadStateError
from support.build import build_app

HERE = Path(__file__).resolve().parent


def make_model(offline: bool):
    if offline:
        from support.fake_model import ScriptedModel
        return ScriptedModel()
    missing = [name for name in ("BASE_URL", "API_KEY", "MODEL") if not os.environ.get(name)]
    if missing:
        sys.exit(f"Set {', '.join(missing)} in example_20/.env (see .env_sample), or use --offline.")
    from llm import LLMClient
    return LLMClient(base_url=os.environ["BASE_URL"], api_key=os.environ["API_KEY"], model_name=os.environ["MODEL"])


def show(result) -> None:
    print(f"ticket {result.thread_id}: {result.status}")
    print("  path : " + " -> ".join(result.steps or ["(nothing new)"]))
    for note in result.state.trail:
        print(f"  trail: {note}")
    if result.status == "interrupted":
        print("  WAITING FOR A PERSON:")
        print("  " + json.dumps(result.interrupt, indent=2).replace("\n", "\n  "))
        print(f"  answer with: python3 main.py resume {result.thread_id} --approve|--reject "
              f"--reviewer NAME --amount {result.interrupt.get('amount')}")
    else:
        print(f"\n  REPLY: {result.state.reply}")


def main() -> int:
    load_dotenv(HERE / ".env")
    parser = argparse.ArgumentParser(description="Example 20: graph-based orchestration, by hand and on LangGraph")
    parser.add_argument("--offline", action="store_true", help="scripted model, no Ollama")
    parser.add_argument("--data", default=str(HERE / "data"))
    parser.add_argument("--engine", choices=["graphkit", "langgraph"], default="graphkit")
    parser.add_argument("--durability", choices=["sync", "async", "exit"], default="sync",
                        help="LangGraph only: when checkpoints are written (LangGraph's own default is async)")
    commands = parser.add_subparsers(dest="command", required=True)

    ask = commands.add_parser("ask", help="start a ticket")
    ask.add_argument("message")
    ask.add_argument("--ticket", default=None)
    ask.add_argument("--customer", default="C1042")
    ask.add_argument("--today", default=None, help="YYYY-MM-DD (default: today)")

    resume = commands.add_parser("resume", help="answer the approval question")
    resume.add_argument("ticket")
    choice = resume.add_mutually_exclusive_group(required=True)
    choice.add_argument("--approve", action="store_true")
    choice.add_argument("--reject", action="store_true")
    resume.add_argument("--reviewer", required=True)
    resume.add_argument("--amount", type=int, required=True, help="the amount you saw in the question")

    commands.add_parser("continue", help="run an unfinished ticket again (after a crash)").add_argument("ticket")
    commands.add_parser("history", help="every checkpoint of a ticket").add_argument("ticket")
    commands.add_parser("graph", help="print the graph as Mermaid")
    options = parser.parse_args()

    limit = int(os.environ.get("REFUND_LIMIT_RUPEES", "1000"))
    needs_model = options.command in ("ask", "resume", "continue")
    model = make_model(options.offline) if needs_model else None
    if options.engine == "langgraph":
        from lg_support.app import build_lg_app
        app, _ = build_lg_app(model, options.data, refund_limit=limit, durability=options.durability)
    else:
        app, _ = build_app(model, options.data, refund_limit=limit)

    try:
        if options.command == "ask":
            ticket = options.ticket or f"T-{uuid.uuid4().hex[:8]}"
            today = date.fromisoformat(options.today) if options.today else date.today()
            show(app.invoke({"ticket_id": ticket, "customer_id": options.customer,
                             "message": options.message, "today": today}, ticket))
        elif options.command == "resume":
            answer = {"decision": "approve" if options.approve else "reject",
                      "reviewer": options.reviewer, "amount": options.amount}
            show(app.resume(options.ticket, answer))
        elif options.command == "continue":
            show(app.invoke(None, options.ticket))
        elif options.command == "history":
            if options.engine == "langgraph":
                rows = [f"{step:>3}  {source:<14} -> {upcoming}" for step, source, upcoming in app.history(options.ticket)]
            else:
                rows = [f"{row.seq:>3}  {row.after_node:<14} -> {row.next_node:<14} {row.status}"
                        for row in app.checkpointer.history(options.ticket)]
            if not rows:
                print(f"no ticket {options.ticket}")
                return 1
            print("\n".join(rows))
        else:
            print(app.compiled.get_graph().draw_mermaid() if options.engine == "langgraph" else app.graph.to_mermaid())
    except (ThreadStateError, ValueError) as error:
        print(f"refused: {error}", file=sys.stderr)
        return 2
    finally:
        if hasattr(app, "close"):
            app.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
