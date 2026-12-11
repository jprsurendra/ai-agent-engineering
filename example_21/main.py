"""
main.py: the DURABLE support desk (example 21). Every command is its own process: that is the
point. A refund request waits in SQLite until a colleague decides, then any process resumes it.

    cd example_21
    python3 main.py message --offline --as asha "Please refund Rs 2499 for ORD-100001, the shoes do not fit"
    python3 main.py approvals                          # what waits for a person
    python3 main.py show A-xxxxxxxxxx --as ravi        # the review screen (part 3); approving needs this first
    python3 main.py approve A-xxxxxxxxxx --as ravi     # four-eyes: asha cannot approve her own request
    python3 main.py reject  A-xxxxxxxxxx --as ravi --note "already refunded by bank transfer"
    python3 main.py resume --offline                   # continue every decided workflow
    python3 main.py work --offline                     # one worker pass: sweep + recover + resume (part 2)
    python3 main.py recover --offline                  # only: take over workflows whose worker died
    python3 main.py sweep                              # only: expire approvals nobody decided in time
    python3 main.py outbox                             # the replies customers get after the decision
    python3 main.py journal W-xxxxxxxxxx               # what happened, in order
    python3 main.py audit                              # every approval: who, how long, did money move
    python3 main.py stats                              # waiting times, decisions per approver, fast approvals
    python3 -m pytest -q                               # tests, no Ollama needed

Files: data/desk.db (workflows, approvals, journal, outbox) and data/shop.db (the refunds that
really happened). .env: BASE_URL, API_KEY, MODEL (not needed with --offline), REFUND_LIMIT_RUPEES,
APPROVAL_TTL_HOURS (default 24), LEASE_SECONDS (default 120: how long a worker may be silent
before another worker takes its workflow over).
"""
import argparse
import os
import sys
import time
from pathlib import Path

from dotenv import load_dotenv

import json

from workflow import DecisionRefused, SqliteShop, WorkflowStore, build_durable_desk
from workflow.review import audit_rows, build_view, format_view, metrics

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"


def make_llm(offline: bool):
    if offline:
        sys.path.insert(0, str(HERE))
        from tests.fakes import GullibleFake
        return GullibleFake()
    missing = [n for n in ("BASE_URL", "API_KEY", "MODEL") if not os.environ.get(n)]
    if missing:
        sys.exit(f"Set {', '.join(missing)} in example_21/.env (see .env_sample), or use --offline.")
    from llm import LLMClient
    return LLMClient(base_url=os.environ["BASE_URL"], api_key=os.environ["API_KEY"], model_name=os.environ["MODEL"])


def open_store(options) -> WorkflowStore:
    Path(options.db).parent.mkdir(parents=True, exist_ok=True)
    hours = float(os.environ.get("APPROVAL_TTL_HOURS", "24"))
    lease = float(os.environ.get("LEASE_SECONDS", "120"))
    return WorkflowStore(options.db, approval_ttl_seconds=hours * 3600, lease_seconds=lease)


def desk(options, store):
    Path(options.shop_db).parent.mkdir(parents=True, exist_ok=True)
    limit = int(os.environ.get("REFUND_LIMIT_RUPEES", "5000"))
    return build_durable_desk(make_llm(options.offline), store, SqliteShop(options.shop_db),
                              staff_id=getattr(options, "staff", None) or "desk", refund_limit=limit)



def main() -> int:
    parser = argparse.ArgumentParser(description="Example 21: durable human-in-the-loop support desk")
    parser.add_argument("--db", default=str(DATA / "desk.db"))
    parser.add_argument("--shop-db", default=str(DATA / "shop.db"))
    commands = parser.add_subparsers(dest="command", required=True)

    message = commands.add_parser("message", help="a customer message (may pause for approval)")
    message.add_argument("text")
    message.add_argument("--customer", default="C1042")
    message.add_argument("--order")
    message.add_argument("--attachment")
    message.add_argument("--as", dest="staff", required=True, help="your staff id: who started this")
    message.add_argument("--offline", action="store_true")

    listing = commands.add_parser("approvals", help="pending approvals (or --all)")
    listing.add_argument("--all", action="store_true")
    one = commands.add_parser("show", help="the review screen; with --as it counts as opened by you")
    one.add_argument("approval_id")
    one.add_argument("--as", dest="staff")
    commands.add_parser("audit")
    commands.add_parser("stats")
    for name in ("approve", "reject"):
        decide = commands.add_parser(name)
        decide.add_argument("approval_id")
        decide.add_argument("--as", dest="staff", required=True, help="your staff id")
        decide.add_argument("--note", default="")
    resume = commands.add_parser("resume", help="continue decided workflows")
    resume.add_argument("workflow_id", nargs="?")
    resume.add_argument("--offline", action="store_true")
    for name, text in (("recover", "take over workflows whose worker died"),
                       ("work", "one worker pass: sweep, recover, resume")):
        worker = commands.add_parser(name, help=text)
        worker.add_argument("--offline", action="store_true")
    commands.add_parser("sweep", help="expire approvals nobody decided in time")
    outbox = commands.add_parser("outbox")
    outbox.add_argument("--customer")
    journal = commands.add_parser("journal")
    journal.add_argument("workflow_id")

    options = parser.parse_args()
    load_dotenv(HERE / ".env")
    store = open_store(options)

    if options.command == "message":
        reply = desk(options, store).start(options.customer, options.text, order_id=options.order,
                                           attachment=options.attachment)
        print(f"[{reply.status}] {reply.text}")
        if reply.approval_id:
            print(f"approval {reply.approval_id} is waiting for a colleague")
    elif options.command == "approvals":
        shop = SqliteShop(options.shop_db)
        items = store.approvals(None if options.all else "pending")
        print("\n\n".join(format_view(build_view(store, shop, a.id), time.time()) for a in items)
              or "nothing waits for a person")
    elif options.command == "show":
        view = build_view(store, SqliteShop(options.shop_db), options.approval_id)
        if view is None:
            print("not found")
            return 1
        if options.staff:
            try:
                store.record_view(options.approval_id, options.staff)
            except DecisionRefused as refused:
                print(f"refused: {refused.code}")
                return 1
        print(format_view(view, time.time()))
        if not options.staff:
            print("  (not recorded as opened: add --as <your staff id> before you approve)")
    elif options.command == "audit":
        for row in audit_rows(store, SqliteShop(options.shop_db)):
            print(json.dumps(row))
    elif options.command == "stats":
        print(json.dumps(metrics(store, SqliteShop(options.shop_db), time.time()), indent=2))
    elif options.command in ("approve", "reject"):
        try:
            approval = store.decide(options.approval_id, options.staff, approve=options.command == "approve",
                                    note=options.note)
        except DecisionRefused as refused:
            print(f"refused: {refused.code}")
            return 1
        print(f"{approval.id}: {approval.status} by {approval.decided_by}. Run 'resume' to continue it.")
    elif options.command == "resume":
        ids = [options.workflow_id] if options.workflow_id else store.ready_to_resume()
        worker = desk(options, store) if ids else None
        for workflow_id in ids:
            reply = worker.resume(workflow_id)
            print(f"{workflow_id}: " + (f"[{reply.status}] {reply.text}" if reply else "nothing to resume"))
        if not ids:
            print("nothing to resume")
    elif options.command == "sweep":
        expired = store.sweep()
        print(f"expired: {', '.join(expired)}" if expired else "nothing expired")
    elif options.command in ("recover", "work"):
        if options.command == "work":
            for approval_id in store.sweep():
                print(f"{approval_id}: expired")
        stale, ready = store.stale(), (store.ready_to_resume() if options.command == "work" else [])
        worker = desk(options, store) if stale or ready else None
        for workflow_id in stale:
            reply = worker.recover(workflow_id)
            print(f"{workflow_id}: recovered " + (f"[{reply.status}] {reply.text}" if reply else "by another worker"))
        for workflow_id in ready:
            reply = worker.resume(workflow_id)
            print(f"{workflow_id}: " + (f"[{reply.status}] {reply.text}" if reply else "taken by another worker"))
        if not stale and not ready:
            print("nothing to do")
    elif options.command == "outbox":
        for workflow_id, customer, text in store.outbox(options.customer):
            print(f"{workflow_id} -> {customer}: {text}")
    elif options.command == "journal":
        for event, detail in store.journal(options.workflow_id):
            print(f"{event:<18} {detail}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
