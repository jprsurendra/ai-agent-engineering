"""
compare.py: measures the two engines on the SAME graph with the scripted model.

    python3 compare.py                 # graphkit only (no LangGraph installed)
    python3 compare.py --tickets 200   # both, if langgraph is installed

What it measures, per engine:
    code        lines of engine code we own (no blank lines, comments or docstrings)
    time        milliseconds per ticket (median and 95th percentile), refund path with an
                approval pause and resume, and a plain order-status path
    storage     checkpoint rows and bytes on disk per ticket

The model is scripted (no LLM), so the time is ENGINE + SQLite overhead only. With a real
model one LLM call takes 0.5-10 seconds; compare those numbers with these.
"""
import argparse
import ast
import io
import statistics
import tempfile
import time
import tokenize
from datetime import date
from pathlib import Path

from support.build import build_app
from support.fake_model import ScriptedModel

HERE = Path(__file__).resolve().parent
TODAY = date(2026, 12, 8)


def code_lines(*paths: Path) -> int:
    """Lines that hold code: no blank lines, no comments, no docstrings."""
    total = 0
    for path in paths:
        source = path.read_text(encoding="utf-8")
        doc_lines = set()
        for node in ast.walk(ast.parse(source)):
            body = getattr(node, "body", None)
            if isinstance(body, list) and body and isinstance(body[0], ast.Expr) \
                    and isinstance(getattr(body[0], "value", None), ast.Constant) and isinstance(body[0].value.value, str):
                doc_lines.update(range(body[0].lineno, body[0].end_lineno + 1))
        lines = set()
        for token in tokenize.generate_tokens(io.StringIO(source).readline):
            if token.type not in (tokenize.COMMENT, tokenize.NL, tokenize.NEWLINE, tokenize.INDENT,
                                  tokenize.DEDENT, tokenize.ENDMARKER):
                lines.update(range(token.start[0], token.end[0] + 1))
        total += len(lines - doc_lines)
    return total


def run_tickets(app, count: int, prefix: str) -> dict:
    refund, status = [], []
    for i in range(count):
        base = {"customer_id": "C1042", "today": TODAY}
        start = time.perf_counter()
        app.invoke({**base, "ticket_id": f"{prefix}R{i}", "message": "Please refund ORD-100001"}, f"{prefix}R{i}")
        app.resume(f"{prefix}R{i}", {"decision": "reject", "reviewer": "Meera", "amount": 2499})   # reject: no payment
        refund.append((time.perf_counter() - start) * 1000)
        start = time.perf_counter()
        app.invoke({**base, "ticket_id": f"{prefix}S{i}", "message": "Where is my order ORD-100003?"}, f"{prefix}S{i}")
        status.append((time.perf_counter() - start) * 1000)
    return {"refund": refund, "status": status}


def summary(values: list[float]) -> str:
    ordered = sorted(values)
    return f"{statistics.median(ordered):6.2f} / {ordered[int(len(ordered) * 0.95) - 1]:6.2f}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tickets", type=int, default=100)
    count = parser.parse_args().tickets

    engines = {"graphkit": lambda d: build_app(ScriptedModel(), d)}
    owned = {"graphkit": code_lines(HERE / "graphkit/engine.py", HERE / "graphkit/checkpoint.py")}
    try:
        from lg_support.app import build_lg_app
        for mode in ("sync", "async"):
            engines[f"langgraph ({mode})"] = lambda d, m=mode: build_lg_app(ScriptedModel(), d, durability=m)
            owned[f"langgraph ({mode})"] = code_lines(HERE / "lg_support/app.py")
    except ImportError:
        print("langgraph is not installed: measuring graphkit only\n")

    print(f"{count} refund tickets (pause + resume) and {count} order-status tickets per engine\n")
    print(f"{'engine':<18} {'own code':>8}   {'refund ms (median / p95)':>25}   {'status ms':>15}   "
          f"{'rows/ticket':>11}   {'bytes/ticket':>12}")
    for name, build in engines.items():
        with tempfile.TemporaryDirectory() as folder:
            app, _ = build(folder)
            run_tickets(app, 5, "warm")                                  # warm up: imports, first SQLite pages
            times = run_tickets(app, count, "")
            if hasattr(app, "close"):
                app.close()
                rows, path = _lg_rows(Path(folder)), Path(folder) / "lg_checkpoints.db"
            else:
                rows, path = _graphkit_rows(Path(folder)), Path(folder) / "checkpoints.db"
            size = sum(p.stat().st_size for p in path.parent.glob(path.name + "*"))
            tickets = 2 * (count + 5)
            print(f"{name:<18} {owned[name]:>8}   {summary(times['refund']):>25}   {summary(times['status']):>15}   "
                  f"{rows / tickets:>11.1f}   {size / tickets:>12,.0f}")


def _graphkit_rows(folder: Path) -> int:
    import sqlite3
    db = sqlite3.connect(folder / "checkpoints.db")
    try:
        return db.execute("SELECT COUNT(*) FROM checkpoints").fetchone()[0]
    finally:
        db.close()


def _lg_rows(folder: Path) -> int:
    import sqlite3
    db = sqlite3.connect(folder / "lg_checkpoints.db")
    try:
        return db.execute("SELECT COUNT(*) FROM checkpoints").fetchone()[0]
    finally:
        db.close()


if __name__ == "__main__":
    main()
