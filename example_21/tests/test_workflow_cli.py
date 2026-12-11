"""
Example 21, part 1, across PROCESSES: every step is a separate `python3 main.py ...` process,
like a real desk where the customer, the approver and the worker never share memory.
"""
import os
import re
import sqlite3
import subprocess
import sys
from pathlib import Path

FOLDER = Path(__file__).resolve().parent.parent


def cli(tmp_path, *args):
    env = {k: v for k, v in os.environ.items() if k not in ("BASE_URL", "API_KEY", "MODEL")}
    out = subprocess.run([sys.executable, "main.py", "--db", str(tmp_path / "desk.db"),
                          "--shop-db", str(tmp_path / "shop.db"), *args],
                         cwd=FOLDER, capture_output=True, text=True, env=env, timeout=120)
    return out.returncode, out.stdout + out.stderr


def paid(tmp_path):
    with sqlite3.connect(tmp_path / "shop.db") as db:
        return db.execute("SELECT order_id, amount FROM refunds").fetchall()


def test_pause_decide_and_resume_in_separate_processes(tmp_path):
    code, out = cli(tmp_path, "message", "--offline", "--as", "asha", "--order", "ORD-100001",
                    "Please refund Rs 2499 for ORD-100001, the shoes do not fit")
    assert code == 0 and "[waiting_approval]" in out
    approval = re.search(r"approval (A-\w+) is waiting", out).group(1)
    workflow = re.search(r"reference (W-\w+)", out).group(1)

    code, out = cli(tmp_path, "approvals")
    assert approval in out and "refund Rs 2499 for ORD-100001" in out and "requested by:    asha" in out
    assert cli(tmp_path, "resume", "--offline")[1].strip() == "nothing to resume"        # nobody decided yet

    code, out = cli(tmp_path, "approve", approval, "--as", "asha")
    assert code == 1 and "refused: own_request" in out                                    # four-eyes
    code, out = cli(tmp_path, "approve", approval, "--as", "ravi")
    assert code == 1 and "refused: not_viewed" in out                                     # part 3: look first
    assert "WARNINGS:        none" in cli(tmp_path, "show", approval, "--as", "ravi")[1]
    code, out = cli(tmp_path, "approve", approval, "--as", "ravi")
    assert code == 0 and f"{approval}: approved by ravi" in out
    assert paid(tmp_path) == []                                                            # approved is not paid

    code, out = cli(tmp_path, "resume", "--offline")
    assert code == 0 and f"{workflow}: [answered]" in out and "Your refund has been started." in out
    assert paid(tmp_path) == [("ORD-100001", 2499)]
    assert cli(tmp_path, "resume", "--offline")[1].strip() == "nothing to resume"
    assert paid(tmp_path) == [("ORD-100001", 2499)]                                       # once

    code, out = cli(tmp_path, "outbox", "--customer", "C1042")
    assert f"{workflow} -> C1042: Thank you for contacting ShopEasy." in out
    code, out = cli(tmp_path, "journal", workflow)
    assert [line.split()[0] for line in out.strip().splitlines()] == ["started", "waiting_approval", "approved",
                                                                      "resumed", "done"]
    assert "nothing waits for a person" in cli(tmp_path, "approvals")[1]
    assert "APPROVED" in cli(tmp_path, "show", approval)[1]


def test_reject_needs_a_note_and_the_customer_is_told(tmp_path):
    out = cli(tmp_path, "message", "--offline", "--as", "asha", "Please refund Rs 599 for ORD-100002")[1]
    approval = re.search(r"approval (A-\w+)", out).group(1)
    code, out = cli(tmp_path, "reject", approval, "--as", "ravi")
    assert code == 1 and "refused: note_required" in out
    assert cli(tmp_path, "reject", approval, "--as", "ravi", "--note", "duplicate request")[0] == 0
    out = cli(tmp_path, "resume", "--offline")[1]
    assert "passed your refund request to a colleague" in out and paid(tmp_path) == []
    assert "note: duplicate request" in cli(tmp_path, "show", approval)[1]
