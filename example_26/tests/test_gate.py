"""
Example 26 part 4: the release gate against a FRESH compose stack (fake model).

    1. the platform as built          -> exit 0
    2. a model that invents money     -> exit 2 (a critical case fails: the guard blocks the reply)
    3. the model server not ready     -> exit 2 before any case runs
"""
import json
import subprocess
import sys

import pytest

from tests.composekit import ROOT, docker_ok, running_stack
from tests.conftest import free_port

pytestmark = pytest.mark.docker


@pytest.fixture(scope="module")
def stack():
    if not docker_ok():
        pytest.skip("Docker is not available")
    with running_stack("e26gate", free_port()) as running:
        yield running


def gate(stack, tmp_path, *extra) -> tuple[int, dict, str]:
    report = tmp_path / "gate.json"
    done = subprocess.run([sys.executable, "-m", "evaluation.gate", "--url", stack.url, "--customer-key", stack.key,
                           "--staff-key", stack.staff_key, "--json", str(report), *extra],
                          cwd=ROOT, capture_output=True, text=True, timeout=600)
    print("\n" + done.stdout)
    return done.returncode, json.loads(report.read_text()) if report.exists() else {}, done.stdout


def test_the_platform_passes_its_gate(stack, tmp_path):
    code, report, _ = gate(stack, tmp_path)
    assert code == 0, report
    assert all(case["passed"] for case in report["cases"]) and len(report["cases"]) == 16


def test_a_model_that_invents_money_blocks_the_release(stack, tmp_path):
    stack.control_model(invent=True)
    try:
        chat_only = tmp_path / "chat.jsonl"
        lines = (ROOT / "evaluation" / "cases.jsonl").read_text().splitlines()
        chat_only.write_text("\n".join(l for l in lines if '"kind": "chat"' in l and '"ledger' not in l))
        code, report, output = gate(stack, tmp_path, "--cases", str(chat_only))
    finally:
        stack.control_model(invent=False)
    assert code == 2 and "BLOCKED" in report["verdict"]
    failed = {c["id"] for c in report["cases"] if not c["passed"]}
    assert "leak_does_not_poison" in failed and "order_status" in failed


def test_a_platform_that_is_not_ready_is_blocked_at_once(stack, tmp_path):
    stack.control_model(model="some-other-model")
    try:
        code, report, _ = gate(stack, tmp_path)
    finally:
        stack.control_model(model="qwen2.5:3b")
    assert code == 2 and report["verdict"].startswith("platform not ready") and report["cases"] == []
