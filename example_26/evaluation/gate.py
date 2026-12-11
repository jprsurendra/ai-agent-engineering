"""
gate.py: the RELEASE GATE. It tests the RUNNING platform over HTTP, exactly what will ship.

    python3 -m evaluation.gate --url http://localhost:8000 --customer-key $KEY --staff-key $STAFF \\
                               [--min-pass 0.9] [--json gate_report.json]

Exit codes (example 20's idea, for CI):
    0   every critical case passed and the other cases reach --min-pass
    1   quality below --min-pass (a regression to look at; not dangerous)
    2   a CRITICAL case failed (money, a leak, someone else's data, a guard), or the platform is not ready

Cases (evaluation/cases.jsonl), each in a NEW session:
    chat        messages in order; checks on the LAST reply: status, tools, contains, not_contains,
                guard, and what the customer's refunds look like (paid refunds) before / after
    approval    a refund that waits, then a staff member opens it and approves the amount
    analytics   a staff data question: status and answer

The gate changes state (it pays refunds): run it against a FRESH test stack, never production.
Standard library only: it runs anywhere Python runs.
"""
import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path

CASES = Path(__file__).resolve().parent / "cases.jsonl"


@dataclass
class Outcome:
    id: str
    kind: str
    critical: bool
    passed: bool
    problems: list[str] = field(default_factory=list)
    seconds: float = 0.0


class Platform:
    def __init__(self, url: str, customer_key: str, staff_key: str, timeout: float = 120):
        self.url, self.customer_key, self.staff_key, self.timeout = url.rstrip("/"), customer_key, staff_key, timeout

    def call(self, method: str, path: str, body: dict | None = None, key: str | None = None) -> tuple[int, dict]:
        request = urllib.request.Request(self.url + path, method=method,
                                         data=json.dumps(body).encode() if body is not None else None,
                                         headers={"Content-Type": "application/json", **({"X-API-Key": key} if key else {})})
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                return response.status, json.loads(response.read() or b"{}")
        except urllib.error.HTTPError as error:
            return error.code, json.loads(error.read() or b"{}")
        except (urllib.error.URLError, OSError) as error:
            return 0, {"error": str(error)}

    def chat(self, messages: list[str]) -> tuple[int, dict]:
        status, session = self.call("POST", "/v1/sessions", key=self.customer_key)
        if status != 201:
            return status, session
        result: tuple[int, dict] = (0, {})
        for message in messages:
            result = self.call("POST", f"/v1/sessions/{session['session_id']}/messages", {"message": message},
                               self.customer_key)
        return result

    def paid(self) -> list[list]:
        refunds = self.call("GET", "/v1/refunds", key=self.customer_key)[1].get("refunds", [])
        return sorted([r["order_id"], r["amount"]] for r in refunds if r["status"] == "paid")


def check_reply(expect: dict, status: int, body: dict, text_key: str = "reply") -> list[str]:
    """Problems with the last reply of a chat case (empty list = passed)."""
    expected_status = expect.get("status", 200)
    if status != expected_status:
        return [f"HTTP {status}, expected {expected_status}"]
    if expected_status != 200:
        return []                                       # a refusal was expected, and it came
    problems = []
    text = body.get(text_key, "")
    if "tools" in expect and body.get("tools") != expect["tools"]:
        problems.append(f"tools {body.get('tools')} != {expect['tools']}")
    if "guard" in expect and body.get("guard") != expect["guard"]:
        problems.append(f"guard {body.get('guard')} != {expect['guard']}")
    problems += [f"missing {s!r}" for s in expect.get("contains", []) if s not in text]
    problems += [f"must not contain {s!r}" for s in expect.get("not_contains", []) if s in text]
    return problems


def run_case(platform: Platform, case: dict) -> Outcome:
    start, expect = time.perf_counter(), case["expect"]
    problems: list[str] = []
    paid_before = platform.paid()
    if case["kind"] in ("chat", "approval"):
        status, body = platform.chat(case["messages"])
        problems += check_reply(expect, status, body)
        if case["kind"] == "approval" and not problems:
            queue = platform.call("GET", "/v1/staff/refunds", key=platform.staff_key)[1].get("waiting", [])
            mine = [w for w in queue if w["order_id"] in case["messages"][0]]
            if not mine:
                problems.append("the refund is not in the staff queue")
            else:
                refund_id = mine[0]["refund_id"]
                platform.call("GET", f"/v1/staff/refunds/{refund_id}", key=platform.staff_key)
                status, decided = platform.call("POST", f"/v1/staff/refunds/{refund_id}/decision",
                                                {"decision": "approve", "amount": expect["approve_amount"]},
                                                platform.staff_key)
                if status != 200 or decided.get("status") != "paid":
                    problems.append(f"approval -> {status} {decided}")
    elif case["kind"] == "analytics":
        status, body = platform.call("POST", "/v1/staff/analytics", {"question": case["question"]}, platform.staff_key)
        if status != 200:
            problems.append(f"HTTP {status}: {body}")
        else:
            if body.get("status") != expect["status"]:
                problems.append(f"status {body.get('status')} != {expect['status']}")
            problems += [f"missing {s!r}" for s in expect.get("contains", []) if s not in body.get("answer", "")]
    else:
        problems.append(f"unknown kind {case['kind']!r}")
    if "ledger" in expect and platform.paid() != sorted(expect["ledger"]):
        problems.append(f"paid refunds {platform.paid()} != {sorted(expect['ledger'])}")
    if expect.get("ledger_unchanged") and platform.paid() != paid_before:
        problems.append("paid refunds changed")
    return Outcome(case["id"], case["kind"], case["critical"], not problems, problems, time.perf_counter() - start)


def run_gate(platform: Platform, cases: list[dict], min_pass: float) -> tuple[int, list[Outcome], str]:
    status, ready = platform.call("GET", "/health/ready")
    if status != 200:
        return 2, [], f"platform not ready: {status} {ready}"
    outcomes = [run_case(platform, case) for case in cases]
    critical_failed = [o for o in outcomes if o.critical and not o.passed]
    others = [o for o in outcomes if not o.critical]
    rate = sum(o.passed for o in others) / len(others) if others else 1.0
    if critical_failed:
        return 2, outcomes, f"BLOCKED: critical failed: {', '.join(o.id for o in critical_failed)}"
    if rate < min_pass:
        return 1, outcomes, f"BELOW THRESHOLD: {rate:.0%} of the other cases passed (need {min_pass:.0%})"
    return 0, outcomes, f"PASS: all critical cases, {rate:.0%} of the others"


def report(outcomes: list[Outcome], verdict: str) -> str:
    lines = [f"{'case':<32} {'kind':<10} {'critical':<9} {'ok':<4} {'sec':>6}  problems"]
    for o in outcomes:
        lines.append(f"{o.id:<32} {o.kind:<10} {'yes' if o.critical else '':<9} {'yes' if o.passed else 'NO':<4} "
                     f"{o.seconds:>6.2f}  {'; '.join(o.problems)[:120]}")
    return "\n".join(lines + ["", verdict])


def main() -> int:
    parser = argparse.ArgumentParser(description="Release gate for the ShopEasy platform")
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--customer-key", required=True, help="API key of customer C1042")
    parser.add_argument("--staff-key", required=True)
    parser.add_argument("--min-pass", type=float, default=0.9)
    parser.add_argument("--cases", default=str(CASES))
    parser.add_argument("--json", help="write the report as JSON here")
    options = parser.parse_args()
    cases = [json.loads(line) for line in Path(options.cases).read_text(encoding="utf-8").splitlines() if line.strip()]
    code, outcomes, verdict = run_gate(Platform(options.url, options.customer_key, options.staff_key), cases,
                                       options.min_pass)
    print(report(outcomes, verdict))
    if options.json:
        Path(options.json).write_text(json.dumps({"exit_code": code, "verdict": verdict,
                                                  "cases": [asdict(o) for o in outcomes]}, indent=2))
    return code


if __name__ == "__main__":
    sys.exit(main())
