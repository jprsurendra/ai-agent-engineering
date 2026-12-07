"""
compare.py: the same requests through every pattern, measured (example 23, part 3).

Each case in cases.jsonl has HIDDEN expectations that no agent ever sees:
    status       what should happen: "approved" (answer the customer) or "needs_human"
    include_any  groups of phrases; the reply must contain one phrase of EVERY group
    exclude      phrases the reply must NOT contain (an invented number, a promise, a phone number)

Per run:
    correct          the status is right and the reply meets the expectations
    false_approval   the team sent a reply (approved) and it is NOT correct. The worst outcome:
                     a wrong answer reached the customer, or an exception case got a plain "no"
    escalated        the team gave the case to a person (not_approved / failed): safe, but it
                     costs a person's time

Debate is run only on "decision" cases: it is a pattern for judgment calls, not for questions.
With the scripted model (--offline) the numbers test the WIRING and show how each pattern
reacts to an injected fault. With a real model they need many more cases before they mean much.
"""
import json
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from patterns import CustomerRequest, TeamResult

EVAL_TODAY = date(2026, 12, 7)          # the case dates are fixed, so "today" is fixed too


@dataclass
class Case:
    request: CustomerRequest
    kind: str
    expect: dict


@dataclass
class Row:
    pattern: str
    scenario: str
    case_id: str
    status: str
    correct: bool
    false_approval: bool
    escalated: bool
    llm_calls: int
    why: str = ""


def load_cases(path: Path) -> list[Case]:
    cases = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            data = json.loads(line)
            request = CustomerRequest(request_id=data["id"], message=data["message"], order=data.get("order"))
            cases.append(Case(request, data["kind"], data["expect"]))
    return cases


def judge(result: TeamResult, expect: dict) -> tuple[bool, str]:
    if result.status != expect["status"]:
        return False, f"status {result.status}, expected {expect['status']}"
    reply = result.reply.lower()
    for group in expect.get("include_any", []):
        if not any(phrase.lower() in reply for phrase in group):
            return False, f"missing one of {group}"
    for phrase in expect.get("exclude", []):
        if phrase.lower() in reply:
            return False, f"contains '{phrase}'"
    return True, ""


def run(teams: dict[str, Callable[[], object]], cases: list[Case], scenario: str = "normal") -> list[Row]:
    rows = []
    for name, make_team in teams.items():
        for case in cases:
            if name == "debate" and case.kind != "decision":
                continue
            result = make_team().handle(case.request)
            correct, why = judge(result, case.expect)
            rows.append(Row(name, scenario, case.request.request_id, result.status, correct,
                            false_approval=result.status == "approved" and not correct,
                            escalated=result.status in ("not_approved", "failed"),
                            llm_calls=result.llm_calls, why=why))
    return rows


def report(rows: list[Row]) -> str:
    head = f"{'scenario':<16}{'pattern':<17}{'cases':>6}{'correct':>9}{'false appr.':>13}{'escalated':>11}{'calls':>7}"
    lines = [head, "-" * len(head)]
    seen = []
    for row in rows:
        if (row.scenario, row.pattern) not in seen:
            seen.append((row.scenario, row.pattern))
    for scenario, pattern in seen:
        group = [r for r in rows if r.scenario == scenario and r.pattern == pattern]
        n = len(group)
        lines.append(f"{scenario:<16}{pattern:<17}{n:>6}{sum(r.correct for r in group):>6}/{n:<2}"
                     f"{sum(r.false_approval for r in group):>10}/{n:<2}{sum(r.escalated for r in group):>8}/{n:<2}"
                     f"{sum(r.llm_calls for r in group) / n:>7.1f}")
    bad = [r for r in rows if r.false_approval]
    if bad:
        lines.append("\nfalse approvals:")
        lines += [f"  {r.scenario} / {r.pattern} / {r.case_id}: {r.why}" for r in bad]
    return "\n".join(lines)


def standard_teams(make_llm: Callable[[], object], policies, today=EVAL_TODAY) -> dict[str, Callable[[], object]]:
    """The four patterns, each with a FRESH model client per request (no state leaks between runs)."""
    from patterns import DebateTeam, HandoffTeam, SupervisorTeam, WriterReviewerTeam
    return {
        "supervisor": lambda: SupervisorTeam(make_llm(), policies, today=today),
        "handoff": lambda: HandoffTeam(make_llm(), policies, today=today),
        "writer_reviewer": lambda: WriterReviewerTeam(make_llm(), policies, today=today),
        "debate": lambda: DebateTeam(make_llm(), policies, today=today),
    }
