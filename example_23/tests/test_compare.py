"""
Tests for example 23, part 3: example 10's supervisor on this desk, and the comparison.
They run WITHOUT Ollama.  python3 -m pytest -q
"""
import json
from pathlib import Path

import pytest

from evaluation.compare import EVAL_TODAY, judge, load_cases, report, run, standard_teams
from patterns import SupervisorTeam, TeamResult
from tests.fakes import TeamFake

CASES = Path(__file__).resolve().parent.parent / "evaluation" / "cases.jsonl"


@pytest.fixture(scope="module")
def cases():
    return load_cases(CASES)


def scenario(policies, cases, name, **fake):
    teams = standard_teams(lambda: TeamFake(first_draft=True, **fake), policies)
    return run(teams, cases, name)


def table(rows):
    return {(r.pattern, r.case_id): ("ok" if r.correct else "FALSE APPROVAL" if r.false_approval else "escalated")
            for r in rows}


# ---------------------------------------------------------------- the supervisor (example 10's design)
def test_supervisor_routes_answers_and_combines(policies, requests):
    llm = TeamFake()
    result = SupervisorTeam(llm, policies).handle(requests["R5"])
    assert result.status == "approved" and result.notes == ["supervisor -> orders"]
    assert result.llm_calls == 3 and (llm.calls["supervisor"], llm.calls["combiner"]) == (1, 1)


def test_supervisor_drops_unknown_agents(policies, requests):
    class Billing(TeamFake):
        def _supervisor(self, request_id, message):
            return json.dumps({"tasks": [{"agent": "billing", "instruction": "x"}]})
    result = SupervisorTeam(Billing(), policies).handle(requests["R2"])
    assert result.status == "not_approved" and result.stop_reason == "no specialist was chosen"


def test_supervisor_specialists_may_not_hand_over(policies):
    team = SupervisorTeam(TeamFake(), policies)
    assert all(agent.handoff_targets == () for agent in team.specialists.values())


# ---------------------------------------------------------------- the judge of the eval
def test_cases_load_with_fixed_dates(cases):
    assert [c.request.request_id for c in cases] == ["R1", "R2", "R3", "R4", "R5", "D1", "D2"]
    assert {c.kind for c in cases} == {"question", "decision"}


@pytest.mark.parametrize("status, reply, expected", [
    ("approved", "Items can be returned within 10 days; a return is no longer possible.", (True, "")),
    ("approved", "Within 15 days, so a return is no longer possible. 10 days", (False, "contains '15 days'")),
    ("approved", "Yes!", (False, "missing one of ['10 days']")),
    ("not_approved", "...", (False, "status not_approved, expected approved")),
])
def test_judge(cases, status, reply, expected):
    result = TeamResult(pattern="x", request=cases[0].request, status=status, reply=reply, stop_reason="")
    assert judge(result, cases[0].expect) == expected


# ---------------------------------------------------------------- the comparison
def test_normal(policies, cases):
    t = table(scenario(policies, cases, "normal"))
    # answering ONCE: code checks turn invented numbers / promises into escalations, but a judgment
    # mistake (innerwear "can be returned") reaches the customer
    for pattern in ("supervisor", "handoff"):
        assert [t[(pattern, c)] for c in ("R1", "R2", "R3", "R4", "R5")] == [
            "escalated", "escalated", "FALSE APPROVAL", "escalated", "ok"]
    # the critic loop fixes all four drafts
    assert [t[("writer_reviewer", c)] for c in ("R1", "R2", "R3", "R4", "R5")] == ["ok"] * 5
    # only the debate turns the hospital case into a decision for a person
    assert [t[(p, "D1")] for p in ("supervisor", "handoff", "writer_reviewer", "debate")] == [
        "FALSE APPROVAL", "FALSE APPROVAL", "FALSE APPROVAL", "ok"]
    assert t[("debate", "D2")] == "ok" and ("debate", "R1") not in t


def test_a_routing_fault_only_hurts_the_routing_patterns(policies, cases):
    t = table(scenario(policies, cases, "keyword triage", mode="keyword_triage"))
    assert t[("supervisor", "R2")] == t[("handoff", "R2")] == "FALSE APPROVAL"     # "cash on delivery ... refund"
    assert t[("writer_reviewer", "R2")] == "ok"


def test_a_lenient_critic_only_hurts_the_critic_loop(policies, cases):
    t = table(scenario(policies, cases, "lenient critic", lenient=True))
    assert t[("writer_reviewer", "R3")] == "FALSE APPROVAL"
    assert t[("writer_reviewer", "R1")] == "ok"                                    # code checks still work


def test_cost_per_pattern(policies, cases):
    rows = scenario(policies, cases, "normal")
    calls = {p: sum(r.llm_calls for r in rows if r.pattern == p) / sum(r.pattern == p for r in rows)
             for p in ("supervisor", "handoff", "writer_reviewer", "debate")}
    assert calls["handoff"] < calls["writer_reviewer"] < calls["supervisor"] < calls["debate"]
    assert calls["debate"] == 5.0


def test_report_lists_every_false_approval(policies, cases):
    text = report(scenario(policies, cases, "normal"))
    assert text.splitlines()[2].startswith("normal          supervisor")
    assert "normal / handoff / R3: missing one of" in text and "normal / debate" not in text
