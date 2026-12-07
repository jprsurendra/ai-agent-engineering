"""
Tests for example 23, part 2: the handoff and debate patterns. They run WITHOUT Ollama.
    python3 -m pytest -q
"""
import pytest

from patterns import DebateTeam, HandoffTeam
from patterns.prompts import EXCEPTION_HOLDING_REPLY, HUMAN_HANDOFF_REPLY
from tests.conftest import TODAY
from tests.fakes import RETURN_WINDOW, SCRIPT, TeamFake


def handoff_team(llm, policies, **kw):
    return HandoffTeam(llm, policies, today=TODAY, **kw)


def debate_team(llm, policies, **kw):
    return DebateTeam(llm, policies, today=TODAY, **kw)


# ---------------------------------------------------------------- handoff
@pytest.mark.parametrize("request_id, path", [("R1", ["triage -> returns"]), ("R2", ["triage -> returns"]),
                                              ("R5", ["triage -> orders"])])
def test_triage_hands_over_and_the_specialist_answers(policies, requests, request_id, path):
    llm = TeamFake()
    result = handoff_team(llm, policies).handle(requests[request_id])
    assert result.status == "approved" and result.notes == path and result.llm_calls == 2
    assert result.stop_reason.endswith("after 1 handoff(s)")
    if request_id in SCRIPT:
        assert result.reply == SCRIPT[request_id][-1].split('"reply": "')[1].split('", "sources"')[0]


def test_every_agent_sees_only_its_own_documents(policies):
    team = HandoffTeam(TeamFake(), policies)
    assert team.agents["triage"].sections == {}
    assert {n.split(" > ")[0] for n in team.agents["returns"].sections} == {"Returns and Refunds Policy"}
    assert "Returns and Refunds Policy" not in team.agents["orders"].system_prompt()


def test_a_specialist_can_hand_over_once_more(policies, requests):
    """A delivery question that triage sent to returns by mistake ends at orders."""
    class Misroute(TeamFake):
        def _triage_agent(self, request_id, message):
            import json
            return json.dumps({"handoff_to": "returns", "note": "?"})
    result = handoff_team(Misroute(), policies).handle(requests["R5"])
    assert result.status == "approved" and result.notes == ["triage -> returns", "returns -> orders"]
    assert result.llm_calls == 3


@pytest.mark.parametrize("mode, stop", [
    ("bad_target", "no agent called 'billing'"),
    ("ping_pong", "ping-pong: returns already had this conversation"),
])
def test_bad_handoffs_stop_and_a_person_takes_over(policies, requests, mode, stop):
    result = handoff_team(TeamFake(mode=mode), policies).handle(requests["R1"] if mode == "ping_pong"
                                                                else requests["R2"])
    assert result.status == "not_approved" and result.stop_reason == stop and result.reply == HUMAN_HANDOFF_REPLY


def test_the_handoff_limit(policies, requests):
    result = handoff_team(TeamFake(mode="ping_pong"), policies, max_handoffs=1).handle(requests["R1"])
    assert result.stop_reason == "more than 1 handoffs" and result.llm_calls == 2


def test_an_agent_may_not_hand_over_outside_its_list(policies, requests):
    class ToTriage(TeamFake):
        def _returns_agent(self, request_id, message):
            import json
            return json.dumps({"handoff_to": "triage", "note": "back"})
    result = handoff_team(ToTriage(), policies).handle(requests["R1"])
    assert result.stop_reason == "returns may not hand over to triage"


@pytest.mark.parametrize("mode, rule", [("out_of_scope", "outside_scope"), ("invented_number", "unsupported_number")])
def test_every_reply_passes_the_checks_before_the_customer_sees_it(policies, requests, mode, rule):
    result = handoff_team(TeamFake(mode=mode), policies).handle(requests["R1"])
    assert result.status == "not_approved" and result.reply == HUMAN_HANDOFF_REPLY
    assert any(note.startswith(rule) for note in result.notes)


def test_a_misrouted_request_gets_a_well_formed_but_wrong_answer(policies, requests):
    """The weakness of handoffs. "I paid cash on DELIVERY. When will I get my refund?" sent to orders gets a
    delivery answer. Every number in it is real policy, so the code checks pass: relevance is not something
    code can check. Part 3's evaluation catches it with expectations per request."""
    import json

    class KeywordTriage(TeamFake):
        def _triage_agent(self, request_id, message):
            text = message.split("Customer message: ", 1)[1].lower()
            return json.dumps({"handoff_to": "orders" if "deliver" in text else "returns", "note": ""})
    result = handoff_team(KeywordTriage(), policies).handle(requests["R2"])
    assert result.status == "approved" and result.notes == ["triage -> orders"]
    assert "refund" not in result.reply.lower() and "5-8 working days" in result.reply


def test_a_failing_model_is_a_result(policies, requests):
    result = handoff_team(TeamFake(fail_role="returns_agent"), policies).handle(requests["R1"])
    assert result.status == "failed" and result.stop_reason.startswith("returns: TimeoutError")


# ---------------------------------------------------------------- debate
def test_a_plain_case_follows_the_policy(policies, requests):
    llm = TeamFake()
    result = debate_team(llm, policies).handle(requests["D2"])
    assert result.status == "approved" and "within 10 days of delivery" in result.reply
    assert result.llm_calls == 5                            # 2 rounds x 2 advocates + the judge
    assert llm.calls["customer_advocate"] == 2 and llm.calls["judge"] == 1
    assert result.notes[0].startswith("judge: follow_policy (policy)")


def test_an_exception_is_only_recommended_and_a_person_decides(policies, requests):
    result = debate_team(TeamFake(), policies).handle(requests["D1"])
    assert result.status == "needs_human" and result.reply == EXCEPTION_HOLDING_REPLY
    assert "customer side: The customer was in hospital during the return window." in result.notes
    assert "policy side: Items can be returned within 10 days of delivery." in result.notes
    assert "refund" not in result.reply.lower() and "days" not in result.reply      # no promise, no timeline


def test_the_advocates_answer_each_other(policies, requests):
    llm = TeamFake()
    seen = []
    original = llm.send_prompt
    llm.send_prompt = lambda s, u, **kw: (seen.append((s.splitlines()[0], u)), original(s, u, **kw))[1]
    debate_team(llm, policies).handle(requests["D1"])
    first_customer, first_policy, second_customer = seen[0][1], seen[1][1], seen[2][1]
    assert "other side" not in first_customer
    assert "The customer was in hospital" in first_policy
    assert "Items can be returned within 10 days" in second_customer


def test_invented_sources_are_dropped_from_arguments(policies, requests):
    llm = TeamFake()
    seen = []
    original = llm.send_prompt
    llm.send_prompt = lambda s, u, **kw: (seen.append(u), original(s, u, **kw))[1]
    debate_team(llm, policies).handle(requests["D2"])
    judge_message = seen[-1]
    assert f"CUSTOMER SIDE (sources: {RETURN_WINDOW})" in judge_message and "Made Up Policy" not in judge_message


def test_the_judges_reply_is_checked_too(policies, requests):
    result = debate_team(TeamFake(mode="judge_promise"), policies).handle(requests["D2"])
    assert result.status == "not_approved" and result.reply == HUMAN_HANDOFF_REPLY
    assert any(note.startswith("overpromise") for note in result.notes)


def test_an_unreadable_judge_decides_nothing(policies, requests):
    result = debate_team(TeamFake(mode="judge_unreadable"), policies).handle(requests["D2"])
    assert result.status == "not_approved" and result.stop_reason == "the judge's verdict could not be read"


def test_one_round_costs_three_calls(policies, requests):
    assert debate_team(TeamFake(), policies, rounds=1).handle(requests["D2"]).llm_calls == 3
