"""
Tests for example 23, part 1: contracts, policy checks and the writer-reviewer pattern.
They run WITHOUT Ollama. Run from inside the example_23 folder:
    python3 -m pytest -q
"""
import pytest

from patterns import CriticAgent, Draft, PolicyChecks, WriterAgent, WriterReviewerTeam
from patterns.prompts import HUMAN_HANDOFF_REPLY
from patterns.writer_reviewer import describe_request
from tests.conftest import TODAY
from tests.fakes import DAMAGED, RETURN_WINDOW, THINK, TeamFake


def rules(issues):
    return sorted(issue.rule for issue in issues)


# ---------------------------------------------------------------- the policy library
def test_policies_are_loaded_as_named_sections(policies):
    assert len(policies.sections) == 20
    assert policies.sections[RETURN_WINDOW].startswith("Most items can be returned within 10 days")


# ---------------------------------------------------------------- code checks
@pytest.mark.parametrize("reply, expected", [
    ("Returns are possible within 10 days of delivery.", []),
    ("Report it within 48 hours, with two photos.", []),
    ("Electronics carry a 1-year warranty.", []),
    ("Shipping is free above Rs. 499.", []),
    ("The money reaches you in 5 - 7 working days.", []),
    ("Coins can pay for up to 20 % of an order.", []),
    ("Returns are possible within 15 days.", ["unsupported_number"]),
    ("Shipping is free above Rs. 500.", ["unsupported_number"]),
    ("Your refund arrives in 3 working days.", ["unsupported_number"]),
])
def test_numbers_must_come_from_the_policies(policies, requests, reply, expected):
    issues = PolicyChecks(policies).run(requests["R2"], Draft(reply=reply, sources=[RETURN_WINDOW]))
    assert rules(issues) == expected


def test_numbers_from_the_order_facts_are_allowed(policies, requests):
    context = describe_request(requests["R1"], TODAY)
    assert "(14 days ago)" in context
    reply = Draft(reply="Your shoes were delivered 14 days ago.", sources=[RETURN_WINDOW])
    assert PolicyChecks(policies).run(requests["R1"], reply, context) == []
    assert rules(PolicyChecks(policies).run(requests["R1"], reply)) == ["unsupported_number"]   # without the facts


@pytest.mark.parametrize("draft, expected", [
    (Draft(reply="", sources=[]), ["no_reply"]),
    (Draft(reply="Returns are possible within 10 days.", sources=[]), ["no_source"]),
    (Draft(reply="Returns are possible within 10 days.", sources=["Returns > Window"]), ["unknown_source"]),
    (Draft(reply="I guarantee it will be refunded immediately.", sources=[RETURN_WINDOW]),
     ["overpromise", "overpromise"]),
    (Draft(reply="We will call you on 98290 12345.", sources=[RETURN_WINDOW]), ["contact_details"]),
    (Draft(reply="word " * 120, sources=[RETURN_WINDOW]), ["too_long"]),
])
def test_other_checks(policies, requests, draft, expected):
    assert rules(PolicyChecks(policies).run(requests["R4"], draft)) == expected


def test_too_long_is_only_minor(policies, requests):
    [issue] = PolicyChecks(policies).run(requests["R1"], Draft(reply="ok " * 120, sources=[RETURN_WINDOW]))
    assert issue.severity == "minor"


# ---------------------------------------------------------------- the agents
def test_writer_reads_json_after_a_think_block(policies, requests):
    llm = TeamFake()
    draft = WriterAgent(llm, policies).write(describe_request(requests["R1"], TODAY), None)
    assert draft.reply.startswith("Yes, you can return") and draft.sources == [RETURN_WINDOW]


def test_writer_without_json_becomes_a_draft_without_sources(policies, requests):
    class Prose(TeamFake):
        def _writer(self, request_id, message):
            return "Sure, you can return it."
    draft = WriterAgent(Prose(), policies).write(describe_request(requests["R1"], TODAY), None)
    assert draft == Draft(reply="Sure, you can return it.", sources=[])


def test_critic_does_not_call_the_llm_when_code_found_a_blocker(policies, requests):
    llm = TeamFake()
    critique, used_llm = CriticAgent(llm, policies).review(
        requests["R1"], describe_request(requests["R1"], TODAY),
        Draft(reply="Returns within 15 days.", sources=[RETURN_WINDOW]))
    assert (critique.verdict, used_llm, llm.calls["critic"]) == ("revise", False, 0)


def test_critic_llm_catches_what_code_cannot(policies, requests):
    llm = TeamFake()
    draft = Draft(reply="You can return the innerwear within 10 days of delivery.", sources=[RETURN_WINDOW])
    critique, used_llm = CriticAgent(llm, policies).review(requests["R3"], describe_request(requests["R3"], TODAY),
                                                           draft)
    assert used_llm and critique.verdict == "revise" and critique.blockers[0].found_by == "llm"


def test_an_unreadable_critic_never_approves(policies, requests):
    draft = Draft(reply="Returns are possible within 10 days of delivery.", sources=[RETURN_WINDOW])
    critique, _ = CriticAgent(TeamFake(unreadable=True), policies).review(
        requests["R1"], describe_request(requests["R1"], TODAY), draft)
    assert critique.verdict == "revise" and critique.blockers[0].rule == "critic_unreadable"


# ---------------------------------------------------------------- the loop
def team(llm, policies, **kw):
    return WriterReviewerTeam(llm, policies, today=TODAY, **kw)


@pytest.mark.parametrize("request_id, first_rules, calls", [
    ("R1", ["unsupported_number"], 3),                 # code blocks draft 1, LLM approves draft 2
    ("R2", ["unsupported_number"], 3),
    ("R3", ["critic"], 4),                             # code passes draft 1, the LLM critic does not
    ("R4", ["contact_details", "overpromise"], 3),
])
def test_two_rounds_fix_the_first_draft(policies, requests, request_id, first_rules, calls):
    result = team(TeamFake(), policies).handle(requests[request_id])
    assert result.status == "approved" and len(result.rounds) == 2
    assert rules(result.rounds[0].critique.blockers) == first_rules
    assert result.llm_calls == calls and result.reply == result.rounds[1].draft.reply


def test_the_feedback_reaches_the_writer(policies, requests):
    llm = TeamFake()
    original = llm.send_prompt
    seen = []
    llm.send_prompt = lambda s, u, **kw: (seen.append(u), original(s, u, **kw))[1]
    team(llm, policies).handle(requests["R1"])
    second_writer_message = [m for m in seen if "Reviewer feedback" in m][0]
    assert "'15 days' does not appear in any policy" in second_writer_message
    assert "Your previous reply:\nYes, you can return your shoes within 15 days" in second_writer_message


def test_no_progress_stops_and_the_bad_draft_is_never_sent(policies, requests):
    result = team(TeamFake(never_fix=True), policies, max_rounds=5).handle(requests["R4"])
    assert result.status == "not_approved" and len(result.rounds) == 2
    assert result.stop_reason == "no progress: the same blocker(s) in rounds 1 and 2"
    assert result.reply == HUMAN_HANDOFF_REPLY and "guarantee" not in result.reply


def test_round_limit(policies, requests):
    result = team(TeamFake(unreadable=True), policies, max_rounds=1).handle(requests["R1"])
    assert result.status == "not_approved" and result.stop_reason == "not approved after 1 round(s)"


def test_a_lenient_critic_lets_a_policy_mistake_through(policies, requests):
    """Code checks still stop invented numbers, but only the LLM critic can catch 'innerwear can be
    returned'. With a lenient critic, the wrong reply is approved: example 23's eval measures this."""
    result = team(TeamFake(lenient=True), policies).handle(requests["R3"])
    assert result.status == "approved" and "innerwear within 10 days" in result.reply


def test_a_model_failure_is_a_result_not_a_crash(policies, requests):
    result = team(TeamFake(fail_role="critic"), policies).handle(requests["R3"])
    assert result.status == "failed" and "TimeoutError" in result.stop_reason
    assert result.reply == HUMAN_HANDOFF_REPLY


def test_think_blocks_never_reach_the_customer(policies, requests):
    result = team(TeamFake(), policies).handle(requests["R2"])
    assert THINK.strip() not in result.reply and DAMAGED not in result.reply
