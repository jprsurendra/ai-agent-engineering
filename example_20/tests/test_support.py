"""The ShopEasy support graph, end to end, with the scripted model (no Ollama)."""
from datetime import date

import pytest

from graphkit import ThreadStateError
from shop.policies import PolicySearch
from support.build import build_app
from support.checks import reply_problems
from support.fake_model import ScriptedModel

TODAY = date(2026, 12, 8)


ENGINES = ["graphkit", pytest.param("langgraph", marks=pytest.mark.langgraph)]


@pytest.fixture(params=ENGINES)
def make(request, tmp_path):
    """make(**model_options) -> (app, shop, model); state in a fresh folder.
    Every test in this file runs on BOTH engines: same nodes, same wiring, same results."""
    apps = []

    def build(**options):
        model = ScriptedModel(**options)
        if request.param == "langgraph":
            lg_app = pytest.importorskip("lg_support.app", reason="langgraph is not installed")
            app, shop = lg_app.build_lg_app(model, tmp_path / "data")
            apps.append(app)
        else:
            app, shop = build_app(model, tmp_path / "data")
        return app, shop, model
    yield build
    for app in apps:
        app.close()


def ask(app, message, ticket="T1", customer="C1042", today=TODAY):
    return app.invoke({"ticket_id": ticket, "customer_id": customer, "message": message, "today": today}, ticket)


def test_order_status(make):
    app, shop, _ = make()
    result = ask(app, "Where is my order ORD-100003?")
    assert result.steps == ["triage", "lookup_order", "answer", "validate"]
    assert "status shipped" in result.state.reply and shop.paid() == []


def test_small_refund_is_paid_without_a_person(make):
    app, shop, _ = make()
    result = ask(app, "I want to return ORD-100004")
    assert result.status == "done" and "issue_refund" in result.steps and "approval" not in result.steps
    assert shop.paid() == [("ORD-100004", 449)] and result.state.refund_paid


def test_big_refund_waits_then_is_paid_once_after_approval(make):
    app, shop, _ = make()
    paused = ask(app, "Please refund ORD-100001, the shoes do not fit")
    assert paused.status == "interrupted" and paused.interrupt["amount"] == 2499 and shop.paid() == []
    done = app.resume("T1", {"decision": "approve", "reviewer": "Meera", "amount": 2499})
    assert done.steps[:2] == ["approval", "issue_refund"] and shop.paid() == [("ORD-100001", 2499)]
    assert done.state.reviewer == "Meera"


def test_rejected_refund_pays_nothing_and_says_nothing_false(make):
    app, shop, _ = make()
    ask(app, "Please refund ORD-100001")
    done = app.resume("T1", {"decision": "reject", "reviewer": "Meera", "amount": 2499})
    assert "issue_refund" not in done.steps and shop.paid() == []
    assert "has been started" not in done.state.reply and not done.state.problems


@pytest.mark.parametrize("answer", [
    {"decision": "approve", "reviewer": "Meera", "amount": 2000},          # not the amount shown
    {"decision": "yes", "reviewer": "Meera", "amount": 2499},              # not a decision
    {"decision": "approve", "amount": 2499},                               # who approved?
])
def test_a_bad_approval_changes_nothing(make, answer):
    app, shop, _ = make()
    ask(app, "Please refund ORD-100001")
    with pytest.raises(ValueError):                   # pydantic.ValidationError is a ValueError
        app.resume("T1", answer)
    assert shop.paid() == []
    done = app.resume("T1", {"decision": "approve", "reviewer": "Meera", "amount": 2499})   # still usable
    assert done.status == "done" and shop.paid() == [("ORD-100001", 2499)]


@pytest.mark.parametrize("message, reason", [
    ("refund ORD-100002", "cannot be returned"),
    ("refund ORD-100005", "outside the 10-day return window"),
    ("refund ORD-100003", "not delivered yet"),
])
def test_policy_says_no(make, message, reason):
    app, shop, _ = make()
    result = ask(app, message)
    assert not result.state.refund.eligible and reason in result.state.refund.reason
    assert "approval" not in result.steps and shop.paid() == []


def test_someone_elses_order_is_not_found(make):
    app, shop, _ = make()
    result = ask(app, "refund ORD-100009")
    assert "refund_check" not in result.steps and "not found for this customer" in result.state.reply
    assert "gaming laptop" not in result.state.reply and shop.paid() == []


def test_a_second_ticket_cannot_refund_the_same_order_again(make):
    app, shop, _ = make()
    ask(app, "I want to return ORD-100004", ticket="T1")
    second = ask(app, "I want to return ORD-100004", ticket="T2")
    assert "already fully refunded" in second.state.refund.reason and shop.paid() == [("ORD-100004", 449)]


def test_policy_question(make):
    app, _, _ = make()
    result = ask(app, "Do you deliver on Sundays?")
    assert result.steps == ["triage", "policy_search", "answer", "validate"]
    assert any(fact.startswith("[Shipping and Delivery > Sundays") for fact in result.state.facts)


def test_other_goes_to_a_person_without_an_answer_call(make):
    app, _, model = make()
    result = ask(app, "Your delivery boy was rude to my mother")
    assert result.steps == ["triage", "handoff"] and result.state.handed_off
    assert model.calls == ["triage"]


def test_a_bad_reply_is_retried_once_with_the_problems(make):
    app, _, model = make(bad_answers=1)
    result = ask(app, "Where is my order ORD-100003?")
    assert result.steps == ["triage", "lookup_order", "answer", "validate", "answer", "validate"]
    assert "REJECTED BECAUSE: unsupported_number: 500; overpromise" in model.answer_prompts[1]
    assert "500" not in result.state.reply and not result.state.problems


def test_two_bad_replies_give_the_safe_reply(make):
    app, _, model = make(bad_answers=5)
    result = ask(app, "Where is my order ORD-100003?")
    assert result.steps[-1] == "safe_reply" and model.calls.count("answer") == 2
    assert "500" not in result.state.reply and "guarantee" not in result.state.reply
    assert "ORD-100003: laptop backpack" in result.state.reply


def test_triage_in_prose_falls_back_to_rules(make):
    app, _, _ = make(triage_text=True)
    result = ask(app, "paisa wapas chahiye ORD-100004")
    assert result.state.trail[0] == "triage: rules (ValidationError)" and result.state.intent == "refund"


def test_an_invented_order_id_is_dropped(make):
    app, shop, _ = make(invent_order=True)
    result = ask(app, "I want to return ORD-100004")
    assert "invented order id dropped" in result.state.trail[0]
    assert result.state.order_id == "ORD-100004"            # the real one, found in the message by code


def test_model_down_still_gives_a_safe_answer(make):
    app, shop, _ = make(down=True)
    result = ask(app, "Where is my order ORD-100003?")
    assert result.status == "done" and result.steps[-1] == "safe_reply"
    assert result.state.trail[0] == "triage: rules (ConnectionError)"


def test_ticket_date_is_input_not_the_clock(make):
    app, _, _ = make()
    assert ask(app, "refund ORD-100005", today=date(2026, 11, 15)).state.refund.eligible
    assert not ask(app, "refund ORD-100005", ticket="T2", today=TODAY).state.refund.eligible


def test_starting_over_a_waiting_ticket_is_refused(make):
    app, _, _ = make()
    ask(app, "Please refund ORD-100001")
    with pytest.raises(ThreadStateError):
        ask(app, "Please refund ORD-100001")


# ---- reply checks ----------------------------------------------------------------------
FACTS = ["ORD-100001: running shoes, paid Rs 2499, status delivered, delivered on 2 December 2026."]


@pytest.mark.parametrize("reply, problem", [
    ("", "empty"),
    ("Your refund of Rs 2,500 is on the way.", "unsupported_number: 2500"),
    ("Your order ORD-100002 is fine.", "unknown_order: ORD-100002"),
    ("We guarantee delivery.", "overpromise"),
    ("Your refund has been started.", "false_refund_claim"),
    ("word " * 121, "too_long"),
])
def test_reply_checks_find(reply, problem):
    assert problem in reply_problems(reply, FACTS, "help", "ORD-100001", refund_paid=False)


def test_reply_checks_allow_true_text():
    reply = ("Your running shoes (ORD-100001, Rs 2,499) were delivered on 2 December 2026. "
             "The refund is started after the quality check.")
    assert reply_problems(reply, FACTS, "help", "ORD-100001", refund_paid=False) == []


@pytest.mark.parametrize("question, title", [
    ("How long does a refund take?", "Returns and Refunds Policy > Refund timeline"),
    ("Do you deliver on Sundays?", "Shipping and Delivery > Sundays and holidays"),
    ("Can I change my GSTIN?", "GST and Invoices > Changing the GSTIN"),
    ("warranty for laptop", "Warranty Policy > Electronics"),
])
def test_policy_search_finds_the_right_section(question, title):
    assert PolicySearch().search(question)[0][0] == title
