"""
Same nodes, same wiring, two engines: for every message the results must be IDENTICAL.

Compared: status, the nodes that ran, the trail, the reply, the refund paid, the question for
the person. (test_support.py already runs its scenarios on both engines; this test compares
the two outputs with each other, field by field.)
"""
from datetime import date

import pytest

pytest.importorskip("langgraph")
pytestmark = pytest.mark.langgraph

from lg_support.app import build_lg_app  # noqa: E402
from support.build import build_app  # noqa: E402
from support.fake_model import ScriptedModel  # noqa: E402

MESSAGES = [
    ("Where is my order ORD-100003?", {}),
    ("I want to return ORD-100004", {}),
    ("Please refund ORD-100001", {}),
    ("refund ORD-100002", {}),
    ("refund ORD-100005", {}),
    ("refund ORD-100009", {}),
    ("Do you deliver on Sundays?", {}),
    ("Your delivery boy was rude", {}),
    ("Where is my order ORD-100003?", {"bad_answers": 1}),
    ("Where is my order ORD-100003?", {"bad_answers": 5}),
    ("paisa wapas chahiye ORD-100004", {"triage_text": True}),
    ("I want to return ORD-100004", {"down": True}),
]


def outcome(app, shop, message):
    result = app.invoke({"ticket_id": "T1", "customer_id": "C1042", "message": message,
                         "today": date(2026, 12, 8)}, "T1")
    parts = [result.status, result.steps, result.interrupt]
    if result.status == "interrupted":
        result = app.resume("T1", {"decision": "approve", "reviewer": "Meera", "amount": result.interrupt["amount"]})
        parts += [result.steps]
    state = result.state
    return parts + [state.trail, state.reply, state.facts, state.problems, shop.paid()]


@pytest.mark.parametrize("message, options", MESSAGES)
def test_both_engines_give_the_same_result(tmp_path, message, options):
    by_hand = outcome(*build_app(ScriptedModel(**options), tmp_path / "graphkit"), message)
    lg_app, lg_shop = build_lg_app(ScriptedModel(**options), tmp_path / "langgraph")
    try:
        assert outcome(lg_app, lg_shop, message) == by_hand
    finally:
        lg_app.close()
