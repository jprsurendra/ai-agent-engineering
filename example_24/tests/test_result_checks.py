"""Example 24 part 3: business rules as checks on the result, measured on right, naive and holdout code."""
from pathlib import Path

import pytest

from agent.data_agent import DataAgent
from agent.fake_model import NAIVE, RIGHT, ScriptedAnalyst
from agent.result_checks import ResultChecks, slices_in
from agent.runner import SandboxRunner
from agent.schema_card import load, schema_card
from evaluation.golden import GOLDEN, HOLDOUT
from evaluation.run_eval import run_eval

HERE = Path(__file__).resolve().parent.parent
DATA = HERE / "dataset" / "orders.csv"


@pytest.fixture(scope="module")
def df():
    return load(DATA)


@pytest.fixture(scope="module")
def checks(df):
    return ResultChecks(df)


@pytest.fixture(scope="module")
def runner():
    return SandboxRunner(DATA, "limits")


def value(df, code: str):
    import numpy as np
    import pandas as pd
    namespace = {"df": df, "pd": pd, "np": np}
    exec(code, namespace)                                        # our own test code, not a model's
    result = namespace["result"]
    if isinstance(result, str):
        return {"kind": "value", "value": result}
    if hasattr(result, "index"):
        return {"kind": "table", "columns": ["k", "v"], "rows": [[str(k), float(v)] for k, v in result.items()],
                "total_rows": len(result), "truncated": False}
    return {"kind": "value", "value": float(result)}


def test_no_right_answer_is_refused(df, checks):
    """False positives: every right golden and holdout answer passes."""
    for golden in GOLDEN + HOLDOUT:
        assert checks.problems(golden.question, value(df, RIGHT[golden.question])) == [], golden.id


def test_every_known_mistake_is_refused(df, checks):
    caught = {question: checks.problems(question, value(df, code)) for question, code in NAIVE.items()}
    golden_ids = {g.question: g.id for g in GOLDEN + HOLDOUT}
    missed = sorted(golden_ids[q] for q, found in caught.items() if not found)
    # top_return_category: the naive answer is RIGHT on this data (Fashion leads both ways);
    # the three holdout mistakes are of kinds the checks were not written for
    assert missed == ["discounted_orders", "repeat_customers", "revenue_first_week", "top_return_category"]


@pytest.mark.parametrize("question, code, problem", [
    ("What was the revenue in Jaipur?", "result = int(df[df.city == 'Jaipur'].amount.sum())",
     "revenue_not_delivered_only"),
    ("What is the return rate for Fashion?",
     "f = df[df.category == 'Fashion']\nresult = round((f.status == 'returned').mean() * 100, 1)",
     "return_rate_with_cancelled"),
    ("What was the revenue in October?", "result = int(df[df.order_date.dt.month == 10].amount.sum())",
     "revenue_not_delivered_only"),
    ("What is the overall return rate?", "result = 140.0", "out_of_range"),
    ("What is the average rating?", "result = 0.4", "out_of_range"),
])
def test_checks_follow_the_slice_in_the_question(df, checks, question, code, problem):
    assert any(found.startswith(problem) for found in checks.problems(question, value(df, code)))


def test_slices_named_in_the_question():
    names = ["all", "jaipur", "fashion", "home & kitchen", "cod", "november"]
    assert slices_in("Revenue in Jaipur in November?", names) == ["jaipur", "november"]
    assert slices_in("Return rate of Home & Kitchen?", names) == ["home & kitchen"]
    assert slices_in("What was the total revenue?", names) == ["all"]


def test_measured_collision_that_led_to_slices(df):
    """Before the fix the overall naive AOV (Rs 4,130) was compared with EVERY slice's right AOV,
    and Delhi's (Rs 4,121, within 0.5%) let it pass."""
    delhi = df[(df.city == "Delhi") & (df.status == "delivered")].amount.mean()
    assert abs(round(df.amount.mean()) - delhi) <= round(df.amount.mean()) * 0.005


# ---- the whole agent with the checks ------------------------------------------------------
def agent(runner, df, checks=True, **options):
    return DataAgent(ScriptedAnalyst(**options), runner, schema_card(DATA), checks=ResultChecks(df) if checks else None)


def outcome(rows):
    return (sum(r.correct for r in rows), sum(not r.correct and r.status != "failed" for r in rows),
            sum(r.status == "failed" for r in rows), sum(r.refused for r in rows))


def test_naive_without_checks_gives_seven_wrong_answers(runner, df):
    assert outcome(run_eval(agent(runner, df, checks=False, naive=True), df)) == (13, 7, 0, 0)


def test_naive_with_checks_gives_no_wrong_answer(runner, df):
    """The model keeps writing the same mistake: it fails honestly instead of answering wrongly."""
    assert outcome(run_eval(agent(runner, df, naive=True), df)) == (13, 0, 7, 21)


def test_naive_that_follows_feedback_gets_everything_right(runner, df):
    rows = run_eval(agent(runner, df, naive=True, learns=True), df)
    assert outcome(rows) == (20, 0, 0, 7) and sum(r.attempts == 2 for r in rows) == 7


def test_right_analyst_is_never_slowed_down(runner, df):
    rows = run_eval(agent(runner, df), df)
    assert outcome(rows) == (20, 0, 0, 0) and all(r.attempts == 1 for r in rows)


def test_holdout_mistakes_pass_the_checks_and_only_the_golden_set_catches_them(runner, df):
    assert outcome(run_eval(agent(runner, df), df, questions=HOLDOUT)) == (3, 0, 0, 0)
    assert outcome(run_eval(agent(runner, df, naive=True, learns=True), df, questions=HOLDOUT)) == (0, 3, 0, 0)
