"""Example 24 part 1: dataset, codegen, runner, the agent loop and the golden eval (no Ollama)."""
import hashlib
from pathlib import Path

import pytest

from agent.answer_check import render, unsupported_numbers
from agent.codegen import extract_code
from agent.data_agent import DataAgent
from agent.fake_model import NAIVE, ScriptedAnalyst
from agent.runner import LocalRunner
from agent.schema_card import load, schema_card
from dataset.generate import write
from evaluation.golden import GOLDEN, check
from evaluation.run_eval import run_eval

HERE = Path(__file__).resolve().parent.parent
DATA = HERE / "dataset" / "orders.csv"
SHA256 = "4a60c3e2e8011509d4e6944abd2fcd766a7b3223b80e8ecd1c8bb58193b1a18a"


@pytest.fixture(scope="module")
def df():
    return load(DATA)


@pytest.fixture(scope="module")
def runner():
    return LocalRunner(DATA, timeout_seconds=5)


def agent(runner, **options) -> tuple[DataAgent, ScriptedAnalyst]:
    model = ScriptedAnalyst(**options)
    return DataAgent(model, runner, schema_card(DATA)), model


# ---- data ---------------------------------------------------------------------------------
def test_the_dataset_is_reproducible(tmp_path):
    assert hashlib.sha256(DATA.read_bytes()).hexdigest() == SHA256
    assert hashlib.sha256(write(tmp_path / "again.csv").read_bytes()).hexdigest() == SHA256


def test_the_schema_card_has_rules_but_not_the_data(df):
    card = schema_card(DATA)
    assert "Revenue = sum of `amount` of DELIVERED orders only" in card
    assert card.count("ORD-2") == 4 and len(card) < 4000          # 1 example + 3 sample rows, not 5,000


# ---- codegen ------------------------------------------------------------------------------
@pytest.mark.parametrize("reply, problem", [
    ("Electronics, because it is expensive.", "no python code block"),
    ("```python\nresult = df[\n```", "SyntaxError"),
    ("```python\nprint(df.amount.sum())\n```", "never assigns the variable `result`"),
    ("```python\n" + "x = 1\n" * 800 + "result = x\n```", "code too long"),
])
def test_codegen_rejects_with_a_reason(reply, problem):
    assert problem in extract_code(reply).problem


def test_codegen_accepts_think_and_two_blocks():
    reply = "<think>hmm</think>```python\nd = df[df.status == 'delivered']\n```\n```python\nresult = len(d)\n```"
    assert extract_code(reply).code == "d = df[df.status == 'delivered']\n\nresult = len(d)"


# ---- runner -------------------------------------------------------------------------------
@pytest.mark.parametrize("code, expected", [
    ("result = 5", {"kind": "value", "value": 5}),
    ("result = df.order_date.max()", {"kind": "value", "value": "2026-11-30T00:00:00"}),
    ("result = df.rating.where(df.rating > 10).mean()", {"kind": "value", "value": None}),
])
def test_runner_returns_json_values(runner, code, expected):
    assert runner.run(code).result == expected


def test_runner_returns_tables_and_caps_them(runner):
    table = runner.run("result = df[['order_id', 'amount']]").result
    assert table["kind"] == "table" and table["total_rows"] == 5000 and len(table["rows"]) == 50 and table["truncated"]
    series = runner.run("result = df.groupby('category').size()").result
    assert series["columns"] == ["category", "value"] and series["total_rows"] == 6


@pytest.mark.parametrize("code, error", [
    ("x = 1\nresult = df['revenue'].sum()", "KeyError: 'revenue'"),
    ("x = 1", "did not set `result`"),
    ("result = [1, 2]", "result is a list"),
    ("import os\nos._exit(3)", "crashed the process (exit code 3)"),
])
def test_runner_reports_errors_briefly(runner, code, error):
    outcome = runner.run(code)
    assert not outcome.ok and error in outcome.error
    assert "/home" not in outcome.error and "site-packages" not in outcome.error


def test_runner_reports_the_line_in_the_models_code(runner):
    assert runner.run("a = 1\nb = 2\nresult = df['nope']").line == 3


def test_runner_stops_an_endless_loop():
    outcome = LocalRunner(DATA, timeout_seconds=1).run("while True:\n    pass\nresult = 1")
    assert not outcome.ok and outcome.error.startswith("TimeoutError") and outcome.seconds < 3


def test_runner_does_not_pass_our_secrets(runner, monkeypatch):
    monkeypatch.setenv("API_KEY", "sk-" + "x" * 20)          # built at run time: the secrets scan stays quiet
    assert runner.run("import os\nresult = os.environ.get('API_KEY', 'absent')").result["value"] == "absent"


# ---- the agent loop -----------------------------------------------------------------------
def test_a_question_end_to_end(runner):
    data_agent, model = agent(runner)
    answer = data_agent.ask("Which category had the highest revenue?")
    assert answer.status == "answered" and "Electronics" in answer.answer and answer.attempts == 1
    assert model.code_calls == 1 and model.answer_calls == 1


@pytest.mark.parametrize("option, feedback", [
    ("broken_first", "KeyError: 'Column not found: revenue'"),        # pandas 3 wording
    ("prose", "no python code block"),
    ("slow", "TimeoutError"),
])
def test_one_repair_with_the_error(option, feedback):
    data_agent, model = agent(LocalRunner(DATA, timeout_seconds=2), **{option: True})
    answer = data_agent.ask("Which category had the highest revenue?")
    assert answer.status == "answered" and answer.attempts == 2
    assert "YOUR PREVIOUS CODE FAILED" in model.prompts[1] and feedback in model.prompts[1]


def test_gives_up_after_two_repairs(runner):
    data_agent, model = agent(runner, code_for={"What was the total revenue?": "result = df['revenue'].sum()"})
    answer = data_agent.ask("What was the total revenue?")
    assert answer.status == "failed" and answer.attempts == 3 and model.code_calls == 3
    assert "KeyError" in answer.answer


def test_an_invented_number_is_rewritten(runner):
    data_agent, model = agent(runner, invent=True)
    answer = data_agent.ask("What was the total revenue?")
    assert answer.status == "answered" and "23%" not in answer.answer and model.answer_calls == 2
    assert "unsupported_number: 23%" in model.prompts[-1]


def test_model_down_fails_cleanly(runner):
    data_agent, _ = agent(runner, down=True)
    assert data_agent.ask("What was the total revenue?").status == "failed"


# ---- answer checks ------------------------------------------------------------------------
TABLE = {"kind": "table", "columns": ["category", "amount"], "rows": [["Electronics", 12828794], ["Fashion", 1924362]],
         "total_rows": 2, "truncated": False}


@pytest.mark.parametrize("answer, bad", [
    ("Electronics earned Rs 1,28,28,794.", []),
    ("Electronics earned about 1.28 crore.", []),
    ("Fashion made Rs 19.24 lakh.", []),
    ("Both categories are shown (2 rows).", []),
    ("Electronics earned 1.3 crore.", ["13,000,000"]),
    ("Electronics is 23% above October.", ["23%"]),
    ("Electronics earned Rs 1,29,00,000.", ["12,900,000"]),
])
def test_answer_numbers(answer, bad):
    assert unsupported_numbers(answer, TABLE, "Show revenue by category for 2026.") == bad


def test_a_share_may_be_written_as_a_percentage():
    assert unsupported_numbers("The return rate is 21.3%.", {"kind": "value", "value": 0.2133}, "rate?") == []


def test_render_shows_how_much_is_hidden():
    big = {**TABLE, "total_rows": 40}
    assert render(big, max_rows=1).endswith("(40 rows in total, first 1 shown)")


# ---- golden set ---------------------------------------------------------------------------
def test_golden_references_are_stable(df):
    expected = {g.id: g.reference(df) for g in GOLDEN}
    assert expected["total_revenue"] == 17603302 and expected["top_category_orders"] == "Fashion"
    assert expected["customers"] == 1842 and round(expected["return_rate"], 4) == 0.0998


def test_the_right_analyst_scores_20_of_20(runner, df):
    rows = run_eval(agent(runner)[0], df)
    assert [row.id for row in rows if not row.correct] == [] and len(rows) == 20


def test_the_naive_analyst_is_caught_by_the_golden_set_only(runner, df):
    rows = run_eval(agent(runner, naive=True)[0], df)
    wrong = {row.id for row in rows if not row.correct}
    assert wrong == {"total_revenue", "top_category_orders", "return_rate", "aov", "rating_electronics",
                     "festival_revenue", "customers"}
    assert all(row.status == "answered" for row in rows)     # every wrong answer passed the agent's own checks
    golden_naive = [q for q in NAIVE if q in {g.question for g in GOLDEN}]
    assert len(golden_naive) == len(wrong) + 1                # top_return_category: the trap did not bite here


@pytest.mark.parametrize("result, ok", [
    ({"kind": "value", "value": 9.98}, True),                 # a percentage
    ({"kind": "value", "value": 0.0998}, True),               # a share
    ({"kind": "value", "value": 9.6}, False),
])
def test_golden_rate_check(df, result, ok):
    golden = next(g for g in GOLDEN if g.id == "return_rate")
    assert check(golden, result, golden.reference(df)) is ok
