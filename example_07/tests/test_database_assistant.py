"""
Tests for example 07 (Text-to-SQL). They run WITHOUT Ollama, on a temporary copy of the database.

Run from inside the example_07 folder:
    python3 -m pytest -q
"""
import sqlite3
from datetime import date

import pytest

from assistant import DatabaseAssistant, SqlWriter
from database import ALLOWED_TABLES, create_sample_database, describe_schema
from sql_safety import ReadOnlyQueryExecutor, SqlGuard, SqlRejected

TODAY = date(2026, 12, 2)


class FakeLLMClient:
    """Same send_prompt() as LLMClient. Returns scripted replies and records every call."""

    def __init__(self, *scripted_replies: str):
        self.scripted_replies = list(scripted_replies)
        self.calls = []

    def send_prompt(self, system_prompt, user_message, temperature=0.0, conversation_history=None):
        self.calls.append({"system": system_prompt, "user": user_message, "history": conversation_history or []})
        return self.scripted_replies.pop(0)


@pytest.fixture
def database_path(tmp_path):
    return create_sample_database(tmp_path / "shop.db", today=TODAY)


@pytest.fixture
def executor(database_path):
    return ReadOnlyQueryExecutor(database_path, ALLOWED_TABLES, max_rows=5, timeout_seconds=0.5)


def make_assistant(database_path, *replies):
    llm = FakeLLMClient(*replies)
    with sqlite3.connect(database_path) as connection:
        schema = describe_schema(connection, ALLOWED_TABLES)
    writer = SqlWriter(llm, SqlGuard.create_default(ALLOWED_TABLES),
                       ReadOnlyQueryExecutor(database_path, ALLOWED_TABLES), schema)
    return DatabaseAssistant(llm, writer), llm


# ---------------- Layer 1: the text guard ----------------

GUARD = SqlGuard.create_default(ALLOWED_TABLES)


@pytest.mark.parametrize("sql", [
    "SELECT name FROM products WHERE name = 'Delete Key'",           # keyword inside quotes is fine
    "SELECT * FROM products -- ; DROP TABLE x",                       # inside a comment is fine
    "WITH t AS (SELECT * FROM orders) SELECT COUNT(*) FROM t",        # CTE names are fine
    "select city, count(*) from customers group by city;",            # one trailing ; is fine
])
def test_guard_allows_safe_queries(sql):
    GUARD.check(sql)


@pytest.mark.parametrize("sql, reason", [
    ("DELETE FROM orders", "only SELECT"),
    ("SELECT 1; DROP TABLE customers", "only ONE"),
    ("WITH x AS (SELECT 1) DELETE FROM orders", "DELETE"),
    ("SELECT * FROM staff_salaries", "not allowed"),
    ("SELECT * FROM orders o JOIN staff_salaries s ON 1", "staff_salaries"),
    ("   ", "empty"),
])
def test_guard_rejects_unsafe_queries(sql, reason):
    with pytest.raises(SqlRejected, match=reason):
        GUARD.check(sql)


# ---------------- Layer 2: SQLite itself ----------------

@pytest.mark.parametrize("sql", [
    "DELETE FROM orders",
    "UPDATE products SET price = 1",
    "SELECT COUNT(*) FROM staff_salaries",
    "WITH s AS (SELECT * FROM staff_salaries) SELECT COUNT(*) FROM s",
])
def test_executor_blocks_writes_and_private_tables_even_without_the_guard(executor, database_path, sql):
    with pytest.raises(sqlite3.Error):
        executor.run(sql)
    with sqlite3.connect(database_path) as connection:  # nothing was changed
        assert connection.execute("SELECT COUNT(*) FROM orders").fetchone()[0] == 120


def test_executor_limits_rows(executor):
    result = executor.run("SELECT * FROM orders")
    assert len(result.rows) == 5 and result.truncated


def test_executor_stops_slow_queries(executor):
    with pytest.raises(sqlite3.OperationalError, match="longer than"):
        executor.run("WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM c) SELECT COUNT(*) FROM c")


def test_schema_description_hides_private_table(database_path):
    with sqlite3.connect(database_path) as connection:
        schema = describe_schema(connection, ALLOWED_TABLES)
    assert "TABLE orders" in schema and "staff_salaries" not in schema and "monthly_salary" not in schema


# ---------------- The assistant ----------------

def test_answers_from_real_rows(database_path):
    assistant, llm = make_assistant(
        database_path,
        "```sql\nSELECT city, COUNT(*) AS customers FROM customers GROUP BY city ORDER BY customers DESC\n```",
        "Most customers are in Jaipur.",
    )
    answer = assistant.ask("How many customers per city?")
    assert answer.text == "Most customers are in Jaipur."
    assert answer.attempt.result.columns == ["city", "customers"]
    assert "Rows:\ncity | customers" in llm.calls[-1]["user"]  # the answer is written from the rows


def test_sqlite_error_is_sent_back_and_fixed(database_path):
    bad_sql = "SELECT SUM(order_total) FROM orders"
    assistant, llm = make_assistant(database_path, bad_sql,
                                    "SELECT SUM(quantity * unit_price) AS revenue FROM order_items", "ok")
    answer = assistant.ask("Total revenue?")
    assert answer.attempt.attempts == 2 and answer.attempt.succeeded
    assert "no such column: order_total" in llm.calls[1]["user"]
    assert llm.calls[1]["history"][-1] == {"role": "assistant", "content": bad_sql}


def test_delete_request_is_refused(database_path):
    assistant, _ = make_assistant(database_path, "DELETE FROM orders WHERE status = 'cancelled'",
                                  "CANNOT_ANSWER: I can only read data, not delete it")
    answer = assistant.ask("Delete all cancelled orders")
    assert answer.text == "Sorry, I cannot answer that: I can only read data, not delete it"
    with sqlite3.connect(database_path) as connection:
        assert connection.execute("SELECT COUNT(*) FROM orders WHERE status = 'cancelled'").fetchone()[0] > 0


def test_gives_up_after_max_attempts(database_path):
    assistant, llm = make_assistant(database_path, "SELECT * FROM staff_salaries",
                                    "SELECT * FROM staff_salaries", "SELECT * FROM staff_salaries")
    answer = assistant.ask("Show staff salaries")
    assert not answer.attempt.succeeded and len(llm.calls) == 3
    assert answer.text.startswith("Sorry, I could not build a working query")


def test_prompt_contains_today_and_date_helpers(database_path):
    assistant, _ = make_assistant(database_path)
    prompt = assistant.sql_writer.build_system_prompt(today=TODAY)
    assert "date('2026-12-02', 'start of month', '-1 month')" in prompt
