"""
sql_writer.py: the LLM step that turns a question into SQL, with self-correction.

    question ─► LLM writes SQL ─► guard check ─► run on database ─► rows
                     ▲                │               │
                     └──── error ◄────┴───────────────┘   (at most max_attempts times)

Errors from BOTH the guard ("only SELECT queries are allowed") and from SQLite
itself ("no such column: order_total") are sent back to the LLM with its own
previous SQL. These are exactly the kind of mistakes an LLM fixes well once it
sees the error, the same idea as the invoice self-correction in example 06.
"""
import re
import sqlite3
from datetime import date

from llm import LLMClient
from sql_safety import QueryResult, ReadOnlyQueryExecutor, SqlGuard, SqlRejected
from .prompts import CANNOT_ANSWER, SQL_FIX_PROMPT, SQL_WRITER_PROMPT


class SqlAttemptResult:
    """What happened when we tried to answer one question with SQL."""

    def __init__(self, sql: str = "", result: QueryResult | None = None, cannot_answer_reason: str = "",
                 errors: list[str] | None = None, attempts: int = 0):
        self.sql = sql
        self.result = result
        self.cannot_answer_reason = cannot_answer_reason
        self.errors = errors or []
        self.attempts = attempts

    @property
    def succeeded(self) -> bool:
        return self.result is not None


class SqlWriter:
    def __init__(self, llm_client: LLMClient, guard: SqlGuard, executor: ReadOnlyQueryExecutor,
                 schema_text: str, max_attempts: int = 3):
        self.llm_client = llm_client
        self.guard = guard
        self.executor = executor
        self.schema_text = schema_text
        self.max_attempts = max_attempts

    def build_system_prompt(self, today: date | None = None) -> str:
        return SQL_WRITER_PROMPT.format(schema=self.schema_text, today=(today or date.today()).isoformat(),
                                        cannot_answer=CANNOT_ANSWER)

    @staticmethod
    def clean_sql(llm_reply: str) -> str:
        """Remove ```sql fences and 'SQL:' labels that LLMs like to add."""
        text = re.sub(r"```(?:sql)?", "", llm_reply, flags=re.IGNORECASE).strip()
        text = re.sub(r"^(?:sql|query)\s*:\s*", "", text, flags=re.IGNORECASE)
        return text.strip()

    def answer_with_sql(self, question: str) -> SqlAttemptResult:
        system_prompt = self.build_system_prompt()
        llm_reply = self.llm_client.send_prompt(system_prompt, question)
        errors: list[str] = []

        for attempt in range(1, self.max_attempts + 1):
            sql = self.clean_sql(llm_reply)

            if sql.upper().startswith(CANNOT_ANSWER):
                reason = sql[len(CANNOT_ANSWER):].lstrip(" :") or "not possible with this database"
                print(f"      attempt {attempt}: LLM says it cannot answer ({reason})")
                return SqlAttemptResult(cannot_answer_reason=reason, attempts=attempt)

            print(f"      attempt {attempt}: SQL = {sql}")
            try:
                self.guard.check(sql)              # layer 1: clear reasons for the LLM
                result = self.executor.run(sql)    # layer 2: SQLite enforces read-only + private tables
                print(f"      attempt {attempt}: {len(result.rows)} row(s)")
                return SqlAttemptResult(sql=sql, result=result, attempts=attempt)
            except SqlRejected as error:
                problem = f"rejected by the safety guard: {error}"
            except sqlite3.Error as error:
                problem = f"SQLite error: {error}"

            errors.append(problem)
            print(f"      attempt {attempt}: {problem}")
            if attempt == self.max_attempts:
                break

            # Show the LLM its own SQL and the exact error, then ask again.
            conversation_so_far = [{"role": "user", "content": question},
                                   {"role": "assistant", "content": llm_reply}]
            llm_reply = self.llm_client.send_prompt(
                system_prompt,
                SQL_FIX_PROMPT.format(error=problem, cannot_answer=CANNOT_ANSWER),
                conversation_history=conversation_so_far,
            )

        return SqlAttemptResult(sql=sql, errors=errors, attempts=self.max_attempts)
