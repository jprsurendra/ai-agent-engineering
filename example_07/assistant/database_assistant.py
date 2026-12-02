"""
database_assistant.py: question in, short answer (plus the SQL and rows) out.

    1. SqlWriter      : LLM writes SQL, the guard and SQLite check and run it (self-correcting)
    2. answer writer  : LLM explains the rows in plain words, using ONLY those rows

The answer always comes with the SQL that produced it. A manager can check
the query, and you can debug a wrong answer by reading it.
"""
from llm import LLMClient
from .prompts import ANSWER_WRITER_PROMPT
from .sql_writer import SqlAttemptResult, SqlWriter


class AssistantAnswer:
    def __init__(self, question: str, text: str, attempt: SqlAttemptResult):
        self.question = question
        self.text = text        # the answer for the user
        self.attempt = attempt  # SQL, rows, errors: for display and debugging


class DatabaseAssistant:
    def __init__(self, llm_client: LLMClient, sql_writer: SqlWriter):
        self.llm_client = llm_client
        self.sql_writer = sql_writer

    def ask(self, question: str) -> AssistantAnswer:
        attempt = self.sql_writer.answer_with_sql(question)

        if attempt.cannot_answer_reason:
            # Fixed text, not LLM text: the reason comes from the SQL step.
            return AssistantAnswer(question, f"Sorry, I cannot answer that: {attempt.cannot_answer_reason}", attempt)

        if not attempt.succeeded:
            return AssistantAnswer(question, "Sorry, I could not build a working query for that question. "
                                             "Please try asking it in a different way.", attempt)

        message = f"Question: {question}\n\nRows:\n{attempt.result.as_text_table()}"
        text = self.llm_client.send_prompt(ANSWER_WRITER_PROMPT, message, temperature=0.2)
        return AssistantAnswer(question, text, attempt)
