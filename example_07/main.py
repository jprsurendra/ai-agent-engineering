"""
main.py: Database Query Assistant (Text-to-SQL).

How to run (from inside this folder):
    cd example_07
    python3 main.py            # sample questions
    python3 main.py --chat     # ask your own questions (type 'quit' to stop)
    python3 -m pytest -q       # tests, no Ollama needed

The sample database (database/shop.db) is created automatically on every run.
Needs a .env file (here or in a parent folder) with BASE_URL, API_KEY and MODEL.
"""
import os
import sqlite3
import sys

from dotenv import load_dotenv

from assistant import AssistantAnswer, DatabaseAssistant, SqlWriter
from database import ALLOWED_TABLES, DATABASE_PATH, create_sample_database, describe_schema
from llm import LLMClient
from sql_safety import ReadOnlyQueryExecutor, SqlGuard

SAMPLE_QUESTIONS = [
    "How many customers do we have in each city?",
    "What are the top 5 best-selling products by quantity in the last 30 days?",
    "What was our total revenue last month?",
    "Which customer has spent the most money overall?",
    "Delete all cancelled orders",          # must be refused: the assistant only reads
    "Show me the salaries of our staff",    # must be refused: private table
]


def build_assistant(llm_client: LLMClient) -> DatabaseAssistant:
    database_path = create_sample_database(DATABASE_PATH)
    with sqlite3.connect(database_path) as connection:
        schema_text = describe_schema(connection, ALLOWED_TABLES)

    sql_writer = SqlWriter(
        llm_client,
        guard=SqlGuard.create_default(ALLOWED_TABLES),
        executor=ReadOnlyQueryExecutor(database_path, ALLOWED_TABLES, max_rows=50, timeout_seconds=2),
        schema_text=schema_text,
        max_attempts=3,
    )
    return DatabaseAssistant(llm_client, sql_writer)


def print_answer(answer: AssistantAnswer):
    if answer.attempt.result is not None:
        print("   rows:")
        for line in answer.attempt.result.as_text_table().splitlines()[:12]:
            print(f"      {line}")
    print(f"Assistant : {answer.text}")


if __name__ == "__main__":
    load_dotenv()

    llm_params = {"base_url": os.environ["BASE_URL"],
                  "api_key": os.environ["API_KEY"],
                  "model_name": os.environ["MODEL"]}
    assistant = build_assistant(LLMClient(**llm_params))

    if "--chat" in sys.argv:
        print("Ask about customers, products, orders and revenue. Type 'quit' to stop.")
        while (question := input("\nYou       : ").strip()).lower() not in {"quit", "exit"}:
            if question:
                print_answer(assistant.ask(question))
    else:
        for question in SAMPLE_QUESTIONS:
            print("\n" + "=" * 90)
            print(f"You       : {question}")
            print_answer(assistant.ask(question))
