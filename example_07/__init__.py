"""
example_07: Database Query Assistant (Text-to-SQL).

Ask questions about a shop database in plain language. The LLM writes SQL,
the SQL is checked and run safely, and the LLM explains the rows.

    database/     sample SQLite shop database + schema description for the LLM
    sql_safety/   SqlGuard (text checks, parent/child classes)
                  ReadOnlyQueryExecutor (read-only file, SQLite authorizer, time limit)
    assistant/    SqlWriter (LLM + self-correction), DatabaseAssistant

How to run (from inside this folder):
    cd example_07
    python3 main.py
    python3 -m pytest -q
"""
