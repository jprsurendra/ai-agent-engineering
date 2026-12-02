"""
sql_guard.py: checks the LLM's SQL BEFORE it touches the database.

The LLM writes SQL as text. That text could be:
    DELETE FROM orders                              (the user asked to "remove" something)
    SELECT 1; DROP TABLE customers                  (two statements, the second destroys data)
    SELECT * FROM staff_salaries                    (private table)

THE CHECKS (parent and child classes, like the pipeline steps in example 06)

    SqlCheck (abstract)          check(sql) -> raises SqlRejected with a clear reason
    ├── SingleStatementCheck     exactly one statement (no "; DROP ...")
    ├── SelectOnlyCheck          must start with SELECT or WITH
    ├── ForbiddenKeywordCheck    no INSERT, UPDATE, DELETE, DROP, ATTACH, PRAGMA, ...
    └── AllowedTablesCheck       only tables from the allowed list

Before checking, string literals and comments are removed, so that
    SELECT * FROM products WHERE name = 'Delete Key'
is NOT rejected just because the word "Delete" appears inside quotes.

IMPORTANT: this guard reads SQL with simple text rules, and text rules can be
fooled. It gives the LLM a CLEAR reason to fix its query. The real guarantee
is in query_executor.py: a read-only connection plus an SQLite "authorizer"
that refuses every write and every private table, whatever the SQL says.
Two independent layers: if one misses something, the other still holds.
"""
import re
from abc import ABC, abstractmethod


class SqlRejected(Exception):
    """Raised when a query is not allowed. The message is shown to the LLM so it can fix the SQL."""


def strip_literals_and_comments(sql: str) -> str:
    """
    Remove what must not be scanned for keywords:
        'Delete Key'      -> ''        (string literal)
        -- comment        -> (removed)
        /* comment */     -> (removed)
    """
    sql = re.sub(r"'(?:[^']|'')*'", "''", sql)          # 'text' and 'it''s'
    sql = re.sub(r'"(?:[^"]|"")*"', '""', sql)            # "quoted identifiers"
    sql = re.sub(r"--[^\n]*", " ", sql)                   # -- line comment
    sql = re.sub(r"/\*.*?\*/", " ", sql, flags=re.DOTALL)  # /* block comment */
    return sql


class SqlCheck(ABC):
    """One rule. Child classes implement check()."""

    @abstractmethod
    def check(self, cleaned_sql: str) -> None:
        """Raise SqlRejected if the rule is broken. `cleaned_sql` has no literals or comments."""


class SingleStatementCheck(SqlCheck):
    def check(self, cleaned_sql: str) -> None:
        # A ";" is only allowed at the very end.
        if ";" in cleaned_sql.strip().rstrip(";"):
            raise SqlRejected("only ONE SQL statement is allowed (found more than one ';')")


class SelectOnlyCheck(SqlCheck):
    def check(self, cleaned_sql: str) -> None:
        first_word = cleaned_sql.strip().split(None, 1)[0].upper() if cleaned_sql.strip() else ""
        if first_word not in ("SELECT", "WITH"):
            raise SqlRejected(f"only SELECT queries are allowed (the query starts with '{first_word}')")


class ForbiddenKeywordCheck(SqlCheck):
    FORBIDDEN = ("INSERT", "UPDATE", "DELETE", "DROP", "ALTER", "CREATE", "REPLACE", "TRUNCATE",
                 "ATTACH", "DETACH", "PRAGMA", "VACUUM", "REINDEX", "GRANT", "REVOKE")

    def check(self, cleaned_sql: str) -> None:
        words = set(re.findall(r"[A-Za-z_]+", cleaned_sql.upper()))
        found = sorted(words.intersection(self.FORBIDDEN))
        if found:
            raise SqlRejected(f"the query must only READ data, but it contains: {', '.join(found)}")


class AllowedTablesCheck(SqlCheck):
    def __init__(self, allowed_tables: tuple[str, ...]):
        self.allowed_tables = {table.lower() for table in allowed_tables}

    def check(self, cleaned_sql: str) -> None:
        # The word after FROM or JOIN is a table name (or a CTE name, which we also accept).
        cte_names = {name.lower() for name in re.findall(r"(\w+)\s+AS\s*\(", cleaned_sql, flags=re.IGNORECASE)}
        used_tables = {name.lower() for name in re.findall(r"\b(?:FROM|JOIN)\s+(\w+)", cleaned_sql, flags=re.IGNORECASE)}
        unknown = sorted(used_tables - self.allowed_tables - cte_names)
        if unknown:
            raise SqlRejected(f"these tables do not exist or are not allowed: {', '.join(unknown)}. "
                              f"Use only: {', '.join(sorted(self.allowed_tables))}")


class SqlGuard:
    """Runs every check in order. The first broken rule stops the query."""

    def __init__(self, checks: list[SqlCheck]):
        self.checks = checks

    @classmethod
    def create_default(cls, allowed_tables: tuple[str, ...]) -> "SqlGuard":
        return cls([
            SingleStatementCheck(),
            SelectOnlyCheck(),
            ForbiddenKeywordCheck(),
            AllowedTablesCheck(allowed_tables),
        ])

    def check(self, sql: str) -> None:
        """Raise SqlRejected if the query is not allowed."""
        cleaned_sql = strip_literals_and_comments(sql)
        if not cleaned_sql.strip():
            raise SqlRejected("the query is empty")
        for sql_check in self.checks:
            sql_check.check(cleaned_sql)
