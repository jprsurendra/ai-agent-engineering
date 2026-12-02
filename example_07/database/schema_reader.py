"""
schema_reader.py: describes the database to the LLM.

The LLM cannot look inside the database. It can only write good SQL if we tell
it which tables and columns exist. We read that straight from SQLite, so the
description can never be out of date.

Only ALLOWED tables are described. A table the LLM is never told about is the
first (but not the only) protection for private data.
"""
import sqlite3


def describe_schema(connection: sqlite3.Connection, allowed_tables: tuple[str, ...],
                    sample_rows: int = 2) -> str:
    """
    Text such as:
        TABLE products (product_id INTEGER, name TEXT, category TEXT, price REAL)
          example rows: (1, 'Bluetooth Headphones', 'Electronics', 1499.0) ...
    Example rows show the LLM what the values look like ('delivered', not 'DELIVERED').
    """
    lines = []
    for table in allowed_tables:
        # PRAGMA table_info returns one row per column: (cid, name, type, notnull, default, pk)
        columns = connection.execute(f"PRAGMA table_info({table})").fetchall()
        column_text = ", ".join(f"{column[1]} {column[2]}" for column in columns)
        lines.append(f"TABLE {table} ({column_text})")

        foreign_keys = connection.execute(f"PRAGMA foreign_key_list({table})").fetchall()
        for key in foreign_keys:  # (id, seq, table, from, to, ...)
            lines.append(f"  {table}.{key[3]} -> {key[2]}.{key[4]}")

        rows = connection.execute(f"SELECT * FROM {table} LIMIT {sample_rows}").fetchall()
        if rows:
            lines.append("  example rows: " + " | ".join(repr(row) for row in rows))
    return "\n".join(lines)
