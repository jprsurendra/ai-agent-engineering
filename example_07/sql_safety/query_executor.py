"""
query_executor.py: runs a query on the database, in a way that CANNOT change or leak data.

Three independent protections, all enforced by SQLite itself (not by text rules):

1. READ-ONLY CONNECTION
   The file is opened with "mode=ro". SQLite refuses every write on this connection.

2. AUTHORIZER
   SQLite calls our function for every action a query wants to do, BEFORE doing it:
       "read column price of table products"          -> we answer OK
       "read column monthly_salary of staff_salaries" -> we answer DENY
       "delete from orders"                           -> we answer DENY
   So even a query that fooled the text guard is stopped here.

3. TIME AND SIZE LIMITS
   A query such as an endless recursive WITH could run forever. A "progress handler"
   checks the clock while SQLite works and stops the query after `timeout_seconds`.
   We also return at most `max_rows` rows, so a huge result cannot flood the LLM.
"""
import sqlite3
import time
from pathlib import Path

# The only SQLite actions a read query needs. SQLITE_RECURSIVE allows "WITH RECURSIVE"
# (useful for date series); the time limit below stops one that never ends.
# (getattr with 33: the constant's number, for Python versions that do not export the name.)
READ_ACTIONS = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION,
                getattr(sqlite3, "SQLITE_RECURSIVE", 33)}


class QueryResult:
    def __init__(self, columns: list[str], rows: list[tuple], truncated: bool):
        self.columns = columns
        self.rows = rows
        self.truncated = truncated  # True if there were more than max_rows rows

    def as_text_table(self) -> str:
        """Rows as a small text table, for the LLM and for printing."""
        if not self.rows:
            return "(no rows)"
        lines = [" | ".join(self.columns)]
        lines += [" | ".join(str(value) for value in row) for row in self.rows]
        if self.truncated:
            lines.append(f"... (only the first {len(self.rows)} rows are shown)")
        return "\n".join(lines)


class ReadOnlyQueryExecutor:
    def __init__(self, database_path: Path, allowed_tables: tuple[str, ...],
                 max_rows: int = 50, timeout_seconds: float = 2.0):
        self.database_path = Path(database_path)
        self.allowed_tables = {table.lower() for table in allowed_tables}
        self.max_rows = max_rows
        self.timeout_seconds = timeout_seconds
        self.private_tables: set[str] = set()  # filled when a connection is opened

    def open_read_only_connection(self) -> sqlite3.Connection:
        # "file:...?mode=ro" with uri=True opens the file READ-ONLY (protection 1).
        connection = sqlite3.connect(f"file:{self.database_path}?mode=ro", uri=True)
        # Learn the names of ALL real tables BEFORE the authorizer is switched on.
        self.private_tables = {
            name.lower() for (name,) in connection.execute("SELECT name FROM sqlite_master WHERE type = 'table'")
        } - self.allowed_tables
        connection.set_authorizer(self.authorize)  # protection 2
        return connection

    def authorize(self, action: int, argument_1, argument_2, database_name, trigger_name) -> int:
        """
        Called by SQLite for every step of a query. Return SQLITE_OK to allow, SQLITE_DENY to refuse.
        For SQLITE_READ, argument_1 is the table name and argument_2 the column name.

        A name in a SQLITE_READ can also be a temporary result (a WITH ... AS name), so we
        deny by the list of real PRIVATE tables rather than allow by the list of allowed ones.
        """
        if action not in READ_ACTIONS:
            return sqlite3.SQLITE_DENY  # any write, schema change, ATTACH, PRAGMA, ...
        if action == sqlite3.SQLITE_READ and argument_1 and argument_1.lower() in self.private_tables:
            return sqlite3.SQLITE_DENY  # e.g. staff_salaries, even inside a WITH or a JOIN
        return sqlite3.SQLITE_OK

    def run(self, sql: str) -> QueryResult:
        """Run one SELECT. Raises sqlite3.Error with SQLite's own message if anything goes wrong."""
        connection = self.open_read_only_connection()
        deadline = time.monotonic() + self.timeout_seconds
        # Called every 1000 SQLite steps; returning a non-zero value stops the query (protection 3).
        connection.set_progress_handler(lambda: int(time.monotonic() > deadline), 1000)
        try:
            cursor = connection.execute(sql)
            columns = [description[0] for description in cursor.description or []]
            rows = cursor.fetchmany(self.max_rows + 1)  # one extra row tells us if there are more
            return QueryResult(columns, rows[: self.max_rows], truncated=len(rows) > self.max_rows)
        except sqlite3.OperationalError as error:
            if "interrupted" in str(error):
                raise sqlite3.OperationalError(
                    f"query stopped: it took longer than {self.timeout_seconds} seconds") from error
            raise
        finally:
            connection.close()
