"""
Validates SQL without running it for real, using SQLite's own parser via
EXPLAIN. Must be given the READ-ONLY connection: its authorizer rejects
writes, unlisted functions and uncatalogued columns at prepare time, so
`EXPLAIN DELETE ...` fails here with "not authorized" instead of passing.

conn.execute() also refuses multiple statements ("SELECT 1; DROP TABLE x").
Depending on the Python version that raises sqlite3.ProgrammingError (3.12+)
or sqlite3.Warning (older), and Warning is NOT a subclass of sqlite3.Error --
so both are caught explicitly.
"""

import sqlite3


def validate_sql(conn: sqlite3.Connection, query: str) -> tuple[bool, str | None]:
    if not query or not query.strip():
        return False, ("your reply contained no SQL query. Reply with exactly one SQLite SELECT "
                       "query in a ```sql block, using only the tables in the schema.")
    try:
        conn.execute(f"EXPLAIN {query}")
        return True, None
    except (sqlite3.Error, sqlite3.Warning) as e:
        return False, str(e)
