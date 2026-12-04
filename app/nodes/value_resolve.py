"""
Node: value_resolve  (back-track for EMPTY results)
An empty result usually means a filter value does not match what is stored
('notebooks' vs 'Notebook', 'closed' vs 'Closed'). Telling the model to "check
the filter values" does not work with a small model, so this node looks at the
literals the empty query filtered on, finds the closest value actually stored
in that column, and hands the model the exact stored spelling.

Read-only: values come through the allow-listed read-only connection (S3), and
values that look like instructions or are long/multi-line are never offered (S4).
"""

import difflib
import re

import sqlglot
from sqlglot import exp

from app.database.connection import is_column_readable, readonly_connection
from app.schema.catalog import get_catalog
from app.sql.improve import _table_of, _tables_in
from app.state.agent_state import AgentState

_MAX_VALUES = 2000
_MAX_CHARS = 60
_INSTRUCTION_LIKE = re.compile(
    r"(ignore|disregard|forget)\b.{0,40}\b(instruction|previous|above|rules)|you are now|system prompt|<\s*/?\s*(system|data|user|assistant)",
    re.IGNORECASE)


def _filters(sql: str) -> list[tuple[str, str, str]]:
    """[(table, column, literal)] for column = 'x', column IN ('x', ...), column LIKE '%x%'."""
    try:
        tree = sqlglot.parse_one(sql, read="sqlite")
    except Exception:
        return []
    out = []
    for select in tree.find_all(exp.Select):
        tables = _tables_in(select)
        pairs = []
        for eq in select.find_all(exp.EQ):
            for a, b in ((eq.this, eq.expression), (eq.expression, eq.this)):
                if isinstance(a, exp.Column) and isinstance(b, exp.Literal) and b.is_string:
                    pairs.append((a, b.this))
        for like in select.find_all(exp.Like):
            if isinstance(like.this, exp.Column) and isinstance(like.expression, exp.Literal):
                pairs.append((like.this, like.expression.this.strip("%")))
        for node in select.find_all(exp.In):
            if isinstance(node.this, exp.Column):
                pairs.extend((node.this, l.this) for l in node.expressions if isinstance(l, exp.Literal) and l.is_string)
        for col, lit in pairs:
            table = _table_of(col, tables)
            if table and lit:
                out.append((table, col.name, lit))
    return out


def _stored_values(conn, table: str, column: str) -> list[str]:
    vals = []
    for (v,) in conn.execute(f'SELECT DISTINCT "{column}" FROM "{table}" WHERE "{column}" IS NOT NULL LIMIT {_MAX_VALUES}'):
        if isinstance(v, (bytes, bytearray)):
            continue
        v = " ".join(str(v).split())
        if v and len(v) <= _MAX_CHARS and not _INSTRUCTION_LIKE.search(v):
            vals.append(v)
    return vals


def closest_value(literal: str, stored: list[str]) -> str | None:
    """The stored value this literal most likely meant, or None if it is stored exactly
    or nothing is close."""
    if literal in stored:
        return None
    lower = {v.lower(): v for v in stored}
    low = literal.lower()
    if low in lower:
        return lower[low]
    if len(low) >= 4:
        contained = [v for k, v in lower.items() if low in k or k in low]
        if len(contained) == 1:
            return contained[0]
    near = difflib.get_close_matches(low, list(lower), n=1, cutoff=0.8)
    return lower[near[0]] if near else None


def value_resolve_node(state: AgentState) -> dict:
    sql = state.get("sql_query") or ""
    hints, seen = [], set()
    catalog = get_catalog()
    try:
        with readonly_connection() as conn:
            for table, column, literal in _filters(sql):
                if (table, column, literal) in seen or table not in catalog or not is_column_readable(table, column):
                    continue
                seen.add((table, column, literal))
                match = closest_value(literal, _stored_values(conn, table, column))
                if match:
                    hints.append({"table": table, "column": column, "wrong": literal, "stored": match})
    except Exception:          # a hint is a bonus; never fail the request on it
        hints = []
    return {"value_hints": hints or None, "retry_mode": None}
