"""
Mistake memory.

The agent used to learn nothing from its failures: the same kind of mistake
(a self-comparing join, an invented column, "most" answered with MAX + GROUP BY)
was made, caught and forgotten on every question.

Now every mistake the validator or diagnose node catches is COUNTED here, by
kind, in a small JSON file (LESSONS_FILE). Once a kind has been seen
LESSONS_MIN_COUNT times, a fixed one-line reminder for it is added to the SQL
prompt -- but only for questions it applies to (e.g. the "superlative" reminder
is never shown for a plain COUNT question). The reminder texts are written by
us, never copied from model output or database values, so nothing the database
contains can reach a prompt through here (S4).

This is the weakest of the safeguards on purpose: a 3B model ignores prompt
hints often, so every mistake that can be caught by a code rule is also in
app/sql/improve.py. Lessons cover the rest.

Never raises: a broken or read-only lessons file just means no lessons.
"""

import json
import os
import re
import tempfile
import threading
from datetime import datetime, timezone

from app.config import LESSONS_ENABLED, LESSONS_FILE, LESSONS_MIN_COUNT, MAX_LESSONS_SHOWN

_lock = threading.Lock()
_SUPERLATIVE = re.compile(r"\b(most|least|highest|lowest|top|max(?:imum)?|min(?:imum)?|largest|smallest|"
                          r"biggest|best|worst|fewest|greatest)\b", re.IGNORECASE)

# kind -> (reminder, applies(question, tables))
LESSONS = {
    "alias_confusion": (
        "In joins, write every column as <alias>.<column> using the alias of the table that owns the column.",
        lambda q, t: len(t) >= 2),
    "unknown_column": (
        "Use only column names exactly as written in the schema; never invent a column.",
        lambda q, t: True),
    "unknown_table": (
        "Use only table names exactly as written in the schema.",
        lambda q, t: True),
    "self_compare_join": (
        "A JOIN condition must compare columns of two DIFFERENT tables (see the join paths), "
        "never a table's column with itself.",
        lambda q, t: len(t) >= 2),
    "sum_text_column": (
        "SUM and AVG only work on numeric columns; use COUNT for text columns.",
        lambda q, t: True),
    "cartesian_join": (
        "Every table in FROM/JOIN must be connected by a join condition and used in the query.",
        lambda q, t: len(t) >= 2),
    "superlative_group": (
        "For 'which/who has the most/least/highest/lowest ...' use ORDER BY <aggregate> DESC/ASC LIMIT 1, "
        "not MAX() in the SELECT list with GROUP BY.",
        lambda q, t: bool(_SUPERLATIVE.search(q))),
    "hint_ignored": (
        "Use every value, column and threshold named in the Hint exactly as written.",
        lambda q, t: "hint:" in q.lower()),
    "number_ignored": (
        "Every number in the question is a filter, threshold or LIMIT: use it in the query.",
        lambda q, t: bool(re.search(r"\d", q.split("\nHint:")[0]))),
    "value_ignored": (
        "If the question names a value stored in the database, filter on that column with the exact stored value.",
        lambda q, t: True),
    "percent_out_of_range": (
        "A percentage is between 0 and 100: divide part by total and multiply by 100.",
        lambda q, t: bool(re.search(r"percent", q, re.IGNORECASE))),
    "top_n_rows": (
        "'Top N' needs ORDER BY ... LIMIT N, so exactly N rows come back.",
        lambda q, t: bool(re.search(r"\btop\s+\d+", q, re.IGNORECASE))),
    "empty_filter_value": (
        "Filter values must equal the stored values exactly (check spelling, capitalisation, plural).",
        lambda q, t: True),
    "null_result": (
        "If a query returns NULL, the column or filter is wrong: check the stored value formats in the schema examples.",
        lambda q, t: True),
    "not_a_single_value": (
        "A 'how many' question asks for ONE number: use COUNT without GROUP BY unless it says per/each.",
        lambda q, t: bool(re.search(r"\bhow many\b", q, re.IGNORECASE))),
    "repeated_query": (
        "If a query failed, change it; do not send the same query again.",
        lambda q, t: True),
    "no_sql_reply": (
        "Always answer with exactly one SQL query in a ```sql block, never with an apology or prose.",
        lambda q, t: True),
}


def _load() -> dict:
    try:
        with open(LESSONS_FILE) as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def record(kind: str) -> None:
    """Count one catch of this mistake kind. Unknown kinds are ignored."""
    if not LESSONS_ENABLED or kind not in LESSONS:
        return
    try:
        with _lock:
            data = _load()
            entry = data.get(kind) or {"count": 0}
            entry["count"] = int(entry.get("count", 0)) + 1
            entry["last_seen"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
            data[kind] = entry
            directory = os.path.dirname(os.path.abspath(LESSONS_FILE))
            fd, tmp = tempfile.mkstemp(dir=directory, prefix=".lessons_", suffix=".tmp")
            with os.fdopen(fd, "w") as f:
                json.dump(data, f, indent=1, sort_keys=True)
            os.replace(tmp, LESSONS_FILE)
    except OSError:
        pass                       # memory is best-effort


def counts() -> dict[str, int]:
    return {k: int(v.get("count", 0)) for k, v in _load().items() if k in LESSONS}


def block(question: str, tables: list[str] | None) -> str:
    """Prompt text with the lessons that apply to this question ('' if none)."""
    if not LESSONS_ENABLED:
        return ""
    seen = [(n, k) for k, n in counts().items() if n >= LESSONS_MIN_COUNT]
    chosen = []
    for n, kind in sorted(seen, reverse=True):
        text, applies = LESSONS[kind]
        if applies(question or "", tables or []):
            chosen.append(text)
        if len(chosen) == MAX_LESSONS_SHOWN:
            break
    if not chosen:
        return ""
    return "\nMISTAKES TO AVOID (caught in earlier questions):\n" + "\n".join(f"  - {t}" for t in chosen) + "\n"
