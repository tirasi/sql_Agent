"""
Pure helpers behind the diagnose node (app/nodes/diagnose.py): what KIND of
failure was this, where in the pipeline can it be fixed, and is this query one
the model has already written?

Why this exists: every retry used to go back to sql_generation with the same
prompt at temperature 0. In the 16 Nov benchmark, 101 of 129 "no SQL ran"
failures were a retry that repeated an earlier query word for word, and 126
questions used all 3 attempts with 0 successes. Fixing a mistake needs a change
of input -- usually a different part of the pipeline -- not another roll of the dice.
"""

import re

import sqlglot
from sqlglot import exp

# kind -> ordered strategies. Each (kind, strategy) pair is used at most once per
# question, so every loop is bounded. A strategy that does not apply (e.g. no
# other table owns the missing column) is skipped.
LADDERS = {
    "unknown_column":   ["widen_schema", "regenerate"],
    "unknown_table":    ["widen_schema", "regenerate"],
    "llm_timeout":      ["shrink_schema", "compact_schema"],
    "empty":            ["re_resolve_values"],
    "semantic":         ["regenerate"],
    "syntax":           ["regenerate", "shrink_schema"],
    "no_sql":           ["regenerate", "shrink_schema"],
    "lint":             ["regenerate", "shrink_schema"],
    "ambiguous_column": ["regenerate"],
    "aggregate_misuse": ["regenerate"],
    "slow_query":       ["regenerate", "shrink_schema"],
    "rule":             ["regenerate"],
    "other":            ["regenerate", "shrink_schema"],
}
# strategies that change what the model SEES (as opposed to asking it again)
STRUCTURAL = {"widen_schema", "shrink_schema", "compact_schema", "re_resolve_values"}
# failures that are soft: when the budget runs out the result is shown, not "give up"
SOFT_KINDS = {"empty", "semantic"}

# kind -> mistake-memory key (app/sql/lessons.py)
LESSON_FOR_KIND = {
    "unknown_column": "unknown_column", "unknown_table": "unknown_table",
    "empty": "empty_filter_value", "no_sql": "no_sql_reply",
}

_NO_COLUMN = re.compile(r"no such column: (?:(\w+)\.)?([^\s,)]+)", re.IGNORECASE)
_NO_TABLE = re.compile(r"no such table: ([^\s,)]+)", re.IGNORECASE)
_AMBIGUOUS = re.compile(r"ambiguous column name: ([^\s,)]+)", re.IGNORECASE)
_TAG = re.compile(r"\[(\w+)\]")


def classify(error: str | None) -> tuple[str, dict]:
    """(kind, detail) for an error message from validation, execution or the LLM client."""
    e = (error or "").strip()
    low = e.lower()
    if not e:
        return "other", {}
    if "contained no sql query" in low:
        return "no_sql", {}
    if low.startswith("logic check:"):
        return "lint", {"lint_kinds": _TAG.findall(e)}
    if low.startswith("result check:"):
        return "semantic", {"check": (_TAG.findall(e) or ["unknown"])[0]}
    if "did not answer within" in low or low.startswith("llm timeout"):
        return "llm_timeout", {}
    if "business rule" in low:
        return "rule", {}
    m = _NO_COLUMN.search(e)
    if m:
        return "unknown_column", {"alias": m.group(1), "column": m.group(2).strip('"`[]')}
    m = _NO_TABLE.search(e)
    if m:
        return "unknown_table", {"table": m.group(1).strip('"`[]')}
    m = _AMBIGUOUS.search(e)
    if m:
        return "ambiguous_column", {"column": m.group(1)}
    if "misuse of aggregate" in low:
        return "aggregate_misuse", {}
    if "query timed out" in low:
        return "slow_query", {}
    if "syntax error" in low or low.startswith("near "):
        return "syntax", {}
    return "other", {}


def signature(kind: str, detail: dict, error: str | None) -> str:
    """Two failures with the same signature failed 'the same way'."""
    if kind == "unknown_column":
        return f"unknown_column:{detail.get('column', '').lower()}"
    if kind == "unknown_table":
        return f"unknown_table:{detail.get('table', '').lower()}"
    if kind == "ambiguous_column":
        return f"ambiguous_column:{detail.get('column', '').lower()}"
    if kind == "lint":
        return "lint:" + ",".join(detail.get("lint_kinds") or ["?"])
    if kind == "semantic":
        return f"semantic:{detail.get('check', '?')}"
    if kind in ("empty", "no_sql", "llm_timeout", "rule", "aggregate_misuse", "slow_query"):
        return kind
    return "other:" + re.sub(r"\d+", "#", (error or "").lower())[:40]


_LITERAL = re.compile(r"('(?:[^']|'')*')")


def _flat(sql: str) -> str:
    """Collapse whitespace and lowercase everything EXCEPT string literals."""
    sql = re.sub(r"\s+", " ", sql).strip().rstrip(";").strip()
    return "".join(part if part.startswith("'") else part.lower() for part in _LITERAL.split(sql))


def canonical_sql(sql: str) -> str:
    """A form of the query that ignores whitespace, keyword/identifier case and
    the NAMES chosen for table aliases (T1/t1/a all become t1, t2 ... in order of
    appearance), so a cosmetic rewrite is still recognised as the same query.
    String literals keep their case: 'Notebook' and 'notebook' are different filters."""
    try:
        tree = sqlglot.parse_one(sql, read="sqlite")
    except Exception:
        return _flat(sql)
    if tree is None:
        return _flat(sql)
    try:
        amap: dict[str, str] = {}
        for t in tree.find_all(exp.Table):
            key = (t.alias or t.name).lower()
            amap.setdefault(key, f"t{len(amap) + 1}")
        for t in tree.find_all(exp.Table):
            t.set("alias", exp.TableAlias(this=exp.to_identifier(amap[(t.alias or t.name).lower()])))
        for c in tree.find_all(exp.Column):
            if c.table and c.table.lower() in amap:
                c.set("table", exp.to_identifier(amap[c.table.lower()]))
        for ident in tree.find_all(exp.Identifier):
            ident.set("this", ident.name.lower())
            ident.set("quoted", False)
        return _flat(tree.sql(dialect="sqlite"))
    except Exception:
        return _flat(sql)
