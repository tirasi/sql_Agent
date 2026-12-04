"""
Node 3: sql_generation
Writes CANDIDATE queries (C1). The candidates are validated, executed and
compared by result in the next nodes; the majority answer wins, and a
disagreement with no majority becomes a clarifying question (C9).

- Round 1: SQL_CANDIDATES calls -- call 1 at temperature 0, the rest sampled
  at 0.7. Each call may itself return up to 3 queries when it sees several
  readings of the question, each tagged "-- interpretation: ...".
- Retry rounds (after an error, or after an empty result): one call with
  the previous query + the problem.
- If the user just picked a reading from a clarifying question, its SQL is
  reused directly -- no LLM call.
- NO REPEATS: every query the model writes is remembered (canonical form: case,
  whitespace and alias names ignored). A retry that returns a query already
  tried is thrown away and regenerated once, at a higher temperature, with the
  failed queries listed ("do not write these again"). If it repeats again the
  graph stops (state["stuck"]) instead of burning another attempt. The one
  exception is the empty-result re-check, where "same query again" is allowed.
- Retry rounds sample at a RAISED temperature (RETRY_BASE_TEMPERATURE + 0.2 per
  extra attempt), not at 0: the same prompt at 0 gives the same query.

Prompt context added here:
- C7: today's date and the stored date format, so "last month" works.
- C4: exact SQL for business terms ("sales" = SUM(orders.amount)).
- C8: on a follow-up, the previous question and its SQL.
"""

import os
import re
from datetime import date
from app.state.agent_state import AgentState
from app.llm.client import call_llm, LLMTimeout
from app.config import SQL_CANDIDATES, REFERENCE_DATE, RETRY_BASE_TEMPERATURE, MAX_TRIED_SHOWN
from app.schema.catalog import get_catalog
from app.sql import lessons
from app.sql.diagnose import canonical_sql
from app.sql.repair import aliases as sql_aliases

PROMPTS_DIR = os.path.join(os.path.dirname(__file__), "..", "prompts")
MAX_CANDIDATES = 5
EMPTY_RESULT_HINT = (
    "The query ran but returned 0 rows. Check that filter values match the stored "
    "values exactly (see VALUES MENTIONED IN THE QUESTION), that joins use the join "
    "paths, and that no filter was added that the question did not ask for. If 0 rows "
    "is genuinely the correct answer, return the same query again."
)


def _load_prompt(filename: str) -> str:
    with open(os.path.join(PROMPTS_DIR, filename), "r") as f:
        return f.read()


# ---------- C3: robust SQL extraction ----------

_FENCE = re.compile(r"```[ \t]*(?:sql|sqlite)?[ \t]*\n?(.*?)```", re.IGNORECASE | re.DOTALL)
_INTERP = re.compile(r"--\s*interpretation\s*:\s*(.+)", re.IGNORECASE)
# a real CTE: WITH [RECURSIVE] name [(cols)] AS (
_CTE = re.compile(r"\bwith\s+(?:recursive\s+)?\w+\s*(?:\([^)]*\))?\s+as\s*\(", re.IGNORECASE)
_LINE_START = re.compile(r"(?im)^[ \t]*(?:select\b|with\s+(?:recursive\s+)?\w+\s*(?:\([^)]*\))?\s+as\s*\()")
_SQL_WORDS = re.compile(r"^\s*(select|from|where|join|left|right|inner|outer|cross|on|and|or|group|order|"
                        r"having|limit|offset|union|except|intersect|with|as|case|when|then|else|end|"
                        r"\)|\(|,|--)", re.IGNORECASE)


def _trim_trailing_prose(sql: str) -> str:
    """Cut explanations the model wrote after the query."""
    if ";" in sql:
        sql = sql[:sql.index(";")]
    kept = []
    for line in sql.splitlines():
        if kept and line.strip() and not _SQL_WORDS.match(line) and re.match(r"^\s*[A-Z][a-z]+\s", line) \
                and not line.startswith((" ", "\t")):
            break        # "This query counts ..." -> stop
        kept.append(line)
    return "\n".join(kept)


def clean_sql(raw: str) -> str:
    """Extract the SQL from a model reply.

    Old version: kept everything from the first word "with" or "select"
    ANYWHERE, so "Here is the query with a join: SELECT ..." became
    "with a join: SELECT ...", which failed and wasted a retry.
    New order: 1) the first ```sql fenced block; 2) a SELECT / real CTE at the
    start of a line; 3) a real CTE anywhere; 4) the first upper-case SELECT,
    else the last "select". Comment lines are dropped and trailing prose is
    cut. If there is no SELECT at all (e.g. the model wrote DELETE), the text
    is kept so the read-only validator can see and block it."""
    text = raw.strip()
    m = _FENCE.search(text)
    if m:
        text = m.group(1)
    text = "\n".join(l for l in text.splitlines() if not l.strip().startswith("--")).strip()

    start = None
    m = _LINE_START.search(text) or _CTE.search(text)
    if m:
        start = m.start()
    else:
        upper = re.search(r"\bSELECT\b", text)
        if upper:
            start = upper.start()
        else:
            allsel = list(re.finditer(r"\bselect\b", text, re.IGNORECASE))
            if allsel:
                start = allsel[-1].start()
    if start is not None:
        text = _trim_trailing_prose(text[start:])
    return text.strip().rstrip(";").strip()


_SQL_START = re.compile(r"^\s*(select|with|insert|update|delete|drop|alter|create|replace|pragma|attach|vacuum)\b",
                        re.IGNORECASE)


def looks_like_sql(text: str) -> bool:
    """False for replies like "I'm sorry, but I can't assist with that." -- they
    used to be sent to SQLite as if they were SQL. Write statements still count
    as SQL so the read-only guard can see and refuse them."""
    return bool(_SQL_START.match(text or ""))


def parse_candidates(raw: str) -> list[dict]:
    """[{"sql", "interpretation"}] from one reply (one or several fenced queries)."""
    out = []
    fences = list(_FENCE.finditer(raw))
    if fences:
        prev_end = 0
        for f in fences:
            before = raw[prev_end:f.start()]
            interp = _INTERP.findall(before) or _INTERP.findall(f.group(1))
            out.append({"sql": clean_sql(f.group(0)), "interpretation": interp[-1].strip() if interp else None})
            prev_end = f.end()
    else:
        chunks = re.split(r"(?=--\s*interpretation\s*:)", raw, flags=re.IGNORECASE)
        for ch in chunks:
            if not ch.strip():
                continue
            interp = _INTERP.findall(ch)
            sql = clean_sql(ch)
            if sql:
                out.append({"sql": sql, "interpretation": interp[0].strip() if interp else None})
    return [c for c in out if c["sql"] and looks_like_sql(c["sql"])]


def _norm_sql(sql: str) -> str:
    return re.sub(r"\s+", " ", sql).strip().lower()


# ---------- prompt context ----------

def today() -> str:
    return REFERENCE_DATE or date.today().isoformat()


def _date_context() -> str:
    """C7: the reference date, WITHOUT assuming a storage format. The old text
    said "dates are stored as YYYY-MM-DD", true for dummy.db but wrong for
    e.g. BIRD's yearmonth.Date ('201201'), so the model used strftime(),
    which returns NULL on that format. The schema now shows example values."""
    d = today()
    return (f"Today's date is {d}. Look at the example values in the schema to see how each "
            f"date column is stored (e.g. 'YYYY-MM-DD', 'YYYYMM', a year number) and compare in "
            f"that same format; for example, the year of 'YYYYMM' text is SUBSTR(col, 1, 4). "
            f"strftime()/date() only work on 'YYYY-MM-DD...' text. For relative dates use the "
            f"date above, e.g. date('{d}', '-30 days'). Do not use date('now').")


def error_hint(error: str | None, sql: str | None = None) -> str:
    """Turn a bare SQLite error into a concrete pointer. Small models often
    cannot fix 'no such column: T2.Consumption' from the message alone
    (BIRD q1479 failed 3 times); naming the table that HAS the column does.
    With the failed `sql`, the hint also names the alias to use instead."""
    if not error:
        return ""
    cat = get_catalog()
    m = re.search(r"no such column: (?:(\w+)\.)?(\S+)", error)
    if m:
        alias, col = m.group(1), m.group(2).strip('"`[]')
        owners = [t for t, meta in cat.items() if col.lower() in {c.lower() for c in meta["columns"]}]
        if owners:
            tip = f"Hint: column {col} exists in table(s): {', '.join(owners)}."
            if alias:
                tip += f" In your query the alias {alias} does not point to that table; use the alias of {owners[0]}."
            if sql:
                amap = sql_aliases(sql)

                def spelled(a: str) -> str:          # the alias exactly as the model wrote it
                    m2 = re.search(r"\b" + re.escape(a) + r"\b", sql, re.IGNORECASE)
                    return m2.group(0) if m2 else a
                shown = ", ".join(f"{spelled(a)}={t}" for a, t in amap.items() if a != t.lower())
                target = amap.get((alias or "").lower())
                if target and target in cat and col.lower() not in {c.lower() for c in cat[target]["columns"]}:
                    tip += f" Alias {alias} is table {target}, which has no column {col}."
                usable = [a for a, t in amap.items() if t in owners and a != t.lower()] or \
                         [t for t in amap.values() if t in owners]
                if usable:
                    tip += f" Write {spelled(usable[0])}.{col}."
                if shown:
                    tip += f" Aliases in your query: {shown}."
            return "\n" + tip
        return f"\nHint: no table has a column named {col}. Use only columns listed in the schema."
    m = re.search(r"no such table: (\S+)", error)
    if m:
        return f"\nHint: there is no table {m.group(1)}. Available tables: {', '.join(cat)}."
    if "misuse of aggregate" in error:
        return ("\nHint: COUNT/SUM/AVG/MAX/MIN cannot be used in WHERE. Put those conditions in "
                "HAVING after a GROUP BY (e.g. GROUP BY T1.id HAVING COUNT(T2.id) > 10).")
    if "ambiguous column name" in error:
        return "\nHint: prefix the column with its table alias (e.g. T1.col)."
    return ""


def _metric_context(state: AgentState) -> str:
    hints = state.get("metric_hints") or []
    if not hints:
        return ""
    return "\nDEFINITIONS (use exactly):\n" + "\n".join(
        f"  - \"{h['term']}\" means {h['sql']}  ({h['description']})" for h in hints) + "\n"


def _followup_context(state: AgentState) -> str:
    history = state.get("history") or []
    if not (state.get("is_follow_up") and history and history[-1].get("sql")):
        return ""
    last = history[-1]
    return ("\nThe new question is a FOLLOW-UP to this previous question. Change the previous "
            "query to answer the new one.\n"
            f"  Previous question: {last['question']}\n"
            f"  Previous SQL: {' '.join(last['sql'].split())}\n")


def _one_line(sql: str, limit: int = 300) -> str:
    flat = " ".join((sql or "").split())
    return flat if len(flat) <= limit else flat[:limit] + " ..."


def _tried_block(state: AgentState, problem: str | None = None) -> str:
    """The failed queries (newest first, at most MAX_TRIED_SHOWN) and why each failed."""
    rows, seen = [], set()
    last = state.get("sql_query")
    if last and problem and state.get("attempts", 0) > 0:
        rows.append((last, problem.strip().splitlines()[0]))
        seen.add(canonical_sql(last))
    for h in reversed(state.get("attempt_history") or []):
        err, sql = h.get("error"), h.get("sql")
        if not sql or not err or "in code" in err or err.startswith("logic fix"):
            continue
        key = canonical_sql(sql)
        if key not in seen:
            seen.add(key)
            rows.append((sql, err))
    rows = rows[:MAX_TRIED_SHOWN]
    if not rows:
        return ""
    return ("\nALREADY TRIED (these did not work; do NOT write them again -- change the approach):\n" +
            "\n".join(f"  {i}. {_one_line(sql)}\n     problem: {' '.join(str(err).split())[:160]}"
                      for i, (sql, err) in enumerate(rows, 1)) + "\n")


def _value_block(state: AgentState) -> str:
    hints = state.get("value_hints") or []
    if not hints:
        return ""
    return "\nVALUE CHECK (stored spelling found in the database):\n" + "\n".join(
        f"  - {h['table']}.{h['column']} = '{h['wrong']}' matched nothing; the closest stored value is "
        f"'{h['stored']}' -- use it exactly." for h in hints) + "\n"


_RESET = {"retry_mode": None, "semantic_failure": None, "llm_timeout": False, "stuck": False, "value_hints": None}


def _collect(system_prompt: str, question: str, temps: list[float]) -> tuple[list[dict], bool]:
    """Run one call per temperature; identical SQL from two calls is run once but
    counts as two votes (the model producing the same query again is evidence of
    agreement). Returns (candidates, timed_out)."""
    cands, by_key = [], {}
    # "multi" = this query came from a reply that itself offered SEVERAL readings:
    # the model saw real ambiguity. Disagreement between single-reading replies
    # is just sampling noise (C9 only asks the user about the former).
    for call_no, t in enumerate(temps):
        try:
            raw = call_llm(system_prompt, question, node_name="sql_generation", temperature=t)
        except LLMTimeout:
            return cands, True            # more calls on the same oversized prompt would time out too
        parsed = parse_candidates(raw)
        multi = len(parsed) > 1
        for c in parsed:
            key = _norm_sql(c["sql"])
            if key in by_key:
                by_key[key]["votes"] += 1
                by_key[key]["interpretation"] = by_key[key]["interpretation"] or c["interpretation"]
                by_key[key]["multi"] = by_key[key]["multi"] or multi
            elif len(cands) < MAX_CANDIDATES:
                by_key[key] = {**c, "votes": 1, "call": call_no, "multi": multi}
                cands.append(by_key[key])
    return cands, False


def sql_generation_node(state: AgentState) -> dict:
    attempts = state.get("attempts", 0)

    if state.get("chosen_sql") and attempts == 0:      # C9: user picked a reading
        cands = [{"sql": state["chosen_sql"], "interpretation": state.get("chosen_interpretation"), "votes": 1}]
        return {"candidates": cands, "sql_query": cands[0]["sql"], "attempts": 1,
                "execution_error": None, "empty_result_retry": False,
                "tried_sql": [canonical_sql(cands[0]["sql"])], **_RESET}

    question = state.get("resolved_input") or state["user_input"]
    empty_retry = bool(state.get("empty_result_retry"))
    if empty_retry:
        problem = EMPTY_RESULT_HINT
    else:
        problem = state.get("semantic_failure") or state.get("validation_error") or state.get("execution_error")
    ctx = dict(
        schema_context=state.get("schema_context") or "",
        join_context=state.get("join_context") or "(single table -- no joins needed)",
        date_context=_date_context(),
        metric_context=_metric_context(state),
        followup_context=_followup_context(state),
        lessons_block=lessons.block(question, state.get("relevant_tables")),
        tried_block="",
        value_block=_value_block(state),
    )

    if attempts == 0 or not problem:
        system_prompt = _load_prompt("sql_generation.md").format(**ctx)
        temps = [0.0] + [0.7] * max(0, SQL_CANDIDATES - 1)
    else:
        ctx["tried_block"] = "" if empty_retry else _tried_block(state, problem)
        system_prompt = _load_prompt("sql_retry.md").format(
            error=problem + error_hint(problem, state.get("sql_query")),
            previous_query=state.get("sql_query"), **ctx)
        temp = RETRY_BASE_TEMPERATURE / 2 if empty_retry else min(0.9, RETRY_BASE_TEMPERATURE + 0.2 * (attempts - 1))
        temps = [round(temp, 2)]

    cands, timed_out = _collect(system_prompt, question, temps)
    if timed_out and not cands:
        # the model could not answer in time: diagnose retries with a smaller schema
        return {"candidates": [], "execution_error": "LLM timeout: the model did not answer in time "
                "(prompt too large or model too slow)", "llm_timeout": True,
                **{k: v for k, v in _RESET.items() if k != "llm_timeout"}}

    tried = set(state.get("tried_sql") or [])
    if cands and tried and not empty_retry:
        fresh = [c for c in cands if canonical_sql(c["sql"]) not in tried]
        if not fresh:
            # every query is one that already failed: ask again, once, with them listed
            ctx["tried_block"] = _tried_block(state, problem) or (
                f"\nALREADY TRIED (did not work): {_one_line(state.get('sql_query') or '')}\n")
            ctx["tried_block"] += "Your last answer repeated one of them. Write a DIFFERENT query.\n"
            again = _load_prompt("sql_retry.md").format(
                error=(problem or "") + error_hint(problem, state.get("sql_query")),
                previous_query=state.get("sql_query"), **ctx)
            more, _ = _collect(again, question, [0.8])
            fresh = [c for c in more if canonical_sql(c["sql"]) not in tried]
            if not fresh:
                lessons.record("repeated_query")
                return {"candidates": [], "stuck": True, "execution_error": "the model only repeated queries "
                        "that had already failed", **{k: v for k, v in _RESET.items() if k != "stuck"}}
        cands = fresh
    if not cands:
        # the model answered in prose (a refusal, a question back ...) instead of SQL
        cands = [{"sql": "", "interpretation": None, "votes": 1}]

    return {
        "candidates": cands,
        "sql_query": cands[0]["sql"],
        "attempts": attempts + 1,
        "execution_error": None,      # clear stale errors from the previous round
        "empty_result_retry": False,
        "tried_sql": [canonical_sql(c["sql"]) for c in cands if c["sql"]],
        **_RESET,
    }
