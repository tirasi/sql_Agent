"""
Node: diagnose  (the back-tracking router)
Reached whenever a round fails: validation found the SQL unusable, execution
errored or returned nothing, the result looked wrong (semantic_check), or the
LLM timed out. It does NOT call an LLM. It decides where to go back to:

  failure                                   first strategy            then
  ----------------------------------------  ------------------------  --------------------
  unknown column / table                    widen_schema -> schema_retrieval (add the owner tables)
                                                                      regenerate
  LLM timeout / prompt too large            shrink_schema -> schema_retrieval (fewer columns)
                                                                      compact_schema (minimal)
  empty result                              re_resolve_values -> value_resolve (closest stored values)
  result looks wrong (NULL, many rows)      regenerate -> sql_generation with the named complaint
  syntax / no SQL / failed logic check      regenerate                shrink_schema
  anything else                             regenerate

Rules that stop the loops:
  - each (failure kind, strategy) pair is spent at most once per question;
  - if the SAME failure comes back right after a plain "regenerate", stop now
    instead of spending the next attempt on a third identical try;
  - the shared attempt budget (MAX_SQL_ATTEMPTS) still applies.
When it stops: "give_up" for hard failures, "accept" (show what we have) for
soft ones (empty or suspicious results), which are not errors.
"""

from app.config import MAX_SQL_ATTEMPTS
from app.schema.catalog import get_catalog
from app.schema.retriever import top_tables
from app.sql import lessons
from app.sql.diagnose import (LADDERS, LESSON_FOR_KIND, SOFT_KINDS, classify, signature)
from app.state.agent_state import AgentState


def _failure(state: AgentState) -> tuple[str, dict, str]:
    """(kind, detail, error text) for whatever just failed."""
    if state.get("llm_timeout"):
        err = state.get("execution_error") or "LLM timeout"
        return "llm_timeout", {}, err
    if state.get("semantic_failure"):
        err = state["semantic_failure"]
        kind, detail = classify(err)
        return kind, detail, err
    if state.get("empty_result_retry"):
        return "empty", {}, "the query returned 0 rows"
    err = state.get("validation_error") or state.get("execution_error") or ""
    kind, detail = classify(err)
    return kind, detail, err


def _widen_targets(kind: str, detail: dict, state: AgentState) -> list[str]:
    """Tables the model needs but did not see (empty list = widening cannot help)."""
    have = {t.lower() for t in state.get("relevant_tables") or []}
    cat = get_catalog()
    if kind == "unknown_column":
        col = (detail.get("column") or "").lower()
        return [t for t, m in cat.items() if t.lower() not in have and col in {c.lower() for c in m["columns"]}]
    if kind == "unknown_table":
        question = state.get("resolved_input") or state["user_input"]
        return [t for t in top_tables(question, 6) if t.lower() not in have][:3]
    return []


def diagnose_node(state: AgentState) -> dict:
    attempts = state.get("attempts", 0)
    kind, detail, error = _failure(state)
    sig = signature(kind, detail, error)
    prev_sigs = state.get("error_signatures") or []
    used = set(state.get("retry_modes_used") or [])
    level = state.get("schema_level") or 0
    soft = kind in SOFT_KINDS
    stop = "accept" if soft else "give_up"

    if LESSON_FOR_KIND.get(kind):
        lessons.record(LESSON_FOR_KIND[kind])

    out = {"failure_kind": kind, "failure_detail": detail, "error_signatures": [sig],
           "llm_timeout": False}

    if kind != "llm_timeout" and attempts >= MAX_SQL_ATTEMPTS:
        return {**out, "retry_mode": stop, "retry_reason": "attempt budget used"}
    if prev_sigs and prev_sigs[-1] == sig and state.get("last_retry_mode") == "regenerate":
        lessons.record("repeated_query")
        return {**out, "retry_mode": stop, "retry_reason": f"same failure twice ({sig})"}

    for mode in LADDERS.get(kind, LADDERS["other"]):
        if f"{kind}:{mode}" in used:
            continue
        feedback = None
        if mode == "widen_schema":
            extra = _widen_targets(kind, detail, state)
            if not extra:
                continue
            feedback = {"extra_tables": extra}
        elif mode == "shrink_schema" and level >= 1:
            continue
        elif mode == "compact_schema" and level >= 2:
            continue
        return {**out, "retry_mode": mode, "last_retry_mode": mode, "schema_feedback": feedback,
                "retry_modes_used": [f"{kind}:{mode}"], "retry_reason": None}
    return {**out, "retry_mode": stop, "retry_reason": f"no strategy left for {kind}"}
