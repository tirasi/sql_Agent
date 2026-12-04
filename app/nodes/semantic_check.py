"""
Node: semantic_check
Runs after execution picked a result. If the result is clearly not an answer
(see app/sql/result_check.py) the graph goes back through diagnose to
sql_generation, with the problem named in the retry prompt. Acts once per
question: a second suspicious result is shown as it is.
"""

from app.config import MAX_SQL_ATTEMPTS
from app.sql import lessons
from app.sql.result_check import check_result
from app.state.agent_state import AgentState


def semantic_check_node(state: AgentState) -> dict:
    question = state.get("resolved_input") or state["user_input"]
    issue = check_result(question, state.get("rows") or [], state.get("columns") or [])
    if issue and (state.get("semantic_retries") or 0) < 1 and state.get("attempts", 0) < MAX_SQL_ATTEMPTS:
        kind = next((k for k in ("null_result", "percent_out_of_range", "top_n_rows") if f"[{k}]" in issue),
                    "not_a_single_value")
        lessons.record(kind)
        return {"semantic_failure": issue, "semantic_retries": 1}
    return {"semantic_failure": None}
