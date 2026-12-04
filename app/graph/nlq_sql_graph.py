import logging

from langgraph.graph import StateGraph, START, END

from app.state.agent_state import AgentState
from app.nodes.intent_guard import intent_guard_node
from app.nodes.context_resolution import context_resolution_node
from app.nodes.schema_retrieval import schema_retrieval_node
from app.nodes.sql_generation import sql_generation_node
from app.nodes.validation import validation_node
from app.nodes.execution import execution_node
from app.nodes.response_generation import response_generation_node
from app.nodes.clarify import clarify_node
from app.nodes.diagnose import diagnose_node
from app.nodes.value_resolve import value_resolve_node
from app.nodes.semantic_check import semantic_check_node


log = logging.getLogger("nlq_sql")


def give_up_node(state: AgentState) -> dict:
    """Out of retries. S7: the raw DB error (which leaks table/column names)
    is logged server-side and kept in attempt_history for the debug trace,
    but the user only sees a friendly message."""
    last = state.get("execution_error") or state.get("validation_error") or "unknown error"
    log.warning("give_up after %s attempts (%s); last error: %s; sql: %s",
                state.get("attempts", 0), state.get("retry_reason"), last, state.get("sql_query"))
    return {"final_answer": (
        f"Sorry, I couldn't answer that reliably after {state.get('attempts', 0)} attempts. "
        "Try rephrasing the question, or name the table or column you mean."
    )}


"""
The graph. Forward path (a chain):

  intent_guard -> context_resolution -> schema_retrieval -> sql_generation
      -> validation -> execution -> semantic_check -> response_generation

Every failure on that path goes to ONE place, diagnose, which decides where to
go back to (see app/nodes/diagnose.py) instead of always re-asking sql_generation:

  validation  invalid SQL / failed logic check ---\
  execution   error / empty result              ---+--> diagnose --> schema_retrieval   widen or shrink the schema
  semantic_check  NULL or wrong-shaped result   ---|             --> value_resolve      closest stored filter values
  sql_generation  LLM timeout                   ---/             --> sql_generation     regenerate (new input, no repeats)
                                                                 --> give_up | response_generation (accept)
  sql_generation  only repeated queries  --------------------------------------------> give_up
  execution       candidates disagree    --------------------------------------------> clarify
                  (the user's pick re-enters at context_resolution on the next turn)
"""


def _route_after_guard(state: AgentState) -> str:
    return END if state.get("blocked") else "context_resolution"


def _route_after_generation(state: AgentState) -> str:
    if state.get("stuck"):
        return "give_up"               # nothing new to try
    if state.get("llm_timeout"):
        return "diagnose"              # shrink the schema and retry
    return "validation"


def _route_after_validation(state: AgentState) -> str:
    if state.get("blocked"):
        return END                     # write / restricted read: refuse, don't retry
    return "execution" if state["is_valid"] else "diagnose"


def _route_after_execution(state: AgentState) -> str:
    if state.get("execution_error"):
        return "diagnose"
    if state.get("needs_clarification"):
        return "clarify"                   # C9: readings disagree -> ask
    if state.get("empty_result_retry"):
        return "diagnose"                  # C1: re-check an empty result once (value check first)
    return "semantic_check"


def _route_after_semantic(state: AgentState) -> str:
    return "diagnose" if state.get("semantic_failure") else "response_generation"


_AFTER_DIAGNOSE = {
    "widen_schema": "schema_retrieval", "shrink_schema": "schema_retrieval", "compact_schema": "schema_retrieval",
    "re_resolve_values": "value_resolve", "regenerate": "sql_generation",
    "accept": "response_generation", "give_up": "give_up",
}


def _route_after_diagnose(state: AgentState) -> str:
    return _AFTER_DIAGNOSE.get(state.get("retry_mode") or "give_up", "give_up")


def build_graph():
    graph = StateGraph(AgentState)

    graph.add_node("intent_guard", intent_guard_node)
    graph.add_node("context_resolution", context_resolution_node)
    graph.add_node("schema_retrieval", schema_retrieval_node)
    graph.add_node("sql_generation", sql_generation_node)
    graph.add_node("validation", validation_node)
    graph.add_node("execution", execution_node)
    graph.add_node("semantic_check", semantic_check_node)
    graph.add_node("diagnose", diagnose_node)
    graph.add_node("value_resolve", value_resolve_node)
    graph.add_node("response_generation", response_generation_node)
    graph.add_node("give_up", give_up_node)
    graph.add_node("clarify", clarify_node)

    graph.add_edge(START, "intent_guard")
    graph.add_conditional_edges(
        "intent_guard", _route_after_guard,
        {"context_resolution": "context_resolution", END: END},
    )
    graph.add_edge("context_resolution", "schema_retrieval")
    graph.add_edge("schema_retrieval", "sql_generation")
    graph.add_conditional_edges(
        "sql_generation", _route_after_generation,
        {"validation": "validation", "diagnose": "diagnose", "give_up": "give_up"},
    )
    graph.add_conditional_edges(
        "validation", _route_after_validation,
        {"execution": "execution", "diagnose": "diagnose", END: END},
    )
    graph.add_conditional_edges(
        "execution", _route_after_execution,
        {"semantic_check": "semantic_check", "clarify": "clarify", "diagnose": "diagnose"},
    )
    graph.add_conditional_edges(
        "semantic_check", _route_after_semantic,
        {"response_generation": "response_generation", "diagnose": "diagnose"},
    )
    graph.add_conditional_edges(
        "diagnose", _route_after_diagnose,
        {"schema_retrieval": "schema_retrieval", "value_resolve": "value_resolve",
         "sql_generation": "sql_generation", "response_generation": "response_generation",
         "give_up": "give_up"},
    )
    graph.add_edge("value_resolve", "sql_generation")
    graph.add_edge("response_generation", END)
    graph.add_edge("give_up", END)
    graph.add_edge("clarify", END)

    return graph.compile()
