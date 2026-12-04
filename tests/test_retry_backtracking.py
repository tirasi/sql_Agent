"""
Regression tests for the retry / back-tracking logic. No Ollama: every LLM call is
a scripted fake. Run:  python -m pytest tests/test_retry_backtracking.py -q

What these protect (each came from the 16 Nov benchmark, see bench/failure_report.py):
  - a retry must not repeat an earlier query (101 of 129 no-SQL failures did);
  - a retry must change its input: higher temperature, a "tried and failed" list, the alias fix named;
  - the graph goes back to the node that can fix the failure, not always to sql_generation;
  - loops end early when the same failure comes back.
"""
import os
import shutil
import sys
import tempfile
from contextlib import ExitStack
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
_tmp = tempfile.mkdtemp(prefix="nlq_retry_")
shutil.copy(ROOT / "dummy.db", os.path.join(_tmp, "t.db"))
os.environ.update(DB_PATH=os.path.join(_tmp, "t.db"), SQL_CANDIDATES="3", REFERENCE_DATE="2024-07-15")
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

import pytest                                                          # noqa: E402
import app.nodes.schema_retrieval as sr                                # noqa: E402
import app.nodes.sql_generation as sg                                  # noqa: E402
import app.nodes.response_generation as rg                             # noqa: E402
import app.nodes.validation as val                                     # noqa: E402
from app.graph.nlq_sql_graph import build_graph                        # noqa: E402
from app.llm.client import LLMTimeout                                  # noqa: E402
from app.nodes.diagnose import diagnose_node                           # noqa: E402
from app.nodes.value_resolve import closest_value                      # noqa: E402
from app.schema import retriever                                       # noqa: E402
from app.sql.diagnose import canonical_sql, classify, signature       # noqa: E402
from app.state.agent_state import make_initial_state                   # noqa: E402

GRAPH = build_graph()

# a query no table can satisfy: orders has no column "price" (cannot be repaired in code)
BAD = "SELECT c.name, sum(o.price) FROM customers c JOIN orders o ON o.customer_id = c.id GROUP BY c.id"
BAD2 = "SELECT c.name, avg(o.price) FROM customers c JOIN orders o ON o.customer_id = c.id GROUP BY c.id"
GOOD = "SELECT c.name, sum(o.amount) FROM customers c JOIN orders o ON o.customer_id = c.id GROUP BY c.id"


def fence(sql, interp=None):
    head = f"-- interpretation: {interp}\n" if interp else ""
    return f"{head}```sql\n{sql}\n```"


def run(question, sql_replies, router='["customers","orders"]', history=None, patches=()):
    """sql_replies are consumed in order; an Exception instance is raised instead of returned."""
    replies = iter(sql_replies)
    prompts, temps, router_calls = [], [], []

    def fake_sql(system, user, node_name=None, temperature=0.0):
        prompts.append(system)
        temps.append(temperature)
        r = next(replies)
        if isinstance(r, Exception):
            raise r
        return r

    def fake_router(*a, **k):
        router_calls.append(1)
        return router
    with ExitStack() as stack:
        stack.enter_context(mock.patch.object(sr, "call_llm", side_effect=fake_router))
        stack.enter_context(mock.patch.object(sg, "call_llm", side_effect=fake_sql))
        stack.enter_context(mock.patch.object(rg, "call_llm", return_value="ok"))
        for p in patches:
            stack.enter_context(p)
        state = GRAPH.invoke(make_initial_state(question, history))
    state["_prompts"], state["_temps"], state["_router_calls"] = prompts, temps, len(router_calls)
    return state


# ---------------------------------------------------------------- 1. retry input changes

def test_retry_raises_temperature_and_lists_tried_queries():
    s = run("Total amount per customer?", [fence(BAD)] * 3 + [fence(GOOD)])
    assert s["_temps"][:3] == [0.0, 0.7, 0.7] and s["_temps"][3] == pytest.approx(0.4)   # retry is not temperature 0
    retry = s["_prompts"][-1]
    assert "ALREADY TRIED" in retry and "o.price" in retry
    assert len(s["rows"]) == 4 and s["attempts"] == 2


def test_error_hint_names_the_alias_to_use():
    sql = "SELECT T3.name FROM orders T3 JOIN customers T1 ON T1.id = T3.customer_id"
    h = sg.error_hint("no such column: T3.name", sql)
    assert "Alias T3 is table orders, which has no column name" in h and "Write T1.name" in h


# ---------------------------------------------------------------- 1. no-repeat guard

def test_repeated_query_is_rejected_regenerated_and_not_counted_as_an_attempt():
    s = run("Total amount per customer?", [fence(BAD)] * 3 + [fence(BAD), fence(GOOD)])
    assert len(s["rows"]) == 4
    assert s["attempts"] == 2                                  # the rejected repeat was free
    assert len(s["_prompts"]) == 5 and "repeated one of them" in s["_prompts"][-1]
    assert s["_temps"][-1] == 0.8


def test_model_that_only_repeats_stops_without_spending_more_attempts():
    s = run("Total amount per customer?", [fence(BAD)] * 3 + [fence(BAD)] * 10)
    assert s["final_answer"].startswith("Sorry, I couldn't answer")
    assert s["stuck"] is True and s["attempts"] == 1
    assert len(s["_prompts"]) == 5                             # 3 first-round calls + retry + one regenerate


def test_same_failure_twice_stops_before_the_third_attempt():
    # two DIFFERENT queries with the SAME problem (no column price): give up after attempt 2
    s = run("Total amount per customer?", [fence(BAD)] * 3 + [fence(BAD2)] + [fence(GOOD)] * 5)
    assert s["final_answer"].startswith("Sorry")
    assert s["attempts"] == 2 and len(s["_prompts"]) == 4
    assert s["error_signatures"] == ["unknown_column:price", "unknown_column:price"]


def test_empty_result_recheck_may_repeat_the_same_query():
    q = "SELECT name FROM customers WHERE city = 'Chennai'"
    s = run("Customers in Chennai?", [fence(q)] * 3 + [fence(q)])
    assert s["rows"] == [] and s["final_answer"].startswith("No matching records") and not s.get("stuck")


def test_canonical_sql_ignores_aliases_case_and_spacing_but_not_literals():
    a = canonical_sql("SELECT T1.name FROM customers AS T1 JOIN orders AS T2 ON T2.customer_id=T1.id WHERE T2.product='Notebook'")
    b = canonical_sql("select c.NAME from customers c join orders o on o.customer_id = c.id where o.product = 'Notebook' ")
    c = canonical_sql("select c.name from customers c join orders o on o.customer_id = c.id where o.product = 'notebook'")
    assert a == b and a != c


# ---------------------------------------------------------------- back track 1: widen the schema

def test_unknown_column_goes_back_to_schema_retrieval_and_widens():
    bad = "SELECT name, amount FROM customers"                 # amount lives in orders, not in the router's set
    no_repair = [mock.patch.object(val, "repair_missing_join", return_value=None),
                 mock.patch.object(val, "repair_alias", return_value=None)]
    s = run("Show each customer name and the amount.", [fence(bad)] * 3 + [fence(
        "SELECT c.name, o.amount FROM customers c JOIN orders o ON o.customer_id = c.id")],
        router='["customers"]', patches=no_repair)
    assert s["retry_modes_used"] == ["unknown_column:widen_schema"]
    assert "orders" in s["relevant_tables"] and "TABLE orders" in s["_prompts"][-1]
    assert s["_router_calls"] == 1                              # the back-track did not call the router again
    assert len(s["rows"]) == 6


def test_widen_is_skipped_when_no_table_owns_the_column():
    st = make_initial_state("q")
    st.update(attempts=1, validation_error="no such column: o.price", relevant_tables=["customers", "orders"])
    out = diagnose_node(st)
    assert out["retry_mode"] == "regenerate" and out["failure_kind"] == "unknown_column"


# ---------------------------------------------------------------- back track 2: empty result -> stored values

def test_closest_value():
    stored = ["Notebook", "Pen Set", "Backpack"]
    assert closest_value("notebooks", stored) == "Notebook"
    assert closest_value("Notebook", stored) is None            # stored exactly: nothing to fix
    assert closest_value("zzzz", stored) is None


def test_empty_result_gets_the_stored_spelling_before_regenerating():
    s = run("Which orders were notebooks?", [fence("SELECT id FROM orders WHERE product = 'notebooks'")] * 3 + [
        fence("SELECT id FROM orders WHERE product = 'Notebook'")])
    last = s["_prompts"][-1]
    assert "returned 0 rows" in last and "closest stored value is 'Notebook'" in last
    assert len(s["rows"]) == 3 and s["retry_modes_used"] == ["empty:re_resolve_values"]


# ---------------------------------------------------------------- back track 3: suspicious result

NULLQ = "SELECT SUM(amount) FROM orders WHERE amount > 99999"      # one row: NULL


def test_null_result_is_sent_back_with_the_problem_named():
    s = run("How many orders are there?", [fence(NULLQ)] * 3 + [fence("SELECT count(*) FROM orders")])
    assert s["rows"] == [(6,)] and "[null_result]" in s["_prompts"][-1]
    assert s["retry_modes_used"] == ["semantic:regenerate"]


def test_how_many_returning_many_rows_is_sent_back():
    s = run("How many orders are there?", [fence("SELECT product, count(*) FROM orders GROUP BY product")] * 3 + [
        fence("SELECT count(*) FROM orders")])
    assert s["rows"] == [(6,)] and "[not_a_single_value]" in s["_prompts"][-1]


def test_semantic_check_acts_once_then_shows_the_result():
    other = "SELECT AVG(amount) FROM orders WHERE amount > 99999"
    s = run("How many orders are there?", [fence(NULLQ)] * 3 + [fence(NULLQ), fence(other)])
    assert s["rows"] == [(None,)] and s["semantic_retries"] == 1 and not s["final_answer"].startswith("Sorry")


def test_result_check_does_not_flag_plural_asks():
    from app.sql.result_check import check_result
    many = [(1,), (2,)]
    assert check_result("How many orders per customer?", many, []) is None
    assert check_result("How many circuits were held in Austria? Please give their location.", many, []) is None
    assert check_result("How many orders are there?", many, []) is not None


# ---------------------------------------------------------------- back track 4: timeouts -> smaller schema

def test_llm_timeout_retries_with_a_smaller_schema():
    s = run("Total amount per customer?", [LLMTimeout("slow"), fence(GOOD), fence(GOOD), fence(GOOD)])
    assert s["schema_level"] == 1 and s["retry_modes_used"] == ["llm_timeout:shrink_schema"]
    assert len(s["rows"]) == 4 and s["attempts"] == 1 and s["_router_calls"] == 1


def test_repeated_timeouts_walk_the_ladder_then_give_up():
    s = run("Total amount per customer?", [LLMTimeout("slow")] * 5)
    assert s["schema_level"] == 2 and s["final_answer"].startswith("Sorry")
    assert s["retry_modes_used"] == ["llm_timeout:shrink_schema", "llm_timeout:compact_schema"]


def _wide(monkeypatch, n_tables=1, description="d"):
    cat = {f"wide{i}": {"description": description,
                        "columns": {**{f"col{j}": "x" for j in range(30)}, f"wide{i}_id": "id", "revenue": "r"},
                        "fks": []} for i in range(n_tables)}
    monkeypatch.setattr(retriever, "get_catalog", lambda: cat)
    monkeypatch.setattr(retriever, "get_relationships", lambda: [])
    monkeypatch.setattr(retriever, "is_column_readable", lambda t, c: True)
    monkeypatch.setattr(retriever, "column_examples", lambda t: {})
    monkeypatch.setattr(retriever, "get_rules", lambda t=None: [])
    return list(cat)


def test_wide_table_is_pruned_to_the_columns_the_question_needs(monkeypatch):
    (t,) = _wide(monkeypatch)
    q = "What is the total revenue?"
    full, mid, tiny = (retriever.get_full_schema_context([t], q, lv) for lv in (0, 1, 2))
    count = lambda text: text.count("\n  - ")
    assert count(full) == 32 and count(mid) == 14 and count(tiny) == 7
    for text in (mid, tiny):
        assert "  - revenue:" in text and f"  - {t}_id:" in text       # named column and join key survive


def test_schema_that_still_does_not_fit_drops_the_weakest_tables(monkeypatch):
    tables = _wide(monkeypatch, n_tables=5, description="d" * 400)
    monkeypatch.setattr(sr, "PROMPT_BUDGET_CHARS", 0)             # budget floor (2000 chars)
    reasons = {t: ["router LLM"] * (5 - i) for i, t in enumerate(tables)}
    level, kept, ctx = sr._fit("q", tables, reasons, [], 0)
    assert level == 2 and len(kept) == 3 and kept == tables[:3]
    assert all("dropped" in reasons[t][-1] for t in tables[3:])


# ---------------------------------------------------------------- back track 5: clarification pick re-enters the pipeline

def test_picked_reading_that_fails_falls_into_the_normal_retry():
    options = [{"interpretation": "by price", "sql": "SELECT price FROM orders", "preview": "x"},
               {"interpretation": "by count", "sql": "SELECT 1", "preview": "y"}]
    history = [{"question": "Who is the top customer?", "sql": "SELECT 1", "relevant_tables": ["customers", "orders"],
                "answer": "?", "clarification_options": options}]
    s = run("1", [fence("SELECT name FROM customers ORDER BY id LIMIT 1")], history=history)
    assert s["rows"] == [("Asha Patel",)]
    assert len(s["_prompts"]) == 1 and "no such column: price" in s["_prompts"][0]   # the chosen SQL failed -> retry, not a dead end


# ---------------------------------------------------------------- diagnose / classify units

@pytest.mark.parametrize("error,kind", [
    ("no such column: T3.atom_id", "unknown_column"), ("no such table: crime", "unknown_table"),
    ("ambiguous column name: molecule_id", "ambiguous_column"), ("misuse of aggregate function COUNT()", "aggregate_misuse"),
    ('near "FROM": syntax error', "syntax"), ("your reply contained no SQL query. Reply with", "no_sql"),
    ("Logic check: [self_compare_join] x", "lint"), ("Result check: [null_result] x", "semantic"),
    ("Business rule 'x' violated", "rule"), ("query timed out after 3000 ms", "slow_query"),
    ("[sql_generation] Ollama model 'm' did not answer within 120s", "llm_timeout"), ("something else", "other")])
def test_classify(error, kind):
    assert classify(error)[0] == kind


def test_signature_is_the_same_for_the_same_missing_column():
    assert signature(*classify("no such column: T1.price"), None) == signature(*classify("no such column: o.PRICE"), None)


def test_budget_exhausted_gives_up_hard_failures_but_accepts_soft_ones():
    hard = make_initial_state("q"); hard.update(attempts=3, validation_error="no such column: x")
    soft = make_initial_state("q"); soft.update(attempts=3, empty_result_retry=True)
    assert diagnose_node(hard)["retry_mode"] == "give_up" and diagnose_node(soft)["retry_mode"] == "accept"


def test_each_strategy_is_used_at_most_once_per_kind():
    st = make_initial_state("q")
    st.update(attempts=1, validation_error="query timed out after 3000 ms",
              retry_modes_used=["slow_query:regenerate", "slow_query:shrink_schema"], schema_level=1)
    assert diagnose_node(st)["retry_mode"] == "give_up"


# ---------------------------------------------------------------- the graph itself

def test_graph_has_every_back_track_edge():
    edges = {(e.source, e.target) for e in GRAPH.get_graph().edges}
    for edge in [("validation", "diagnose"), ("execution", "diagnose"), ("semantic_check", "diagnose"),
                 ("sql_generation", "diagnose"), ("diagnose", "schema_retrieval"), ("diagnose", "value_resolve"),
                 ("diagnose", "sql_generation"), ("diagnose", "give_up"), ("diagnose", "response_generation"),
                 ("value_resolve", "sql_generation"), ("sql_generation", "give_up"), ("execution", "semantic_check"),
                 ("execution", "clarify"), ("semantic_check", "response_generation")]:
        assert edge in edges, edge
    assert ("validation", "sql_generation") not in edges and ("execution", "sql_generation") not in edges
