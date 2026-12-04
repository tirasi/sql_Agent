"""
Regression tests for the generic SQL checks (app/sql/improve.py lint_sql + the
superlative rewrite) and the mistake memory (app/sql/lessons.py). Every check here is
wrong for ANY database -- none is tuned to a benchmark. Offline: no LLM.
Run:  python -m pytest tests/test_sql_checks.py -q
"""
import os
import shutil
import sys
import tempfile
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
_tmp = tempfile.mkdtemp(prefix="nlq_checks_")
shutil.copy(ROOT / "dummy.db", os.path.join(_tmp, "t.db"))
os.environ.update(DB_PATH=os.path.join(_tmp, "t.db"), SQL_CANDIDATES="3", REFERENCE_DATE="2024-07-15")
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

import pytest                                                          # noqa: E402
import app.nodes.schema_retrieval as sr                                # noqa: E402
import app.nodes.sql_generation as sg                                  # noqa: E402
import app.nodes.response_generation as rg                             # noqa: E402
from app.graph.nlq_sql_graph import build_graph                        # noqa: E402
from app.sql import lessons                                            # noqa: E402
from app.sql.improve import improve_sql, lint_sql                      # noqa: E402
from app.state.agent_state import make_initial_state                   # noqa: E402

GRAPH = build_graph()


def kinds(sql, question="q", severity=None):
    return [f["kind"] for f in lint_sql(sql, question) if severity in (None, f["severity"])]


# ---------------------------------------------------------------- lint rules

def test_self_compare_join_is_an_error():
    sql = "SELECT t1.name FROM customers t1 JOIN orders t2 ON t2.customer_id = t1.id JOIN customers t3 ON t3.id = t3.id"
    assert "self_compare_join" in kinds(sql, severity="error")


def test_sum_over_a_text_column_is_an_error_but_numeric_and_count_are_fine():
    assert kinds("SELECT SUM(c.name) FROM customers c", severity="error") == ["sum_text_column"]
    assert kinds("SELECT AVG(name) FROM customers", severity="error") == ["sum_text_column"]
    assert kinds("SELECT SUM(o.amount) FROM orders o", severity="error") == []
    assert kinds("SELECT COUNT(c.name) FROM customers c", severity="error") == []


def test_joined_table_nothing_connects_or_uses_is_an_error():
    assert kinds("SELECT c.name FROM customers c JOIN orders o ON 1 = 1", severity="error") == ["cartesian_join"]
    assert kinds("SELECT c.name FROM customers c JOIN orders o", severity="error") == ["cartesian_join"]


def test_normal_joins_are_not_flagged():
    for sql in ["SELECT COUNT(*) FROM customers c JOIN orders o ON o.customer_id = c.id",
                "SELECT c.name, SUM(o.amount) FROM customers c JOIN orders o ON o.customer_id = c.id GROUP BY c.id",
                "SELECT c.name FROM customers c, orders o WHERE o.customer_id = c.id AND o.product = 'Pen Set'",
                "SELECT c.name FROM customers c JOIN orders o USING (id)"]:
        assert kinds(sql, severity="error") == [], sql


def test_a_connected_but_unused_join_is_only_a_warning():
    f = lint_sql("SELECT c.name FROM customers c JOIN orders o ON o.customer_id = c.id", "q")
    assert [(x["kind"], x["severity"]) for x in f] == [("unused_join", "warning")]


@pytest.mark.parametrize("sql,flagged", [
    ("SELECT name FROM customers WHERE city = 'Mumbai'", True),       # Hint's value never used
    ("SELECT name FROM customers WHERE city = 'Jaipur'", False),
    ("SELECT name FROM customers WHERE lower(city) = 'jaipur'", False),
])
def test_hint_values_must_reach_the_query(sql, flagged):
    q = "Who lives there?\nHint: lives there refers to city = 'Jaipur'"
    assert ("hint_ignored" in kinds(sql, q, "error")) is flagged


def test_hint_check_is_conservative():
    sql = "SELECT 1"
    assert kinds(sql, "Who?", "error") == []                                          # no Hint at all
    assert kinds(sql, "Who?\nHint: the answer is a count", "error") == []              # nothing comparable in it
    assert kinds("SELECT x FROM t WHERE d = '2019-08-20'", "q\nHint: d = '2019-8-20'", "error") == []   # same date
    # several comparisons: using any one of them is enough
    assert kinds("SELECT x FROM t WHERE s = 'C'", "q\nHint: s = 'C' means a; s = 'D' means b", "error") == []
    # numbers match as whole numbers only
    assert "hint_ignored" in kinds("SELECT x FROM t WHERE w > 35", "q\nHint: w > 3.5", "error")


def test_lint_never_raises_on_unparseable_sql():
    assert lint_sql("SELEC FROM WHERE", "q") == [] and lint_sql("", "q") == []


# ---------------------------------------------------------------- superlative rewrite

SPEND = "SELECT c.name, SUM(o.amount) FROM customers c JOIN orders o ON o.customer_id = c.id GROUP BY c.name"


def test_which_most_gets_ordered_and_limited():
    sql, notes = improve_sql(SPEND, "Which customer has the highest total spend?")
    assert sql.endswith("ORDER BY SUM(o.amount) DESC LIMIT 1") and notes[0].startswith("superlative_group")


def test_least_orders_ascending_and_max_function_decides_for_max():
    sql, _ = improve_sql(SPEND, "Which customer spent the least?")
    assert "ORDER BY SUM(o.amount) ASC LIMIT 1" in sql
    sql, _ = improve_sql("SELECT c.city, MAX(o.amount) FROM customers c JOIN orders o ON o.customer_id = c.id GROUP BY c.city",
                         "Which city had the biggest order?")
    assert "ORDER BY MAX(o.amount) DESC LIMIT 1" in sql and sql.startswith("SELECT c.city FROM")      # helper column dropped


@pytest.mark.parametrize("question", [
    "How many customers per city?",                       # not a 'which'
    "Which cities have the most customers? List all.",    # asks for a list
    "Which customers are in the top 3 by spend?",         # needs LIMIT 3, not 1
    "Which customer ordered each product the most?",      # per-group answer
])
def test_superlative_rewrite_leaves_other_questions_alone(question):
    sql, notes = improve_sql(SPEND, question)
    assert sql == SPEND and not notes


def test_superlative_rewrite_leaves_ranked_or_filtered_queries_alone():
    for q in [SPEND + " ORDER BY 2 DESC LIMIT 1", SPEND + " HAVING SUM(o.amount) > 100"]:
        assert improve_sql(q, "Which customer has the highest total spend?")[1] == [] or \
               not any(n.startswith("superlative_group") for n in improve_sql(q, "Which customer has the highest total spend?")[1])


# ---------------------------------------------------------------- in the graph

def fence(sql):
    return f"```sql\n{sql}\n```"


def run(question, replies, tables='["customers","orders"]'):
    it, prompts = iter(replies), []

    def fake(system, user, node_name=None, temperature=0.0):
        prompts.append(system)
        return next(it)
    with mock.patch.object(sr, "call_llm", return_value=tables), mock.patch.object(sg, "call_llm", side_effect=fake), \
            mock.patch.object(rg, "call_llm", return_value="ok"):
        state = GRAPH.invoke(make_initial_state(question))
    state["_prompts"] = prompts
    return state


def test_lint_error_rejects_the_query_with_a_named_complaint_then_retries():
    bad = "SELECT c.name FROM customers c JOIN orders o ON c.id = c.id"
    good = "SELECT c.name FROM customers c JOIN orders o ON o.customer_id = c.id WHERE o.product = 'Pen Set'"
    s = run("Who bought a pen set?", [fence(bad)] * 3 + [fence(good)])
    assert s["rows"] == [("Asha Patel",)]
    assert "Logic check" in s["_prompts"][-1] and "[self_compare_join]" in s["_prompts"][-1]
    assert s["retry_modes_used"] == ["lint:regenerate"]


def test_lint_is_only_enforced_on_the_first_generation():
    # the retry trips a rule too -> accepted as it is: a wrong rule can cost a retry, never the answer
    bad1 = "SELECT c.name FROM customers c JOIN orders o ON c.id = c.id"
    bad2 = "SELECT c.city FROM customers c JOIN orders o ON o.id = o.id"
    s = run("Who bought a pen set?", [fence(bad1)] * 3 + [fence(bad2)])
    assert s["attempts"] == 2 and s["rows"] and not s["final_answer"].startswith("Sorry")


def test_superlative_rewrite_runs_inside_the_graph():
    s = run("Which customer has the highest total spend?", [fence(SPEND)] * 3)
    assert [r[0] for r in s["rows"]][:1] == ["Kabir Singh"] and len(s["rows"]) == 1
    assert "ORDER BY SUM(o.amount) DESC LIMIT 1" in s["sql_query"]


# ---------------------------------------------------------------- mistake memory

@pytest.fixture
def memory(tmp_path, monkeypatch):
    monkeypatch.setattr(lessons, "LESSONS_FILE", str(tmp_path / "lessons.json"))
    monkeypatch.setattr(lessons, "LESSONS_ENABLED", True)
    return tmp_path / "lessons.json"


def test_a_lesson_appears_only_after_it_was_seen_twice(memory):
    lessons.record("self_compare_join")
    assert lessons.block("q", ["customers", "orders"]) == ""
    lessons.record("self_compare_join")
    text = lessons.block("q", ["customers", "orders"])
    assert "MISTAKES TO AVOID" in text and "DIFFERENT tables" in text
    assert lessons.counts() == {"self_compare_join": 2}


def test_lessons_are_shown_only_where_they_apply(memory):
    for kind in ("superlative_group", "hint_ignored", "alias_confusion"):
        lessons.record(kind), lessons.record(kind)
    assert lessons.block("How many customers are there?", ["customers"]) == ""
    both = lessons.block("Which customer spent the most?\nHint: spent refers to amount", ["customers", "orders"])
    assert "ORDER BY" in both and "Hint" in both and "alias" in both


def test_at_most_three_lessons_most_frequent_first(memory):
    for kind, n in (("unknown_column", 5), ("unknown_table", 4), ("no_sql_reply", 3), ("repeated_query", 2)):
        for _ in range(n):
            lessons.record(kind)
    text = lessons.block("q", ["a", "b"])
    assert text.count("\n  - ") == 3 and "never invent a column" in text and "do not send the same query" not in text


def test_memory_never_raises_and_ignores_unknown_kinds(memory, tmp_path, monkeypatch):
    lessons.record("not_a_real_kind")
    assert not memory.exists()
    monkeypatch.setattr(lessons, "LESSONS_FILE", str(tmp_path / "no_such_dir" / "x.json"))
    lessons.record("unknown_column")                            # unwritable: silently skipped
    assert lessons.block("q", []) == ""
    monkeypatch.setattr(lessons, "LESSONS_FILE", str(tmp_path / "bad.json"))
    (tmp_path / "bad.json").write_text("{not json")
    assert lessons.counts() == {}


def test_lessons_reach_the_generation_prompt_and_can_be_switched_off(memory, monkeypatch):
    for _ in range(2):
        lessons.record("unknown_column")
    s = run("How many orders are there?", [fence("SELECT count(*) FROM orders")] * 3)
    assert "never invent a column" in s["_prompts"][0]
    monkeypatch.setattr(lessons, "LESSONS_ENABLED", False)
    s = run("How many orders are there?", [fence("SELECT count(*) FROM orders")] * 3)
    assert "MISTAKES TO AVOID" not in s["_prompts"][0]


def test_diagnose_records_failures_it_sees(memory):
    from app.nodes.diagnose import diagnose_node
    st = make_initial_state("q")
    st.update(attempts=1, validation_error="no such column: x", relevant_tables=["customers"])
    diagnose_node(st)
    assert lessons.counts() == {"unknown_column": 1}


# ---------------------------------------------------------------- question vs query: numbers, values, result sanity

def test_numbers_in_the_question_must_reach_the_query():
    q = "Which customers placed orders worth more than 500?"
    assert "number_ignored" in kinds("SELECT c.name FROM customers c", q, "error")
    assert kinds("SELECT name FROM orders WHERE amount > 500", q, "error") == []
    assert kinds("SELECT name FROM orders ORDER BY amount DESC LIMIT 3", "Top 3 orders?", "error") == []


def test_number_check_is_conservative():
    assert kinds("SELECT 1", "Which customers are there?", "error") == []                    # no number asked
    assert kinds("SELECT 1", "How many orders have id 1?", "error") == []                     # 0 and 1 are ignored
    assert kinds("SELECT a FROM t WHERE d LIKE '201306%'", "Sales in June 2013?", "error") == []   # year inside a date string
    assert kinds("SELECT a FROM t WHERE r < 0.5", "Rows under 50%?", "error") == []           # percent as a fraction
    assert "number_ignored" not in kinds("SELECT a FROM t", "Rows?\nHint: x > 5", "error")       # Hint numbers: _lint_hint's job


def test_stored_value_in_the_question_must_be_filtered_on():
    from app.sql.improve import lint_values
    m = [("orders", "product", "Notebook")]
    assert [f["kind"] for f in lint_values("SELECT count(*) FROM orders", m)] == ["value_ignored"]
    assert lint_values("SELECT count(*) FROM orders WHERE product = 'Notebook'", m) == []
    assert lint_values("SELECT count(*) FROM orders WHERE lower(product) LIKE '%notebook%'", m) == []
    assert lint_values("SELECT 1", []) == []
    assert lint_values("SELECT 1", [("t", "c", "12"), ("t", "c", "ab")]) == []               # numbers and tiny values are skipped


def test_value_check_runs_in_the_graph():
    s = run("How many Notebook orders are there?",
            [fence("SELECT count(*) FROM orders")] * 3 + [fence("SELECT count(*) FROM orders WHERE product = 'Notebook'")])
    assert s["rows"] == [(3,)] and "[value_ignored]" in s["_prompts"][-1]
    assert s["retry_modes_used"] == ["lint:regenerate"]


def test_result_sanity_checks():
    from app.sql.result_check import check_result
    assert "percent_out_of_range" in check_result("What percentage of orders are paid?", [(250.0,)], [])
    assert check_result("What percentage of orders are paid?", [(40.0,)], []) is None
    assert check_result("What is the percentage increase in sales?", [(250.0,)], []) is None      # can exceed 100
    assert "top_n_rows" in check_result("List the top 3 customers by spend.", [(1,), (2,), (3,), (4,)], [])
    assert check_result("List the top 3 customers by spend.", [(1,), (2,), (3,)], []) is None
