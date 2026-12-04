"""Tests for bench/failure_report.py (the failure-category tracker). Offline.
Run:  python -m pytest tests/test_tracker_report.py -q"""
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "bench"))

import failure_report as fr                                            # noqa: E402


def rec(i, **kw):
    base = {"id": i, "question": "How many?", "evidence": "", "ex_strict": False, "pred_failed": False,
            "clarified": False, "blocked_reason": None, "pred_error": None, "pred_sql": "SELECT 1", "trace": [],
            "attempts": 1, "confidence": 1.0, "gold_error": None, "pred_row_count": 1, "gold_row_count": 1,
            "pred_rows": [[1]], "gold_rows": [[2]]}
    base.update(kw)
    return base


def test_primary_causes():
    cases = [
        (rec(1, pred_failed=True, pred_error="no such column: T1.x"), "invented_column"),
        (rec(2, pred_failed=True, pred_error="ReadTimeout: HTTPConnectionPool(host='x'): Read timed out."), "llm_timeout"),
        (rec(3, pred_failed=True, pred_error=None, trace=[{"sql": "SELECT", "error": "your reply contained no SQL query."}]), "no_sql_reply"),
        (rec(4, pred_failed=True, pred_error='near "FROM": syntax error'), "syntax_error"),
        (rec(5, pred_failed=True, pred_error="boom"), "other_error"),
        (rec(6, clarified=True), "asked_clarification"),
        (rec(7, blocked_reason="write"), "blocked"),
        (rec(8, pred_row_count=0, pred_rows=[]), "empty_result"),
        (rec(9, pred_row_count=2, gold_row_count=1), "wrong_row_count"),
        (rec(10, pred_rows=[[1, 2]], gold_rows=[[1]]), "wrong_columns"),
        (rec(11), "wrong_values"),
    ]
    for r, cause in cases:
        assert fr.primary_cause(r) == cause, (r["id"], cause)


def test_pattern_tags_find_sql_mistakes_and_retry_behaviour():
    r = rec(1, pred_sql="SELECT a.x FROM a JOIN b ON b.id = b.id", attempts=3,
            trace=[{"sql": "SELECT 1 FROM t", "error": "e"}, {"sql": "select  1 from T", "error": "e"}])
    tags = fr.pattern_tags(r)
    assert {"self_compare_join", "used_all_attempts", "retry_repeat", "confident_but_wrong"} <= set(tags)
    hint = rec(2, question="Who?", evidence="s = 'C'", pred_sql="SELECT n FROM t WHERE s = 'D'")
    assert "hint_ignored" in fr.pattern_tags(hint)


def test_analyze_counts_only_scored_failures():
    rows = [rec(1, ex_strict=True), rec(2), rec(3, pred_failed=True, pred_error="no such table: x"),
            rec(4, gold_error="gold failed")]
    a = fr.analyze(rows)
    assert (a["scored"], a["passed"], a["failed"]) == (3, 1, 2)
    assert a["primary"] == {"wrong_values": 1, "unknown_table": 1}
    assert a["examples"]["unknown_table"] == [3]


def test_report_shows_the_change_against_an_older_run(tmp_path, capsys):
    old = tmp_path / "benchmark_old.jsonl"
    new = tmp_path / "benchmark_new.jsonl"
    old.write_text("\n".join(json.dumps(r) for r in [rec(1, pred_failed=True, pred_error="no such column: x"),
                                                     rec(2, pred_failed=True, pred_error="no such column: y"), rec(3)]))
    new.write_text("\n".join(json.dumps(r) for r in [rec(1, pred_failed=True, pred_error="no such column: x"),
                                                     rec(2, ex_strict=True), rec(3)]))
    assert fr.main([str(new), "--compare", str(old)]) == 0
    out = capsys.readouterr().out
    line = next(l for l in out.splitlines() if l.strip().startswith("invented_column"))
    assert "-1" in line and "vs benchmark_old.jsonl" in out


def test_json_output_and_real_run_smoke(capsys):
    assert fr.main([str(ROOT / "bench" / "results" / "benchmark_20261116_142735.jsonl"), "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["scored"] == 499 and data["passed"] == 168 and sum(data["primary"].values()) == 331
