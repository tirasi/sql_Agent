#!/usr/bin/env python3
"""
Failure tracker: tag every failed question of a benchmark run with WHY it failed,
and count the tags, so the next fix goes to the biggest category and the run after
shows whether that category shrank.

  python bench/failure_report.py                      # newest bench/results/benchmark_*.jsonl
  python bench/failure_report.py FILE                 # a specific run
  python bench/failure_report.py FILE --compare OLD   # adds the change since OLD
  python bench/failure_report.py FILE --json          # machine-readable

Each failure gets ONE primary cause:
  no SQL ran       invented_column, unknown_table, syntax_error, llm_timeout, slow_query,
                   no_sql_reply, aggregate_misuse, ambiguous_column, other_error
  ran, wrong       empty_result, wrong_columns (right rows, extra/missing columns),
                   wrong_row_count, wrong_values (same shape, different values)
  other            asked_clarification, blocked
and any number of PATTERN tags found in the SQL itself (the same checks the agent
runs: app/sql/improve.py lint_sql), plus how the retry loop behaved:
  self_compare_join, cartesian_join, hint_ignored, superlative_group, sum_text_column*,
  retry_repeat (a retry rewrote an earlier query), used_all_attempts, confident_but_wrong
  (confidence 1.0 and still wrong).
  * sum_text_column needs the evaluated database's catalog (set DB_PATH to it).
"""

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

RESULTS = ROOT / "bench" / "results"
_ERRORS = [   # (regex on the error text, primary cause); first match wins
    (r"did not answer within|ReadTimeout|Read timed out|LLM timeout", "llm_timeout"),
    (r"contained no SQL query", "no_sql_reply"),
    (r"no such column", "invented_column"),
    (r"no such table", "unknown_table"),
    (r"misuse of aggregate", "aggregate_misuse"),
    (r"ambiguous column", "ambiguous_column"),
    (r"syntax error|^near ", "syntax_error"),
    (r"query timed out", "slow_query"),
]


def _flat(sql) -> str:
    return re.sub(r"\s+", " ", sql or "").strip().lower()


def last_error(r: dict) -> str:
    if r.get("pred_error"):
        return str(r["pred_error"])
    for h in reversed(r.get("trace") or []):
        if h.get("error"):
            return str(h["error"])
    return ""


def primary_cause(r: dict) -> str:
    """One category for a failed question."""
    if r.get("blocked_reason"):
        return "blocked"
    if r.get("clarified"):
        return "asked_clarification"
    if r.get("pred_failed"):
        err = last_error(r)
        for pattern, cause in _ERRORS:
            if re.search(pattern, err, re.IGNORECASE):
                return cause
        return "other_error"
    if not r.get("pred_row_count"):
        return "empty_result"
    gold, pred = r.get("gold_rows") or [], r.get("pred_rows") or []
    if r.get("gold_row_count") != r.get("pred_row_count"):
        return "wrong_row_count"
    if gold and pred and len(gold[0]) != len(pred[0]):
        return "wrong_columns"
    return "wrong_values"


def pattern_tags(r: dict) -> list[str]:
    from app.sql.improve import lint_sql          # imported late: needs the app config
    tags = []
    question = r.get("question") or ""
    if r.get("evidence"):
        question += "\nHint: " + r["evidence"]
    if r.get("pred_sql"):
        tags += [f["kind"] for f in lint_sql(r["pred_sql"], question) if f["severity"] == "error"
                 or f["kind"] == "superlative_group"]
    sqls = [_flat(h.get("sql")) for h in (r.get("trace") or []) if h.get("sql")]
    if len(set(sqls)) < len(sqls):
        tags.append("retry_repeat")
    if (r.get("attempts") or 0) >= 3:
        tags.append("used_all_attempts")
    if r.get("confidence") == 1.0 and not r.get("pred_failed"):
        tags.append("confident_but_wrong")
    return tags


def analyze(rows: list[dict]) -> dict:
    scored = [r for r in rows if not r.get("gold_error")]
    failed = [r for r in scored if r.get("ex_strict") is not True]
    primary, tags = Counter(), Counter()
    examples = defaultdict(list)
    for r in failed:
        cause = primary_cause(r)
        primary[cause] += 1
        examples[cause].append(r.get("id"))
        for t in pattern_tags(r):
            tags[t] += 1
            examples["tag:" + t].append(r.get("id"))
    return {"scored": len(scored), "passed": len(scored) - len(failed), "failed": len(failed),
            "primary": dict(primary), "tags": dict(tags), "examples": dict(examples)}


def load(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def newest() -> Path:
    files = sorted(RESULTS.glob("benchmark_*.jsonl"))
    if not files:
        sys.exit(f"no benchmark_*.jsonl in {RESULTS}")
    return files[-1]


def render(name: str, a: dict, old: dict | None = None, old_name: str = "", k: int = 3) -> str:
    out = [f"FAILURE REPORT  {name}",
           f"  {a['scored']} scored, {a['passed']} passed ({a['passed'] / max(a['scored'], 1):.1%}), "
           f"{a['failed']} failed", ""]

    def table(title, counts, prev, key_prefix=""):
        out.append(title)
        head = f"  {'cause':<24}{'n':>5}{'% of failures':>15}" + (f"{'vs ' + old_name:>16}" if prev is not None else "")
        out.append(head + "   example ids")
        for cause, n in sorted(counts.items(), key=lambda kv: -kv[1]):
            line = f"  {cause:<24}{n:>5}{n / max(a['failed'], 1):>14.0%} "
            if prev is not None:
                d = n - prev.get(cause, 0)
                line += f"{d:>+15d} "
            ids = ", ".join(str(i) for i in a["examples"].get(key_prefix + cause, [])[:k])
            out.append(line + "  " + ids)
        if prev is not None:
            for cause in sorted(set(prev) - set(counts)):
                out.append(f"  {cause:<24}{0:>5}{'0%':>15} {-prev[cause]:>+15d}")
        out.append("")
    table("Primary cause (one per failed question)", a["primary"], old["primary"] if old else None)
    if a["tags"] or (old and old["tags"]):
        table("Pattern tags (a question can have several)", a["tags"], old["tags"] if old else None, "tag:")
    return "\n".join(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("file", nargs="?", help="results .jsonl (default: newest in bench/results/)")
    ap.add_argument("--compare", help="an older results file: show the change per category")
    ap.add_argument("--examples", type=int, default=3, help="example question ids per category")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    path = Path(args.file) if args.file else newest()
    a = analyze(load(path))
    old = analyze(load(Path(args.compare))) if args.compare else None
    if args.json:
        print(json.dumps({"file": path.name, **a, **({"compare": old} if old else {})}, indent=1))
    else:
        print(render(path.name, a, old, Path(args.compare).name if args.compare else "", args.examples))
    return 0


if __name__ == "__main__":
    sys.exit(main())
