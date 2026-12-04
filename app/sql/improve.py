"""
Deterministic logic fixes for generated SQL (no LLM, no bigger model).

Small models make the same few LOGIC mistakes over and over, and retrying
the model does not fix them (BIRD smoke test: 3/3 identical wrong answers).
These are recognised in the parsed query (sqlglot AST) and rewritten:

1. count_condition     COUNT(Currency = 'EUR') counts every non-NULL row (it
                       is always the row count). -> SUM(CASE WHEN cond THEN 1 ELSE 0 END)
2. integer_division    SUM(..)/COUNT(..) on integers truncates in SQLite
                       (3/4 = 0). -> 1.0 * numerator / denominator
3. fanout_ranking      "Who had the least consumption in 2012?" ranked
                       customers by ONE monthly row (ORDER BY T2.Consumption
                       LIMIT 1). Ranking a parent (customer) by a child table
                       (yearmonth, many rows per customer) needs the TOTAL:
                       -> GROUP BY the selected columns, ORDER BY SUM(child col).
                       Skipped when the question asks about a single row
                       ("single", "individual", "one order", ...).
4. period_grouping     "Which year ...?" grouped by the full date (201201 = a
                       MONTH). If the question says year/month and the column's
                       stored values are longer dates, group by SUBSTR(col,...).
8. aggregate_in_case   CASE WHEN city='Jaipur' THEN COUNT(*) ELSE 0 END ... GROUP BY city
                       (aggregate INSIDE the CASE: one mostly-zero row per city).
                       -> SUM(CASE WHEN city='Jaipur' THEN 1 ELSE 0 END); rule 6 then
                       drops the GROUP BY.
9. ratio_completion    "What is the ratio of A to B?" but the query returns two counts
                       and no ratio. -> 1.0 * A / B, with A/B ordered as the question
                       mentions them.
6. conditional_groupby GROUP BY Currency + SUM(CASE WHEN Currency='CZK' ...) - SUM(CASE WHEN
                       Currency='EUR' ...): the CASE already splits by currency,
                       so grouping by it (without outputting it) breaks the
                       result into one row per currency (BIRD q1476). -> GROUP BY removed.
7. derived_projection  "What was the difference ...?" returned CZK total, EUR total
                       AND the difference. When one output is computed from the
                       others (a - b, a / b ...), the components are dropped.
10. superlative_group  "Which event has the HIGHEST spend-to-budget ratio?" answered with
                       SELECT event, MAX(spent/amount) ... GROUP BY event: one row per
                       event, nothing is ranked. -> ORDER BY <aggregate> DESC/ASC LIMIT 1
                       (and the aggregate leaves SELECT unless the question asks for it).
5. ranking_projection  "Which year ... the most ...?" returned the year AND the
                       total it was ranked by. A who/which + most/least
                       question asks for the identity only: aggregate columns
                       used only for ranking are dropped from SELECT.

Every rule only fires on a clear pattern; anything unparseable is left
alone. Callers validate the result and fall back to the original SQL.

lint_sql() is the second half of this file: mistakes that cannot be rewritten
safely (the right query is unknown) but are recognisable and wrong for ANY
database, so the validation node rejects the query with a named complaint:

  self_compare_join   t3.client_id = t3.client_id  (always true, joins nothing)
  sum_text_column     SUM/AVG over a column whose values are text, not numbers
  cartesian_join      a joined table that nothing connects and nothing uses
  hint_ignored        the Hint's own values/thresholds appear nowhere in the query
and warnings (never blocking, shown in the failure report):
  unused_join, superlative_group
"""

import re
import sqlglot
from sqlglot import exp

from app.schema.catalog import get_catalog, get_relationships, column_types

_AGG = (exp.Sum, exp.Count, exp.Avg, exp.Max, exp.Min)
_PRED = (exp.EQ, exp.NEQ, exp.GT, exp.GTE, exp.LT, exp.LTE, exp.Like, exp.In, exp.Is,
         exp.And, exp.Or, exp.Not, exp.Between)
_SINGLE_ROW_WORDS = re.compile(
    r"\b(single|individual|one (?:order|transaction|purchase|month|record|row)|"
    r"per (?:order|transaction|purchase|record)|a (?:single )?(?:order|transaction|purchase)|"
    r"largest (?:order|transaction|purchase|payment)|biggest (?:order|transaction|purchase|payment)|"
    r"smallest (?:order|transaction|purchase|payment))\b", re.IGNORECASE)
_SUPERLATIVE = re.compile(r"\b(most|least|highest|lowest|top|bottom|max(?:imum)?|min(?:imum)?|largest|"
                          r"smallest|biggest|best|worst|fewest|greatest|more|less)\b", re.IGNORECASE)
_IDENTITY_Q = re.compile(r"^\s*(?:in [^,]+,\s*)?(which|who|whose|what (?:is|was|are|were) the (?:name|id|year|month|date))\b",
                         re.IGNORECASE)


# ---------------------------------------------------------------- helpers

def _tables_in(select: exp.Select) -> dict[str, str]:
    """alias/name (lower) -> real table name, for this SELECT's FROM/JOINs."""
    out = {}
    for t in select.find_all(exp.Table):
        if t.find_ancestor(exp.Select) is not select:
            continue
        out[t.name.lower()] = t.name
        if t.alias:
            out[t.alias.lower()] = t.name
    return out


def _table_of(col: exp.Column, tables: dict[str, str]) -> str | None:
    if col.table:
        return tables.get(col.table.lower())
    cat = get_catalog()
    owners = {real for real in tables.values()
              if col.name.lower() in {c.lower() for c in cat.get(real, {}).get("columns", {})}}
    return owners.pop() if len(owners) == 1 else None


def _is_many_to_one(child: str, parents: set[str]) -> bool:
    """child has a foreign key to one of parents (child = many side)."""
    child_l, parents_l = child.lower(), {p.lower() for p in parents}
    for r in get_relationships():
        if r["from_table"].lower() == child_l and r["to_table"].lower() in parents_l:
            return True
    # no declared FK: same-named key column in both tables (e.g. CustomerID)
    cat = get_catalog()
    child_cols = {c.lower() for c in cat.get(child, {}).get("columns", {})}
    for p in parents:
        pcols = {c.lower() for c in cat.get(p, {}).get("columns", {})}
        if any(c.endswith("id") for c in child_cols & pcols):
            return True
    return False


def _date_prefix_len(table: str, column: str, unit: str) -> int | None:
    """How many leading chars of the stored value give the year/month."""
    from app.schema.retriever import column_examples   # local: avoids an import cycle
    vals = column_examples(table).get(column) or []
    if not vals:
        return None
    v = str(vals[0])
    if unit == "year":
        return 4 if re.match(r"^(19|20)\d{2}\D?\d{2}", v) and len(v) > 4 else None
    if re.match(r"^(19|20)\d{2}-\d{2}-\d{2}", v):
        return 7                                        # YYYY-MM-DD -> YYYY-MM
    if re.match(r"^(19|20)\d{6}$", v):
        return 6                                        # YYYYMMDD   -> YYYYMM
    return None


def _substr(col: exp.Expression, n: int) -> exp.Expression:
    return exp.Anonymous(this="SUBSTR", expressions=[col.copy(), exp.Literal.number(1), exp.Literal.number(n)])


# ---------------------------------------------------------------- rules

def _count_condition(tree: exp.Expression, notes: list) -> None:
    fixed = 0
    for c in list(tree.find_all(exp.Count)):
        arg = c.this
        if isinstance(arg, _PRED):
            c.replace(exp.Sum(this=exp.Case(ifs=[exp.If(this=arg.copy(), true=exp.Literal.number(1))],
                                            default=exp.Literal.number(0))))
            fixed += 1
    if fixed:
        notes.append(f"count_condition: {fixed} x COUNT(condition) -> SUM(CASE WHEN condition THEN 1 ELSE 0 END)")


def _integer_division(tree: exp.Expression, notes: list) -> None:
    for d in list(tree.find_all(exp.Div)):
        left, right = d.this, d.expression
        if not (left.find(exp.Sum, exp.Count) and right.find(exp.Sum, exp.Count)):
            continue
        if left.find(exp.Cast) or any(isinstance(l, exp.Literal) and "." in l.this for l in left.find_all(exp.Literal)):
            continue
        d.set("this", exp.Mul(this=exp.Literal.number("1.0"), expression=left.copy()))
        notes.append("integer_division: SUM/COUNT ratio made decimal (1.0 * ...)")


def _fanout_ranking(select: exp.Select, question: str, notes: list) -> None:
    if select.args.get("group") or not select.args.get("limit") or _SINGLE_ROW_WORDS.search(question):
        return
    order = select.args.get("order")
    if not order or len(order.expressions) != 1:
        return
    ordered = order.expressions[0]
    key = ordered.this
    if not isinstance(key, exp.Column) or any(isinstance(e.unalias(), _AGG) or e.find(*_AGG) for e in select.selects):
        return
    tables = _tables_in(select)
    sel_cols = [e.unalias() for e in select.selects]
    if not all(isinstance(c, exp.Column) for c in sel_cols):
        return
    parents = {_table_of(c, tables) for c in sel_cols}
    child = _table_of(key, tables)
    if None in parents or child is None or child in parents or not _is_many_to_one(child, parents):
        return
    agg = exp.Avg if re.search(r"\baverage\b|\bavg\b|\bmean\b", question, re.I) else exp.Sum
    select.set("group", exp.Group(expressions=[c.copy() for c in sel_cols]))
    ordered.set("this", agg(this=key.copy()))
    notes.append(f"fanout_ranking: ranked {'/'.join(sorted(parents))} by one {child} row -> "
                 f"GROUP BY + ORDER BY {agg.__name__.upper()}({key.sql('sqlite')})")


def _period_grouping(select: exp.Select, question: str, notes: list) -> None:
    unit = "year" if re.search(r"\b(year|yearly|annual(?:ly)?)\b", question, re.I) else \
           "month" if re.search(r"\b(month|monthly)\b", question, re.I) else None
    group = select.args.get("group")
    if not unit or not group:
        return
    tables = _tables_in(select)
    for g in list(group.expressions):
        if not isinstance(g, exp.Column):
            continue
        table = _table_of(g, tables)
        n = table and _date_prefix_len(table, g.name, unit)
        if not n:
            continue
        target = g.sql("sqlite")
        for node in list(select.find_all(exp.Column)):       # same column in SELECT / GROUP / ORDER
            if node.sql("sqlite") == target and node.find_ancestor(exp.Select) is select \
                    and not isinstance(node.parent, (exp.Sum, exp.Avg, exp.Count, exp.Max, exp.Min)):
                node.replace(_substr(node, n))
        notes.append(f"period_grouping: grouped by full date {target} -> SUBSTR({target}, 1, {n}) ({unit})")


# the question ALSO asks for a number ("... and how much is the average price?"):
# the aggregate is part of the answer, not a ranking helper (BIRD 1531)
_ASKS_FOR_NUMBER = re.compile(r"\b(how (?:much|many)|average|avg|total|amount|sum|count|number of|price|cost|"
                              r"percentage|ratio)\b", re.IGNORECASE)


def _ranking_projection(select: exp.Select, question: str, notes: list) -> None:
    if not (_IDENTITY_Q.search(question) and _SUPERLATIVE.search(question)) or _ASKS_FOR_NUMBER.search(question):
        return
    if not (select.args.get("order") and select.args.get("limit")):
        return
    keep, drop = [], []
    for e in select.selects:
        (drop if isinstance(e.unalias(), _AGG) else keep).append(e)
    if not drop or not keep:
        return
    aliases = {e.alias.lower(): e.unalias() for e in drop if e.alias}
    for o in select.args["order"].expressions:
        if isinstance(o.this, exp.Column) and not o.this.table and o.this.name.lower() in aliases:
            o.set("this", aliases[o.this.name.lower()].copy())
    select.set("expressions", keep)
    notes.append("ranking_projection: dropped ranking-only column(s) "
                 + ", ".join(e.sql("sqlite") for e in drop) + " from SELECT")


def _aggregate_in_case(tree: exp.Expression, notes: list) -> None:
    fixed = 0
    for case in list(tree.find_all(exp.Case)):
        if case.find_ancestor(*_AGG) or len(case.args.get("ifs") or []) != 1:
            continue
        branch = case.args["ifs"][0]
        agg, default = branch.args.get("true"), case.args.get("default")
        if not isinstance(agg, _AGG):
            continue
        if default is not None and not (isinstance(default, exp.Null) or
                                        (isinstance(default, exp.Literal) and default.this in ("0", "0.0"))):
            continue
        cond = branch.this.copy()
        inner = agg.this
        if isinstance(agg, exp.Count) and (inner is None or isinstance(inner, exp.Star)):
            new = exp.Sum(this=exp.Case(ifs=[exp.If(this=cond, true=exp.Literal.number(1))],
                                        default=exp.Literal.number(0)))
        elif isinstance(agg, exp.Sum):
            new = exp.Sum(this=exp.Case(ifs=[exp.If(this=cond, true=inner.copy())], default=exp.Literal.number(0)))
        else:   # COUNT(x), AVG, MAX, MIN: rows outside the condition become NULL and are ignored
            new = type(agg)(this=exp.Case(ifs=[exp.If(this=cond, true=inner.copy())]))
        case.replace(new)
        fixed += 1
    if fixed:
        notes.append(f"aggregate_in_case: {fixed} x CASE WHEN cond THEN AGG(...) -> AGG(CASE WHEN cond ...)")


_RATIO_Q = re.compile(r"\bratio\b|\btimes as (?:many|much)\b|\btimes (?:more|bigger|larger)\b", re.IGNORECASE)


def _ratio_completion(select: exp.Select, question: str, notes: list) -> None:
    if not _RATIO_Q.search(question) or len(select.selects) != 2 or select.find(exp.Div):
        return
    a, b = (e.unalias() for e in select.selects)
    if not (isinstance(a, _AGG) and isinstance(b, _AGG)):
        return

    def first_mention(e):
        pos = [question.lower().find(str(l.this).lower()) for l in e.find_all(exp.Literal) if l.is_string]
        pos = [p for p in pos if p >= 0]
        return min(pos) if pos else None
    pa, pb = first_mention(a), first_mention(b)
    if pa is not None and pb is not None and pb < pa:
        a, b = b, a                                    # numerator = the one the question names first
    ratio = exp.Div(this=exp.Mul(this=exp.Literal.number("1.0"), expression=a.copy()), expression=b.copy())
    select.set("expressions", [exp.alias_(ratio, "ratio")])
    notes.append("ratio_completion: question asks for a ratio; replaced the two counts with 1.0 * A / B")


def _conditional_groupby(select: exp.Select, notes: list) -> None:
    group = select.args.get("group")
    if not group or not all(isinstance(g, exp.Column) for g in group.expressions):
        return
    outputs = {e.unalias().sql("sqlite").lower() for e in select.selects if isinstance(e.unalias(), exp.Column)}
    cond_cols = set()
    for agg in select.find_all(*_AGG):
        for branch in agg.find_all(exp.If):              # CASE WHEN ... and IIF(...) both parse to If
            for col in branch.this.find_all(exp.Column):
                cond_cols.add(col.sql("sqlite").lower())
    gcols = [g.sql("sqlite").lower() for g in group.expressions]
    if gcols and all(g in cond_cols and g not in outputs for g in gcols):
        select.set("group", None)
        notes.append(f"conditional_groupby: removed GROUP BY {', '.join(gcols)} (already split by CASE, not in output)")


_DERIVED_Q = re.compile(r"\b(difference|differ|ratio|percent(?:age)?|proportion|share|times|"
                        r"how much (?:more|less|higher|lower|bigger|smaller))\b", re.IGNORECASE)


def _derived_projection(select: exp.Select, question: str, notes: list) -> None:
    if not _DERIVED_Q.search(question) or len(select.selects) < 2:
        return
    def core(e):
        e = e.unalias()
        while isinstance(e, exp.Paren):
            e = e.this
        return e
    derived = [e for e in select.selects if isinstance(core(e), (exp.Sub, exp.Div, exp.Add, exp.Mul))
               and core(e).find(*_AGG)]
    if len(derived) != 1:
        return
    inside = {n.sql("sqlite").lower() for n in derived[0].find_all(exp.Expression)}
    drop = [e for e in select.selects if e is not derived[0] and core(e).sql("sqlite").lower() in inside]
    if not drop or len(drop) != len(select.selects) - 1:
        return                                           # only when EVERY other column is a component
    select.set("expressions", [derived[0]])
    notes.append("derived_projection: kept only the computed column; dropped components "
                 + ", ".join(e.alias_or_name for e in drop))


# ---------------------------------------------------------------- superlative_group

_SUPER_STRICT = re.compile(r"\b(most|least|highest|lowest|max(?:imum)?|min(?:imum)?|largest|smallest|biggest|"
                           r"best|worst|fewest|greatest)\b", re.IGNORECASE)
_WHICH = re.compile(r"\b(which|who|whose)\b", re.IGNORECASE)
_NOT_ONE_ROW = re.compile(r"\b(top\s+(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten)|each|every|list|per)\b",
                          re.IGNORECASE)
_ASC_WORDS = re.compile(r"\b(least|lowest|min(?:imum)?|smallest|fewest|worst)\b", re.IGNORECASE)


def _superlative_target(select: exp.Select, question: str):
    """(aggregate node, descending?) when this query answers a 'which ... most/highest'
    question with an aggregate in SELECT + GROUP BY and nothing ranked; else None."""
    q = question.split("\nHint:")[0]
    if not (_WHICH.search(q) and _SUPER_STRICT.search(q)) or _NOT_ONE_ROW.search(q):
        return None
    if not select.args.get("group") or select.args.get("order") or select.args.get("limit") \
            or select.args.get("having"):
        return None
    aggs = [e.unalias() for e in select.selects if isinstance(e.unalias(), _AGG)]
    if len(aggs) != 1:
        return None
    agg = aggs[0]
    if isinstance(agg, exp.Max):
        desc = True
    elif isinstance(agg, exp.Min):
        desc = False
    else:
        desc = not _ASC_WORDS.search(q)
    return agg, desc


def _superlative_group(select: exp.Select, question: str, notes: list) -> None:
    target = _superlative_target(select, question)
    if not target:
        return
    agg, desc = target
    # nulls_first matches SQLite's own default (NULL sorts as the smallest value), so no
    # "NULLS LAST" is written: older SQLite versions do not understand that syntax
    select.set("order", exp.Order(expressions=[exp.Ordered(this=agg.copy(), desc=desc, nulls_first=not desc)]))
    select.set("limit", exp.Limit(expression=exp.Literal.number(1)))
    keep = [e for e in select.selects if not isinstance(e.unalias(), _AGG)]
    dropped = ""
    if keep and not _ASKS_FOR_NUMBER.search(question.split("\nHint:")[0]):
        select.set("expressions", keep)
        dropped = " (aggregate left the SELECT list)"
    notes.append(f"superlative_group: 'which ... most/least' needs ranking -> ORDER BY {agg.sql('sqlite')} "
                 f"{'DESC' if desc else 'ASC'} LIMIT 1{dropped}")


# ---------------------------------------------------------------- entry point

def improve_sql(sql: str, question: str) -> tuple[str, list[str]]:
    """Returns (possibly rewritten SQL, list of notes). Unchanged SQL and no
    notes when nothing applies or the SQL can't be parsed."""
    try:
        tree = sqlglot.parse_one(sql, read="sqlite")
    except Exception:
        return sql, []
    if not isinstance(tree, exp.Select):
        return sql, []
    notes: list[str] = []
    try:
        _count_condition(tree, notes)
        _aggregate_in_case(tree, notes)
        _integer_division(tree, notes)
        _conditional_groupby(tree, notes)
        _ratio_completion(tree, question, notes)
        _derived_projection(tree, question, notes)
        _fanout_ranking(tree, question, notes)
        _period_grouping(tree, question, notes)
        _superlative_group(tree, question, notes)
        _ranking_projection(tree, question, notes)
        # projections may have removed a column that was only grouped on (BIRD 1528:
        # Segment dropped, GROUP BY Segment left behind) -> check the GROUP BY again
        before = len(notes)
        _conditional_groupby(tree, notes)
        if len(notes) > before and any(n.startswith("conditional_groupby") for n in notes[:before]):
            notes.pop()                                  # same rule already reported
    except Exception:
        return sql, []
    return (tree.sql(dialect="sqlite") if notes else sql), notes


# ---------------------------------------------------------------- lint

_NUMBER = re.compile(r"^\s*[-+]?(\d+\.?\d*|\.\d+)([eE][-+]?\d+)?\s*$")
_HINT = re.compile(r"\bhint\s*:(.*)", re.IGNORECASE | re.DOTALL)
_HINT_CMP = re.compile(r"""([A-Za-z_][\w.]*)\s*(?:=|<>|!=|>=|<=|>|<)\s*(?:'([^']*)'|"([^"]*)"|(-?\d+(?:\.\d+)?))""")


def _is_text_column(table: str, column: str) -> str | None:
    """An example value if this column is declared text AND holds non-numeric text, else None.
    (A TEXT column that stores numbers is fine to SUM.)"""
    ctype = column_types().get(table.lower(), {}).get(column.lower(), "")
    if not any(k in ctype for k in ("CHAR", "TEXT", "CLOB")):
        return None
    from app.schema.retriever import column_examples       # local: avoids an import cycle
    examples = {k.lower(): v for k, v in column_examples(table).items()}.get(column.lower()) or []
    return next((v for v in examples if not _NUMBER.match(str(v))), None)


def _alias_of(col: exp.Column, tables: dict[str, str]) -> str | None:
    """Lower-case alias/name this column refers to; unqualified columns are resolved by owner."""
    if col.table:
        return col.table.lower() if col.table.lower() in tables else None
    cat = get_catalog()
    owners = [a for a, real in tables.items()
              if col.name.lower() in {c.lower() for c in cat.get(real, {}).get("columns", {})}]
    return owners[0] if len(owners) == 1 else None


def _own_select(node: exp.Expression, select: exp.Select) -> bool:
    return node.find_ancestor(exp.Select) is select


def _lint_self_compare(select: exp.Select, out: list) -> None:
    for eq in select.find_all(exp.EQ):
        a, b = eq.this, eq.expression
        if _own_select(eq, select) and isinstance(a, exp.Column) and isinstance(b, exp.Column) \
                and a.name.lower() == b.name.lower() and (a.table or "").lower() == (b.table or "").lower():
            out.append({"kind": "self_compare_join", "severity": "error", "message": (
                f"[self_compare_join] `{eq.sql('sqlite')}` compares a column with itself, so it is always true "
                f"and joins nothing. Join each table to a DIFFERENT table using the join paths.")})


def _lint_sum_text(select: exp.Select, out: list) -> None:
    tables = _tables_in(select)
    for agg in select.find_all(exp.Sum, exp.Avg):
        arg = agg.this
        if not (_own_select(agg, select) and isinstance(arg, exp.Column)):
            continue
        table = _table_of(arg, tables)
        example = table and _is_text_column(table, arg.name)
        if example:
            out.append({"kind": "sum_text_column", "severity": "error", "message": (
                f"[sum_text_column] {type(agg).__name__.upper()}({arg.sql('sqlite')}) adds up {table}.{arg.name}, "
                f"a text column (values like '{example}'), not a number. Use COUNT, or the numeric column "
                f"the question means.")})


def _lint_joins(select: exp.Select, out: list) -> None:
    joins = select.args.get("joins") or []
    if not joins:
        return
    tables = _tables_in(select)
    for join in joins:
        target = join.this
        if not isinstance(target, exp.Table):
            continue
        alias = (target.alias or target.name).lower()
        on, using = join.args.get("on"), join.args.get("using")
        on_ids = {id(c) for c in on.find_all(exp.Column)} if on is not None else set()
        if using:
            connected = True
        elif on is None:
            connected = False
        else:
            connected = bool({_alias_of(c, tables) for c in on.find_all(exp.Column)} - {alias, None})
        used = sum(1 for c in select.find_all(exp.Column)
                   if _own_select(c, select) and id(c) not in on_ids and _alias_of(c, tables) == alias)
        for other in joins:                      # a later JOIN ... ON that uses this table counts as using it
            if other is not join and other.args.get("on") is not None:
                used += sum(1 for c in other.args["on"].find_all(exp.Column) if _alias_of(c, tables) == alias)
        if not connected and used == 0:
            out.append({"kind": "cartesian_join", "severity": "error", "message": (
                f"[cartesian_join] table {target.name} (alias {alias}) is joined but no condition connects it "
                f"to another table and no column of it is used, which multiplies the rows. Remove it or join "
                f"it using the join paths.")})
        elif connected and used == 0 and not select.find(exp.Star):
            out.append({"kind": "unused_join", "severity": "warning", "message": (
                f"[unused_join] table {target.name} is joined but none of its columns is used.")})


def _squash(text: str) -> str:
    """Lower case, digit runs without leading zeros, punctuation and spaces removed."""
    return re.sub(r"[^a-z0-9]", "", re.sub(r"\d+", lambda m: str(int(m.group())), text.lower()))


def _lint_hint(sql: str, question: str, out: list) -> None:
    m = _HINT.search(question or "")
    if not m:
        return
    wanted = []
    for col, s1, s2, num in _HINT_CMP.findall(m.group(1)):
        lit = s1 or s2 or num
        if lit and lit not in ("0", "1"):
            wanted.append((col, lit, bool(num)))
    if not wanted:
        return
    flat_sql = _squash(sql)

    def present(lit: str, numeric: bool) -> bool:
        if numeric:
            return re.search(r"(?<![\w.])" + re.escape(lit) + r"(?![\w.])", sql) is not None
        if re.search(r"(?<![\w])" + re.escape(lit) + r"(?![\w])", sql, re.IGNORECASE):
            return True                        # whole-word match: 'C' must not hit inside SELECT
        # dates written differently ('2019-8-20' vs '2019-08-20') are the same value; only
        # digit-bearing literals are compared this loosely, so 'C' never matches inside SELECT
        return bool(re.search(r"\d", lit)) and len(lit) >= 6 and _squash(lit) in flat_sql
    if not any(present(lit, numeric) for _, lit, numeric in wanted):
        col, lit, numeric = wanted[0]
        out.append({"kind": "hint_ignored", "severity": "error", "message": (
            f"[hint_ignored] the Hint defines {col} with {'the number' if numeric else 'the value'} "
            f"{lit!r}, but the query never uses it. Use the Hint's values and thresholds exactly.")})


_NUM_TOKEN = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?(?![\w])")


def _numbers(text: str) -> set[float]:
    out = set()
    for m in re.findall(r"\d+(?:\.\d+)?", text):
        out.add(float(m))
    return out


def _lint_numbers(sql: str, question: str, out: list) -> None:
    """Every number the question states is a filter, a threshold or a LIMIT. If the question has
    numbers and NONE of them (as a value, a percentage or a year inside a date) is in the query,
    the query cannot be answering that question. Conservative on purpose: one match is enough."""
    q = (question or "").split("\nHint:")[0]
    wanted = []
    for tok in _NUM_TOKEN.findall(q):
        v = abs(float(tok))
        if v not in (0.0, 1.0):
            wanted.append((tok, v))
    if not wanted:
        return
    have = _numbers(sql)
    runs = re.findall(r"\d+", sql)             # '201306' contains the year 2013 and the month 06
    for tok, v in wanted:
        if v in have or v / 100 in have or v * 100 in have:
            return
        if tok.isdigit() and len(tok) >= 2 and any(tok in run for run in runs):
            return
    out.append({"kind": "number_ignored", "severity": "error", "message": (
        f"[number_ignored] the question gives the number {wanted[0][0]}, but the query uses none of the "
        f"numbers in the question. Use it as the filter, threshold or LIMIT the question asks for.")})


def lint_values(sql: str, mentions: list) -> list[dict]:
    """mentions = [(table, column, stored_value)] found in the question (value index).
    If the question names stored values and NONE of them appears in the query, the filter is missing."""
    wanted = []
    for _, col, val in mentions or []:
        v = str(val)
        if len(v) >= 3 and not v.replace(".", "").isdigit():
            wanted.append((col, v))
    if not wanted:
        return []
    low = sql.lower()
    if any(v.lower() in low for _, v in wanted):
        return []
    col, v = wanted[0]
    return [{"kind": "value_ignored", "severity": "error", "message": (
        f"[value_ignored] the question mentions the stored value '{v}' (column {col}), but the query "
        f"never filters on it. Filter on that column with the exact stored value.")}]



def lint_sql(sql: str, question: str) -> list[dict]:
    """Findings [{"kind", "severity": "error"|"warning", "message"}] for a query.
    Pure and conservative: unparseable SQL gives no findings."""
    try:
        tree = sqlglot.parse_one(sql, read="sqlite")
    except Exception:
        return []
    if tree is None:
        return []
    out: list[dict] = []
    try:
        for select in tree.find_all(exp.Select):
            _lint_self_compare(select, out)
            _lint_sum_text(select, out)
            _lint_joins(select, out)
        _lint_hint(sql, question, out)
        _lint_numbers(sql, question, out)
        if isinstance(tree, exp.Select) and _superlative_target(tree, question):
            out.append({"kind": "superlative_group", "severity": "warning", "message": (
                "[superlative_group] a 'which ... most/least' question is answered with an aggregate and "
                "GROUP BY but no ORDER BY ... LIMIT 1.")})
    except Exception:
        return []
    seen, unique = set(), []
    for f in out:
        if (f["kind"], f["message"]) not in seen:
            seen.add((f["kind"], f["message"]))
            unique.append(f)
    return unique
