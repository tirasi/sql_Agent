"""
Checks a RESULT against the question -- the one thing validation and the
syntax checks cannot see. Deliberately small and conservative: it only flags
patterns that are wrong for almost any database, and the graph acts on a flag at
most once per question (the answer is then shown as it is).

  null_result         the whole result is a single NULL (SUM over nothing, strftime on a
                      value format it cannot read ...). A NULL is never the answer to a question.
  not_a_single_value  "How many ...?" returned several rows although the question has no
                      per / each / by / list part.
  percent_out_of_range  a "percent/percentage" question whose single number is below 0 or above 100.
  top_n_rows          "top N ..." returned more than N rows.
"""

import re

_HOW_MANY = re.compile(r"^\W*(?:and\s+)?how many\b", re.IGNORECASE)
_PLURAL_ASK = re.compile(r"\b(each|per|by|every|for all|grouped|group|breakdown|respectively|list|also|"
                         r"and (?:state|name|list|mention|what|which|how)|mention|state the|show|please|give|tell|"
                         r"their)\b|,\s*and\b", re.IGNORECASE)
_SECOND_ASK = re.compile(r"\?\s*\S")        # a second sentence after the question mark asks for more


def check_result(question: str, rows: list, columns: list) -> str | None:
    """A 'Result check: [kind] message' string, or None when nothing looks wrong."""
    if len(rows) == 1 and all(v is None for v in rows[0]):
        return ("Result check: [null_result] the query returned only NULL. A column or filter is wrong, or "
                "a date/number function does not match how the values are stored (see the example values "
                "in the schema). Rewrite the query so it returns a real value.")
    q = question.split("\nHint:")[0]
    if _HOW_MANY.search(q) and not _PLURAL_ASK.search(q) and not _SECOND_ASK.search(q) and len(rows) > 1:
        return (f"Result check: [not_a_single_value] the question is 'how many' and asks for ONE number, but "
                f"the query returned {len(rows)} rows. Use COUNT(...) without GROUP BY (COUNT(DISTINCT ...) "
                f"if the same entity can repeat).")
    if re.search(r"percent", q, re.IGNORECASE) and len(rows) == 1 and len(rows[0]) == 1 \
            and isinstance(rows[0][0], (int, float)) and not (0 <= rows[0][0] <= 100) \
            and not re.search(r"\b(increase|decrease|change|growth|difference|more|less|times)\b", q, re.IGNORECASE):
        return (f"Result check: [percent_out_of_range] a percentage must be between 0 and 100 but the query "
                f"returned {rows[0][0]}. Divide the part by the total and multiply by 100.")
    top = re.search(r"\btop\s+(\d+)\b", q, re.IGNORECASE)
    if top and len(rows) > int(top.group(1)):
        return (f"Result check: [top_n_rows] the question asks for the top {top.group(1)} but the query "
                f"returned {len(rows)} rows. Use ORDER BY ... LIMIT {top.group(1)}.")
    return None
