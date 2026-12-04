# NLQ-to-SQL Agent

Ask a question in plain English, get a validated SQL query, the result, and an answer — from a
LangGraph agent that runs on small local models (Ollama) and **knows when not to trust itself**:
it compares several candidate queries, fixes common SQL logic mistakes in code, asks when a
question is genuinely ambiguous, and can never modify the database.

## Pipeline

```
question
  → intent_guard          refuse write requests ("delete …") before any LLM call
  → context_resolution    value/table synonyms, metric terms ("sales" = SUM(amount)), follow-ups
  → schema_retrieval      tables via LLM router + word forms + stored values + FK bridges
  → sql_generation        up to 3 candidate queries (plan line + interpretation each)
  → validation            read-only parse check, alias repair, logic fixes, business rules
  → execution             run all candidates, vote on results, confidence score
  → response_generation   answer with values filled in from the rows (no invented numbers)
     or clarify           "did you mean 1) … 2) …?" when readings disagree
```

Every failure (validation, execution, empty/suspicious result, LLM timeout) goes to a `diagnose` node,
which classifies it and picks the back-track instead of always re-asking the model:

| Failure | Goes back to | Change |
|---|---|---|
| unknown column/table | `schema_retrieval` | widen the schema with the table that owns the column |
| LLM timeout | `schema_retrieval` | smaller schema (fewer columns, then fewer tables) |
| empty result | `value_resolve` → `sql_generation` | closest stored value is shown ("'notebooks' → 'Notebook'") |
| NULL / many rows for a "how many" | `sql_generation` | `semantic_check` names the problem (acts once) |
| syntax, alias, logic check | `sql_generation` | error named, alias fix named, tried queries listed |

Retry rules: a repeated query is rejected and does not count as an attempt; retries run at a higher
temperature; each strategy is used once per failure kind; the same failure twice stops early.
`app/sql/improve.py` holds generic checks (self-comparing join, SUM/AVG on text, cartesian join,
ignored Hint value, a number or stored value in the question that never reaches the query, "which … most" without ORDER BY/LIMIT 1) and `result_check.py` (NULL result, "how many" returning many rows, percentage outside 0–100, "top N" returning more than N rows). `app/sql/lessons.py` keeps counts of
mistakes seen (`lessons.json`, gitignored; `LESSONS_ENABLED=0` for clean benchmarks) and adds a
one-line reminder to the prompt once a mistake has happened twice. Graph picture: `docs/graph.md`
(`python -m app.graph.render > docs/graph.md`).

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt pytest
cp .env.example .env                  # LLM_PROVIDER=ollama (default) or anthropic
ollama pull phi4-mini && ollama pull qwen2.5-coder:3b && ollama pull qwen2.5:3b
python -m pytest tests -q             # offline tests, no LLM needed
```

## Use it

```bash
python app/ask.py                                   # interactive, on dummy.db
python app/ask.py "How many customers are there?"   # one question
python app/ask.py --db path/to/any.sqlite           # any SQLite file; schema read from the file
python app/ask.py --sql-only --candidates 1         # just the SQL, fastest
python app/server.py                                # web UI with step-by-step trace: http://127.0.0.1:8000
```

In `ask.py`: follow-up questions work, answer a clarifying question with its number,
`/tables`, `/reset`, `exit`.

## Measure it

```bash
python bench/run_benchmark.py --questions <mini_dev_sqlite.json> --db-root <dev_databases> --sample 100
python bench/show_results.py --failed               # SQL of the latest run
python bench/quick_eval.py                          # 23 questions on dummy.db (incl. safety)
python bench/failure_report.py [--compare OLD.jsonl]   # failures by category, change vs an older run
```

Scores BIRD Mini-Dev by execution accuracy (strict, best guess, lenient). Every run is added to
[`bench/lookback.md`](bench/lookback.md): command, what changed, score, and each question's SQL and results.

## Project layout

```
app/
  ask.py, server.py, static/       command-line and web front ends
  graph/nlq_sql_graph.py           the LangGraph wiring and routing
  nodes/                           one file per graph node (see pipeline)
  sql/                             validator, executor (timeout, row cap), repair.py, improve.py (logic fixes)
  schema/                          catalog (live DB introspection), retriever, value index, bootstrap
  database/connection.py           read-only connection + authorizer (allow-listed tables, columns, functions)
  llm/client.py                    one call_llm() for Ollama/Anthropic, per-node model routing
  prompts/  state/  config.py
schema_data/                       descriptions, synonyms, metrics, business rules, access policy for dummy.db
bench/                             benchmark + eval scripts, lookback.md, results/
tests/                             security, pipeline, retry/back-tracking, SQL checks + lessons, failure report
```

## Safety

Generated SQL runs on a read-only connection with a SQLite authorizer: only catalogued
tables/columns and allow-listed functions are readable, writes/PRAGMA/ATTACH are refused at
prepare time, each query has a timeout and row cap, and every request gets its own connection.
Database values are treated as data in prompts, and all values are escaped in the web UI.

## Configuration

All settings are environment variables — see `.env.example` (models, `SQL_CANDIDATES`,
`QUERY_TIMEOUT_MS`, `MAX_RESULT_ROWS`, `DEBUG_TRACE`, `REFERENCE_DATE`, `AUTO_EXPOSE_SCHEMA`, `OLLAMA_NUM_CTX`, `OLLAMA_TIMEOUT_S`,
`RETRY_BASE_TEMPERATURE`, `PROMPT_BUDGET_CHARS`, `LESSONS_ENABLED` …).

## Latest accuracy (BIRD Mini-Dev, 499 questions)

```
================ BENCHMARK SUMMARY ================
Questions scored     : 499  (skipped, gold SQL failed: 1)
EX strict            :  33.7% (168/499)   <- clarifying question = wrong
EX best guess        :  33.7% (168/499)
EX lenient (unofficial, extra columns OK):  36.1% (180/499)
Asked to clarify     :   1.2% (6/499)
Refused / blocked    :   0.0% (0/499)
No SQL ran           :  25.9% (129/499)
Avg latency          : 31.1s per question

By difficulty:
  challenging   18.8% (19/101)
  moderate      29.2% (73/250)
  simple        51.4% (76/148)

By database:
  california_schools           3.3% (1/30)
  card_games                  28.8% (15/52)
  codebase_community          35.4% (17/48)
  debit_card_specializing     40.0% (12/30)
  european_football_2         52.9% (27/51)
  financial                    6.2% (2/32)
  formula_1                   31.8% (21/66)
  student_club                56.2% (27/48)
  superhero                   48.1% (25/52)
  thrombosis_prediction       28.0% (14/50)
  toxicology                  17.5% (7/40)

Confidence check (is the agent right more often when its candidates agree?):
  all candidates agreed :  46.4% (168/362)
  candidates disagreed  :   0.0% (0/2)
```

## License

MIT
