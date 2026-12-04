Your previous SQL query did not work:

{error}

Previous query:
{previous_query}
{tried_block}{value_block}
Write a CORRECTED SQLite query for the user's question. Put it in a ```sql
fenced block with this line directly above it:
-- interpretation: <what this query answers, in plain words>
No other text. Use ONLY the schema and join paths below. Select only the
columns the question asks for, and follow any "Hint:" in the question.

{lessons_block}{date_context}

Schema:
{schema_context}

Join paths:
{join_context}
{metric_context}{followup_context}
