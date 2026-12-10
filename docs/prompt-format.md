# Prompt format

Cero-1-ttSQL was trained on one prompt layout. `cero1 ask` and the `/v1/sql` endpoints build it for you. When you call the model any other way, such as through chat completions, vLLM or transformers, send exactly this layout, byte for byte.

## The system message

```text
You turn questions into SQL. Write one read-only query in the given dialect, using only the given schema. Start with a short comment that explains your plan, unless comments are off. If the schema cannot answer the question, write only a comment that ends with UNANSWERABLE: and what is missing.
```

## The user message

```text
Dialect: sqlite
Schema:
CREATE TABLE customers (id INTEGER PRIMARY KEY, name TEXT, country TEXT, status TEXT);
CREATE TABLE orders (id INTEGER PRIMARY KEY, customer_id INTEGER, ordered_at DATE, total REAL);

Comments: on
Notes: An active customer has status = 'A'.
Question: How many active customers ordered in 2025?
```

- `Dialect:` is `sqlite`, `postgresql` or `spark`.
- The schema can be plain `CREATE TABLE` statements, or include column comments and sample values. One blank line follows it.
- `Comments: off` gives the query without the plan comment.
- `Notes:` is optional, for business terms the schema does not spell out. Leave the line out when there are none.
- The question can be in English or Turkish.

The schema comes before the question on purpose. Everything up to `Comments:` is the same for every question on a database, so a server can read it once and cache it. That is how the runtime answers later questions on a schema in under half a second.

## The full prompt

With the chat template applied and thinking off, the model sees this:

```text
<|im_start|>system
You turn questions into SQL. Write one read-only query in the given dialect, using only the given schema. Start with a short comment that explains your plan, unless comments are off. If the schema cannot answer the question, write only a comment that ends with UNANSWERABLE: and what is missing.<|im_end|>
<|im_start|>user
Dialect: sqlite
Schema:
CREATE TABLE customers (id INTEGER PRIMARY KEY, name TEXT, country TEXT, status TEXT);
CREATE TABLE orders (id INTEGER PRIMARY KEY, customer_id INTEGER, ordered_at DATE, total REAL);

Comments: on
Notes: An active customer has status = 'A'.
Question: How many active customers ordered in 2025?<|im_end|>
<|im_start|>assistant
<think>

</think>

```

The empty `<think>` block is how thinking is turned off. Keep it.

## The answer

An answer is an optional one-line plan comment, then one read-only query (`SELECT` or `WITH`), with no code fence and no trailing semicolon. Asked "How many customers are from Germany?" on a one-table schema, the model replied:

```sql
/* Select from customers table; filter by country = 'Germany'; count the number of customers. */
SELECT COUNT(*) FROM customers WHERE country = 'Germany'
```

When the schema cannot answer, the answer is one comment that ends with `UNANSWERABLE:` and what is missing, in the question's language. Asked "What is the average delivery time per carrier?" on the same schema, the model replied:

```sql
/* The schema does not contain any table or column related to delivery time or carriers.
UNANSWERABLE: No table contains delivery time or carrier information. */
```

The runtime splits every reply into these parts: `kind` (`sql`, `unanswerable` or `invalid`), `sql`, `comment` and `reason`. With the `sql` extra installed, it also checks that the query parses as one `SELECT` or `WITH` statement in its dialect.

## Decoding

Use greedy decoding, as the model was trained. It is the default everywhere in the runtime. Sampling still works, and low temperatures cost almost nothing:

| Setting | Score on the held-out test |
|---|---|
| Greedy | 74.86 |
| Temperature 0.2, top-p 0.95 | 74.82 |
| Temperature 0.5, top-p 0.95 | 74.33 |
| Temperature 0.7, top-p 0.8, top-k 20 | 74.03 |
| Temperature 1.0, top-p 0.95 | 72.94 |
| No settings sent, so vLLM's defaults at the time (temperature 1.0) | 71.93 |

Execution accuracy on 887 held-out questions, served with vLLM. Each sampled setting is the mean of three seeds. Greedy output can shift slightly between server launches, so read differences of about half a point as noise. Our final greedy run scored 74.52.
