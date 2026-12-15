# Playground

A local web page for trying Cero-1-ttSQL on a database. Pick a sample database or open your own SQLite file, then ask in English or Turkish and see the plan and the query. Edit the query, run it read-only, and see the rows.

It runs on your machine only. The page talks to a small backend on 127.0.0.1, and the backend asks a running `cero1 serve`.

<p align="center">
  <img src="assets/cero-1-ttsql-playground.png" alt="The Cero-1-ttSQL playground on the Bank sample database: the question 'For each region, how many premium customers have at least one blocked card?', the model's plan and SQL query, and the five rows it returns" width="100%">
</p>

## Start it

Start the model server in one terminal:

```bash
cero1 serve --model konic-labs/cero-1-ttsql --port 8080
```

Then start the playground in another:

```bash
cero1-playground --open
```

It prints its address, `http://127.0.0.1:8765/`, and `--open` opens the page in your browser. `python -m cero1.playground` works the same way.

On a remote GPU machine, run both commands there, then forward the port from your own computer and open `http://127.0.0.1:8765/` in your browser:

```bash
ssh -L 8765:127.0.0.1:8765 you@gpu-machine
```

Use the same port on both ends: the playground answers only requests addressed to its own port.

Without the model server you can still browse schemas and run SQL. Asking then says the server is not running.

| Option | Default | What it does |
|---|---|---|
| `--server` | `http://127.0.0.1:8080` | The `cero1 serve` to ask |
| `--port` | `8765` | The playground's port, on 127.0.0.1 |
| `--db PATH` | none | A SQLite file to open read-only. Repeat it for more |
| `--open` | off | Open the page in your browser |

## What you see

- **Database:** the samples, files given with `--db`, and files opened in the page.
- **Schema:** each table and its row count. Open a table to see its columns, their types, the keys and what each column references.
- **Question:** write your own or pick a sample. **Notes** is optional: business terms the schema does not spell out, sent as the prompt's `Notes:` line. Ctrl+Enter asks.
- **Answer:** the plan comment, or the reason when the schema cannot answer. Under it: the prompt's length in tokens, the time to read the prompt and to write the answer, and whether the schema was already cached.
- **SQL:** the model's query, ready to edit. Ctrl+Enter runs it. You can also write your own.
- **Rows:** the result, up to 1,000 rows.

When the model answers with a query, the playground runs it once right away, so the rows arrive with the answer.

## Sample databases

`samples.py` builds three SQLite databases when the playground starts, from code with a fixed seed. The data is made up: nothing comes from a benchmark, a training set or a customer. The files sit in a temporary folder that is removed when the playground stops.

| Sample | What it holds |
|---|---|
| Mağaza | A Turkish online shop, with Turkish table and column names: customers, categories, products, orders, order lines and returns, 2024 to 2026 |
| Bank | A retail bank: branches, customers, accounts, cards, transactions and fraud alerts |
| Telecom | A mobile operator: tariffs, subscribers, calls, data sessions and payments |

Each comes with four questions to try, in English and Turkish. One of the four is a question its schema cannot answer.

## Your own database

- `--db path/to/file.db` opens the file where it is, read-only.
- **Open a SQLite file** in the page sends the playground a copy, up to 256 MB. The copy opens read-only and is removed when the playground stops. Your file is not touched.

The browser uploads only the selected file. If another program has the database open in write-ahead logging (WAL) mode, recent commits can still be in the separate `-wal` file. To upload a consistent snapshot that includes those commits, use SQLite's backup command and open the snapshot in the page:

```bash
sqlite3 -readonly path/to/live.db '.backup path/to/snapshot.db'
```

The model gets the file's own `CREATE TABLE` and `CREATE VIEW` statements as the schema, in file order: the plain layout it was trained on. See [Prompt format](prompt-format.md).

## Read-only and local

- Every database opens read-only: a `mode=ro` connection, `PRAGMA query_only`, and an authorizer that allows reads only. Writes, `ATTACH`, `PRAGMA` and `VACUUM INTO` are refused.
- One statement per run, at most 1,000 rows and 15 seconds.
- The playground listens on 127.0.0.1 only. It answers only requests addressed to 127.0.0.1 or localhost, and refuses requests from other websites.
- The page loads nothing from the internet. Its fonts, Inter Tight, Geist Mono and Newsreader, ship with it under the SIL Open Font License, with the license texts beside them.

## Limits

- SQLite only. The CLI and the server cover PostgreSQL and Spark SQL.
- One model server at a time, set with `--server`.
- The playground's tests use a stand-in for the model (see [Development](development.md#run-the-tests)).
