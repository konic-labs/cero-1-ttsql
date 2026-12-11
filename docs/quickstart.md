# Quickstart

Install the runtime, ask a first question, then start a server.

## Install

You need Python 3.11 or later. For real use, run it on Linux with an NVIDIA GPU. Every number in these docs was measured on one RTX PRO 6000 Blackwell.

If your system Python is older (Ubuntu 22.04 ships 3.10), one way to get 3.11 is uv:

```bash
pip install uv
python3 -m uv venv --python 3.11 --seed .venv && source .venv/bin/activate
```

The PyTorch that pip installs by default is built for CUDA 13 and needs a recent NVIDIA driver. If `nvidia-smi` shows CUDA 12, install the matching PyTorch build first, for example for CUDA 12.8:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu128
```

Then install the runtime:

```bash
git clone https://github.com/konic-labs/cero-1-ttsql && cd cero-1-ttsql
pip install -e .
```

On Linux this also installs `fla-core`, which gives long prompts their fast prefill. To also check that each answer parses as a single query in its dialect, add the `sql` extra:

```bash
pip install -e ".[sql]"
```

Two errors you may meet:

- `pip install -e .` fails with a message about `build_editable` or PEP 660: the Python or pip is too old. Use Python 3.11 or later and run `pip install -U pip`.
- The first run on a GPU fails with `Python.h: No such file or directory`: Triton needs your Python's headers, for example `sudo apt install python3.11-dev`.

## Ask a question

Put your schema in a file of `CREATE TABLE` statements:

```bash
echo "CREATE TABLE customers (id INTEGER PRIMARY KEY, name TEXT, country TEXT);" > schema.sql
```

Then ask:

```bash
cero1 ask --model konic-labs/cero-1-ttsql --schema schema.sql \
  --question "How many customers are from Germany?"
```

`--model` takes the Hugging Face repo id. The first run downloads the 8.4 GB of weights into your Hugging Face cache, and later runs reuse them. A local model folder works too. `--schema` takes a file, or the schema text itself.

The command prints the model's reply as written: a one-line plan comment, then the query. This is the model's own answer to that question:

```sql
/* Select from customers table; filter by country = 'Germany'; count the number of customers. */
SELECT COUNT(*) FROM customers WHERE country = 'Germany'
```

When the schema cannot answer a question, the model says so and names what is missing. Asked "What is the average delivery time per carrier?" on the same schema, it replied:

```sql
/* The schema does not contain any table or column related to delivery time or carriers.
UNANSWERABLE: No table contains delivery time or carrier information. */
```

Add `--json` to get the reply split into its parts (kind, SQL, comment, refusal reason), with token counts and timings. Use `--dialect postgresql` or `--dialect spark` for the other two dialects, and `--evidence` for business terms the schema does not spell out. The [CLI guide](cli.md) lists every option.

## Start a server

```bash
cero1 serve --model konic-labs/cero-1-ttsql --port 8080 --served-model-name cero-1-ttsql-4b
```

Send it a schema and a question:

```bash
curl localhost:8080/v1/sql -H 'Content-Type: application/json' -d '{
  "schema": "CREATE TABLE customers (id INTEGER PRIMARY KEY, name TEXT, country TEXT);",
  "question": "How many customers are from Germany?",
  "dialect": "sqlite"}'
```

The reply is JSON with the same parts as `cero1 ask --json`, plus the raw reply text. The server keeps the schema primed, so the next question on it starts answering in under half a second.

## Use an OpenAI client

The server also speaks the OpenAI chat completions API, with streaming. With the OpenAI Python package (`pip install openai`), send the prompt in the [format the model was trained on](prompt-format.md):

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8080/v1", api_key="unused")

system = (
    "You turn questions into SQL. Write one read-only query in the given dialect, using only the given schema. "
    "Start with a short comment that explains your plan, unless comments are off. "
    "If the schema cannot answer the question, write only a comment that ends with UNANSWERABLE: and what is missing."
)
user = (
    "Dialect: sqlite\n"
    "Schema:\n"
    "CREATE TABLE customers (id INTEGER PRIMARY KEY, name TEXT, country TEXT);\n"
    "\n"
    "Comments: on\n"
    "Question: How many customers are from Germany?"
)

reply = client.chat.completions.create(
    model="cero-1-ttsql-4b",
    messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
)
print(reply.choices[0].message.content)
```

The server finds the schema part of the prompt and caches it, just as `/v1/sql` does.

## Next

- [Playground](playground.md): try the model in a local web page, on sample databases or your own.
- [CLI](cli.md): every command and option.
- [Server API](server-api.md): every endpoint, field and default.
- [Prompt format](prompt-format.md): the layout the model expects, and its answers.
- [Performance](performance.md): speed and memory, measured.
