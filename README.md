<p align="center">
  <img src="docs/assets/cero-1-banner.png" alt="Cero-1 by Konic" width="100%">
</p>

<p align="center">
  <a href="https://huggingface.co/konic-labs/cero-1-ttsql"><strong>Model on Hugging Face</strong></a>
  &nbsp;&middot;&nbsp;
  <a href="#docs"><strong>Docs</strong></a>
</p>

# Cero-1-ttSQL runtime

The CLI and OpenAI-compatible server for **Cero-1-ttSQL**, Konic's 4B text-to-SQL model. A small PyTorch and Triton runtime made for this one model: give it a schema and a question, get back one read-only query.

- **Fast on one GPU:** a 1K-token prompt gets its first token in 0.08 s, and the answer streams at 139 tokens per second. Even a 250K-token prompt starts in 19.7 s.
- **Schema caching:** a schema is read once. Later questions on it start answering in 0.04 to 0.42 s, and 32 questions on one schema decode together at 1,313 tokens per second.
- **Small:** 8.4 GB of weights. 8-bit mode holds 5.3 GB of GPU memory.
- **Drop-in:** OpenAI-compatible chat completions with streaming, plus a plain `/v1/sql` endpoint.

## The model

On 887 held-out questions over databases it never saw, Cero-1-ttSQL scores 74.5%, ahead of Qwen4-35B-A3B, the 35B model that taught it (69.8%). It also knows when to say no: 97% of the questions the schema cannot answer get a right refusal.

<p align="center">
  <img src="docs/assets/cero-1-ttsql-accuracy.png" alt="Execution accuracy. Konic held-out test, 887 questions on databases Cero-1-ttSQL never saw: Cero-1-ttSQL 4B 74.5, Qwen4-35B-A3B (its teacher) 69.8, its 4B base 53.0. Questions the schema cannot answer, 169 of the 887: Cero-1-ttSQL 97.0, Qwen4-35B-A3B 69.8, base 55.0. Same prompt for all three, thinking off; Qwen4-35B-A3B ran as its FP8 build." width="100%">
</p>

Benchmarks, prompt format and training are on the [model card](https://huggingface.co/konic-labs/cero-1-ttsql).

## Quickstart

```bash
git clone https://github.com/konic-labs/cero-1-ttsql && cd cero-1-ttsql
pip install -e .
```

On a CUDA 12 driver, install the matching PyTorch build first, as the [Quickstart](docs/quickstart.md#install) shows.

Ask one question. `--model` takes the Hugging Face repo id and downloads the weights once; `--schema` takes a file of `CREATE TABLE` statements, or the schema text itself.

```bash
echo "CREATE TABLE customers (id INTEGER PRIMARY KEY, name TEXT, country TEXT);" > schema.sql
cero1 ask --model konic-labs/cero-1-ttsql --schema schema.sql \
  --question "How many customers are from Germany?"
```

It prints the model's reply: a one-line plan comment and the query, or a refusal that names what is missing. Add `--json` for the parts and timings.

Or serve it:

```bash
cero1 serve --model konic-labs/cero-1-ttsql --port 8080 --served-model-name cero-1-ttsql-4b
```

```bash
curl localhost:8080/v1/sql -H 'Content-Type: application/json' -d '{
  "schema": "CREATE TABLE customers (id INTEGER PRIMARY KEY, name TEXT, country TEXT);",
  "question": "How many customers are from Germany?",
  "dialect": "sqlite"}'
```

Any OpenAI client works too: point it at `http://localhost:8080/v1` and use the model `cero-1-ttsql-4b`.

## Playground

With the server running, `cero1-playground --open` starts a local web page. Pick a sample database or open your own SQLite file, ask in English or Turkish, see the plan and the query, and run it read-only. The [Playground](docs/playground.md) guide has the details.

<p align="center">
  <img src="docs/assets/cero-1-ttsql-playground.png" alt="The Cero-1-ttSQL playground on the Bank sample database: the question 'For each region, how many premium customers have at least one blocked card?', the model's plan and SQL query, and the five rows it returns" width="100%">
</p>

## Docs

| Guide | What it covers |
|---|---|
| [Quickstart](docs/quickstart.md) | Install, a first question, a first server |
| [Playground](docs/playground.md) | A local web page: pick a database, ask, run the SQL read-only |
| [CLI](docs/cli.md) | Every command and option |
| [Server API](docs/server-api.md) | Endpoints, request and reply fields, OpenAI compatibility |
| [Prompt format](docs/prompt-format.md) | The layout the model was trained on, and its answers |
| [Performance](docs/performance.md) | Speed and memory, measured |
| [Architecture](docs/architecture.md) | The engine, the schema cache and the kernels |
| [Development](docs/development.md) | Tests and parity checks |

## Requirements

Python 3.11 or later. For real use, Linux with an NVIDIA GPU; the numbers above were measured on one RTX PRO 6000 Blackwell. Each fused kernel also has a plain PyTorch version, so more than half of the test suite runs without a GPU.

## License

Apache 2.0. See [LICENSE](LICENSE).
