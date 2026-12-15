# Server API

`cero1 serve` runs an HTTP server with two kinds of endpoint. The SQL endpoints take a schema and questions and build the prompt for you. The OpenAI endpoints take chat messages, so any OpenAI client works.

```bash
cero1 serve --model konic-labs/cero-1-ttsql --port 8080 --served-model-name cero-1-ttsql-4b
```

| Endpoint | What it does |
|---|---|
| [`POST /v1/sql`](#post-v1sql) | One question on a schema |
| [`POST /v1/sql/batch`](#post-v1sqlbatch) | Many questions on one schema, answered together |
| [`POST /v1/prime`](#post-v1prime) | Reads a schema ahead of time |
| [`POST /v1/chat/completions`](#post-v1chatcompletions) | OpenAI chat completions, with streaming |
| [`GET /v1/models`](#get-v1models) | The served model id |
| [`GET /health`](#get-health) | Status |

## How schema caching works

Every prompt puts the schema before the question. The server reads a schema once, keeps its state on the GPU, and starts each new question from that state, so later questions on the same schema skip the schema entirely. They start answering in 0.04 to 0.42 s, for prompts from 1K to 250K tokens.

The server keeps one schema primed at a time. A question on a different schema replaces it. With `--cache-dir`, replaced schemas are also kept on disk and load back quickly. Requests run on the GPU one at a time; to answer many questions on one schema together, use `/v1/sql/batch`, or start the server with `--dynamic-batch` to batch greedy requests on the same schema that arrive together.

## `POST /v1/sql`

```bash
curl localhost:8080/v1/sql -H 'Content-Type: application/json' -d '{
  "schema": "CREATE TABLE customers (id INTEGER PRIMARY KEY, name TEXT, country TEXT);",
  "question": "How many customers are from Germany?",
  "dialect": "sqlite"}'
```

| Request field | Default | What it is |
|---|---|---|
| `schema` | required | The schema, as `CREATE TABLE` statements |
| `question` | required | The question, in English or Turkish |
| `dialect` | `"sqlite"` | `"sqlite"`, `"postgresql"` or `"spark"` |
| `evidence` | `""` | Business terms the schema does not spell out. Sent as the prompt's `Notes:` line |
| `comments` | `true` | `false` asks for the query without its plan comment |
| `max_tokens` | `512` | The most tokens to generate |
| `temperature` | `0.0` | `0.0` is greedy decoding, as the model was trained |
| `top_p` | `1.0` | Nucleus sampling, when `temperature` is above 0 |

| Reply field | What it holds |
|---|---|
| `kind` | `"sql"` for a query, `"unanswerable"` for a refusal, `"invalid"` for a reply that is neither |
| `sql` | The query, without its comment |
| `comment` | The plan comment, or the full refusal comment |
| `reason` | For a refusal, what is missing. For an invalid reply, why it is invalid |
| `raw_text` | The model's reply as written |
| `prompt_tokens`, `generated_tokens` | Token counts |
| `prefill_ms`, `decode_ms` | Time to read the prompt, and time to write the answer |
| `cache_hit` | `true` when the schema came from the cache |

## `POST /v1/sql/batch`

Answers many questions on one schema in one batch. The schema is read once and shared by every question, and the answers are decoded together: 32 questions on one 8K schema decode at 1,313 tokens per second.

```bash
curl localhost:8080/v1/sql/batch -H 'Content-Type: application/json' -d '{
  "schema": "CREATE TABLE customers (id INTEGER PRIMARY KEY, name TEXT, country TEXT);",
  "questions": ["How many customers are from Germany?", "List the countries with more than 10 customers."],
  "dialect": "sqlite"}'
```

| Request field | Default | What it is |
|---|---|---|
| `schema` | required | The schema |
| `questions` | required | A list of questions |
| `evidences` | none | A list of notes, one per question. Use `""` for a question without one |
| `dialect`, `comments`, `max_tokens`, `temperature`, `top_p` | as in `/v1/sql` | Shared by every question |

| Reply field | What it holds |
|---|---|
| `results` | One object per question, in order, with `kind`, `sql`, `comment`, `reason`, `raw_text` and `generated_tokens` |
| `cache_hit` | `true` when the schema came from the cache |
| `decode_ms` | Time to write all the answers |

## `POST /v1/prime`

Reads a schema ahead of time, so its first question is fast.

| Request field | Default | What it is |
|---|---|---|
| `schema` | required | The schema |
| `dialect` | `"sqlite"` | The dialect is part of the cached prompt, so prime with the one you will ask in |
| `use_disk_cache` | `true` | Also save the state to disk, when the server has `--cache-dir` |

The reply has `schema_hash`, `prefix_tokens`, `cache_hit` and `prime_ms`.

## `POST /v1/chat/completions`

The OpenAI chat completions API. Send the system prompt and user message in the [format the model was trained on](prompt-format.md). The [quickstart](quickstart.md#use-an-openai-client) has a full Python example.

| Request field | Default | What it is |
|---|---|---|
| `messages` | required | OpenAI chat messages |
| `max_tokens` or `max_completion_tokens` | `512` | The most tokens to generate |
| `temperature` | `0.0` | `0.0` is greedy decoding, as the model was trained |
| `top_p` | `1.0` | Nucleus sampling |
| `top_k` | `0` (off) | Top-k sampling |
| `n` | `1` | Answers per request, decoded together. Streaming always sends one |
| `n` | `1` | Number of completions, a positive integer. Streaming supports only `1` |
| `stream` | `false` | Stream the answer as server-sent events |
| `stream_options.include_usage` | `false` | Add a final chunk with token usage |
| `tools` | none | OpenAI tool definitions. Tool calls in a reply come back as `tool_calls` |
| `chat_template_kwargs.enable_thinking` | `false` | Keep it off; the model was trained without thinking |
| `use_disk_cache` | `true` | Use the disk cache, when the server has `--cache-dir` |

The `model` field is accepted and the reply names the served model. The reply is a standard `chat.completion` object with `usage`, plus a `cero1_meta` object:

| `cero1_meta` field | What it holds |
|---|---|
| `cache_hit` | `true` when the shared part of the prompt came from the cache |
| `cached_prompt_tokens` | How many prompt tokens came from the cache |
| `prefill_ms`, `decode_ms` | Time to read the prompt, and time to write the answer |
| `raw_text` | The model's reply as written, one entry per answer |

### What gets cached

For a system message plus one user message in the trained format, the server caches everything up to the `Comments:` line: the system prompt, the dialect and the schema. Chat requests on the same schema then share it. For longer conversations, and for requests with `tools`, it caches the system message instead, in memory only.

### Streaming

With `"stream": true`, the reply is a stream of `chat.completion.chunk` events: first the role, then the answer as it is written, then a chunk with `finish_reason`, then `data: [DONE]`. If the client disconnects, generation stops.

## `GET /v1/models`

Lists one model, with the id from `--served-model-name`. Without that option, the id is a fingerprint of the weights.

## `GET /health`

Returns `{"status": "ok", "model": "<weights fingerprint>"}`.

## Errors

A request the server cannot answer gets status 400 with `{"error": "<message>"}`, for example a missing field, a dialect other than the three above, or a prompt longer than the 262K-token context window. An unknown path gets status 404, and a failure inside the server gets status 500. During a stream, an error arrives as a final `error` event.
