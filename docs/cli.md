# CLI

`cero1` has four commands:

| Command | What it does |
|---|---|
| `cero1 ask` | Answers one question on a schema. `cero1 query` is the same command |
| `cero1 prime` | Reads a schema ahead of time and saves its state to a disk cache |
| `cero1 serve` | Runs the HTTP server |
| `cero1 bench` | Measures batched decode speed on one schema |

## Options every command takes

| Option | Default | What it does |
|---|---|---|
| `--model` | required | A local model folder, or a Hugging Face repo id such as `konic-labs/cero-1-ttsql`. A repo is downloaded once into your Hugging Face cache |
| `--device` | `auto` | `auto`, `cuda` or `cpu`. `auto` picks the GPU when PyTorch can use one and warns when it falls back to the CPU; `cuda` stops with an error instead. Weights load in BF16 on the GPU, FP32 on the CPU |
| `--quant` | `none` | `none` or `int8`. See [8-bit mode](#8-bit-mode) |
| `--cache-dir` | off | A folder for the disk schema cache. See [The disk cache](#the-disk-cache) |

## `cero1 ask`

```bash
cero1 ask --model konic-labs/cero-1-ttsql --schema schema.sql \
  --question "How many customers are from Germany?"
```

| Option | Default | What it does |
|---|---|---|
| `--schema` | required | A file of `CREATE TABLE` statements, or the schema text itself. A path to a file that does not exist is an error |
| `--question` | required | The question, in English or Turkish |
| `--dialect` | `sqlite` | `sqlite`, `postgresql` or `spark` |
| `--evidence` | none | Business terms the schema does not spell out, such as `An active customer has status = 'A'.` Sent as the prompt's `Notes:` line |
| `--no-comments` | off | Asks for the query without its plan comment |
| `--max-tokens` | `512` | The most tokens to generate |
| `--temperature` | `0.0` | `0.0` is greedy decoding, as the model was trained. See [Decoding](prompt-format.md#decoding) |
| `--json` | off | Prints the reply split into parts, with timings |

Without `--json`, `ask` prints the model's reply as written. With it, the output is a JSON object:

| Field | What it holds |
|---|---|
| `kind` | `sql` for a query, `unanswerable` for a refusal, `invalid` for a reply that is neither |
| `sql` | The query, without its comment |
| `comment` | The plan comment, or the full refusal comment |
| `reason` | For a refusal, what is missing. For an invalid reply, why it is invalid |
| `prompt_tokens`, `generated_tokens` | Token counts |
| `prefill_ms`, `decode_ms` | Time to read the prompt, and time to write the answer |
| `cache_hit` | `true` when the schema came from the cache |

## `cero1 prime`

```bash
cero1 prime --model konic-labs/cero-1-ttsql --cache-dir ~/.cache/cero1 --schema schema.sql
```

Reads a schema once and saves its state in `--cache-dir`. Any later `ask` or `serve` with the same `--cache-dir` loads that state instead of reading the schema again. Use it to warm up large schemas before traffic arrives.

| Option | Default | What it does |
|---|---|---|
| `--cache-dir` | required | The folder to save the state in |
| `--schema` | required | A file, or the schema text itself |
| `--dialect` | `sqlite` | The dialect is part of the cached prompt, so prime with the dialect you will ask in |

It prints `schema_hash`, `prefix_tokens`, `cache_hit` and `prime_ms`.

## `cero1 serve`

```bash
cero1 serve --model konic-labs/cero-1-ttsql --port 8080 --served-model-name cero-1-ttsql-4b
```

| Option | Default | What it does |
|---|---|---|
| `--host` | `127.0.0.1` | The address to listen on. Use `0.0.0.0` to accept other machines |
| `--port` | `8080` | The port |
| `--served-model-name` | weights fingerprint | The model id that `/v1/models` reports |
| `--idle-unload-s` | `0` (off) | After this many idle seconds, move the weights to CPU memory and free the GPU. The next request moves them back |
| `--request-log` | off | A file that gets one JSON line per chat request: the last message, the reply, token counts, cache hit and timings |
| `--dynamic-batch` | off | Decode greedy requests that arrive together on the same schema as one batch. Much faster with many clients; as with `/v1/sql/batch`, an answer can then differ from the one the question gets alone |

Before it starts listening, the server captures the CUDA graph it uses to decode single greedy requests. The first batch of each size captures one more graph, which adds well under a second. On a new machine, the first batch also compiles its kernels once, which takes a few seconds. The [Server API](server-api.md) guide covers every endpoint.

With `--idle-unload-s`, an idle server keeps 0.7 GB of GPU memory allocated by PyTorch. Moving the weights back took 1.2 s in BF16 and 0.6 s in 8-bit mode.

## `cero1 bench`

```bash
cero1 bench --model konic-labs/cero-1-ttsql --schema-tokens 8192 --batch-size 32
```

Primes a synthetic schema, then decodes a batch of questions on it at full length, with no early stop. It prints the timings, decode tokens per second and GPU memory as JSON.

| Option | Default | What it does |
|---|---|---|
| `--schema-tokens` | `4096` | Length of the shared schema |
| `--question-tokens` | `32` | Length of each question |
| `--batch-size` | `16` | Questions decoded together |
| `--gen-tokens` | `64` | Tokens generated per question |
| `--disk-cache` | off | Also time saving the schema state to disk and loading it back |
| `--offload` | off | Also time moving the weights to CPU memory and back |

Our measurements are in [Performance](performance.md).

## 8-bit mode

`--quant int8` stores the weights of the linear layers in every block in 8 bits, with one scale per output channel, and computes in BF16. With an 8K schema primed, the model then holds 5.3 GB of GPU memory instead of 8.8 GB. Single requests decode through the CUDA graph in 8-bit mode too.

## The disk cache

The cache is off until you pass `--cache-dir`. Each saved state is one file, named by the model's fingerprint and the schema's hash. The fingerprint covers the model folder, its config and its weight files, so changed weights never load an old state. Use a separate `--cache-dir` for each `--quant` mode.

Loading an 8K schema's state from disk took 208 ms in BF16 and 106 ms in 8-bit mode.
