# Development

How to work on the runtime and check that it still gives the right answers.

## Set up

```bash
git clone https://github.com/konic-labs/cero-1-ttsql && cd cero-1-ttsql
pip install -e ".[dev]"
```

The `dev` extra adds `pytest`, `transformers` (the reference the tests compare against) and `sqlglot`. [Architecture](architecture.md#where-things-are) maps the source files.

## Run the tests

```bash
pytest tests/ -v
```

| File | What it checks | Needs |
|---|---|---|
| `test_runtime_parity.py` | The runtime against the `transformers` reference implementation, on a small random model: prefill and decode, prime and fork, the disk cache, batches with questions of different lengths, shared-prefix attention, merged projections, 8-bit mode, the HTTP server and chat completions | One test needs a GPU |
| `test_cuda_kernels.py` | Each Triton kernel against its PyTorch version, plus the single-request CUDA graph | A GPU |
| `test_chat.py` | Tool-call parsing and streaming. Two tests also compare chat rendering with `transformers` | Those two need `CERO1_MODEL_DIR`, a local model folder |
| `test_cli.py` | Reading `--schema` from a file or from inline text | Nothing |
| `test_playground.py` | The playground: the sample databases, read-only runs, and questions asked through the real HTTP server. A stand-in engine replies with two answers the real model gave, a query and a refusal | Nothing |

Without a GPU, 25 tests run and 14 skip. Before release, the full suite passed on a GPU, 29 of 29; `test_cli.py` and `test_playground.py` came later. The playground has not yet been run against the real model.

To include the chat rendering tests, point them at the model:

```bash
CERO1_MODEL_DIR=/path/to/cero-1-ttsql pytest tests/test_chat.py -v
```

## How we check parity

The tests hold the runtime to a reference. On the small random model, the runtime's prefill and decode match the `transformers` reference to within 1e-4. Priming a schema and forking a question from it gives the same result as reading the whole prompt at once. Each fused kernel matches its PyTorch version.

On the real model, before release:

- **Accuracy.** `cero1 serve` and vLLM both scored 74.52 on the 887-question held-out test. A fresh install, fetching the model by its Hugging Face id, scored 74.97.
- **Prime and fork.** Single-request decode from a primed schema gave the same 32 greedy tokens as reading the whole prompt at once. We checked three splits of schema and question: 1,800 + 200, 100 + 39,900 and 35,000 + 5,000 tokens.
- **CUDA graph.** Decoding through the graph and without it gave the same text on 20 of 20 prompts from the held-out test.
- **Speed work.** The chunked prefill and the single-request CUDA graph together gave the same text as the version before them, on 12 of 12 held-out prompts.
- **Sampling.** With the same seed, sampled decoding gave the same tokens with the graph on and off.

## Conventions

- **Every Triton kernel has a PyTorch version** that gives the same result, and a test that compares the two. The PyTorch version is what runs without a GPU.
- **The prompt layout is fixed.** The model was trained on it byte for byte. See [Prompt format](prompt-format.md).
- **Commits** follow [Conventional Commits](https://www.conventionalcommits.org): `feat:`, `fix:`, `docs:`, `test:`, `refactor:`, with a scope where it helps, as in `fix(cli): ...`.
