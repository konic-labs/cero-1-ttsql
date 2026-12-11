# Architecture

How the runtime turns a schema and a question into SQL quickly. It is a small PyTorch and Triton codebase written for this one model, with no dependency on `transformers` at run time.

## The model

Cero-1-ttSQL is a 4B hybrid model with 32 layers:

- **24 Gated DeltaNet layers.** Each keeps a fixed-size recurrent state instead of a growing cache, so their memory does not grow with the prompt.
- **8 full-attention layers.** These keep keys and values for every token, as a transformer does.
- A 248,320-token vocabulary and a 262,144-token context window, with weights in BF16.

The fixed-size state is what makes long schemas cheap: most of the memory a long prompt takes sits in the 8 attention layers.

## Prime and fork

Every prompt puts the schema before the question, and everything up to the question is the same for every question on that database. The runtime takes advantage of this.

```mermaid
flowchart LR
    S[Schema] --> P[Prime once]
    P --> M[Primed state]
    M <--> D[(Disk cache)]
    M --> F1[Question 1]
    M --> F2[Question 2]
    M --> F3[Question N]
```

1. **Prime.** The shared part of the prompt (the system prompt, the dialect and the schema) runs through the model once. What it leaves behind is the primed state: the recurrent state of each DeltaNet layer and the keys and values of each attention layer.
2. **Fork.** Each question starts from the primed state. Only the question's own few tokens are read, then the answer is written.

The primed state is kept on the GPU and reused for as long as questions arrive on that schema. With `--cache-dir`, it is also saved to disk, so a restart or a schema switch can load it back instead of reading the schema again.

## Decoding one request

A single greedy request, in BF16 or 8-bit mode, decodes through one CUDA graph: the whole step, from the 32 layers to the choice of the next token, captured once and replayed for every token. Each request's caches are bound to the graph through small tables of pointers, so the same graph serves any schema, at any length up to 250K tokens, with no new capture.

## Decoding many questions together

When many questions share a schema, they decode as one batch:

- The DeltaNet layers give each question its own copy of the primed state, which is small and fixed in size.
- The attention layers use shared-prefix attention, in the style of the Hydragen method. Attention over the schema is computed for all questions at once, reading the schema's keys and values a single time. Attention over each question's own tokens is computed separately. The two parts are then merged exactly, through their log-sum-exp values, so the result is the same as full attention. When the batch is small and the schema long, the shared part is also split along the schema to keep the whole GPU busy.

Greedy batches of 2 to 128 questions decode through CUDA graphs too, one per batch size, captured the first time that size runs. The batch graphs share one buffer for the DeltaNet states, sized for the largest batch so far.

[Performance](performance.md#shared-prefix-attention) shows where this pays off.

## Reading long prompts

Prompts are read in chunks of 32K tokens. The DeltaNet layers use the chunked kernels from `fla-core`, which installs with the runtime on Linux. The attention layers use PyTorch's fused scaled-dot-product attention. This is how a 250K-token prompt gets its first token in 19.7 s.

## Fused kernels

The hot paths run as fused Triton kernels, in `src/cero1/kernels/`:

| Kernel | What it fuses |
|---|---|
| `fused_ops.py` | RMSNorm with the residual add, gated RMSNorm, SwiGLU, and the DeltaNet convolution step |
| `gdn_decode.py` | One full DeltaNet decode step, updating the state in place |
| `b1_decode_attn.py` | Single-request attention and cache writes, safe to capture in a CUDA graph |
| `shared_prefix_attn.py` | Shared-prefix attention for batches |
| `batched_decode_attn.py` | Batch attention and cache writes, safe to capture in a CUDA graph |
| `lm_head_sampler.py` | The 248K-token output projection together with greedy, top-k and top-p sampling |
| `int8_linear.py` | 8-bit weight matrix products that never expand the weights back to BF16 in memory |

The model also merges its projections where it can, so that, for example, the query, key and value projections run as one matrix product.

Every kernel has a plain PyTorch version that gives the same result. The tests compare the two, and the PyTorch versions are what run on a machine without a GPU. The kernels that run only inside a CUDA graph are tested against the regular decode path instead.

## 8-bit mode

With `--quant int8`, the weights of the linear layers in every block are stored in 8 bits, with one scale per output channel. Products run in BF16 straight from the 8-bit weights: a matrix-vector kernel for one request, and a tiled tensor-core kernel for batches. With an 8K schema primed, the model then holds 5.3 GB of GPU memory instead of 8.8 GB.

## Idle offload

With `cero1 serve --idle-unload-s`, a background thread watches for idle time. When the server has been idle that long, the weights and the primed state move to CPU memory, and the GPU is free for other work. The next request moves them back.

## The server

The server uses only the Python standard library. It accepts connections in parallel and runs requests on the GPU one at a time, or, with `--dynamic-batch`, decodes greedy requests on the same schema that arrive together as one batch. Chat requests are rendered with the model's own `chat_template.jinja`, so a chat prompt is the same text that Hugging Face and vLLM would build.

## Good to know

- **One primed schema at a time.** The server keeps one schema's state on the GPU. Traffic that alternates between databases re-reads each schema on the switch, or loads it from disk with `--cache-dir`.
- **`cero1 prime` needs `--cache-dir`.** Priming saves the state for later runs, so it only helps when there is a cache folder to save it in.

## Where things are

| File | What it holds |
|---|---|
| `src/cero1/cli.py` | The `cero1` command |
| `src/cero1/server.py` | The HTTP server |
| `src/cero1/engine.py` | Prompt building, prime and fork, decoding, idle offload |
| `src/cero1/model.py` | The model's layers and weight loading |
| `src/cero1/config.py` | The model configuration |
| `src/cero1/cache.py` | The decode cache, the primed state and the disk cache |
| `src/cero1/graph_decode.py` | The CUDA graphs for single requests and for batches |
| `src/cero1/batcher.py` | `serve --dynamic-batch`: groups greedy requests on the same schema into batches |
| `src/cero1/chat.py` | Chat templates, tool-call parsing and streaming |
| `src/cero1/parse.py` | Splitting a reply into comment, query or refusal |
| `src/cero1/playground/` | The local web playground: its backend, the sample databases and the page |
| `src/cero1/kernels/` | The fused Triton kernels and their PyTorch versions |
