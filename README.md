# Cero-1 Text-to-SQL Runtime (`cero-1-ttsql`)

A lean, standalone PyTorch + Triton inference runtime, CLI, and OpenAI-compatible HTTP server built specifically for **Konic Cero-1** (a 4B hybrid GatedDeltaNet + GQA text-to-SQL model based on Qwen3.5-4B).

No vLLM, SGLang, or compiled C++ wheel required.

## Highlights

- **Shared-schema prime-and-fork + optional disk cache:** Prefill a large database schema once, keep its hybrid GDN + KV state, and answer later questions on it in milliseconds. Persisting states to disk is opt-in with `--cache-dir` (a 250k-token schema state is about 8 GB).
- **Hydragen-style shared-schema batched attention (with Split-K):** Reads the shared schema KV cache once from GPU memory across all concurrent questions on the same schema, merging shared prefix and private question suffix with exact online-softmax LSE combining.
- **Fused public Triton kernels:** Fused dense BF16 GDN decode step, fused W8A16 per-channel weight-only linear, fused 248k LM-head GEMV + sampler, fused causal conv1d + SiLU decode step, and fused zero-centered / gated RMSNorm + residual + SwiGLU, with exact PyTorch fallbacks on CPU.
- **On-demand GPU memory & stock INT8 mode:** Automatically offloads weights to CPU RAM when idle (`--idle-unload-s`) and supports per-channel INT8 weight-only quantization (`--quant int8`).
- **Long context:** The model's native 262,144-token window. Prompts are prefilled with BF16 flash attention in 32k-token chunks, and single-request decode runs from one captured CUDA graph.
- **OpenAI-compatible HTTP server:** Serves `/v1/chat/completions`, `/v1/models`, `/v1/sql`, `/v1/sql/batch`, `/v1/prime`, and `/health` with automatic shared-schema prefix caching. Chat completions support SSE streaming and tool calling: prompts are rendered with the model's own `chat_template.jinja`, and tool calls are parsed into OpenAI `tool_calls`. `--served-model-name` sets the model id and `--request-log` writes one JSON line per request.

## Quickstart

The weights are on Hugging Face as [`konic-labs/cero-1-ttsql`](https://huggingface.co/konic-labs/cero-1-ttsql). `--model` takes that repo id (downloaded once into the Hugging Face cache) or a local directory.

```bash
git clone https://github.com/konic-labs/cero-1-ttsql && cd cero-1-ttsql
pip install -e .

# Start the HTTP server (OpenAI /v1/chat/completions + /v1/sql)
cero1 serve --model konic-labs/cero-1-ttsql --port 8080 --served-model-name cero-1-ttsql-4b --idle-unload-s 300

# Answer a single question (`ask` and `query` are aliases)
cero1 ask --model konic-labs/cero-1-ttsql --schema schema.sql --question "Top 5 customers by revenue"

# Prime a schema into a disk cache (the disk cache is used only when --cache-dir is set)
cero1 prime --model konic-labs/cero-1-ttsql --cache-dir ~/.cache/cero1 --schema schema.sql --dialect sqlite

# Benchmark shared-schema batched throughput (BF16 or fused W8A16 INT8)
cero1 bench --model konic-labs/cero-1-ttsql --schema-tokens 8192 --batch-size 32 --gen-tokens 64 --quant none --disk-cache --offload
```

The server decodes greedily and with thinking off unless a request says otherwise; the model was trained that way and sampling lowers accuracy.

## Verified Benchmarks (NVIDIA RTX PRO 6000 Blackwell 96 GB)

All 27 CPU + CUDA kernel, runtime and server tests pass (`pytest tests/ -v`). Real 4B weight parity against HuggingFace `Qwen3_5ForCausalLM` achieves **0.999942** logit cosine similarity (`max_abs_diff = 0.0938`) and **32/32 exact greedy token match**. Greedy answers from the server match vLLM token for token on 12/12 held-out evaluation prompts and on 5/5 long prompts of 18k to 57k tokens.

### Single Request Through the HTTP Server (BF16, greedy, streamed)

| Prompt tokens | First token, new schema | First token, cached schema | Decode |
| ---: | ---: | ---: | ---: |
| 1,145 | 0.08 s | 0.04 s | 138.6 tok/s |
| 8,156 | 0.31 s | 0.04 s | 135.4 tok/s |
| 32,123 | 1.22 s | 0.07 s | 125.5 tok/s |
| 64,138 | 2.81 s | 0.11 s | 114.9 tok/s |
| 128,106 | 7.10 s | 0.20 s | 99.2 tok/s |
| 250,128 | 19.72 s | 0.42 s | 77.7 tok/s |

Peak GPU memory stays under 27 GB at 250k tokens. `/v1/sql/batch` on one 8,192-token schema reaches 182 tok/s at `B=8` and 640 tok/s at `B=32`.

### Shared-Schema Batched Decode (`L_schema = 8,192`, `64` generated tokens per request)

Measured with `cero1 bench` before the CUDA-graph single-request decode: `B=1` is now about 135 tok/s (table above). The batched path (`B >= 2`) is unchanged.

| Mode | GPU Memory | Schema Prime (8k) | Suffix Prefill (`B=32`) | `B=1` Decode | `B=8` Decode | `B=16` Decode | `B=32` Decode | `B=32` End-to-End |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **BF16 (`--quant none`)** | 8.84 GB | 224.6 ms (36.5k tok/s) | 41.0 ms | 47.0 tok/s | 329.1 tok/s | 654.9 tok/s | **1,312.8 tok/s** | **1,278.6 tok/s** |
| **W8A16 INT8 (`--quant int8`)** | **5.28 GB** (-40%) | 244.0 ms (33.6k tok/s) | 40.5 ms | 45.7 tok/s | 321.9 tok/s | 641.3 tok/s | **1,285.5 tok/s** | **1,253.0 tok/s** |

### Hydragen Shared-Schema Attention vs Materialized SDPA (`H_q=16, H_kv=4, D=256`)

| Shared Schema (`L_s`) | Batch (`B`) | Hydragen Split-K | Materialized SDPA | Speedup | Shared KV Storage |
| ---: | ---: | ---: | ---: | ---: | :--- |
| 8,192 | 32 | 596 us | 722 us | **1.21x** | 1x (zero-copy) vs 32x |
| 16,384 | 16 | 592 us | 722 us | **1.22x** | 1x (zero-copy) vs 16x |
| 16,384 | 32 | 594 us | 1,426 us | **2.40x** | 1x (zero-copy) vs 32x |

### Disk Schema Cache & Idle GPU Offload (`L_schema = 8,192`)

| Mode | Cold Disk Prime + Save | Warm Disk Cache Load | Offload to CPU RAM | GPU Memory When Offloaded | Reload to GPU |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **BF16** | 1,169.5 ms | **207.9 ms** (5.6x) | 4,617.5 ms | 711.5 MB | 1,172.5 ms |
| **W8A16 INT8** | 1,071.6 ms | **106.5 ms** (10.1x) | 1,725.5 ms | 711.5 MB | **644.2 ms** |

## License

Apache-2.0.
