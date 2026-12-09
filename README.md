# Cero-1 Text-to-SQL Runtime (`cero-1-ttsql`)

A lean, standalone PyTorch + Triton inference runtime, CLI, and OpenAI-compatible HTTP server built specifically for **Konic Cero-1** (a 4B hybrid GatedDeltaNet + GQA text-to-SQL model based on Qwen3.5-4B).

No vLLM, SGLang, or compiled C++ wheel required.

## Highlights

- **Shared-schema prime-and-fork + disk cache:** Prefill a large database schema once, persist its hybrid GDN + KV state to disk, and fork concurrent user questions in milliseconds.
- **Hydragen-style shared-schema batched attention (with Split-K):** Reads the shared schema KV cache once from GPU memory across all concurrent questions on the same schema, merging shared prefix and private question suffix with exact online-softmax LSE combining.
- **Fused public Triton kernels:** Fused dense BF16 GDN decode step, fused W8A16 per-channel weight-only linear, fused 248k LM-head GEMV + sampler, fused causal conv1d + SiLU decode step, and fused zero-centered / gated RMSNorm + residual + SwiGLU, with exact PyTorch fallbacks on CPU.
- **On-demand GPU memory & stock INT8 mode:** Automatically offloads weights to CPU RAM when idle (`--idle-unload-s`) and supports per-channel INT8 weight-only quantization (`--quant int8`).
- **OpenAI-compatible HTTP server:** Serves `/v1/chat/completions`, `/v1/models`, `/v1/sql`, `/v1/sql/batch`, `/v1/prime`, and `/health` with automatic shared-schema prefix caching.

## Quickstart

```bash
pip install -e .

# Prime a schema into the local disk cache
cero1 prime --model /path/to/cero-1 --schema schema.sql --dialect sqlite

# Answer a single question (`ask` and `query` are aliases)
cero1 ask --model /path/to/cero-1 --schema schema.sql --question "Top 5 customers by revenue"

# Start the HTTP server (OpenAI /v1/chat/completions + /v1/sql)
cero1 serve --model /path/to/cero-1 --port 8080 --idle-unload-s 300

# Benchmark shared-schema batched throughput (BF16 or fused W8A16 INT8)
cero1 bench --model /path/to/cero-1 --schema-tokens 8192 --batch-size 32 --gen-tokens 64 --quant none --disk-cache --offload
```

## Verified Benchmarks (NVIDIA RTX PRO 6000 Blackwell 96 GB)

All 18 CPU + CUDA Triton kernel and runtime parity tests pass (`pytest tests/ -v`), and real 4B weight parity against HuggingFace `Qwen3_5ForCausalLM` achieves **0.999942** logit cosine similarity (`max_abs_diff = 0.0938`) and **32/32 exact greedy token match**.

### Shared-Schema Batched Decode (`L_schema = 8,192`, `64` generated tokens per request)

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
