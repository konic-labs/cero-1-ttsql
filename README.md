# Cero-1 Text-to-SQL Runtime (`cero-1-ttsql`)

A lean, standalone PyTorch + Triton inference runtime, CLI, and OpenAI-compatible HTTP server built specifically for **Konic Cero-1** (a 4B hybrid GatedDeltaNet + GQA text-to-SQL model based on Qwen3.5-4B).

No vLLM, SGLang, or compiled C++ wheel required.

## Highlights

- **Shared-schema prime-and-fork + disk cache:** Prefill a large database schema once, persist its hybrid GDN + KV state to disk, and fork concurrent user questions in milliseconds.
- **Hydragen-style shared-schema batched attention:** Reads the shared schema KV cache once from GPU memory across all concurrent questions on the same schema, merging shared prefix and private question suffix with exact online-softmax LSE combining.
- **Fused public Triton kernels:** Fused dense BF16 GDN decode step, fused 248k LM-head GEMV + sampler, and fused zero-centered RMSNorm / residual / SwiGLU, with exact PyTorch fallbacks on CPU.
- **On-demand VRAM & stock INT8 mode:** Automatically offloads weights to CPU RAM when idle (`--idle-unload-s`) and supports clean per-channel INT8 weight-only quantization (`--quant int8`).

## Quickstart

```bash
pip install -e .

# Prime a schema into the local disk cache
cero1 prime --model /path/to/cero-1 --schema schema.sql --dialect sqlite

# Answer a single question
cero1 query --model /path/to/cero-1 --schema schema.sql --question "Top 5 customers by revenue"

# Start the HTTP server (OpenAI /v1/chat/completions + /v1/sql)
cero1 serve --model /path/to/cero-1 --port 8080 --idle-unload-s 300

# Benchmark shared-schema batched throughput
cero1 bench --model /path/to/cero-1 --schema-tokens 4096 --batch-size 16 --gen-tokens 64
```

## License

Apache-2.0.
