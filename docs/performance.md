# Performance

Speed and memory of the runtime, as we measured them. Everything ran on one NVIDIA RTX PRO 6000 Blackwell Server Edition, with `fla-core` installed for the fast prefill.

## One request

`cero1 serve` in BF16:

| Prompt tokens | Time to first token | Decode | GPU memory in use (nvidia-smi, server running) |
|---:|---:|---:|---:|
| 1,145 | 0.08 s | 138.6 tok/s | 9.2 GB |
| 8,156 | 0.31 s | 135.4 tok/s | 10.5 GB |
| 32,123 | 1.22 s | 125.5 tok/s | 14.6 GB |
| 64,138 | 2.81 s | 114.9 tok/s | 15.8 GB |
| 128,106 | 7.10 s | 99.2 tok/s | 18.0 GB |
| 250,128 | 19.72 s | 77.7 tok/s | 21.9 GB |

Once a schema is cached, later questions on it start answering in 0.04 to 0.42 s across these sizes.

## Many questions on one schema

When questions share a schema, the runtime reads the schema once and decodes all the answers together. Speed grows almost in step with the batch: from 164 tokens per second for 4 questions to 1,313 for 32.

Decode tokens per second:

| Questions | BF16, 4K schema | BF16, 8K schema | 8-bit, 4K schema | 8-bit, 8K schema |
|---:|---:|---:|---:|---:|
| 1 | 47 | 47 | 46 | 46 |
| 4 | 163 | 164 | 161 | 161 |
| 8 | 328 | 329 | 324 | 322 |
| 16 | 662 | 655 | 569 | 641 |
| 32 | 1,305 | 1,313 | 1,282 | 1,286 |

The single-question row was measured before single-request decode moved to a CUDA graph, in both modes. In BF16 with greedy decoding, one request now decodes at about 139 tokens per second, as in the table above.

GPU memory in the same runs:

| Mode | Schema | Held | Peak |
|---|---:|---:|---:|
| BF16 | 4K | 8.7 GB | 12.3 GB |
| BF16 | 8K | 8.8 GB | 22.6 GB |
| 8-bit | 4K | 5.1 GB | 9.4 GB |
| 8-bit | 8K | 5.3 GB | 19.1 GB |

Held is what the model and the primed schema keep in use. Peak is the most in use at any point in the run (PyTorch's own count). It is reached while the schema is read, so it is the same for 1 to 32 questions. These peaks were measured before prefill was split into chunks; the current runtime peaks lower.

## Shared-prefix attention

In a batch, every question attends to the same schema. The runtime's shared-prefix attention reads the schema's keys and values once for the whole batch, instead of once per question, then merges in each question's own part. It pays off as batches and schemas grow: 1.21x faster than standard attention for 32 questions on an 8K schema, 1.22x for 16 questions on a 16K schema, and 2.40x for 32 questions on a 16K schema.

<details>
<summary><strong>Every size we measured</strong></summary>

Time for one attention call, in microseconds. Standard attention gives each question its own full copy of the schema.

| Schema | Questions | Shared-prefix | Standard | Speed-up |
|---:|---:|---:|---:|---:|
| 4K | 1 | 605 | 29 | 0.05x |
| 4K | 4 | 606 | 29 | 0.05x |
| 4K | 8 | 610 | 48 | 0.08x |
| 4K | 16 | 604 | 189 | 0.31x |
| 4K | 32 | 592 | 369 | 0.62x |
| 8K | 1 | 581 | 33 | 0.06x |
| 8K | 4 | 603 | 50 | 0.08x |
| 8K | 8 | 595 | 191 | 0.32x |
| 8K | 16 | 590 | 371 | 0.63x |
| 8K | 32 | 596 | 722 | 1.21x |
| 16K | 1 | 567 | 42 | 0.07x |
| 16K | 4 | 608 | 192 | 0.32x |
| 16K | 8 | 594 | 368 | 0.62x |
| 16K | 16 | 592 | 722 | 1.22x |
| 16K | 32 | 594 | 1,426 | 2.40x |

The shared-prefix time stays flat as the batch grows, while standard attention grows with every question.

</details>

## Disk cache and idle offload

For an 8K schema:

| | BF16 | 8-bit |
|---|---:|---:|
| Read the schema and save its state to disk | 1,170 ms | 1,072 ms |
| Load the state back from disk | 208 ms | 106 ms |
| Move the weights to CPU memory | 4.6 s | 1.7 s |
| GPU memory left while offloaded (PyTorch allocated) | 0.7 GB | 0.7 GB |
| Move the weights back to the GPU | 1.2 s | 0.6 s |

The disk cache is on with `--cache-dir`, and idle offload with `cero1 serve --idle-unload-s`. See the [CLI guide](cli.md).

## Same accuracy as vLLM

Speed does not cost accuracy. On the 887-question held-out test, with greedy decoding:

| Engine | Execution accuracy |
|---|---:|
| `cero1 serve` | 74.52 |
| vLLM | 74.52 |
| `cero1 serve`, fresh install of this release, model fetched by its Hugging Face id | 74.97 |

Greedy output can shift slightly between runs, so read differences of about half a point as noise.

## Measure it yourself

```bash
cero1 bench --model konic-labs/cero-1-ttsql --schema-tokens 8192 --batch-size 32
cero1 bench --model konic-labs/cero-1-ttsql --schema-tokens 8192 --batch-size 32 --quant int8
cero1 bench --model konic-labs/cero-1-ttsql --schema-tokens 8192 --disk-cache --offload
```

`bench` prints decode speed, timings and GPU memory as JSON. The [CLI guide](cli.md#cero1-bench) lists its options.
