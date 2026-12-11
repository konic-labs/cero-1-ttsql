"""The `cero1` command for the Cero-1 text-to-SQL runtime: `ask` (alias `query`), `prime`, `serve` and `bench`."""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Sequence

import torch

from cero1.engine import CeroEngine, GenerationConfig
from cero1.server import serve_http


def _resolve_model(spec: str) -> str:
    """A local model directory, or a Hugging Face repo id (for example konic-labs/cero-1-ttsql), downloaded once into the HF cache."""
    local = Path(spec).expanduser()
    if local.is_dir():
        return str(local)
    if spec.startswith((".", "/", "~")) or not re.fullmatch(r"[\w.-]+/[\w.-]+", spec):
        raise SystemExit(f"--model {spec!r}: no such local directory")
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import RepositoryNotFoundError

    try:
        return snapshot_download(spec, allow_patterns=["*.json", "*.jinja", "*.safetensors", "LICENSE", "README.md"])
    except RepositoryNotFoundError:
        raise SystemExit(
            f"--model {spec!r}: not a local directory, and no Hugging Face repo by that id is visible to you "
            "(for a private repo, log in with `hf auth login` or set HF_TOKEN)"
        ) from None


def _read_schema(schema_arg: str) -> str:
    p = Path(schema_arg)
    try:
        is_file = p.is_file()
    except OSError:  # too long to be a path, so it is the schema text itself
        is_file = False
    return p.read_text(encoding="utf-8") if is_file else schema_arg


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="cero1", description="Cero-1-ttSQL, Konic's text-to-SQL model: ask, prime, serve and bench")
    sub = parser.add_subparsers(dest="cmd", required=True)

    def _add_common(sp: argparse.ArgumentParser) -> None:
        sp.add_argument(
            "--model",
            required=True,
            help="Local model directory, or a Hugging Face repo id such as konic-labs/cero-1-ttsql",
        )
        sp.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
        sp.add_argument("--quant", default="none", choices=["none", "int8"])
        sp.add_argument(
            "--cache-dir",
            default=None,
            help="Optional directory for persistent disk schema cache (disabled unless set)",
        )

    p_prime = sub.add_parser("prime", help="Read a schema once and save its state in --cache-dir")
    _add_common(p_prime)
    p_prime.add_argument("--schema", required=True, help="Path to SQL DDL file or inline schema text")
    p_prime.add_argument("--dialect", default="sqlite", choices=["sqlite", "postgresql", "spark"])

    p_query = sub.add_parser("ask", aliases=["query"], help="Generate SQL for one question against a schema")
    _add_common(p_query)
    p_query.add_argument("--schema", required=True)
    p_query.add_argument("--question", required=True)
    p_query.add_argument("--evidence", default="")
    p_query.add_argument("--dialect", default="sqlite", choices=["sqlite", "postgresql", "spark"])
    p_query.add_argument("--max-tokens", type=int, default=512)
    p_query.add_argument("--temperature", type=float, default=0.0)
    p_query.add_argument("--no-comments", action="store_true")
    p_query.add_argument("--json", dest="as_json", action="store_true")

    p_serve = sub.add_parser("serve", help="Run the HTTP server: SQL endpoints and an OpenAI-compatible API, with schema caching")
    _add_common(p_serve)
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8080)
    p_serve.add_argument("--idle-unload-s", type=float, default=0.0)
    p_serve.add_argument(
        "--served-model-name", default=None, help="Model id shown by /v1/models (default: weights fingerprint)"
    )
    p_serve.add_argument(
        "--request-log",
        default=None,
        help="Append one JSON line per chat request (prompt tail, raw output, tool calls)",
    )
    p_serve.add_argument(
        "--dynamic-batch",
        action="store_true",
        default=False,
        help="Batch concurrent greedy requests sharing a schema on the GPU worker (default: off)",
    )

    p_bench = sub.add_parser("bench", help="Benchmark shared-schema prime-and-fork batched decode throughput")
    _add_common(p_bench)
    p_bench.add_argument("--schema-tokens", type=int, default=4096)
    p_bench.add_argument("--question-tokens", type=int, default=32)
    p_bench.add_argument("--batch-size", type=int, default=16)
    p_bench.add_argument("--gen-tokens", type=int, default=64)
    p_bench.add_argument("--disk-cache", action="store_true", help="Benchmark cold disk save vs warm disk cache load")
    p_bench.add_argument("--offload", action="store_true", help="Benchmark idle GPU->CPU offload and reload latency")

    args = parser.parse_args(argv)
    engine = CeroEngine.from_pretrained(
        _resolve_model(args.model),
        device=args.device,
        quant=args.quant,
        cache_dir=args.cache_dir,
        idle_unload_s=getattr(args, "idle_unload_s", 0.0),
    )

    try:
        if args.cmd == "prime":
            state, hit, ms = engine.prime_schema(_read_schema(args.schema), dialect=args.dialect)
            print(
                json.dumps(
                    {
                        "schema_hash": state.schema_hash,
                        "prefix_tokens": state.prefix_len,
                        "cache_hit": hit,
                        "prime_ms": round(ms, 2),
                    },
                    indent=2,
                )
            )
        elif args.cmd in ("ask", "query"):
            res = engine.query(
                _read_schema(args.schema),
                args.question,
                dialect=args.dialect,
                evidence=args.evidence,
                gen_cfg=GenerationConfig(
                    max_new_tokens=args.max_tokens,
                    temperature=args.temperature,
                    comments=not args.no_comments,
                ),
            )
            if args.as_json:
                print(
                    json.dumps(
                        {
                            "kind": res.parsed.kind,
                            "sql": res.parsed.sql,
                            "comment": res.parsed.comment,
                            "reason": res.parsed.reason,
                            "prompt_tokens": res.prompt_tokens,
                            "generated_tokens": res.generated_tokens,
                            "prefill_ms": res.prefill_ms,
                            "decode_ms": res.decode_ms,
                            "cache_hit": res.cache_hit,
                        },
                        indent=2,
                        ensure_ascii=False,
                    )
                )
            else:
                print(res.raw_text)
        elif args.cmd == "serve":
            engine.warmup_b1_decode_graph()
            serve_http(
                engine,
                host=args.host,
                port=args.port,
                served_model_name=args.served_model_name,
                request_log=args.request_log,
                dynamic_batch=args.dynamic_batch,
            )
        elif args.cmd == "bench":
            prefix_ids = [100 + (i % 500) for i in range(args.schema_tokens)]
            suffix_batch = [
                [600 + ((b * 37 + i) % 500) for i in range(args.question_tokens)] for b in range(args.batch_size)
            ]
            primed, _, prime_ms = engine.prime_schema_ids(prefix_ids, use_disk_cache=False)
            # Warm up with one short run
            engine.generate_from_primed(primed, suffix_batch[:1], gen_cfg=GenerationConfig(max_new_tokens=4), eos_id=-1)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            gen_ids, suf_ms, dec_ms = engine.generate_from_primed(
                primed,
                suffix_batch,
                gen_cfg=GenerationConfig(max_new_tokens=args.gen_tokens, temperature=0.0),
                eos_id=-1,
            )
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            total_gen = sum(len(g) for g in gen_ids)
            total_s = time.perf_counter() - t0
            report = {
                "quant": args.quant,
                "schema_tokens": args.schema_tokens,
                "batch_size": args.batch_size,
                "gen_tokens_per_req": args.gen_tokens,
                "prime_ms": round(prime_ms, 2),
                "suffix_prefill_ms": round(suf_ms, 2),
                "decode_ms": round(dec_ms, 2),
                "decode_tok_s": round(total_gen / max(dec_ms / 1000.0, 1e-6), 1),
                "end_to_end_tok_s": round(total_gen / max(total_s, 1e-6), 1),
            }
            if torch.cuda.is_available():
                report["gpu_mem_alloc_mb"] = round(torch.cuda.memory_allocated() / 1e6, 1)
                report["gpu_mem_peak_mb"] = round(torch.cuda.max_memory_allocated() / 1e6, 1)
            if args.disk_cache:
                import tempfile

                with tempfile.TemporaryDirectory() as td:
                    engine.cache_dir = Path(td)
                    engine._active_schema_hash = None
                    engine._active_primed = None
                    _, hit1, cold_ms = engine.prime_schema_ids(prefix_ids, use_disk_cache=True)
                    engine._active_schema_hash = None
                    engine._active_primed = None
                    _, hit2, warm_ms = engine.prime_schema_ids(prefix_ids, use_disk_cache=True)
                    report["disk_cache_cold_ms"] = round(cold_ms, 2)
                    report["disk_cache_warm_ms"] = round(warm_ms, 2)
                    report["disk_cache_warm_hit"] = bool(hit2)
            if args.offload and torch.cuda.is_available():
                t_off = time.perf_counter()
                engine.offload_to_cpu()
                torch.cuda.synchronize()
                off_ms = (time.perf_counter() - t_off) * 1000.0
                mem_off_mb = round(torch.cuda.memory_allocated() / 1e6, 1)
                t_rel = time.perf_counter()
                engine.ensure_loaded()
                torch.cuda.synchronize()
                rel_ms = (time.perf_counter() - t_rel) * 1000.0
                report["offload_ms"] = round(off_ms, 2)
                report["offload_gpu_mem_mb"] = mem_off_mb
                report["reload_ms"] = round(rel_ms, 2)
            print(json.dumps(report, indent=2))
    finally:
        engine.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
