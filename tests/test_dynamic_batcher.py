"""Unit tests for opt-in DynamicBatcher (concurrent same-schema batching & streaming)."""

from __future__ import annotations

import threading

import torch

from cero1.batcher import DynamicBatcher
from cero1.config import Qwen35Config
from cero1.engine import CeroEngine, GenerationConfig
from cero1.model import CeroQwen35Model


class _SimpleTok:
    def encode(self, s: str) -> list[int]:
        return [1 + (ord(c) % 240) for c in s]

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        return " ".join(map(str, ids))


def _make_engine(device: str = "cpu") -> CeroEngine:
    torch.manual_seed(91)
    cfg = Qwen35Config(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        partial_rotary_factor=0.25,
        linear_conv_kernel_dim=4,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        layer_types=["linear_attention", "full_attention"],
        eos_token_id=255,
    )
    dtype = torch.float32 if device == "cpu" else torch.bfloat16
    model = CeroQwen35Model(cfg).to(device=device, dtype=dtype).eval()
    model.fuse_projections()
    return CeroEngine(model, _SimpleTok(), device=device, dtype=dtype, use_cuda_graph=(device == "cuda"))


def test_dynamic_batcher_concurrent_sql_and_heterogeneous_chat_streaming() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    eng = _make_engine(device)
    batcher = DynamicBatcher(eng, max_batch_size=8, coalesce_ms=10.0)
    try:
        schema = "CREATE TABLE orders (id INT, total REAL);"
        questions = ["count orders", "sum total", "max total", "min total"]
        seq_ref = [
            eng.query(schema, q, gen_cfg=GenerationConfig(max_new_tokens=8, temperature=0.0)).raw_text
            for q in questions
        ]

        # Fire all 4 concurrently through DynamicBatcher
        futs = [
            batcher.submit_query(schema, q, gen_cfg=GenerationConfig(max_new_tokens=8, temperature=0.0))
            for q in questions
        ]
        conc_res = [f.result(timeout=30) for f in futs]
        assert len(conc_res) == 4
        for r in conc_res:
            assert r.generated_tokens <= 8
        if device == "cpu":
            assert [r.raw_text for r in conc_res] == seq_ref

        # Concurrent streaming chats with heterogeneous max_tokens (4 vs 10) + mixed schema
        limits = [4, 10, 6, 8]
        streamed: list[list[int]] = [[] for _ in limits]

        def _make_cb(idx: int):
            def _cb(_b: int, tid: int) -> bool:
                streamed[idx].append(tid)
                return True

            return _cb

        chat_futs = []
        for idx, lim in enumerate(limits):
            s = schema if idx < 3 else "CREATE TABLE other (x INT);"
            msgs = [
                {"role": "system", "content": s},
                {"role": "user", "content": f"question number {idx}?"},
            ]
            chat_futs.append(
                batcher.submit_chat(
                    msgs,
                    gen_cfg=GenerationConfig(max_new_tokens=lim, temperature=0.0),
                    on_token=_make_cb(idx),
                )
            )
        chat_res = [f.result(timeout=30) for f in chat_futs]
        for idx, (resp, lim) in enumerate(zip(chat_res, limits)):
            assert resp["usage"]["completion_tokens"] <= lim
            assert len(streamed[idx]) == resp["usage"]["completion_tokens"]
    finally:
        batcher.shutdown(wait=True)
        eng.close()
