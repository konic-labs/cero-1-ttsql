"""Numerical parity and runtime tests for standalone Cero-1 (cero-1-ttsql) vs the transformers reference."""

from __future__ import annotations

import json
import threading
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

from cero1.cache import HybridDecodeCache, PrimedSchemaState
from cero1.config import Qwen35Config
from cero1.engine import CeroEngine, GenerationConfig
from cero1.kernels.shared_prefix_attn import shared_prefix_attention
from cero1.model import CeroQwen35Model, StockInt8Linear
from cero1.parse import parse_output
from cero1.server import make_handler


def _make_paired_models(seed: int = 1234) -> tuple[Qwen3_5ForCausalLM, CeroQwen35Model]:
    torch.manual_seed(seed)
    hf_cfg = Qwen3_5TextConfig(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_conv_kernel_dim=4,
        layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"],
        rms_norm_eps=1e-6,
        rope_parameters={"rope_type": "default", "rope_theta": 10_000_000, "partial_rotary_factor": 0.25},
        tie_word_embeddings=True,
    )
    hf_model = Qwen3_5ForCausalLM(hf_cfg).eval()
    cero_cfg = Qwen35Config.from_dict(hf_cfg.to_dict())
    cero_model = CeroQwen35Model.from_hf_state_dict(cero_cfg, hf_model.state_dict(), dtype=torch.float32)
    return hf_model, cero_model


class _SimpleTokenizer:
    def encode(self, text: str) -> list[int]:
        return [10 + (b % 200) for b in text.encode("utf-8")]

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        return "/* test */\nSELECT " + str(len(ids))

    def token_to_id(self, tok: str) -> int:
        return 1


@torch.no_grad()
def test_exact_parity_against_hf_qwen35_prefill_and_decode() -> None:
    hf_model, cero_model = _make_paired_models(seed=7)
    input_ids = torch.randint(5, 250, (1, 24), dtype=torch.long)

    # 1. Full sequence prefill parity vs HF
    hf_out = hf_model.model(input_ids=input_ids, use_cache=False).last_hidden_state
    cache_full = HybridDecodeCache(cero_model.config, 1, 32, torch.device("cpu"), torch.float32)
    cero_out = cero_model.forward_hidden(input_ids, cache_full)
    max_diff_prefill = (hf_out - cero_out).abs().max().item()
    assert max_diff_prefill < 1e-4, f"prefill diff too high: {max_diff_prefill}"

    # 2. Split prefill (16 tok) + token-by-token decode (8 tok) parity vs HF
    cache_inc = HybridDecodeCache(cero_model.config, 1, 32, torch.device("cpu"), torch.float32)
    h_pre = cero_model.forward_hidden(input_ids[:, :16], cache_inc)
    dec_chunks = [h_pre]
    for t in range(16, 24):
        dec_chunks.append(cero_model.forward_hidden(input_ids[:, t : t + 1], cache_inc))
    cero_inc = torch.cat(dec_chunks, dim=1)
    max_diff_inc = (hf_out - cero_inc).abs().max().item()
    assert max_diff_inc < 1e-4, f"incremental decode diff too high: {max_diff_inc}"


@torch.no_grad()
def test_hydragen_shared_prefix_attention_vs_naive_concat() -> None:
    torch.manual_seed(42)
    B, H_q, H_kv, D = 4, 8, 2, 32
    L_s, L_p = 29, 11
    G_q = H_q // H_kv
    scale = D**-0.5

    for Q_len in (1, 4):
        q = torch.randn(B, H_q, Q_len, D)
        ks = torch.randn(1, H_kv, L_s, D)
        vs = torch.randn(1, H_kv, L_s, D)
        kp = torch.randn(B, H_kv, L_p, D)
        vp = torch.randn(B, H_kv, L_p, D)

        # Optional ragged valid mask on private prefix slots (new Q_len tail slots always valid)
        priv_mask = torch.ones(B, L_p, dtype=torch.bool)
        priv_mask[0, :3] = False
        priv_mask[2, :2] = False

        got = shared_prefix_attention(q, ks, vs, kp, vp, scale=scale, causal_priv=True, priv_valid_mask=priv_mask)

        # Reference naive concatenated attention
        k_full = torch.cat([ks.expand(B, -1, -1, -1), kp], dim=2).repeat_interleave(G_q, dim=1)
        v_full = torch.cat([vs.expand(B, -1, -1, -1), vp], dim=2).repeat_interleave(G_q, dim=1)
        scores = torch.matmul(q, k_full.transpose(-2, -1)) * scale
        if Q_len > 1:
            q_pos = torch.arange(L_s + L_p - Q_len, L_s + L_p)[:, None]
            k_pos = torch.arange(L_s + L_p)[None, :]
            scores = scores.masked_fill((k_pos > q_pos)[None, None, :, :], float("-inf"))
        full_valid = torch.cat([torch.ones(B, L_s, dtype=torch.bool), priv_mask], dim=1)
        scores = scores.masked_fill(~full_valid[:, None, None, :], float("-inf"))
        ref = torch.matmul(F.softmax(scores, dim=-1), v_full)

        assert (got - ref).abs().max().item() < 1e-5


@torch.no_grad()
def test_prime_and_fork_disk_cache_and_ragged_batch_exact_parity(tmp_path: Path) -> None:
    hf_model, cero_model = _make_paired_models(seed=99)
    engine = CeroEngine(
        cero_model,
        _SimpleTokenizer(),
        device="cpu",
        dtype=torch.float32,
        model_fingerprint="tiny_fp",
        cache_dir=tmp_path / "schema_cache",
    )

    schema_ids = list(range(20, 40))  # 20-token shared schema
    primed1, hit1, _ = engine.prime_schema_ids(schema_ids, use_disk_cache=True)
    assert hit1 is False

    # Clear in-memory state and verify disk reload hits cleanly
    engine._active_schema_hash = None
    engine._active_primed = None
    primed2, hit2, _ = engine.prime_schema_ids(schema_ids, use_disk_cache=True)
    assert hit2 is True
    assert primed2.prefix_len == len(schema_ids)
    assert torch.equal(primed1.shared_k[3], primed2.shared_k[3])

    # Zero-copy check on HybridDecodeCache fork
    fork_cache = HybridDecodeCache(cero_model.config, 3, 64, torch.device("cpu"), torch.float32, primed=primed2)
    assert fork_cache.shared_k[3].data_ptr() == primed2.shared_k[3].data_ptr()

    # Ragged question suffixes (lengths 7, 11, 5) batched via Hydragen decode vs independent HF greedy decoding
    suffixes = [
        [50, 51, 52, 53, 54, 55, 56],
        [60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70],
        [80, 81, 82, 83, 84],
    ]
    gen_batched, _, _ = engine.generate_from_primed(
        primed2,
        suffixes,
        gen_cfg=GenerationConfig(max_new_tokens=8, temperature=0.0),
        eos_id=-1,
    )

    # Independent HF greedy decode reference per question
    for s_ids, got_ids in zip(suffixes, gen_batched):
        seq = list(schema_ids) + list(s_ids)
        expected: list[int] = []
        for _ in range(8):
            logits = hf_model(input_ids=torch.tensor([seq], dtype=torch.long), use_cache=False).logits[:, -1, :]
            nxt = int(logits.argmax(dim=-1).item())
            expected.append(nxt)
            seq.append(nxt)
        assert got_ids == expected, f"Mismatch on ragged suffix len={len(s_ids)}: {got_ids} != {expected}"


@torch.no_grad()
def test_stock_int8_quantization_and_offload(tmp_path: Path) -> None:
    _, cero_fp32 = _make_paired_models(seed=11)
    _, cero_i8 = _make_paired_models(seed=11)
    cero_i8.quantize_int8_stock()
    assert isinstance(cero_i8.layers[0].mlp.gate_proj, StockInt8Linear)
    assert cero_i8.layers[0].mlp.gate_proj.qweight.dtype == torch.int8

    ids = torch.randint(5, 200, (1, 12))
    h_ref = cero_fp32.forward_hidden(
        ids, HybridDecodeCache(cero_fp32.config, 1, 16, torch.device("cpu"), torch.float32)
    )
    h_q = cero_i8.forward_hidden(ids, HybridDecodeCache(cero_i8.config, 1, 16, torch.device("cpu"), torch.float32))
    cos = F.cosine_similarity(h_ref.flatten(), h_q.flatten(), dim=0).item()
    assert cos > 0.99, f"INT8 cosine similarity too low: {cos}"

    engine = CeroEngine(cero_i8, _SimpleTokenizer(), device="cpu", dtype=torch.float32, cache_dir=tmp_path)
    engine.offload_to_cpu()
    engine.ensure_loaded()
    engine.close()


def test_parse_output_and_http_server(tmp_path: Path) -> None:
    assert parse_output("/* count */\nSELECT COUNT(*) FROM t").kind == "sql"
    assert parse_output("/* missing\nUNANSWERABLE: no column */").kind == "unanswerable"
    assert parse_output("/* nested /* bad */ */\nSELECT 1").kind == "invalid"
    assert parse_output("```sql\nSELECT 1\n```").kind == "invalid"

    _, cero_model = _make_paired_models(seed=5)
    engine = CeroEngine(cero_model, _SimpleTokenizer(), device="cpu", dtype=torch.float32, cache_dir=tmp_path)
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(engine))
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as r:
            assert json.loads(r.read())["status"] == "ok"

        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/sql/batch",
            data=json.dumps(
                {
                    "schema": "CREATE TABLE t (id INT, city TEXT);",
                    "questions": ["Count rows", "List distinct cities in the table"],
                    "max_tokens": 4,
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=10) as r:
            body = json.loads(r.read())
            assert len(body["results"]) == 2
            assert body["results"][0]["kind"] == "sql"
    finally:
        server.shutdown()
        server.server_close()
        engine.close()


def test_splitk_lse_merge_exact_parity() -> None:
    from cero1.kernels.shared_prefix_attn import choose_num_splits, merge_split_lse

    assert choose_num_splits(m_size=16, h_kv=4, l_s=4096, block_m=16) >= 8
    assert choose_num_splits(m_size=16, h_kv=4, l_s=128, block_m=16) == 1

    torch.manual_seed(99)
    H_kv, M, L_s, D = 4, 24, 300, 64
    q = torch.randn(H_kv, M, D)
    k = torch.randn(H_kv, L_s, D)
    v = torch.randn(H_kv, L_s, D)
    scale = D**-0.5

    # Full exact reference
    scores = torch.matmul(q, k.transpose(-2, -1)) * scale
    lse_ref = torch.logsumexp(scores, dim=-1)
    o_ref = torch.matmul(torch.exp(scores - lse_ref.unsqueeze(-1)), v)

    # Split into 4 uneven splits + 1 empty split (-inf LSE)
    splits = [(0, 96), (96, 192), (192, 288), (288, 300), (300, 300)]
    o_parts, lse_parts = [], []
    for s0, s1 in splits:
        if s0 >= s1:
            o_parts.append(torch.zeros(H_kv, M, D))
            lse_parts.append(torch.full((H_kv, M), float("-inf")))
        else:
            sc = torch.matmul(q, k[:, s0:s1, :].transpose(-2, -1)) * scale
            ls = torch.logsumexp(sc, dim=-1)
            op = torch.matmul(torch.exp(sc - ls.unsqueeze(-1)), v[:, s0:s1, :])
            o_parts.append(op)
            lse_parts.append(ls)

    o_got, lse_got = merge_split_lse(torch.stack(o_parts, dim=1), torch.stack(lse_parts, dim=1))
    assert (o_got - o_ref).abs().max().item() < 1e-5
    assert (lse_got - lse_ref).abs().max().item() < 1e-5


@torch.no_grad()
def test_fuse_projections_exact_parity_and_int8() -> None:
    _, cero_unfused = _make_paired_models(seed=21)
    _, cero_fused = _make_paired_models(seed=21)
    cero_fused.fuse_projections()

    ids = torch.randint(5, 250, (2, 12), dtype=torch.long)
    c_u = HybridDecodeCache(cero_unfused.config, 2, 20, torch.device("cpu"), torch.float32)
    c_f = HybridDecodeCache(cero_fused.config, 2, 20, torch.device("cpu"), torch.float32)

    h_u = cero_unfused.forward_hidden(ids[:, :8], c_u)
    h_f = cero_fused.forward_hidden(ids[:, :8], c_f)
    assert (h_u - h_f).abs().max().item() < 1e-5

    for t in range(8, 12):
        du = cero_unfused.forward_hidden(ids[:, t : t + 1], c_u)
        df = cero_fused.forward_hidden(ids[:, t : t + 1], c_f)
        assert (du - df).abs().max().item() < 1e-5

    cero_fused.quantize_int8_stock()
    assert isinstance(cero_fused.layers[0].mlp.gate_up_proj, StockInt8Linear)
    assert isinstance(cero_fused.layers[0].mixer.in_proj_all, StockInt8Linear)
    assert isinstance(cero_fused.layers[3].mixer.qkv_proj, StockInt8Linear)

    c_q = HybridDecodeCache(cero_fused.config, 2, 20, torch.device("cpu"), torch.float32)
    h_q = cero_fused.forward_hidden(ids[:, :8], c_q)
    cos = F.cosine_similarity(h_u.flatten(), h_q.flatten(), dim=0).item()
    assert cos > 0.99


@torch.no_grad()
def test_conv1d_silu_decode_step_exact_parity() -> None:
    from cero1.kernels.fused_ops import conv1d_silu_decode_step

    torch.manual_seed(33)
    B, C, S, K = 3, 64, 7, 4
    x = torch.randn(B, C, S)
    w = torch.randn(C, 1, K)
    init_state = torch.randn(B, C, K - 1)

    # Multi-token reference
    cat = torch.cat([init_state, x], dim=-1)
    ref_out = F.silu(F.conv1d(cat, w, padding=0, groups=C))
    ref_state = cat[:, :, -(K - 1) :]

    # Step-by-step decode
    state = init_state.clone()
    outs = [conv1d_silu_decode_step(x[:, :, t], state, w) for t in range(S)]
    got_out = torch.stack(outs, dim=-1)

    assert (got_out - ref_out).abs().max().item() < 1e-5
    assert (state - ref_state).abs().max().item() < 1e-6


def test_model_fingerprint_invalidates_on_weight_change(tmp_path: Path) -> None:
    from cero1.cache import compute_model_fingerprint

    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    sf = tmp_path / "model.safetensors"
    sf.write_bytes(b"1234")
    fp1 = compute_model_fingerprint(tmp_path)
    sf.write_bytes(b"12345678")
    fp2 = compute_model_fingerprint(tmp_path)
    assert fp1 != fp2


def test_openai_chat_completions_endpoint_and_prefix_split(tmp_path: Path) -> None:
    from cero1.engine import format_chat_messages, split_cacheable_chat_prefix

    msgs = [
        {"role": "system", "content": "You turn questions into SQL."},
        {
            "role": "user",
            "content": "Dialect: sqlite\nSchema:\nCREATE TABLE t(a INT);\n\nComments: on\nQuestion: Count rows.",
        },
    ]
    full = format_chat_messages(msgs, enable_thinking=False)
    pfx, sfx = split_cacheable_chat_prefix(full)
    assert pfx + sfx == full
    assert pfx.endswith("CREATE TABLE t(a INT);\n\n")
    assert sfx.startswith("Comments: on\nQuestion: Count rows.")

    _, cero_model = _make_paired_models(seed=9)
    engine = CeroEngine(cero_model, _SimpleTokenizer(), device="cpu", dtype=torch.float32, cache_dir=tmp_path)
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(engine))
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=5) as r:
            models = json.loads(r.read())
            assert models["object"] == "list" and len(models["data"]) == 1

        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=json.dumps({"model": "cero1", "messages": msgs, "max_tokens": 4, "temperature": 0.0, "n": 2}).encode(
                "utf-8"
            ),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=10) as r:
            body = json.loads(r.read())
            assert body["object"] == "chat.completion"
            assert len(body["choices"]) == 2
            assert body["usage"]["prompt_tokens"] > 0
            assert body["cero1_meta"]["cache_hit"] is False

        # A second question on the same schema must hit the primed cache
        msgs2 = [
            msgs[0],
            {
                "role": "user",
                "content": "Dialect: sqlite\nSchema:\nCREATE TABLE t(a INT);\n\nComments: on\nQuestion: Sum a.",
            },
        ]
        req2 = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=json.dumps({"model": "cero1", "messages": msgs2, "max_tokens": 4, "temperature": 0.0}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req2, timeout=10) as r:
            body2 = json.loads(r.read())
            assert body2["cero1_meta"]["cache_hit"] is True
    finally:
        server.shutdown()
        server.server_close()
        engine.close()


def test_disk_cache_is_opt_in(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    _, cero_model = _make_paired_models(seed=77)
    eng_default = CeroEngine(cero_model, _SimpleTokenizer(), device="cpu", dtype=torch.float32)
    assert eng_default.cache_dir is None
    primed1, hit1, _ = eng_default.prime_schema_ids([10, 11, 12, 13], use_disk_cache=True)
    assert hit1 is False
    # Nothing should be written under $HOME/.cache when cache_dir is not explicitly set.
    assert not (tmp_path / ".cache").exists()
    # In-memory active cache still hits on the same schema.
    _, hit2, _ = eng_default.prime_schema_ids([10, 11, 12, 13], use_disk_cache=True)
    assert hit2 is True
    eng_default.close()

    # Opt-in --cache-dir persists and reloads cleanly across engine instances.
    cdir = tmp_path / "optin_cache"
    eng_opt = CeroEngine(cero_model, _SimpleTokenizer(), device="cpu", dtype=torch.float32, cache_dir=cdir)
    _, hit3, _ = eng_opt.prime_schema_ids([10, 11, 12, 13], use_disk_cache=True)
    assert hit3 is False
    assert list(cdir.glob("*.pt"))
    eng_opt.close()

    eng_opt2 = CeroEngine(cero_model, _SimpleTokenizer(), device="cpu", dtype=torch.float32, cache_dir=cdir)
    _, hit4, _ = eng_opt2.prime_schema_ids([10, 11, 12, 13], use_disk_cache=True)
    assert hit4 is True
    eng_opt2.close()


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA"))],
)
@torch.no_grad()
def test_ragged_batch_ignores_garbage_in_padding(device: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Ragged suffixes leave a masked gap in the private KV cache, and masked probabilities are 0 while 0 * NaN = NaN.
    Fill every private cache slot with NaN, then with zeros: the tokens must be the same (regression for '/*!!!!')."""
    _, cero_model = _make_paired_models(seed=7)
    dtype = torch.float32 if device == "cpu" else torch.bfloat16
    cero_model = cero_model.to(device=device, dtype=dtype)
    suffixes = [[50, 51, 52, 53, 54, 55, 56], [60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70], [80, 81, 82, 83, 84]]
    orig_init = HybridDecodeCache.__init__

    def run(fill: float) -> list[list[int]]:
        def init(self, *args, **kwargs):  # type: ignore[no-untyped-def]
            orig_init(self, *args, **kwargs)
            for t in list(self.priv_k.values()) + list(self.priv_v.values()):
                if isinstance(t, torch.Tensor):
                    t.fill_(fill)

        monkeypatch.setattr(HybridDecodeCache, "__init__", init)
        engine = CeroEngine(
            cero_model, _SimpleTokenizer(), device=device, dtype=dtype, model_fingerprint=f"tiny_{fill}"
        )
        primed, _, _ = engine.prime_schema_ids(list(range(20, 40)))
        got, _, _ = engine.generate_from_primed(
            primed, suffixes, gen_cfg=GenerationConfig(max_new_tokens=8, temperature=0.0), eos_id=-1
        )
        return got

    assert run(float("nan")) == run(0.0)


def test_context_limit_and_evidences_length_enforced() -> None:
    _, cero_model = _make_paired_models(seed=13)
    object.__setattr__(cero_model.config, "max_position_embeddings", 32)
    engine = CeroEngine(cero_model, _SimpleTokenizer(), device="cpu", dtype=torch.float32)
    try:
        with pytest.raises(ValueError, match="exceeds the context window"):
            engine.prime_schema_ids(list(range(40)))
        with pytest.raises(ValueError, match="exceeds the context window"):
            engine.query("CREATE TABLE t (a INT);", "Count rows", gen_cfg=GenerationConfig(max_new_tokens=30))
        with pytest.raises(ValueError, match="evidences length"):
            engine.query_batch("CREATE TABLE t (a INT);", ["q1", "q2"], evidences=["only one"])
    finally:
        engine.close()
