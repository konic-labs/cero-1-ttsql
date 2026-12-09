"""CUDA Triton kernel numerical parity tests for Cero-1 (skipped cleanly on CPU-only runs)."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

from cero1.kernels.fused_ops import (
    fused_residual_rmsnorm,
    fused_swiglu,
    rmsnorm_zero_centered,
)
from cero1.kernels.gdn_decode import gdn_decode_step
from cero1.kernels.lm_head_sampler import fused_lm_head_sample
from cero1.kernels.shared_prefix_attn import shared_prefix_attention

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Triton kernel tests")


def test_triton_fused_ops_parity_cuda() -> None:
    torch.manual_seed(0)
    device = torch.device("cuda")
    x = torch.randn(16, 2560, device=device, dtype=torch.bfloat16)
    r = torch.randn(16, 2560, device=device, dtype=torch.bfloat16)
    w = torch.randn(2560, device=device, dtype=torch.bfloat16) * 0.1

    y_tri = rmsnorm_zero_centered(x, w, 1e-6)
    xf = x.float()
    y_ref = (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-6) * (1.0 + w.float())).bfloat16()
    assert (y_tri - y_ref).abs().max().item() < 2e-2

    h_tri, yn_tri = fused_residual_rmsnorm(x, r, w, 1e-6)
    h_ref = (x.float() + r.float()).bfloat16()
    yn_ref = (
        h_ref.float() * torch.rsqrt(h_ref.float().pow(2).mean(-1, keepdim=True) + 1e-6) * (1.0 + w.float())
    ).bfloat16()
    assert (h_tri - h_ref).abs().max().item() < 2e-2
    assert (yn_tri - yn_ref).abs().max().item() < 2e-2

    g = torch.randn(16, 9216, device=device, dtype=torch.bfloat16)
    u = torch.randn(16, 9216, device=device, dtype=torch.bfloat16)
    s_tri = fused_swiglu(g, u)
    s_ref = (F.silu(g.float()) * u.float()).bfloat16()
    assert (s_tri - s_ref).abs().max().item() < 2e-2


def test_triton_gdn_decode_step_exact_qwen35_shapes_cuda() -> None:
    torch.manual_seed(1)
    device = torch.device("cuda")
    B, H_k, H_v, D_k, D_v = 8, 16, 32, 128, 128
    q = torch.randn(B, 1, H_k, D_k, device=device, dtype=torch.bfloat16)
    k = torch.randn(B, 1, H_k, D_k, device=device, dtype=torch.bfloat16)
    v = torch.randn(B, 1, H_v, D_v, device=device, dtype=torch.bfloat16)
    g = -torch.rand(B, 1, H_v, device=device, dtype=torch.float32) * 0.5
    beta = torch.sigmoid(torch.randn(B, 1, H_v, device=device, dtype=torch.float32))

    s_tri = torch.randn(B, H_v, D_k, D_v, device=device, dtype=torch.float32) * 0.1
    s_ref = s_tri.clone()

    y_tri = gdn_decode_step(q, k, v, g, beta, s_tri)

    # Exact PyTorch FP32 reference
    qf = q[:, 0].float()
    qf = qf * torch.rsqrt((qf * qf).sum(-1, keepdim=True) + 1e-6) * (D_k**-0.5)
    kf = k[:, 0].float()
    kf = kf * torch.rsqrt((kf * kf).sum(-1, keepdim=True) + 1e-6)
    qf = qf.repeat_interleave(H_v // H_k, dim=1)
    kf = kf.repeat_interleave(H_v // H_k, dim=1)
    vf = v[:, 0].float()
    s_ref = s_ref * g[:, 0].exp()[:, :, None, None]
    kv_mem = (s_ref * kf.unsqueeze(-1)).sum(dim=-2)
    delta = (vf - kv_mem) * beta[:, 0].unsqueeze(-1)
    s_ref = s_ref + kf.unsqueeze(-1) * delta.unsqueeze(-2)
    y_ref = (s_ref * qf.unsqueeze(-1)).sum(dim=-2).unsqueeze(1).bfloat16()

    assert (s_tri - s_ref).abs().max().item() < 1e-4
    assert (y_tri - y_ref).abs().max().item() < 2e-2


def test_triton_hydragen_shared_prefix_attention_qwen35_shapes_cuda() -> None:
    torch.manual_seed(2)
    device = torch.device("cuda")
    B, H_q, H_kv, D, L_s, L_p = 16, 16, 4, 256, 1024, 32
    G_q = H_q // H_kv
    scale = 1.0 / math.sqrt(D)

    q = torch.randn(B, H_q, 1, D, device=device, dtype=torch.bfloat16)
    ks = torch.randn(1, H_kv, L_s, D, device=device, dtype=torch.bfloat16)
    vs = torch.randn(1, H_kv, L_s, D, device=device, dtype=torch.bfloat16)
    kp = torch.randn(B, H_kv, L_p, D, device=device, dtype=torch.bfloat16)
    vp = torch.randn(B, H_kv, L_p, D, device=device, dtype=torch.bfloat16)

    o_tri = shared_prefix_attention(q, ks, vs, kp, vp, scale=scale)

    k_full = torch.cat([ks.expand(B, -1, -1, -1), kp], dim=2).repeat_interleave(G_q, dim=1).float()
    v_full = torch.cat([vs.expand(B, -1, -1, -1), vp], dim=2).repeat_interleave(G_q, dim=1).float()
    scores = torch.matmul(q.float(), k_full.transpose(-2, -1)) * scale
    o_ref = torch.matmul(F.softmax(scores, dim=-1), v_full).bfloat16()

    assert (o_tri - o_ref).abs().max().item() < 2e-2


def test_triton_lm_head_248k_greedy_parity_cuda() -> None:
    torch.manual_seed(3)
    device = torch.device("cuda")
    B, D, V = 4, 2560, 248320
    h = torch.randn(B, D, device=device, dtype=torch.bfloat16)
    w = torch.randn(V, D, device=device, dtype=torch.bfloat16) * 0.02

    got = fused_lm_head_sample(h, w, temperature=0.0)
    ref = F.linear(h.float(), w.float()).argmax(dim=-1)
    assert torch.equal(got, ref)


def test_triton_hydragen_splitk_small_batch_long_schema_cuda() -> None:
    torch.manual_seed(7)
    device = torch.device("cuda")
    B, H_q, H_kv, D, L_s, L_p = 4, 16, 4, 256, 4096, 24
    G_q = H_q // H_kv
    scale = 1.0 / math.sqrt(D)

    q = torch.randn(B, H_q, 1, D, device=device, dtype=torch.bfloat16)
    ks = torch.randn(1, H_kv, L_s, D, device=device, dtype=torch.bfloat16)
    vs = torch.randn(1, H_kv, L_s, D, device=device, dtype=torch.bfloat16)
    kp = torch.randn(B, H_kv, L_p, D, device=device, dtype=torch.bfloat16)
    vp = torch.randn(B, H_kv, L_p, D, device=device, dtype=torch.bfloat16)

    o_splitk = shared_prefix_attention(q, ks, vs, kp, vp, scale=scale)
    o_single = shared_prefix_attention(q, ks, vs, kp, vp, scale=scale, num_splits=1)

    # Naive full-concat reference
    k_full = torch.cat([ks.expand(B, -1, -1, -1), kp], dim=2).repeat_interleave(G_q, dim=1).float()
    v_full = torch.cat([vs.expand(B, -1, -1, -1), vp], dim=2).repeat_interleave(G_q, dim=1).float()
    scores = torch.matmul(q.float(), k_full.transpose(-2, -1)) * scale
    o_ref = torch.matmul(torch.softmax(scores, dim=-1), v_full).to(torch.bfloat16)

    assert (o_splitk.float() - o_ref.float()).abs().max().item() < 2e-2
    assert (o_splitk.float() - o_single.float()).abs().max().item() < 2e-2


def test_triton_w8a16_int8_linear_cuda() -> None:
    from cero1.kernels.int8_linear import int8_weight_only_linear
    from cero1.model import StockInt8Linear

    torch.manual_seed(17)
    device = torch.device("cuda")
    for M, K, N in ((1, 2560, 9216), (4, 2560, 10240), (64, 9216, 2560)):
        lin = torch.nn.Linear(K, N, bias=False).to(dtype=torch.bfloat16)
        qmod = StockInt8Linear.from_linear(lin).to(device)
        x = torch.randn(M, K, device=device, dtype=torch.bfloat16)
        got = int8_weight_only_linear(x, qmod.qweight, qmod.scale)
        w_ref = qmod.qweight.float() * qmod.scale.float()
        ref = F.linear(x.float(), w_ref).to(torch.bfloat16)
        rel = (got.float() - ref.float()).norm() / ref.float().norm().clamp_min(1e-6)
        assert rel.item() < 1e-2, f"W8A16 mismatch for M={M},K={K},N={N}: rel={rel.item()}"


def test_triton_rmsnorm_gated_and_conv1d_silu_decode_cuda() -> None:
    from cero1.kernels.fused_ops import conv1d_silu_decode_step, rmsnorm_gated

    torch.manual_seed(19)
    device = torch.device("cuda")
    x = torch.randn(16 * 32, 128, device=device, dtype=torch.bfloat16)
    g = torch.randn(16 * 32, 128, device=device, dtype=torch.bfloat16)
    w = torch.randn(128, device=device, dtype=torch.bfloat16)
    got = rmsnorm_gated(x, g, w, 1e-6)
    xf = x.float()
    ref = ((w.float() * (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-6))) * F.silu(g.float())).bfloat16()
    assert (got.float() - ref.float()).abs().max().item() < 3e-2

    B, C, K = 8, 8192, 4
    xc = torch.randn(B, C, device=device, dtype=torch.bfloat16)
    st_tri = torch.randn(B, C, K - 1, device=device, dtype=torch.bfloat16)
    st_ref = st_tri.clone()
    cw = torch.randn(C, 1, K, device=device, dtype=torch.bfloat16)

    out_tri = conv1d_silu_decode_step(xc, st_tri, cw)
    cat = torch.cat([st_ref, xc.unsqueeze(-1)], dim=-1)
    st_ref.copy_(cat[:, :, -(K - 1) :])
    out_ref = F.silu((cat.float() * cw.squeeze(1).float().unsqueeze(0)).sum(dim=-1)).bfloat16()

    assert (out_tri.float() - out_ref.float()).abs().max().item() < 3e-2
    assert torch.equal(st_tri, st_ref)


def test_triton_lm_head_b1_and_b4_greedy_parity_cuda() -> None:
    torch.manual_seed(23)
    device = torch.device("cuda")
    D, V = 2560, 248320
    w = torch.randn(V, D, device=device, dtype=torch.bfloat16) * 0.02
    for B in (1, 4):
        h = torch.randn(B, D, device=device, dtype=torch.bfloat16)
        got = fused_lm_head_sample(h, w, temperature=0.0)
        ref = F.linear(h.float(), w.float()).argmax(dim=-1)
        assert torch.equal(got, ref), f"LM head mismatch for B={B}"


def test_triton_swiglu_int64_250k_and_pair_cuda() -> None:
    from cero1.kernels.fused_ops import fused_swiglu, fused_swiglu_pair

    device = torch.device("cuda")
    # Small exact check for fused_swiglu_pair
    torch.manual_seed(41)
    gu = torch.randn(4, 32, 2 * 1024, device=device, dtype=torch.bfloat16)
    got = fused_swiglu_pair(gu)
    g, u = torch.chunk(gu, 2, dim=-1)
    ref = (F.silu(g.float()) * u.float()).bfloat16()
    assert (got.float() - ref.float()).abs().max().item() < 2e-2

    # 250k x 9216 = 2.304e9 elements (> 2^31-1): previously overflowed int32 and caused Xid 43.
    g_big = torch.ones((1, 250_000, 9216), device=device, dtype=torch.bfloat16)
    u_big = torch.full((1, 250_000, 9216), 2.0, device=device, dtype=torch.bfloat16)
    out_big = fused_swiglu(g_big, u_big)
    torch.cuda.synchronize()
    expected = (F.silu(torch.tensor(1.0)) * 2.0).item()
    assert abs(out_big[0, -1, -1].float().item() - expected) < 2e-2
    del g_big, u_big, out_big
    torch.cuda.empty_cache()


def test_sdpa_prefill_unprimed_and_b1_shared_prefix_cuda() -> None:
    torch.manual_seed(43)
    device = torch.device("cuda")
    H_q, H_kv, D = 16, 4, 256
    G_q = H_q // H_kv
    scale = 1.0 / math.sqrt(D)

    # 1) Unprimed causal prefill (Q_len == L_p)
    q = torch.randn(1, H_q, 512, D, device=device, dtype=torch.bfloat16)
    k = torch.randn(1, H_kv, 512, D, device=device, dtype=torch.bfloat16)
    v = torch.randn(1, H_kv, 512, D, device=device, dtype=torch.bfloat16)
    got = shared_prefix_attention(q, None, None, k, v, scale=scale, causal_priv=True)
    # Exact FP32 causal reference
    kf = k.repeat_interleave(G_q, dim=1).float()
    vf = v.repeat_interleave(G_q, dim=1).float()
    sc = torch.matmul(q.float(), kf.transpose(-2, -1)) * scale
    mask = torch.triu(torch.ones(512, 512, device=device, dtype=torch.bool), diagonal=1)
    sc = sc.masked_fill(mask[None, None], float("-inf"))
    ref = torch.matmul(torch.softmax(sc, dim=-1), vf).bfloat16()
    assert (got.float() - ref.float()).abs().max().item() < 2e-2

    # 2) B=1 shared prefix + causal suffix prefill (causal_lower_right)
    ks = torch.randn(1, H_kv, 300, D, device=device, dtype=torch.bfloat16)
    vs = torch.randn(1, H_kv, 300, D, device=device, dtype=torch.bfloat16)
    kp = torch.randn(1, H_kv, 200, D, device=device, dtype=torch.bfloat16)
    vp = torch.randn(1, H_kv, 200, D, device=device, dtype=torch.bfloat16)
    qp = torch.randn(1, H_q, 200, D, device=device, dtype=torch.bfloat16)
    got2 = shared_prefix_attention(qp, ks, vs, kp, vp, scale=scale, causal_priv=True)
    k_all = torch.cat([ks, kp], dim=2).repeat_interleave(G_q, dim=1).float()
    v_all = torch.cat([vs, vp], dim=2).repeat_interleave(G_q, dim=1).float()
    sc2 = torch.matmul(qp.float(), k_all.transpose(-2, -1)) * scale
    q_pos = torch.arange(300, 500, device=device)[:, None]
    k_pos = torch.arange(500, device=device)[None, :]
    sc2 = sc2.masked_fill((k_pos > q_pos)[None, None], float("-inf"))
    ref2 = torch.matmul(torch.softmax(sc2, dim=-1), v_all).bfloat16()
    assert (got2.float() - ref2.float()).abs().max().item() < 2e-2


def test_b1_cuda_graph_decode_parity_multi_schema_cuda() -> None:
    from cero1.config import Qwen35Config
    from cero1.engine import CeroEngine, GenerationConfig
    from cero1.model import CeroQwen35Model

    torch.manual_seed(55)
    device = torch.device("cuda")
    cfg = Qwen35Config(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        partial_rotary_factor=0.25,
        linear_conv_kernel_dim=4,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        layer_types=["linear_attention", "full_attention", "linear_attention", "full_attention"],
        eos_token_id=255,
    )
    model = CeroQwen35Model(cfg).to(device=device, dtype=torch.bfloat16).eval()
    model.fuse_projections()

    class _Tok:
        def encode(self, s: str) -> list[int]:
            return [ord(c) % 250 for c in s]

        def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
            return ",".join(map(str, ids))

    eng_eager = CeroEngine(model, _Tok(), device=device, dtype=torch.bfloat16, use_cuda_graph=False)
    eng_graph = CeroEngine(model, _Tok(), device=device, dtype=torch.bfloat16, use_cuda_graph=True)
    eng_graph.warmup_b1_decode_graph()
    runner_id = id(eng_graph._b1_graph_runner)
    assert eng_graph._b1_graph_runner is not None

    # Verify exact parity across two distinct schemas (different L_s) with zero recapture.
    for prefix_len, suf in [(64, [5, 6, 7, 8, 9]), (192, [11, 12, 13, 14, 15, 16, 17])]:
        prefix_ids = [20 + (i % 80) for i in range(prefix_len)]
        p_e, _, _ = eng_eager.prime_schema_ids(prefix_ids, use_disk_cache=False)
        p_g, _, _ = eng_graph.prime_schema_ids(prefix_ids, use_disk_cache=False)
        e_out, _, _ = eng_eager.generate_from_primed(
            p_e, [suf], gen_cfg=GenerationConfig(max_new_tokens=20, temperature=0.0), eos_id=-1
        )
        g_out, _, _ = eng_graph.generate_from_primed(
            p_g, [suf], gen_cfg=GenerationConfig(max_new_tokens=20, temperature=0.0), eos_id=-1
        )
        assert g_out == e_out, f"Mismatch at prefix_len={prefix_len}: {g_out} != {e_out}"
        assert id(eng_graph._b1_graph_runner) == runner_id

    # Verify on_token early stop works identically on the CUDA-Graph path.
    seen: list[int] = []

    def _stop_after_5(_b: int, tid: int) -> bool:
        seen.append(tid)
        return len(seen) < 5

    g_stop, _, _ = eng_graph.generate_from_primed(
        p_g, [[11, 12, 13]], gen_cfg=GenerationConfig(max_new_tokens=20, temperature=0.0), on_token=_stop_after_5
    )
    assert len(seen) == 5 and g_stop[0] == seen
    eng_eager.close()
    eng_graph.close()
