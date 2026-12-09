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
