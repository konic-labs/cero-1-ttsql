"""Fused single-token GatedDeltaNet (GDN) decode step Triton kernel + exact PyTorch fallback.

Performs one decode step in-place on `state` [B, H_v, D_k, D_v] (fp32):
  1. L2-normalize q and k (with q scaled by 1/sqrt(D_k))
  2. S <- S * exp(g)
  3. kv_mem = sum_k S[k, v] * k[k]
  4. delta = (v - kv_mem) * beta
  5. S <- S + k[:, None] * delta[None, :]
  6. y = sum_k S[k, v] * q[k]

Reads S once and writes S once from GPU memory per decode step, instead of once per unfused op.
"""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:
    _HAS_TRITON = False


if _HAS_TRITON:

    @triton.jit
    def _gdn_decode_step_kernel(
        Q_ptr,
        K_ptr,
        V_ptr,
        G_ptr,
        B_ptr,
        S_ptr,
        O_ptr,
        stride_qb,
        stride_qh,
        stride_kb,
        stride_kh,
        stride_vb,
        stride_vh,
        stride_gb,
        stride_gh,
        stride_bb,
        stride_bh,
        stride_sb,
        stride_sh,
        stride_sk,
        stride_sv,
        stride_ob,
        stride_oh,
        H_v: tl.constexpr,
        GVA_RATIO: tl.constexpr,
        D_K: tl.constexpr,
        D_V: tl.constexpr,
        BLOCK_V: tl.constexpr,
    ):
        pid_bh = tl.program_id(0)
        pid_vt = tl.program_id(1)
        b = pid_bh // H_v
        hv = pid_bh % H_v
        hk = hv // GVA_RATIO

        offs_k = tl.arange(0, D_K)
        offs_v = pid_vt * BLOCK_V + tl.arange(0, BLOCK_V)
        mask_v = offs_v < D_V

        q = tl.load(Q_ptr + b * stride_qb + hk * stride_qh + offs_k).to(tl.float32)
        k = tl.load(K_ptr + b * stride_kb + hk * stride_kh + offs_k).to(tl.float32)
        v = tl.load(V_ptr + b * stride_vb + hv * stride_vh + offs_v, mask=mask_v, other=0.0).to(tl.float32)

        g_val = tl.load(G_ptr + b * stride_gb + hv * stride_gh).to(tl.float32)
        beta_val = tl.load(B_ptr + b * stride_bb + hv * stride_bh).to(tl.float32)

        # Exact L2 norm + 1/sqrt(D_K) query scaling (matching the reference l2norm, eps=1e-6)
        q_inv = tl.rsqrt(tl.sum(q * q, axis=0) + 1e-6) * (1.0 / tl.sqrt(float(D_K)))
        k_inv = tl.rsqrt(tl.sum(k * k, axis=0) + 1e-6)
        q = q * q_inv
        k = k * k_inv

        s_base = S_ptr + b * stride_sb + hv * stride_sh
        s_ptrs = s_base + offs_k[:, None] * stride_sk + offs_v[None, :] * stride_sv
        s_mask = mask_v[None, :]
        S = tl.load(s_ptrs, mask=s_mask, other=0.0).to(tl.float32)

        S = S * tl.exp(g_val)
        kv_mem = tl.sum(S * k[:, None], axis=0)
        delta = (v - kv_mem) * beta_val
        S = S + k[:, None] * delta[None, :]
        y = tl.sum(S * q[:, None], axis=0)

        tl.store(s_ptrs, S, mask=s_mask)
        tl.store(O_ptr + b * stride_ob + hv * stride_oh + offs_v, y, mask=mask_v)



    @triton.jit
    def _gdn_decode_step_fused_kernel(
        Q_ptr,
        K_ptr,
        V_ptr,
        A_ptr,
        B_ptr,
        ALOG_ptr,
        DT_ptr,
        S_ptr,
        O_ptr,
        stride_qb,
        stride_qh,
        stride_kb,
        stride_kh,
        stride_vb,
        stride_vh,
        stride_ab,
        stride_ah,
        stride_bb,
        stride_bh,
        stride_sb,
        stride_sh,
        stride_sk,
        stride_sv,
        stride_ob,
        stride_oh,
        H_v: tl.constexpr,
        GVA_RATIO: tl.constexpr,
        D_K: tl.constexpr,
        D_V: tl.constexpr,
        BLOCK_V: tl.constexpr,
        IS_BF16_B: tl.constexpr,
    ):
        pid_bh = tl.program_id(0)
        pid_vt = tl.program_id(1)
        b = pid_bh // H_v
        hv = pid_bh % H_v
        hk = hv // GVA_RATIO

        offs_k = tl.arange(0, D_K)
        offs_v = pid_vt * BLOCK_V + tl.arange(0, BLOCK_V)
        mask_v = offs_v < D_V

        q = tl.load(Q_ptr + b * stride_qb + hk * stride_qh + offs_k).to(tl.float32)
        k = tl.load(K_ptr + b * stride_kb + hk * stride_kh + offs_k).to(tl.float32)
        v = tl.load(V_ptr + b * stride_vb + hv * stride_vh + offs_v, mask=mask_v, other=0.0).to(tl.float32)

        a_val = tl.load(A_ptr + b * stride_ab + hv * stride_ah).to(tl.float32)
        b_val = tl.load(B_ptr + b * stride_bb + hv * stride_bh).to(tl.float32)
        a_log_val = tl.load(ALOG_ptr + hv).to(tl.float32)
        dt_val = tl.load(DT_ptr + hv).to(tl.float32)

        beta_val = 1.0 / (1.0 + tl.extra.cuda.libdevice.exp(-b_val))
        if IS_BF16_B:
            beta_val = beta_val.to(tl.bfloat16, fp_downcast_rounding="rtne").to(tl.float32)
        x_sp = a_val + dt_val
        sp = tl.where(x_sp > 20.0, x_sp, tl.extra.cuda.libdevice.log1p(tl.extra.cuda.libdevice.exp(x_sp)))
        g_val = -tl.extra.cuda.libdevice.exp(a_log_val) * sp

        q_inv = tl.rsqrt(tl.sum(q * q, axis=0) + 1e-6) * (1.0 / tl.sqrt(float(D_K)))
        k_inv = tl.rsqrt(tl.sum(k * k, axis=0) + 1e-6)
        q = q * q_inv
        k = k * k_inv

        s_base = S_ptr + b * stride_sb + hv * stride_sh
        s_ptrs = s_base + offs_k[:, None] * stride_sk + offs_v[None, :] * stride_sv
        s_mask = mask_v[None, :]
        S = tl.load(s_ptrs, mask=s_mask, other=0.0).to(tl.float32)

        S = S * tl.exp(g_val)
        kv_mem = tl.sum(S * k[:, None], axis=0)
        delta = (v - kv_mem) * beta_val
        S = S + k[:, None] * delta[None, :]
        y = tl.sum(S * q[:, None], axis=0)

        tl.store(s_ptrs, S, mask=s_mask)
        tl.store(O_ptr + b * stride_ob + hv * stride_oh + offs_v, y, mask=mask_v)


def _l2norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt((x * x).sum(dim=-1, keepdim=True) + eps)


def gdn_decode_step(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    state: torch.Tensor,
) -> torch.Tensor:
    """Single-token GDN decode step updating `state` IN-PLACE and returning `[B, 1, H_v, D_v]`.

    Inputs:
      q, k: [B, 1, H_k, D_k]
      v:    [B, 1, H_v, D_v]
      g:    [B, 1, H_v] (already `-exp(A_log) * softplus(a + dt_bias)`)
      beta: [B, 1, H_v] (already `sigmoid(b)`)
      state: [B, H_v, D_k, D_v] float32 (mutated in-place)
    """
    in_dtype = q.dtype
    B, _, H_k, D_k = q.shape
    H_v, D_v = v.shape[2], v.shape[3]
    gva_ratio = H_v // H_k

    if _HAS_TRITON and q.is_cuda and (D_k & (D_k - 1) == 0) and D_k <= 256:
        q2 = q[:, 0].contiguous()
        k2 = k[:, 0].contiguous()
        v2 = v[:, 0].contiguous()
        g2 = g[:, 0].contiguous()
        b2 = beta[:, 0].contiguous()
        out = torch.empty((B, H_v, D_v), device=q.device, dtype=in_dtype)
        block_v = 32 if D_v >= 32 else triton.next_power_of_2(D_v)
        grid = (B * H_v, (D_v + block_v - 1) // block_v)
        _gdn_decode_step_kernel[grid](
            q2,
            k2,
            v2,
            g2,
            b2,
            state,
            out,
            q2.stride(0),
            q2.stride(1),
            k2.stride(0),
            k2.stride(1),
            v2.stride(0),
            v2.stride(1),
            g2.stride(0),
            g2.stride(1),
            b2.stride(0),
            b2.stride(1),
            state.stride(0),
            state.stride(1),
            state.stride(2),
            state.stride(3),
            out.stride(0),
            out.stride(1),
            H_v=H_v,
            GVA_RATIO=gva_ratio,
            D_K=D_k,
            D_V=D_v,
            BLOCK_V=block_v,
        )
        return out.unsqueeze(1)

    # Exact PyTorch fallback (CPU or non-pow2 D_k)
    qf = _l2norm(q[:, 0].float()) * (D_k**-0.5)
    kf = _l2norm(k[:, 0].float())
    if gva_ratio > 1:
        qf = qf.repeat_interleave(gva_ratio, dim=1)
        kf = kf.repeat_interleave(gva_ratio, dim=1)
    vf = v[:, 0].float()
    decay = g[:, 0].float().exp()[:, :, None, None]
    bf = beta[:, 0].float().unsqueeze(-1)

    state.mul_(decay)
    kv_mem = (state * kf.unsqueeze(-1)).sum(dim=-2)
    delta = (vf - kv_mem) * bf
    state.add_(kf.unsqueeze(-1) * delta.unsqueeze(-2))
    out = (state * qf.unsqueeze(-1)).sum(dim=-2)
    return out.unsqueeze(1).to(in_dtype)


def gdn_decode_step_fused(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    state: torch.Tensor,
) -> torch.Tensor:
    """Single-token GDN decode step fusing gate computation (`a, b, A_log, dt_bias`) into the kernel."""
    in_dtype = q.dtype
    B, _, H_k, D_k = q.shape
    H_v, D_v = v.shape[2], v.shape[3]
    gva_ratio = H_v // H_k

    if _HAS_TRITON and q.is_cuda and (D_k & (D_k - 1) == 0) and D_k <= 256:
        q2 = q[:, 0].contiguous()
        k2 = k[:, 0].contiguous()
        v2 = v[:, 0].contiguous()
        a2 = a[:, 0].contiguous()
        b2 = b[:, 0].contiguous()
        out = torch.empty((B, H_v, D_v), device=q.device, dtype=in_dtype)
        block_v = 32 if D_v >= 32 else triton.next_power_of_2(D_v)
        grid = (B * H_v, (D_v + block_v - 1) // block_v)
        _gdn_decode_step_fused_kernel[grid](
            q2,
            k2,
            v2,
            a2,
            b2,
            A_log,
            dt_bias,
            state,
            out,
            q2.stride(0),
            q2.stride(1),
            k2.stride(0),
            k2.stride(1),
            v2.stride(0),
            v2.stride(1),
            a2.stride(0),
            a2.stride(1),
            b2.stride(0),
            b2.stride(1),
            state.stride(0),
            state.stride(1),
            state.stride(2),
            state.stride(3),
            out.stride(0),
            out.stride(1),
            H_v=H_v,
            GVA_RATIO=gva_ratio,
            D_K=D_k,
            D_V=D_v,
            BLOCK_V=block_v,
            IS_BF16_B=(b2.dtype == torch.bfloat16),
        )
        return out.unsqueeze(1)

    beta = b.sigmoid()
    g = -A_log.float().exp() * torch.nn.functional.softplus(a.float() + dt_bias.float())
    return gdn_decode_step(q, k, v, g, beta, state)
