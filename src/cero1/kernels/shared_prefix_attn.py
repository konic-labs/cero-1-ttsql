"""Hydragen-style Shared-Schema Batched Attention (headline public kernel).

When B concurrent questions share a primed schema KV prefix `K_shared, V_shared` of shape
`[1, H_kv, L_s, D]` and each question has a small private KV suffix `K_priv, V_priv` of shape
`[B, H_kv, L_p, D]`, naively expanding K_shared/V_shared reads the schema KV B times from GPU memory.

Instead, we decompose attention EXACTLY via online-softmax log-sum-exp (LSE) combining:
  1. Shared prefix pass: reshape Q [B, H_q, Q_len, D] -> [H_kv, M, D] where M = B * G_q * Q_len.
     A single tiled Triton flash-attention kernel streams K_shared/V_shared ONCE across M queries
     using tensor-core `tl.dot`, returning (O_shared, LSE_shared).
  2. Private suffix pass: causal attention over tiny K_priv/V_priv -> (O_priv, LSE_priv).
  3. Exact LSE merge: combines (O_shared, LSE_shared) and (O_priv, LSE_priv) with zero approximation.
"""

from __future__ import annotations

import math

import torch

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:
    _HAS_TRITON = False


if _HAS_TRITON:

    @triton.jit
    def _shared_prefix_flash_kernel(
        Q_ptr,  # [H_kv, M, D]
        K_ptr,  # [H_kv, L_s, D]
        V_ptr,  # [H_kv, L_s, D]
        O_ptr,  # [H_kv, M, D] (fp32)
        LSE_ptr,  # [H_kv, M] (fp32)
        stride_qh,
        stride_qm,
        stride_qd,
        stride_kh,
        stride_kl,
        stride_kd,
        stride_vh,
        stride_vl,
        stride_vd,
        stride_oh,
        stride_om,
        stride_od,
        stride_lh,
        stride_lm,
        M,
        L_s,
        scale,
        D: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_h = tl.program_id(1)

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, D)
        mask_m = offs_m < M

        q_ptrs = Q_ptr + pid_h * stride_qh + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qd
        q = tl.load(q_ptrs, mask=mask_m[:, None], other=0.0)

        m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
        l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
        acc = tl.zeros([BLOCK_M, D], dtype=tl.float32)

        for start_n in range(0, L_s, BLOCK_N):
            offs_n = start_n + tl.arange(0, BLOCK_N)
            mask_n = offs_n < L_s

            k_ptrs = K_ptr + pid_h * stride_kh + offs_n[:, None] * stride_kl + offs_d[None, :] * stride_kd
            v_ptrs = V_ptr + pid_h * stride_vh + offs_n[:, None] * stride_vl + offs_d[None, :] * stride_vd
            k = tl.load(k_ptrs, mask=mask_n[:, None], other=0.0)
            v = tl.load(v_ptrs, mask=mask_n[:, None], other=0.0)

            qk = tl.dot(q, tl.trans(k), out_dtype=tl.float32) * scale
            qk = tl.where(mask_n[None, :], qk, float("-inf"))

            m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
            p = tl.exp(qk - m_ij[:, None])
            alpha = tl.exp(m_i - m_ij)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v, out_dtype=tl.float32)
            m_i = m_ij

        o = acc / tl.maximum(l_i[:, None], 1e-20)
        lse = m_i + tl.log(tl.maximum(l_i, 1e-20))

        o_ptrs = O_ptr + pid_h * stride_oh + offs_m[:, None] * stride_om + offs_d[None, :] * stride_od
        tl.store(o_ptrs, o, mask=mask_m[:, None])
        tl.store(LSE_ptr + pid_h * stride_lh + offs_m * stride_lm, lse, mask=mask_m)


def _shared_prefix_pass(
    q: torch.Tensor,
    k_shared: torch.Tensor,
    v_shared: torch.Tensor,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact (O_shared [B, H_q, Q_len, D] fp32, LSE_shared [B, H_q, Q_len] fp32)."""
    B, H_q, Q_len, D = q.shape
    _, H_kv, L_s, _ = k_shared.shape
    G_q = H_q // H_kv
    M = B * G_q * Q_len

    # Group queries by KV head: [B, H_kv, G_q, Q_len, D] -> [H_kv, B*G_q*Q_len, D]
    q_grouped = q.view(B, H_kv, G_q, Q_len, D).permute(1, 0, 2, 3, 4).reshape(H_kv, M, D).contiguous()
    ks = k_shared[0].contiguous()  # [H_kv, L_s, D]
    vs = v_shared[0].contiguous()  # [H_kv, L_s, D]

    if _HAS_TRITON and q.is_cuda and (D & (D - 1) == 0) and D <= 256 and L_s > 0:
        o_flat = torch.empty((H_kv, M, D), device=q.device, dtype=torch.float32)
        lse_flat = torch.empty((H_kv, M), device=q.device, dtype=torch.float32)
        if D >= 256:
            # Stay within 96 KB shared memory limit on SM120 / consumer & workstation GPUs
            block_m = 32 if M >= 32 else 16
            block_n = 32
            num_stages = 2
            num_warps = 4
        else:
            block_m = 64 if M >= 32 else 16
            block_n = 64
            num_stages = 2
            num_warps = 4
        grid = ((M + block_m - 1) // block_m, H_kv)
        _shared_prefix_flash_kernel[grid](
            q_grouped,
            ks,
            vs,
            o_flat,
            lse_flat,
            q_grouped.stride(0),
            q_grouped.stride(1),
            q_grouped.stride(2),
            ks.stride(0),
            ks.stride(1),
            ks.stride(2),
            vs.stride(0),
            vs.stride(1),
            vs.stride(2),
            o_flat.stride(0),
            o_flat.stride(1),
            o_flat.stride(2),
            lse_flat.stride(0),
            lse_flat.stride(1),
            M,
            L_s,
            scale,
            D=D,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            num_stages=num_stages,
            num_warps=num_warps,
        )
    else:
        # Exact batched matmul reference (still shares K_shared/V_shared across all M queries!)
        scores = torch.matmul(q_grouped.float(), ks.float().transpose(-2, -1)) * scale  # [H_kv, M, L_s]
        lse_flat = torch.logsumexp(scores, dim=-1)  # [H_kv, M]
        probs = torch.exp(scores - lse_flat.unsqueeze(-1))
        o_flat = torch.matmul(probs, vs.float())  # [H_kv, M, D]

    o = o_flat.view(H_kv, B, G_q, Q_len, D).permute(1, 0, 2, 3, 4).reshape(B, H_q, Q_len, D)
    lse = lse_flat.view(H_kv, B, G_q, Q_len).permute(1, 0, 2, 3).reshape(B, H_q, Q_len)
    return o, lse


def _private_suffix_pass(
    q: torch.Tensor,
    k_priv: torch.Tensor,
    v_priv: torch.Tensor,
    scale: float,
    causal: bool = True,
    priv_valid_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact causal attention over private suffix returning (O_priv fp32, LSE_priv fp32)."""
    B, H_q, Q_len, D = q.shape
    H_kv = k_priv.shape[1]
    L_p = k_priv.shape[2]
    G_q = H_q // H_kv

    kp = k_priv.repeat_interleave(G_q, dim=1).float() if G_q > 1 else k_priv.float()
    vp = v_priv.repeat_interleave(G_q, dim=1).float() if G_q > 1 else v_priv.float()

    scores = torch.matmul(q.float(), kp.transpose(-2, -1)) * scale  # [B, H_q, Q_len, L_p]
    if causal and Q_len > 1:
        q_pos = torch.arange(L_p - Q_len, L_p, device=q.device)[:, None]
        k_pos = torch.arange(L_p, device=q.device)[None, :]
        mask = k_pos > q_pos
        scores = scores.masked_fill(mask[None, None, :, :], float("-inf"))
    if priv_valid_mask is not None:
        scores = scores.masked_fill(~priv_valid_mask[:, None, None, :], float("-inf"))

    lse = torch.logsumexp(scores, dim=-1)  # [B, H_q, Q_len]
    probs = torch.exp(scores - lse.unsqueeze(-1))
    o = torch.matmul(probs, vp)
    return o, lse


def shared_prefix_attention(
    q: torch.Tensor,
    k_shared: torch.Tensor | None,
    v_shared: torch.Tensor | None,
    k_priv: torch.Tensor | None,
    v_priv: torch.Tensor | None,
    *,
    scale: float | None = None,
    causal_priv: bool = True,
    priv_valid_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact Hydragen shared-prefix + private-suffix batched attention.

    Shapes:
      q:               [B, H_q, Q_len, D]
      k_shared:        [1, H_kv, L_s, D] or None
      v_shared:        [1, H_kv, L_s, D] or None
      k_priv:          [B, H_kv, L_p, D] or None
      v_priv:          [B, H_kv, L_p, D] or None
      priv_valid_mask: [B, L_p] bool (True on valid private KV slots) or None
    Returns `[B, H_q, Q_len, D]` in `q.dtype`.
    """
    in_dtype = q.dtype
    if scale is None:
        scale = 1.0 / math.sqrt(q.shape[-1])

    has_shared = k_shared is not None and k_shared.shape[2] > 0
    has_priv = k_priv is not None and k_priv.shape[2] > 0

    if not has_shared and not has_priv:
        return torch.zeros_like(q)

    if has_shared and not has_priv:
        o_s, _ = _shared_prefix_pass(q, k_shared, v_shared, scale)
        return o_s.to(in_dtype)

    if has_priv and not has_shared:
        o_p, _ = _private_suffix_pass(
            q, k_priv, v_priv, scale, causal=causal_priv, priv_valid_mask=priv_valid_mask
        )
        return o_p.to(in_dtype)

    # Exact online-softmax LSE merge of shared schema prefix and private question suffix
    o_s, lse_s = _shared_prefix_pass(q, k_shared, v_shared, scale)
    o_p, lse_p = _private_suffix_pass(
        q, k_priv, v_priv, scale, causal=causal_priv, priv_valid_mask=priv_valid_mask
    )

    m = torch.maximum(lse_s, lse_p)
    w_s = torch.exp(lse_s - m)
    w_p = torch.exp(lse_p - m)
    o = (w_s.unsqueeze(-1) * o_s + w_p.unsqueeze(-1) * o_p) / (w_s + w_p).unsqueeze(-1)
    return o.to(in_dtype)
