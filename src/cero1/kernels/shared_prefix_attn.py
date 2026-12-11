"""Shared-schema batched attention, in the style of Hydragen.

When B concurrent questions share a primed schema KV prefix `K_shared, V_shared` of shape
`[1, H_kv, L_s, D]` and each question has a small private KV suffix `K_priv, V_priv` of shape
`[B, H_kv, L_p, D]`, naively expanding K_shared/V_shared reads the schema KV B times from GPU memory.

Instead, attention is decomposed exactly via online-softmax log-sum-exp (LSE) combining:
  1. Shared prefix pass: reshape Q [B, H_q, Q_len, D] -> [H_kv, M, D] where M = B * G_q * Q_len.
     A tiled Triton flash-attention kernel (with Split-K along L_s when M is small and L_s is long
     so all GPU SMs stay busy) streams K_shared/V_shared once across M queries using tensor-core
     `tl.dot`, returning exact (O_shared, LSE_shared).
  2. Private suffix pass: causal attention over tiny K_priv/V_priv -> (O_priv, LSE_priv).
  3. Exact LSE merge: combines (O_shared, LSE_shared) and (O_priv, LSE_priv) with zero approximation.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

try:
    from torch.nn.attention import SDPBackend as _SDPBackend
    from torch.nn.attention import sdpa_kernel as _sdpa_kernel
except Exception:
    _SDPBackend = None
    _sdpa_kernel = None

try:
    from torch.nn.attention.bias import causal_lower_right as _causal_lower_right
except Exception:
    _causal_lower_right = None


def _sdpa_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    attn_mask=None,
    is_causal: bool = False,
    scale: float | None = None,
    enable_gqa: bool = False,
) -> torch.Tensor:
    """Run SDPA, skipping cuDNN on Hopper (sm90) where its shape-keyed plan cache stalls ~740 ms per new length."""
    if (
        q.is_cuda
        and _sdpa_kernel is not None
        and _SDPBackend is not None
        and torch.cuda.get_device_capability(q.device) == (9, 0)
    ):
        with _sdpa_kernel(
            [_SDPBackend.FLASH_ATTENTION, _SDPBackend.EFFICIENT_ATTENTION, _SDPBackend.MATH]
        ):
            return F.scaled_dot_product_attention(
                q, k, v, attn_mask=attn_mask, is_causal=is_causal, scale=scale, enable_gqa=enable_gqa
            )
    return F.scaled_dot_product_attention(
        q, k, v, attn_mask=attn_mask, is_causal=is_causal, scale=scale, enable_gqa=enable_gqa
    )

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:
    _HAS_TRITON = False


def choose_num_splits(m_size: int, h_kv: int, l_s: int, block_m: int) -> int:
    """Select Split-K partitions along L_s so small-batch long-schema decode saturates GPU SMs."""
    base_ctas = ((m_size + block_m - 1) // block_m) * h_kv
    if l_s < 512 or base_ctas >= 64:
        return 1
    max_useful_splits = max(1, (l_s + 255) // 256)
    target_splits = max(1, (128 + base_ctas - 1) // base_ctas)
    return min(32, max_useful_splits, target_splits)


def merge_split_lse(
    o_part: torch.Tensor,
    lse_part: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact online-softmax reduction of Split-K partial outputs `[H_kv, S, M, D]` and `[H_kv, S, M]`."""
    m = lse_part.max(dim=1).values  # [H_kv, M]
    # Guard against all -inf rows (empty mask edge case)
    safe_m = torch.where(torch.isfinite(m), m, torch.zeros_like(m))
    w = torch.exp(lse_part - safe_m.unsqueeze(1))
    w = torch.where(torch.isfinite(lse_part), w, torch.zeros_like(w))
    denom = w.sum(dim=1)  # [H_kv, M]
    o_flat = (w.unsqueeze(-1) * o_part).sum(dim=1) / denom.clamp(min=1e-20).unsqueeze(-1)
    lse_flat = safe_m + torch.log(denom.clamp(min=1e-20))
    lse_flat = torch.where(torch.isfinite(m), lse_flat, m)
    return o_flat, lse_flat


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
        pid_h = tl.program_id(1).to(tl.int64)

        offs_m = pid_m.to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        offs_d = tl.arange(0, D).to(tl.int64)
        mask_m = offs_m < M

        q_ptrs = Q_ptr + pid_h * stride_qh + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qd
        q = tl.load(q_ptrs, mask=mask_m[:, None], other=0.0)

        m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
        l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
        acc = tl.zeros([BLOCK_M, D], dtype=tl.float32)

        for start_n in range(0, L_s, BLOCK_N):
            offs_n = start_n.to(tl.int64) + tl.arange(0, BLOCK_N).to(tl.int64)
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

    @triton.jit
    def _shared_prefix_flash_splitk_kernel(
        Q_ptr,  # [H_kv, M, D]
        K_ptr,  # [H_kv, L_s, D]
        V_ptr,  # [H_kv, L_s, D]
        O_part_ptr,  # [H_kv, S, M, D] (fp32)
        LSE_part_ptr,  # [H_kv, S, M] (fp32)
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
        stride_os,
        stride_om,
        stride_od,
        stride_lh,
        stride_ls,
        stride_lm,
        M,
        L_s,
        split_len,
        scale,
        D: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_h = tl.program_id(1).to(tl.int64)
        pid_s = tl.program_id(2).to(tl.int64)

        offs_m = pid_m.to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        offs_d = tl.arange(0, D).to(tl.int64)
        mask_m = offs_m < M

        start_s = pid_s * split_len
        end_s = tl.minimum(start_s + split_len, L_s)

        o_ptrs = (
            O_part_ptr
            + pid_h * stride_oh
            + pid_s * stride_os
            + offs_m[:, None] * stride_om
            + offs_d[None, :] * stride_od
        )
        lse_ptrs = LSE_part_ptr + pid_h * stride_lh + pid_s * stride_ls + offs_m * stride_lm

        if start_s >= L_s:
            tl.store(o_ptrs, tl.zeros([BLOCK_M, D], dtype=tl.float32), mask=mask_m[:, None])
            tl.store(lse_ptrs, tl.full([BLOCK_M], float("-inf"), dtype=tl.float32), mask=mask_m)
            return

        q_ptrs = Q_ptr + pid_h * stride_qh + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qd
        q = tl.load(q_ptrs, mask=mask_m[:, None], other=0.0)

        m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
        l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
        acc = tl.zeros([BLOCK_M, D], dtype=tl.float32)

        for start_n in range(start_s, end_s, BLOCK_N):
            offs_n = start_n.to(tl.int64) + tl.arange(0, BLOCK_N).to(tl.int64)
            mask_n = offs_n < end_s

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

        tl.store(o_ptrs, o, mask=mask_m[:, None])
        tl.store(lse_ptrs, lse, mask=mask_m)


def _shared_prefix_pass(
    q: torch.Tensor,
    k_shared: torch.Tensor,
    v_shared: torch.Tensor,
    scale: float,
    *,
    num_splits: int | None = None,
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
        if D >= 256:
            # Stay within 96 KB shared memory limit on SM120 / workstation GPUs
            block_m = 32 if M >= 32 else 16
            block_n = 32
            num_stages = 2
            num_warps = 4
        else:
            block_m = 64 if M >= 32 else 16
            block_n = 64
            num_stages = 2
            num_warps = 4

        splits = choose_num_splits(M, H_kv, L_s, block_m) if num_splits is None else max(1, int(num_splits))
        grid_m = (M + block_m - 1) // block_m

        if splits > 1:
            raw_chunk = (L_s + splits - 1) // splits
            split_len = ((raw_chunk + block_n - 1) // block_n) * block_n
            o_part = torch.empty((H_kv, splits, M, D), device=q.device, dtype=torch.float32)
            lse_part = torch.empty((H_kv, splits, M), device=q.device, dtype=torch.float32)
            _shared_prefix_flash_splitk_kernel[(grid_m, H_kv, splits)](
                q_grouped,
                ks,
                vs,
                o_part,
                lse_part,
                q_grouped.stride(0),
                q_grouped.stride(1),
                q_grouped.stride(2),
                ks.stride(0),
                ks.stride(1),
                ks.stride(2),
                vs.stride(0),
                vs.stride(1),
                vs.stride(2),
                o_part.stride(0),
                o_part.stride(1),
                o_part.stride(2),
                o_part.stride(3),
                lse_part.stride(0),
                lse_part.stride(1),
                lse_part.stride(2),
                M,
                L_s,
                split_len,
                scale,
                D=D,
                BLOCK_M=block_m,
                BLOCK_N=block_n,
                num_stages=num_stages,
                num_warps=num_warps,
            )
            o_flat, lse_flat = merge_split_lse(o_part, lse_part)
        else:
            o_flat = torch.empty((H_kv, M, D), device=q.device, dtype=torch.float32)
            lse_flat = torch.empty((H_kv, M), device=q.device, dtype=torch.float32)
            _shared_prefix_flash_kernel[(grid_m, H_kv)](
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
        # Exact batched matmul reference (still shares K_shared/V_shared across all M queries)
        scores = torch.matmul(q_grouped.float(), ks.float().transpose(-2, -1)) * scale  # [H_kv, M, L_s]
        lse_flat = torch.logsumexp(scores, dim=-1)  # [H_kv, M]
        probs = torch.exp(scores - lse_flat.unsqueeze(-1))
        o_flat = torch.matmul(probs, vs.float())  # [H_kv, M, D]

    o = o_flat.view(H_kv, B, G_q, Q_len, D).permute(1, 0, 2, 3, 4).reshape(B, H_q, Q_len, D)
    lse = lse_flat.view(H_kv, B, G_q, Q_len).permute(1, 0, 2, 3).reshape(B, H_q, Q_len)
    return o, lse


_PRIV_SCORE_ELEMS = 1 << 28  # fp32 elements per score block (1 GiB)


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

    # The fp32 score block is B * H_q * rows * L_p. Long prompts are done in query blocks of about 1 GiB,
    # so memory grows linearly with prompt length instead of with its square.
    rows = max(1, min(Q_len, _PRIV_SCORE_ELEMS // max(1, B * H_q * L_p)))
    kp_t = kp.transpose(-2, -1)
    k_pos = torch.arange(L_p, device=q.device)[None, :]
    outs, lses = [], []
    for s in range(0, Q_len, rows):
        e = min(Q_len, s + rows)
        scores = torch.matmul(q[:, :, s:e].float(), kp_t) * scale  # [B, H_q, rows, L_p]
        if causal and Q_len > 1:
            q_pos = torch.arange(L_p - Q_len + s, L_p - Q_len + e, device=q.device)[:, None]
            scores = scores.masked_fill((k_pos > q_pos)[None, None, :, :], float("-inf"))
        if priv_valid_mask is not None:
            scores = scores.masked_fill(~priv_valid_mask[:, None, None, :], float("-inf"))
        lse = torch.logsumexp(scores, dim=-1)  # [B, H_q, rows]
        probs = torch.exp(scores - lse.unsqueeze(-1))
        del scores
        outs.append(torch.matmul(probs, vp))
        lses.append(lse)
        del probs
    if len(outs) == 1:
        return outs[0], lses[0]
    return torch.cat(outs, dim=2), torch.cat(lses, dim=2)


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
    num_splits: int | None = None,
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
        o_s, _ = _shared_prefix_pass(q, k_shared, v_shared, scale, num_splits=num_splits)
        return o_s.to(in_dtype)

    B, H_q, Q_len, _ = q.shape
    use_sdpa = (
        q.is_cuda
        and in_dtype in (torch.bfloat16, torch.float16)
        and priv_valid_mask is None
    )

    if has_priv and not has_shared:
        L_p = k_priv.shape[2]
        if use_sdpa and (Q_len > 1 or L_p <= 8192):
            enable_gqa = H_q != k_priv.shape[1]
            if not causal_priv or Q_len == 1:
                return _sdpa_prefill(
                    q, k_priv, v_priv, is_causal=False, scale=scale, enable_gqa=enable_gqa
                )
            if Q_len == L_p:
                return _sdpa_prefill(
                    q, k_priv, v_priv, is_causal=True, scale=scale, enable_gqa=enable_gqa
                )
            if _causal_lower_right is not None:
                return _sdpa_prefill(
                    q,
                    k_priv,
                    v_priv,
                    attn_mask=_causal_lower_right(Q_len, L_p),
                    scale=scale,
                    enable_gqa=enable_gqa,
                )
        o_p, _ = _private_suffix_pass(
            q, k_priv, v_priv, scale, causal=causal_priv, priv_valid_mask=priv_valid_mask
        )
        return o_p.to(in_dtype)

    # B == 1 shared-prefix prefill (chat / agent long suffixes): concat KV (zero batch duplication)
    # and run Flash/Efficient SDPA with bottom-right causal mask.
    if use_sdpa and B == 1 and Q_len > 1 and (not causal_priv or _causal_lower_right is not None):
        k_all = torch.cat([k_shared, k_priv], dim=2)
        v_all = torch.cat([v_shared, v_priv], dim=2)
        enable_gqa = H_q != k_all.shape[1]
        mask = _causal_lower_right(Q_len, k_all.shape[2]) if causal_priv else None
        return _sdpa_prefill(
            q, k_all, v_all, attn_mask=mask, scale=scale, enable_gqa=enable_gqa
        )

    # Exact online-softmax LSE merge of shared schema prefix and private question suffix
    # (used for B > 1 Hydragen shared-prefix batching and zero-copy B=1 decode).
    o_s, lse_s = _shared_prefix_pass(q, k_shared, v_shared, scale, num_splits=num_splits)
    o_p, lse_p = _private_suffix_pass(
        q, k_priv, v_priv, scale, causal=causal_priv, priv_valid_mask=priv_valid_mask
    )

    m = torch.maximum(lse_s, lse_p)
    w_s = torch.exp(lse_s - m)
    w_p = torch.exp(lse_p - m)
    o = (w_s.unsqueeze(-1) * o_s + w_p.unsqueeze(-1) * o_p) / (w_s + w_p).unsqueeze(-1)
    return o.to(in_dtype)
