"""CUDA-Graph-safe batched (B >= 2) Hydragen decode attention kernels (Triton, pointer-table indirection).

Designed for bucketed multi-B CUDA Graph capture (B in {2, 4, 8, 16, 32, 64, 128}):
- Zero host synchronization and zero dynamic allocations inside the decode step.
- Reads shared schema KV (`[1, H_kv, L_s, D]`), per-row private KV (`[B, H_kv, max_priv, D]`),
  and optional ragged `priv_valid_mask` (`[B, max_priv]` bool) through GPU pointer tables so one
  captured graph per batch bucket works across any schema, prefix length (0 to 250k+), and
  equal-length or ragged batch with zero recapture.
- Shared-prefix pass streams `K_shared, V_shared` once across all `B * G_q` queries via Tensor Cores
  with Split-K; private-suffix pass merges Split-K shared partials, causal/masked private KV, and
  attention output gating (`* sigmoid(gate)`) in one fused kernel.
"""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except Exception:  # pragma: no cover
    HAS_TRITON = False


def batched_total_splits(batch_size: int, g_q: int = 4) -> int:
    """Choose fixed Split-K count per batch bucket so SMs stay saturated while scratch stays ~4 MB."""
    m = batch_size * g_q
    if m <= 32:
        return 32
    if m <= 64:
        return 16
    if m <= 128:
        return 8
    if m <= 256:
        return 4
    return 2


if HAS_TRITON:

    @triton.jit
    def _bf16_mul_add_b(a, b, c, d):
        p1 = tl.inline_asm_elementwise(
            "{ .reg .b16 t; cvt.rn.bf16.f32 t, $1; cvt.f32.bf16 $0, t; }",
            "=f,f",
            [a * b],
            dtype=tl.float32,
            is_pure=True,
            pack=1,
        )
        p2 = tl.inline_asm_elementwise(
            "{ .reg .b16 t; cvt.rn.bf16.f32 t, $1; cvt.f32.bf16 $0, t; }",
            "=f,f",
            [c * d],
            dtype=tl.float32,
            is_pure=True,
            pack=1,
        )
        return (p1 + p2).to(tl.bfloat16, fp_downcast_rounding="rtne")

    @triton.jit
    def _set_mask_slot_ptr_kernel(
        Priv_mask_ptr_gpu,      # [1] int64 (0 if no mask)
        Priv_mask_stride_b_gpu, # [1] int64
        Slot_ptr,               # [1] int32
        B_CAP,
    ):
        b = tl.program_id(0).to(tl.int64)
        if b >= B_CAP:
            return
        m_i64 = tl.load(Priv_mask_ptr_gpu).to(tl.int64)
        if m_i64 == 0:
            return
        stride_b = tl.load(Priv_mask_stride_b_gpu).to(tl.int64)
        slot = tl.load(Slot_ptr).to(tl.int64)
        m_ptr = m_i64.to(tl.pointer_type(tl.int8))
        tl.store(m_ptr + b * stride_b + slot, tl.full([], 1, dtype=tl.int8))

    @triton.jit
    def _batched_qk_norm_rope_write_kv_kernel(
        QKV_ptr,              # [B_cap, H_q*2*D + 2*H_kv*D] contiguous
        Q_norm_w_ptr,         # [D]
        K_norm_w_ptr,         # [D]
        Cos_ptr,              # [B_cap, RDIM] contiguous
        Sin_ptr,              # [B_cap, RDIM] contiguous
        Q_out_ptr,            # [H_kv, B_cap * G_q, D] contiguous
        Priv_K_ptrs,          # [N_ATTN] int64
        Priv_V_ptrs,          # [N_ATTN] int64
        Priv_stride_b_ptr,    # [1] int64
        Priv_stride_h_ptr,    # [1] int64
        Slot_ptr,             # [1] int32
        stride_qb,
        stride_cb,
        layer_ord,
        eps: tl.constexpr,
        B_CAP,
        H_Q: tl.constexpr,
        H_KV: tl.constexpr,
        G_Q: tl.constexpr,
        D: tl.constexpr,
        HALF_RDIM: tl.constexpr,
        IS_BF16: tl.constexpr,
        USE_BF16_ASM: tl.constexpr,
    ):
        pid_h = tl.program_id(0).to(tl.int64)
        b = tl.program_id(1).to(tl.int64)
        offs_d = tl.arange(0, D).to(tl.int64)
        offs_h = tl.arange(0, HALF_RDIM).to(tl.int64)
        out_dtype = tl.bfloat16 if IS_BF16 else tl.float16
        rdim = 2 * HALF_RDIM

        c = tl.load(Cos_ptr + b * stride_cb + offs_h).to(tl.float32)
        s = tl.load(Sin_ptr + b * stride_cb + offs_h).to(tl.float32)

        if pid_h < H_Q:
            q_base = b * stride_qb + pid_h * (2 * D)
            x = tl.load(QKV_ptr + q_base + offs_d).to(tl.float32)
            w = tl.load(Q_norm_w_ptr + offs_d).to(tl.float32)
            rstd = tl.rsqrt(tl.sum(x * x, axis=0) / D + eps)
            xn = (x * rstd * (1.0 + w)).to(out_dtype, fp_downcast_rounding="rtne")

            x0 = tl.load(QKV_ptr + q_base + offs_h).to(tl.float32)
            w0 = tl.load(Q_norm_w_ptr + offs_h).to(tl.float32)
            x1 = tl.load(QKV_ptr + q_base + HALF_RDIM + offs_h).to(tl.float32)
            w1 = tl.load(Q_norm_w_ptr + HALF_RDIM + offs_h).to(tl.float32)
            q0 = (x0 * rstd * (1.0 + w0)).to(out_dtype, fp_downcast_rounding="rtne").to(tl.float32)
            q1 = (x1 * rstd * (1.0 + w1)).to(out_dtype, fp_downcast_rounding="rtne").to(tl.float32)

            h_kv = pid_h // G_Q
            g = pid_h % G_Q
            m_idx = b * G_Q + g
            dst = Q_out_ptr + (h_kv * (B_CAP * G_Q) + m_idx) * D
            tl.store(dst + offs_d, xn, mask=(offs_d >= rdim))
            if USE_BF16_ASM:
                tl.store(dst + offs_h, _bf16_mul_add_b(q0, c, -q1, s))
                tl.store(dst + HALF_RDIM + offs_h, _bf16_mul_add_b(q1, c, q0, s))
            else:
                tl.store(dst + offs_h, (q0 * c - q1 * s).to(out_dtype))
                tl.store(dst + HALF_RDIM + offs_h, (q1 * c + q0 * s).to(out_dtype))
        else:
            h_kv = pid_h - H_Q
            q_out_dim = H_Q * (2 * D)
            kv_out_dim = H_KV * D
            k_base = b * stride_qb + q_out_dim + h_kv * D
            v_base = b * stride_qb + q_out_dim + kv_out_dim + h_kv * D

            x = tl.load(QKV_ptr + k_base + offs_d).to(tl.float32)
            w = tl.load(K_norm_w_ptr + offs_d).to(tl.float32)
            rstd = tl.rsqrt(tl.sum(x * x, axis=0) / D + eps)
            xn = (x * rstd * (1.0 + w)).to(out_dtype, fp_downcast_rounding="rtne")

            x0 = tl.load(QKV_ptr + k_base + offs_h).to(tl.float32)
            w0 = tl.load(K_norm_w_ptr + offs_h).to(tl.float32)
            x1 = tl.load(QKV_ptr + k_base + HALF_RDIM + offs_h).to(tl.float32)
            w1 = tl.load(K_norm_w_ptr + HALF_RDIM + offs_h).to(tl.float32)
            k0 = (x0 * rstd * (1.0 + w0)).to(out_dtype, fp_downcast_rounding="rtne").to(tl.float32)
            k1 = (x1 * rstd * (1.0 + w1)).to(out_dtype, fp_downcast_rounding="rtne").to(tl.float32)

            v = tl.load(QKV_ptr + v_base + offs_d).to(out_dtype)

            slot = tl.load(Slot_ptr).to(tl.int64)
            stride_pb = tl.load(Priv_stride_b_ptr).to(tl.int64)
            stride_ph = tl.load(Priv_stride_h_ptr).to(tl.int64)
            dst_off = b * stride_pb + h_kv * stride_ph + slot * D

            if IS_BF16:
                kb_ptr = tl.load(Priv_K_ptrs + layer_ord).to(tl.pointer_type(tl.bfloat16))
                vb_ptr = tl.load(Priv_V_ptrs + layer_ord).to(tl.pointer_type(tl.bfloat16))
            else:
                kb_ptr = tl.load(Priv_K_ptrs + layer_ord).to(tl.pointer_type(tl.float16))
                vb_ptr = tl.load(Priv_V_ptrs + layer_ord).to(tl.pointer_type(tl.float16))

            tl.store(kb_ptr + dst_off + offs_d, xn, mask=(offs_d >= rdim))
            if USE_BF16_ASM:
                tl.store(kb_ptr + dst_off + offs_h, _bf16_mul_add_b(k0, c, -k1, s))
                tl.store(kb_ptr + dst_off + HALF_RDIM + offs_h, _bf16_mul_add_b(k1, c, k0, s))
            else:
                tl.store(kb_ptr + dst_off + offs_h, (k0 * c - k1 * s).to(out_dtype))
                tl.store(kb_ptr + dst_off + HALF_RDIM + offs_h, (k1 * c + k0 * s).to(out_dtype))
            tl.store(vb_ptr + dst_off + offs_d, v)

    @triton.jit
    def _batched_shared_prefix_splitk_ptr_kernel(
        Q_ptr,                # [H_kv, M, D] contiguous
        Shared_K_ptrs,        # [N_ATTN] int64
        Shared_V_ptrs,        # [N_ATTN] int64
        Shared_len_ptr,       # [1] int32
        Shared_stride_h_ptr,  # [1] int64
        O_part_ptr,           # [H_kv, TOTAL_SPLITS, M, D] fp32
        LSE_part_ptr,         # [H_kv, TOTAL_SPLITS, M] fp32
        stride_qh,
        stride_qm,
        stride_oh,
        stride_os,
        stride_om,
        stride_lh,
        stride_ls,
        M,
        scale,
        layer_ord,
        D: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        TOTAL_SPLITS: tl.constexpr,
        IS_BF16: tl.constexpr,
    ):
        pid_m = tl.program_id(0).to(tl.int64)
        pid_h = tl.program_id(1).to(tl.int64)
        pid_s = tl.program_id(2).to(tl.int64)

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        offs_d = tl.arange(0, D).to(tl.int64)
        mask_m = offs_m < M

        lse_ptrs = LSE_part_ptr + pid_h * stride_lh + pid_s * stride_ls + offs_m
        l_s = tl.load(Shared_len_ptr).to(tl.int64)
        if l_s <= 0:
            tl.store(lse_ptrs, tl.full([BLOCK_M], float("-inf"), dtype=tl.float32), mask=mask_m)
            return

        num_blocks = (l_s + BLOCK_N - 1) // BLOCK_N
        blocks_per_split = tl.maximum((num_blocks + TOTAL_SPLITS - 1) // TOTAL_SPLITS, 1)
        start_s = pid_s * blocks_per_split * BLOCK_N
        end_s = tl.minimum(start_s + blocks_per_split * BLOCK_N, l_s)
        if start_s >= end_s:
            tl.store(lse_ptrs, tl.full([BLOCK_M], float("-inf"), dtype=tl.float32), mask=mask_m)
            return

        q = tl.load(Q_ptr + pid_h * stride_qh + offs_m[:, None] * stride_qm + offs_d[None, :],
                    mask=mask_m[:, None], other=0.0)
        s_stride_h = tl.load(Shared_stride_h_ptr).to(tl.int64)
        if IS_BF16:
            ks_ptr = tl.load(Shared_K_ptrs + layer_ord).to(tl.pointer_type(tl.bfloat16))
            vs_ptr = tl.load(Shared_V_ptrs + layer_ord).to(tl.pointer_type(tl.bfloat16))
        else:
            ks_ptr = tl.load(Shared_K_ptrs + layer_ord).to(tl.pointer_type(tl.float16))
            vs_ptr = tl.load(Shared_V_ptrs + layer_ord).to(tl.pointer_type(tl.float16))

        m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
        l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
        acc = tl.zeros([BLOCK_M, D], dtype=tl.float32)

        pos = start_s
        while pos < end_s:
            offs_n = pos + tl.arange(0, BLOCK_N).to(tl.int64)
            mask_n = offs_n < end_s
            kv_off = pid_h * s_stride_h + offs_n[:, None] * D + offs_d[None, :]
            k_tile = tl.load(ks_ptr + kv_off, mask=mask_n[:, None], other=0.0)
            v_tile = tl.load(vs_ptr + kv_off, mask=mask_n[:, None], other=0.0)
            qk = tl.dot(q, tl.trans(k_tile), out_dtype=tl.float32) * scale
            qk = tl.where(mask_n[None, :], qk, float("-inf"))
            m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
            p = tl.exp(qk - m_ij[:, None])
            alpha = tl.exp(m_i - m_ij)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None] + tl.dot(p.to(v_tile.dtype), v_tile, out_dtype=tl.float32)
            m_i = m_ij
            pos += BLOCK_N

        safe_l = tl.maximum(l_i, 1e-20)
        o = acc / safe_l[:, None]
        lse = m_i + tl.log(safe_l)

        o_ptrs = (
            O_part_ptr
            + pid_h * stride_oh
            + pid_s * stride_os
            + offs_m[:, None] * stride_om
            + offs_d[None, :]
        )
        tl.store(o_ptrs, o, mask=mask_m[:, None])
        tl.store(lse_ptrs, lse, mask=mask_m)

    @triton.jit
    def _batched_priv_attn_merge_gate_kernel(
        Q_ptr,                  # [H_kv, B_cap * G_q, D] contiguous
        Priv_K_ptrs,            # [N_ATTN] int64
        Priv_V_ptrs,            # [N_ATTN] int64
        Priv_stride_b_ptr,      # [1] int64
        Priv_stride_h_ptr,      # [1] int64
        Priv_len_ptr,           # [1] int32
        Priv_mask_ptr_gpu,      # [1] int64 (0 if None)
        Priv_mask_stride_b_gpu, # [1] int64
        Shared_len_ptr,         # [1] int32
        O_part_ptr,             # [H_kv, TOTAL_SPLITS, M, D] fp32
        LSE_part_ptr,           # [H_kv, TOTAL_SPLITS, M] fp32
        QKV_ptr,                # [B_cap, stride_qb] (for fused gate)
        Out_ptr,                # [B_cap, H_q, D] contiguous
        stride_qh,
        stride_qm,
        stride_oh,
        stride_os,
        stride_om,
        stride_lh,
        stride_ls,
        stride_qb,
        scale,
        layer_ord,
        B_CAP,
        H_Q: tl.constexpr,
        G_Q: tl.constexpr,
        D: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N_P: tl.constexpr,
        BLOCK_N_S: tl.constexpr,
        TOTAL_SPLITS: tl.constexpr,
        IS_BF16: tl.constexpr,
    ):
        b = tl.program_id(0).to(tl.int64)
        h_kv = tl.program_id(1).to(tl.int64)

        offs_g = tl.arange(0, BLOCK_M).to(tl.int64)
        mask_g = offs_g < G_Q
        offs_d = tl.arange(0, D).to(tl.int64)
        m_offs = b * G_Q + offs_g
        out_dtype = tl.bfloat16 if IS_BF16 else tl.float16

        q = tl.load(
            Q_ptr + h_kv * stride_qh + m_offs[:, None] * stride_qm + offs_d[None, :],
            mask=mask_g[:, None],
            other=0.0,
        ).to(tl.float32)

        # 1) Private suffix online softmax over [0, l_p) with optional ragged priv_valid_mask
        l_p = tl.load(Priv_len_ptr).to(tl.int64)
        stride_pb = tl.load(Priv_stride_b_ptr).to(tl.int64)
        stride_ph = tl.load(Priv_stride_h_ptr).to(tl.int64)
        kv_base = b * stride_pb + h_kv * stride_ph

        if IS_BF16:
            kp_ptr = tl.load(Priv_K_ptrs + layer_ord).to(tl.pointer_type(tl.bfloat16))
            vp_ptr = tl.load(Priv_V_ptrs + layer_ord).to(tl.pointer_type(tl.bfloat16))
        else:
            kp_ptr = tl.load(Priv_K_ptrs + layer_ord).to(tl.pointer_type(tl.float16))
            vp_ptr = tl.load(Priv_V_ptrs + layer_ord).to(tl.pointer_type(tl.float16))

        mask_i64 = tl.load(Priv_mask_ptr_gpu).to(tl.int64)
        mask_stride_b = tl.load(Priv_mask_stride_b_gpu).to(tl.int64)

        m_p = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
        l_p_acc = tl.zeros([BLOCK_M], dtype=tl.float32)
        acc_p = tl.zeros([BLOCK_M, D], dtype=tl.float32)

        pos = tl.full([], 0, dtype=tl.int64)
        while pos < l_p:
            offs_n = pos + tl.arange(0, BLOCK_N_P).to(tl.int64)
            mask_n = offs_n < l_p
            if mask_i64 != 0:
                m_ptr = mask_i64.to(tl.pointer_type(tl.int8))
                valid_b = tl.load(m_ptr + b * mask_stride_b + offs_n, mask=mask_n, other=0) != 0
                mask_valid = mask_n & valid_b
            else:
                mask_valid = mask_n
            kv_off = kv_base + offs_n[:, None] * D + offs_d[None, :]
            k_tile = tl.load(kp_ptr + kv_off, mask=mask_valid[:, None], other=0.0).to(tl.float32)
            v_tile = tl.load(vp_ptr + kv_off, mask=mask_valid[:, None], other=0.0).to(tl.float32)
            qk = tl.dot(q, tl.trans(k_tile)) * scale
            qk = tl.where(mask_valid[None, :], qk, float("-inf"))
            m_ij = tl.max(qk, axis=1)
            m_new = tl.maximum(m_p, m_ij)
            # Guard -inf - (-inf) when an entire tile is masked out
            safe_m_new = tl.where(m_new > float("-inf"), m_new, 0.0)
            alpha = tl.where(m_p > float("-inf"), tl.exp(m_p - safe_m_new), 0.0)
            p = tl.where(qk > float("-inf"), tl.exp(qk - safe_m_new[:, None]), 0.0)
            l_p_acc = l_p_acc * alpha + tl.sum(p, axis=1)
            acc_p = acc_p * alpha[:, None] + tl.dot(p, v_tile)
            m_p = m_new
            pos += BLOCK_N_P

        safe_lp = tl.where(l_p_acc > 0.0, l_p_acc, 1.0)
        o_p = acc_p / safe_lp[:, None]
        lse_p = tl.where(l_p_acc > 0.0, m_p + tl.log(safe_lp), float("-inf"))

        # 2) Reduce shared prefix splits & merge with (o_p, lse_p) via exact online LSE
        l_s = tl.load(Shared_len_ptr).to(tl.int64)
        if l_s > 0:
            num_blocks = (l_s + BLOCK_N_S - 1) // BLOCK_N_S
            blocks_per_split = tl.maximum((num_blocks + TOTAL_SPLITS - 1) // TOTAL_SPLITS, 1)
            active_splits = tl.minimum((num_blocks + blocks_per_split - 1) // blocks_per_split, TOTAL_SPLITS)

            m_all = lse_p
            for s in range(0, active_splits):
                ls = tl.load(LSE_part_ptr + h_kv * stride_lh + s * stride_ls + m_offs, mask=mask_g, other=float("-inf"))
                m_all = tl.maximum(m_all, ls)
            safe_m = tl.where(m_all > float("-inf"), m_all, 0.0)

            w_p = tl.where(lse_p > float("-inf"), tl.exp(lse_p - safe_m), 0.0)
            denom = w_p
            acc_all = w_p[:, None] * o_p

            for s in range(0, active_splits):
                ls = tl.load(LSE_part_ptr + h_kv * stride_lh + s * stride_ls + m_offs, mask=mask_g, other=float("-inf"))
                w_s = tl.where(ls > float("-inf"), tl.exp(ls - safe_m), 0.0)
                o_s = tl.load(
                    O_part_ptr + h_kv * stride_oh + s * stride_os + m_offs[:, None] * stride_om + offs_d[None, :],
                    mask=mask_g[:, None],
                    other=0.0,
                )
                denom += w_s
                acc_all += w_s[:, None] * o_s

            out = acc_all / tl.maximum(denom[:, None], 1e-20)
        else:
            out = o_p

        # 3) Fused * sigmoid(gate) from qkv and store directly to [B_cap, H_q, D]
        hq_offs = h_kv * G_Q + offs_g
        gate = tl.load(
            QKV_ptr + b * stride_qb + hq_offs[:, None] * (2 * D) + D + offs_d[None, :],
            mask=mask_g[:, None],
            other=0.0,
        ).to(tl.float32)
        sg = (1.0 / (1.0 + tl.extra.cuda.libdevice.exp(-gate))).to(out_dtype, fp_downcast_rounding="rtne").to(tl.float32)
        out_gated = out.to(out_dtype, fp_downcast_rounding="rtne").to(tl.float32) * sg

        tl.store(
            Out_ptr + (b * H_Q + hq_offs[:, None]) * D + offs_d[None, :],
            out_gated,
            mask=mask_g[:, None],
        )


def set_mask_slot_ptr(
    priv_mask_ptr_gpu: torch.Tensor,
    priv_mask_stride_b_gpu: torch.Tensor,
    slot_gpu: torch.Tensor,
    batch_cap: int,
) -> None:
    """Mark `priv_valid_mask[:, slot] = True` on GPU when a ragged mask pointer is active."""
    _set_mask_slot_ptr_kernel[(batch_cap,)](
        priv_mask_ptr_gpu,
        priv_mask_stride_b_gpu,
        slot_gpu,
        B_CAP=batch_cap,
    )


def batched_qk_norm_rope_write_kv(
    qkv: torch.Tensor,                  # [B_cap, 1, H_q*2*D + 2*H_kv*D] contiguous
    q_norm_w: torch.Tensor,             # [D]
    k_norm_w: torch.Tensor,             # [D]
    cos: torch.Tensor,                  # [B_cap, 1, 1, RDIM]
    sin: torch.Tensor,                  # [B_cap, 1, 1, RDIM]
    q_out: torch.Tensor,                # [H_kv, B_cap * G_q, D] contiguous
    priv_k_ptrs: torch.Tensor,          # [N_ATTN] int64
    priv_v_ptrs: torch.Tensor,          # [N_ATTN] int64
    priv_stride_b_gpu: torch.Tensor,    # [1] int64
    priv_stride_h_gpu: torch.Tensor,    # [1] int64
    slot_gpu: torch.Tensor,             # [1] int32
    layer_ord: int,
    *,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    rotary_dim: int,
    eps: float,
) -> torch.Tensor:
    B_cap = qkv.shape[0]
    G_q = num_heads // num_kv_heads
    qkv_2d = qkv.view(B_cap, -1)
    cos_2d = cos.view(B_cap, rotary_dim).contiguous()
    sin_2d = sin.view(B_cap, rotary_dim).contiguous()
    is_bf16 = qkv.dtype == torch.bfloat16
    use_bf16_asm = is_bf16 and torch.cuda.get_device_capability(qkv.device)[0] >= 8
    _batched_qk_norm_rope_write_kv_kernel[(num_heads + num_kv_heads, B_cap)](
        qkv_2d,
        q_norm_w,
        k_norm_w,
        cos_2d,
        sin_2d,
        q_out,
        priv_k_ptrs,
        priv_v_ptrs,
        priv_stride_b_gpu,
        priv_stride_h_gpu,
        slot_gpu,
        qkv_2d.stride(0),
        cos_2d.stride(0),
        layer_ord,
        eps=eps,
        B_CAP=B_cap,
        H_Q=num_heads,
        H_KV=num_kv_heads,
        G_Q=G_q,
        D=head_dim,
        HALF_RDIM=rotary_dim // 2,
        IS_BF16=is_bf16,
        USE_BF16_ASM=use_bf16_asm,
        num_warps=4,
    )
    return q_out


def batched_decode_attention_ptr(
    q_grouped: torch.Tensor,             # [H_kv, B_cap * G_q, D] contiguous
    qkv: torch.Tensor,                   # [B_cap, 1, stride_qb] contiguous (for fused gate)
    shared_k_ptrs: torch.Tensor,         # [N_ATTN] int64
    shared_v_ptrs: torch.Tensor,         # [N_ATTN] int64
    priv_k_ptrs: torch.Tensor,           # [N_ATTN] int64
    priv_v_ptrs: torch.Tensor,           # [N_ATTN] int64
    shared_len_gpu: torch.Tensor,        # [1] int32
    priv_len_gpu: torch.Tensor,          # [1] int32
    shared_stride_h_gpu: torch.Tensor,   # [1] int64
    priv_stride_b_gpu: torch.Tensor,     # [1] int64
    priv_stride_h_gpu: torch.Tensor,     # [1] int64
    priv_mask_ptr_gpu: torch.Tensor,     # [1] int64 (0 if None)
    priv_mask_stride_b_gpu: torch.Tensor,# [1] int64
    scale: float,
    o_part: torch.Tensor,                # [H_kv, TOTAL_SPLITS, M, D] fp32
    lse_part: torch.Tensor,              # [H_kv, TOTAL_SPLITS, M] fp32
    out: torch.Tensor,                   # [B_cap, 1, H_q * D] contiguous
    layer_ord: int,
    *,
    batch_cap: int,
    num_heads: int,
    num_kv_heads: int,
    total_splits: int,
) -> torch.Tensor:
    H_kv = num_kv_heads
    G_q = num_heads // num_kv_heads
    M = batch_cap * G_q
    D = q_grouped.shape[2]
    is_bf16 = q_grouped.dtype == torch.bfloat16

    if D >= 256:
        block_m_s = 32 if M >= 32 else 16
        block_n_s = 32
        num_stages_s = 2
    else:
        block_m_s = 64 if M >= 32 else 16
        block_n_s = 64
        num_stages_s = 2

    grid_m = (M + block_m_s - 1) // block_m_s
    _batched_shared_prefix_splitk_ptr_kernel[(grid_m, H_kv, total_splits)](
        q_grouped,
        shared_k_ptrs,
        shared_v_ptrs,
        shared_len_gpu,
        shared_stride_h_gpu,
        o_part,
        lse_part,
        q_grouped.stride(0),
        q_grouped.stride(1),
        o_part.stride(0),
        o_part.stride(1),
        o_part.stride(2),
        lse_part.stride(0),
        lse_part.stride(1),
        M,
        scale,
        layer_ord,
        D=D,
        BLOCK_M=block_m_s,
        BLOCK_N=block_n_s,
        TOTAL_SPLITS=total_splits,
        IS_BF16=is_bf16,
        num_stages=num_stages_s,
        num_warps=4,
    )

    qkv_2d = qkv.view(batch_cap, -1)
    block_m_p = 16
    block_n_p = 32 if D >= 256 else 64
    _batched_priv_attn_merge_gate_kernel[(batch_cap, H_kv)](
        q_grouped,
        priv_k_ptrs,
        priv_v_ptrs,
        priv_stride_b_gpu,
        priv_stride_h_gpu,
        priv_len_gpu,
        priv_mask_ptr_gpu,
        priv_mask_stride_b_gpu,
        shared_len_gpu,
        o_part,
        lse_part,
        qkv_2d,
        out,
        q_grouped.stride(0),
        q_grouped.stride(1),
        o_part.stride(0),
        o_part.stride(1),
        o_part.stride(2),
        lse_part.stride(0),
        lse_part.stride(1),
        qkv_2d.stride(0),
        scale,
        layer_ord,
        B_CAP=batch_cap,
        H_Q=num_heads,
        G_Q=G_q,
        D=D,
        BLOCK_M=block_m_p,
        BLOCK_N_P=block_n_p,
        BLOCK_N_S=block_n_s,
        TOTAL_SPLITS=total_splits,
        IS_BF16=is_bf16,
        num_stages=2,
        num_warps=4,
    )
    return out
