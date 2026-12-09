"""CUDA-Graph-safe B=1 decode attention and KV scatter kernels (Triton, pointer-table indirection).

Designed for single-graph capture per engine lifetime:
- Zero Python/host synchronization and zero dynamic allocations inside the decode step.
- Reads shared and private KV buffers through GPU int64 pointer tables so ONE captured
  CUDA Graph works across any schema, any prefix length (0 to 250k+), and any private
  cache capacity with zero recapture and zero KV memory duplication.
- Unified Split-K over total_len = L_shared + L_priv saturates GPU SMs at long contexts
  while skipping idle splits at short contexts.
"""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except Exception:  # pragma: no cover
    HAS_TRITON = False


B1_TOTAL_SPLITS = 64


if HAS_TRITON:

    @triton.jit
    def _write_kv_slot_ptr_kernel(
        K_new_ptr,          # [H_kv, D] contiguous
        V_new_ptr,          # [H_kv, D] contiguous
        Priv_K_ptrs,        # [N_ATTN] int64 device pointers
        Priv_V_ptrs,        # [N_ATTN] int64 device pointers
        Priv_stride_h_ptr,  # [1] int64 (= max_priv * D)
        Slot_ptr,           # [1] int32
        layer_ord,
        D: tl.constexpr,
        IS_BF16: tl.constexpr,
    ):
        h = tl.program_id(0).to(tl.int64)
        slot = tl.load(Slot_ptr).to(tl.int64)
        stride_h = tl.load(Priv_stride_h_ptr).to(tl.int64)
        offs_d = tl.arange(0, D).to(tl.int64)

        k = tl.load(K_new_ptr + h * D + offs_d)
        v = tl.load(V_new_ptr + h * D + offs_d)
        dst_off = h * stride_h + slot * D + offs_d

        if IS_BF16:
            kb_ptr = tl.load(Priv_K_ptrs + layer_ord).to(tl.pointer_type(tl.bfloat16))
            vb_ptr = tl.load(Priv_V_ptrs + layer_ord).to(tl.pointer_type(tl.bfloat16))
            tl.store(kb_ptr + dst_off, k.to(tl.bfloat16))
            tl.store(vb_ptr + dst_off, v.to(tl.bfloat16))
        else:
            kb_ptr = tl.load(Priv_K_ptrs + layer_ord).to(tl.pointer_type(tl.float16))
            vb_ptr = tl.load(Priv_V_ptrs + layer_ord).to(tl.pointer_type(tl.float16))
            tl.store(kb_ptr + dst_off, k.to(tl.float16))
            tl.store(vb_ptr + dst_off, v.to(tl.float16))

    @triton.jit
    def _b1_decode_unified_splitk_kernel(
        Q_ptr,                # [H_kv, G_q, D] contiguous
        Shared_K_ptrs,        # [N_ATTN] int64
        Shared_V_ptrs,        # [N_ATTN] int64
        Priv_K_ptrs,          # [N_ATTN] int64
        Priv_V_ptrs,          # [N_ATTN] int64
        Shared_len_ptr,       # [1] int32
        Priv_len_ptr,         # [1] int32
        Shared_stride_h_ptr,  # [1] int64
        Priv_stride_h_ptr,    # [1] int64
        O_part_ptr,           # [H_q, TOTAL_SPLITS, D] fp32
        LSE_part_ptr,         # [H_q, TOTAL_SPLITS] fp32
        stride_qh,
        stride_qm,
        stride_oph,
        stride_ops,
        stride_lph,
        scale,
        layer_ord,
        G_Q: tl.constexpr,
        D: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        TOTAL_SPLITS: tl.constexpr,
        IS_BF16: tl.constexpr,
    ):
        pid_h = tl.program_id(0).to(tl.int64)
        pid_s = tl.program_id(1).to(tl.int64)

        l_s = tl.load(Shared_len_ptr).to(tl.int64)
        l_p = tl.load(Priv_len_ptr).to(tl.int64)
        total_len = l_s + l_p

        offs_m = tl.arange(0, BLOCK_M).to(tl.int64)
        mask_m = offs_m < G_Q
        hq_offs = pid_h * G_Q + offs_m

        num_blocks = (total_len + BLOCK_N - 1) // BLOCK_N
        blocks_per_split = (num_blocks + TOTAL_SPLITS - 1) // TOTAL_SPLITS
        k_start = pid_s * blocks_per_split * BLOCK_N
        k_end = tl.minimum(k_start + blocks_per_split * BLOCK_N, total_len)

        if k_start >= k_end:
            tl.store(LSE_part_ptr + hq_offs * stride_lph + pid_s, float("-inf"), mask=mask_m)
            return

        offs_d = tl.arange(0, D).to(tl.int64)
        q = tl.load(
            Q_ptr + pid_h * stride_qh + offs_m[:, None] * stride_qm + offs_d[None, :],
            mask=mask_m[:, None],
            other=0.0,
        ).to(tl.float32)

        m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
        l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
        acc = tl.zeros([BLOCK_M, D], dtype=tl.float32)

        # Phase 1: shared KV portion [k_start, min(k_end, l_s))
        if k_start < l_s:
            s_end = tl.minimum(k_end, l_s)
            s_stride_h = tl.load(Shared_stride_h_ptr).to(tl.int64)
            if IS_BF16:
                ks_ptr = tl.load(Shared_K_ptrs + layer_ord).to(tl.pointer_type(tl.bfloat16))
                vs_ptr = tl.load(Shared_V_ptrs + layer_ord).to(tl.pointer_type(tl.bfloat16))
            else:
                ks_ptr = tl.load(Shared_K_ptrs + layer_ord).to(tl.pointer_type(tl.float16))
                vs_ptr = tl.load(Shared_V_ptrs + layer_ord).to(tl.pointer_type(tl.float16))
            pos = k_start
            while pos < s_end:
                offs_n = pos + tl.arange(0, BLOCK_N).to(tl.int64)
                mask_n = offs_n < s_end
                kv_off = pid_h * s_stride_h + offs_n[:, None] * D + offs_d[None, :]
                k_tile = tl.load(ks_ptr + kv_off, mask=mask_n[:, None], other=0.0).to(tl.float32)
                qk = tl.dot(q, tl.trans(k_tile)) * scale
                qk = tl.where(mask_n[None, :], qk, float("-inf"))
                m_ij = tl.max(qk, axis=1)
                m_new = tl.maximum(m_i, m_ij)
                alpha = tl.exp(m_i - m_new)
                p = tl.exp(qk - m_new[:, None])
                l_i = l_i * alpha + tl.sum(p, axis=1)
                v_tile = tl.load(vs_ptr + kv_off, mask=mask_n[:, None], other=0.0).to(tl.float32)
                acc = acc * alpha[:, None] + tl.dot(p, v_tile)
                m_i = m_new
                pos += BLOCK_N

        # Phase 2: private KV portion [max(k_start, l_s) - l_s, k_end - l_s)
        if k_end > l_s:
            p_start = tl.maximum(k_start, l_s) - l_s
            p_end = k_end - l_s
            p_stride_h = tl.load(Priv_stride_h_ptr).to(tl.int64)
            if IS_BF16:
                kp_ptr = tl.load(Priv_K_ptrs + layer_ord).to(tl.pointer_type(tl.bfloat16))
                vp_ptr = tl.load(Priv_V_ptrs + layer_ord).to(tl.pointer_type(tl.bfloat16))
            else:
                kp_ptr = tl.load(Priv_K_ptrs + layer_ord).to(tl.pointer_type(tl.float16))
                vp_ptr = tl.load(Priv_V_ptrs + layer_ord).to(tl.pointer_type(tl.float16))
            pos = p_start
            while pos < p_end:
                offs_n = pos + tl.arange(0, BLOCK_N).to(tl.int64)
                mask_n = offs_n < p_end
                kv_off = pid_h * p_stride_h + offs_n[:, None] * D + offs_d[None, :]
                k_tile = tl.load(kp_ptr + kv_off, mask=mask_n[:, None], other=0.0).to(tl.float32)
                qk = tl.dot(q, tl.trans(k_tile)) * scale
                qk = tl.where(mask_n[None, :], qk, float("-inf"))
                m_ij = tl.max(qk, axis=1)
                m_new = tl.maximum(m_i, m_ij)
                alpha = tl.exp(m_i - m_new)
                p = tl.exp(qk - m_new[:, None])
                l_i = l_i * alpha + tl.sum(p, axis=1)
                v_tile = tl.load(vp_ptr + kv_off, mask=mask_n[:, None], other=0.0).to(tl.float32)
                acc = acc * alpha[:, None] + tl.dot(p, v_tile)
                m_i = m_new
                pos += BLOCK_N

        safe_l = tl.where(l_i > 0.0, l_i, 1.0)
        o_norm = acc / safe_l[:, None]
        lse = m_i + tl.log(safe_l)

        tl.store(
            O_part_ptr + hq_offs[:, None] * stride_oph + pid_s * stride_ops + offs_d[None, :],
            o_norm,
            mask=mask_m[:, None],
        )
        tl.store(
            LSE_part_ptr + hq_offs * stride_lph + pid_s,
            lse,
            mask=mask_m,
        )

    @triton.jit
    def _b1_decode_reduce_kernel(
        O_part_ptr,    # [H_q, TOTAL_SPLITS, D] fp32
        LSE_part_ptr,  # [H_q, TOTAL_SPLITS] fp32
        Out_ptr,       # [H_q, D]
        stride_oph,
        stride_ops,
        stride_lph,
        D: tl.constexpr,
        TOTAL_SPLITS: tl.constexpr,
    ):
        h = tl.program_id(0).to(tl.int64)
        offs_d = tl.arange(0, D).to(tl.int64)

        m = float("-inf")
        for s in range(0, TOTAL_SPLITS):
            ls = tl.load(LSE_part_ptr + h * stride_lph + s)
            m = tl.maximum(m, ls)

        safe_m = tl.where(m > float("-inf"), m, 0.0)
        denom = 0.0
        acc = tl.zeros([D], dtype=tl.float32)
        for s in range(0, TOTAL_SPLITS):
            ls = tl.load(LSE_part_ptr + h * stride_lph + s)
            if ls > float("-inf"):
                w = tl.exp(ls - safe_m)
                denom += w
                o_s = tl.load(O_part_ptr + h * stride_oph + s * stride_ops + offs_d)
                acc += w * o_s

        out = acc / tl.maximum(denom, 1e-20)
        tl.store(Out_ptr + h * D + offs_d, out)


def write_kv_slot_ptr(
    k_new: torch.Tensor,
    v_new: torch.Tensor,
    priv_k_ptrs: torch.Tensor,
    priv_v_ptrs: torch.Tensor,
    priv_stride_h_gpu: torch.Tensor,
    slot_gpu: torch.Tensor,
    layer_ord: int,
) -> None:
    """Write single-token `[1, H_kv, 1, D]` K, V via GPU pointer table into private ring buffer."""
    H_kv, D = k_new.shape[1], k_new.shape[3]
    k2 = k_new.view(H_kv, D).contiguous()
    v2 = v_new.view(H_kv, D).contiguous()
    is_bf16 = k_new.dtype == torch.bfloat16
    _write_kv_slot_ptr_kernel[(H_kv,)](
        k2,
        v2,
        priv_k_ptrs,
        priv_v_ptrs,
        priv_stride_h_gpu,
        slot_gpu,
        layer_ord,
        D=D,
        IS_BF16=is_bf16,
    )


def b1_decode_attention_ptr(
    q: torch.Tensor,                   # [1, H_q, 1, D]
    shared_k_ptrs: torch.Tensor,       # [N_ATTN] int64
    shared_v_ptrs: torch.Tensor,       # [N_ATTN] int64
    priv_k_ptrs: torch.Tensor,         # [N_ATTN] int64
    priv_v_ptrs: torch.Tensor,         # [N_ATTN] int64
    shared_len_gpu: torch.Tensor,      # [1] int32
    priv_len_gpu: torch.Tensor,        # [1] int32
    shared_stride_h_gpu: torch.Tensor, # [1] int64
    priv_stride_h_gpu: torch.Tensor,   # [1] int64
    scale: float,
    o_part: torch.Tensor,              # [H_q, TOTAL_SPLITS, D] fp32
    lse_part: torch.Tensor,            # [H_q, TOTAL_SPLITS] fp32
    out: torch.Tensor,                 # [1, H_q, 1, D] in_dtype
    layer_ord: int,
    num_kv_heads: int,
    total_splits: int = B1_TOTAL_SPLITS,
) -> torch.Tensor:
    """CUDA-graph-safe B=1 decode attention over pointer-table shared + private KV buffers."""
    H_q, D = q.shape[1], q.shape[3]
    H_kv = num_kv_heads
    G_q = H_q // H_kv
    is_bf16 = q.dtype == torch.bfloat16

    q_g = q.view(H_kv, G_q, D).contiguous()
    block_m = 16
    block_n = 32 if D >= 256 else 64
    num_stages = 2 if D >= 256 else 3

    _b1_decode_unified_splitk_kernel[(H_kv, total_splits)](
        q_g,
        shared_k_ptrs,
        shared_v_ptrs,
        priv_k_ptrs,
        priv_v_ptrs,
        shared_len_gpu,
        priv_len_gpu,
        shared_stride_h_gpu,
        priv_stride_h_gpu,
        o_part,
        lse_part,
        q_g.stride(0),
        q_g.stride(1),
        o_part.stride(0),
        o_part.stride(1),
        lse_part.stride(0),
        scale,
        layer_ord,
        G_Q=G_q,
        D=D,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        TOTAL_SPLITS=total_splits,
        IS_BF16=is_bf16,
        num_stages=num_stages,
        num_warps=4,
    )

    out_2d = out.view(H_q, D)
    _b1_decode_reduce_kernel[(H_q,)](
        o_part,
        lse_part,
        out_2d,
        o_part.stride(0),
        o_part.stride(1),
        lse_part.stride(0),
        D=D,
        TOTAL_SPLITS=total_splits,
        num_warps=4,
    )
    return out
