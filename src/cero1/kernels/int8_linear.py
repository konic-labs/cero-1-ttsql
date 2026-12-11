"""Fused Triton W8A16 per-channel weight-only linear kernels + exact PyTorch fallback.

Avoids materializing a full dequantized BF16 weight matrix in GPU memory:
  - M == 1 (single-request decode): fused 1-byte/weight GEMV reading qweight once.
  - M >= 2 (batched decode & prefill): fused tiled Tensor-Core matmul reading qweight
    once per output tile (exact int8 -> bf16/fp16 cast for [-127, 127]) with FP32
    accumulation and post-loop channel scaling.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:
    _HAS_TRITON = False


if _HAS_TRITON:

    @triton.jit
    def _w8a16_gemv_kernel(
        X_ptr,      # [K]
        QW_ptr,     # [N, K] int8
        Scale_ptr,  # [N] fp32
        Out_ptr,    # [N]
        stride_wn,
        N,
        K,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        K_ALIGNED: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N

        # Accumulate in a 2D [BLOCK_N, BLOCK_K] register tile and reduce once after
        # the K loop to avoid an intra-CTA reduction barrier on every K tile.
        acc = tl.zeros([BLOCK_N, BLOCK_K], dtype=tl.float32)
        for k in range(0, K, BLOCK_K):
            offs_k = k + tl.arange(0, BLOCK_K)
            if K_ALIGNED:
                x = tl.load(X_ptr + offs_k).to(tl.float32)
                qw = tl.load(
                    QW_ptr + offs_n[:, None] * stride_wn + offs_k[None, :],
                    mask=mask_n[:, None],
                    other=0,
                    eviction_policy="evict_first",
                ).to(tl.float32)
            else:
                mask_k = offs_k < K
                x = tl.load(X_ptr + offs_k, mask=mask_k, other=0.0).to(tl.float32)
                qw = tl.load(
                    QW_ptr + offs_n[:, None] * stride_wn + offs_k[None, :],
                    mask=mask_n[:, None] & mask_k[None, :],
                    other=0,
                    eviction_policy="evict_first",
                ).to(tl.float32)
            acc += qw * x[None, :]

        sum_acc = tl.sum(acc, axis=1)
        scale = tl.load(Scale_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
        tl.store(Out_ptr + offs_n, sum_acc * scale, mask=mask_n)

    @triton.jit
    def _w8a16_matmul_kernel(
        X_ptr,      # [M, K]
        QW_ptr,     # [N, K] int8
        Scale_ptr,  # [N] fp32
        Out_ptr,    # [M, N]
        stride_xm,
        stride_wn,
        stride_om,
        M,
        N,
        K,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_m = offs_m < M
        mask_n = offs_n < N

        acc = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
        for k in range(0, K, BLOCK_K):
            offs_k = k + tl.arange(0, BLOCK_K)
            mask_k = offs_k < K
            a = tl.load(
                X_ptr + offs_m[:, None] * stride_xm + offs_k[None, :],
                mask=mask_m[:, None] & mask_k[None, :],
                other=0.0,
            )
            # Load qweight transposed as [BLOCK_K, BLOCK_N]; every int8 in [-127, 127]
            # is represented with zero rounding error in bf16, fp16, and fp32.
            qw_t = tl.load(
                QW_ptr + offs_n[None, :] * stride_wn + offs_k[:, None],
                mask=mask_n[None, :] & mask_k[:, None],
                other=0,
            ).to(a.dtype)
            acc += tl.dot(a, qw_t, out_dtype=tl.float32)

        scale = tl.load(Scale_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
        out = acc * scale[None, :]
        tl.store(
            Out_ptr + offs_m[:, None] * stride_om + offs_n[None, :],
            out,
            mask=mask_m[:, None] & mask_n[None, :],
        )


def int8_weight_only_linear(
    x: torch.Tensor,
    qweight: torch.Tensor,
    scale: torch.Tensor,
) -> torch.Tensor:
    """Compute `x @ (qweight * scale).T` using fused W8A16 Triton kernels on CUDA.

    Args:
      x: `[..., K]` floating tensor (bf16/fp16/fp32)
      qweight: `[N, K]` int8 quantized weights
      scale: `[N, 1]` or `[N]` float32 per-output-channel scales
    """
    orig_shape = x.shape
    K = orig_shape[-1]
    N = qweight.shape[0]
    x2d = x.contiguous().view(-1, K)
    M = x2d.shape[0]
    scale_1d = scale.contiguous().view(N)

    if _HAS_TRITON and x.is_cuda and qweight.dtype == torch.int8:
        qw = qweight.contiguous()
        out = torch.empty((M, N), device=x.device, dtype=x.dtype)
        if M == 1:
            if K >= 512:
                block_n = 2
                block_k = 512
                num_warps = 2
                num_stages = 3
            else:
                block_n = 4
                block_k = 128
                num_warps = 4
                num_stages = 2
            k_aligned = (K % block_k) == 0
            grid = ((N + block_n - 1) // block_n,)
            _w8a16_gemv_kernel[grid](
                x2d.view(-1),
                qw,
                scale_1d,
                out.view(-1),
                qw.stride(0),
                N,
                K,
                BLOCK_N=block_n,
                BLOCK_K=block_k,
                K_ALIGNED=k_aligned,
                num_warps=num_warps,
                num_stages=num_stages,
            )
            return out.view(*orig_shape[:-1], N)

        block_m = 16 if M <= 16 else (32 if M <= 32 else 64)
        block_n = 64
        block_k = 64
        grid = ((M + block_m - 1) // block_m, (N + block_n - 1) // block_n)
        _w8a16_matmul_kernel[grid](
            x2d,
            qw,
            scale_1d,
            out,
            x2d.stride(0),
            qw.stride(0),
            out.stride(0),
            M,
            N,
            K,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            BLOCK_K=block_k,
            num_warps=4,
            num_stages=2,
        )
        return out.view(*orig_shape[:-1], N)

    # Exact PyTorch fallback (CPU)
    w = qweight.to(x.dtype) * scale.view(N, 1).to(x.dtype)
    return F.linear(x2d, w).view(*orig_shape[:-1], N)
