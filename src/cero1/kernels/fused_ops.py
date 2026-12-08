"""Fused zero-centered RMSNorm, residual+RMSNorm, gated RMSNorm, and SwiGLU kernels."""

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
    def _rmsnorm_zc_kernel(
        X_ptr,
        W_ptr,
        Y_ptr,
        stride_x: tl.constexpr,
        N: tl.constexpr,
        eps: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK_N)
        mask = cols < N
        x = tl.load(X_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(W_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        var = tl.sum(x * x, axis=0) / N
        rstd = tl.rsqrt(var + eps)
        y = x * rstd * (1.0 + w)
        tl.store(Y_ptr + row * stride_x + cols, y, mask=mask)

    @triton.jit
    def _fused_res_rmsnorm_zc_kernel(
        X_ptr,
        R_ptr,
        W_ptr,
        H_ptr,
        Y_ptr,
        stride: tl.constexpr,
        N: tl.constexpr,
        eps: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK_N)
        mask = cols < N
        x = tl.load(X_ptr + row * stride + cols, mask=mask, other=0.0).to(tl.float32)
        r = tl.load(R_ptr + row * stride + cols, mask=mask, other=0.0).to(tl.float32)
        h = x + r
        tl.store(H_ptr + row * stride + cols, h, mask=mask)
        w = tl.load(W_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        var = tl.sum(h * h, axis=0) / N
        rstd = tl.rsqrt(var + eps)
        y = h * rstd * (1.0 + w)
        tl.store(Y_ptr + row * stride + cols, y, mask=mask)

    @triton.jit
    def _fused_swiglu_kernel(
        G_ptr,
        U_ptr,
        O_ptr,
        n_elements,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elements
        g = tl.load(G_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(U_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        out = (g * tl.sigmoid(g)) * u
        tl.store(O_ptr + offs, out, mask=mask)


def rmsnorm_zero_centered(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Qwen3.5 RMSNorm: ((x / rms(x)) * (1.0 + weight)).to(x.dtype)."""
    if _HAS_TRITON and x.is_cuda and x.shape[-1] <= 8192:
        orig_shape = x.shape
        x2d = x.contiguous().view(-1, orig_shape[-1])
        out = torch.empty_like(x2d)
        n = orig_shape[-1]
        block_n = triton.next_power_of_2(n)
        _rmsnorm_zc_kernel[(x2d.shape[0],)](x2d, weight.contiguous(), out, n, n, eps, BLOCK_N=block_n)
        return out.view(orig_shape)

    xf = x.float()
    normed = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (normed * (1.0 + weight.float())).type_as(x)


def fused_residual_rmsnorm(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused `(h = x + residual, y = rmsnorm_zero_centered(h, weight, eps))` in one memory pass."""
    if _HAS_TRITON and x.is_cuda and x.shape[-1] <= 8192:
        orig_shape = x.shape
        x2d = x.contiguous().view(-1, orig_shape[-1])
        r2d = residual.contiguous().view(-1, orig_shape[-1])
        h2d = torch.empty_like(x2d)
        y2d = torch.empty_like(x2d)
        n = orig_shape[-1]
        block_n = triton.next_power_of_2(n)
        _fused_res_rmsnorm_zc_kernel[(x2d.shape[0],)](
            x2d, r2d, weight.contiguous(), h2d, y2d, n, n, eps, BLOCK_N=block_n
        )
        return h2d.view(orig_shape), y2d.view(orig_shape)

    h = x + residual
    return h, rmsnorm_zero_centered(h, weight, eps)


def rmsnorm_gated(
    x: torch.Tensor,
    gate: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Qwen3.5 GDN output norm: RMSNorm(x) * weight * silu(gate)."""
    in_dtype = x.dtype
    xf = x.float()
    normed = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    out = (weight * normed.to(in_dtype)) * F.silu(gate.float())
    return out.to(in_dtype)


def fused_swiglu(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """Fused `silu(gate) * up`."""
    if _HAS_TRITON and gate.is_cuda:
        g = gate.contiguous()
        u = up.contiguous()
        out = torch.empty_like(g)
        n = g.numel()
        block = 1024
        grid = ((n + block - 1) // block,)
        _fused_swiglu_kernel[grid](g, u, out, n, BLOCK=block)
        return out
    return (F.silu(gate.float()) * up.float()).to(gate.dtype)
