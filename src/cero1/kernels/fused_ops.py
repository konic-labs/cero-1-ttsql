"""Fused zero-centered RMSNorm, residual+RMSNorm, gated RMSNorm, SwiGLU, and decode conv1d+SiLU."""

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
        row = tl.program_id(0).to(tl.int64)
        cols = tl.arange(0, BLOCK_N).to(tl.int64)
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
        ROUND_H_DTYPE: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        cols = tl.arange(0, BLOCK_N).to(tl.int64)
        mask = cols < N
        x = tl.load(X_ptr + row * stride + cols, mask=mask, other=0.0).to(tl.float32)
        r = tl.load(R_ptr + row * stride + cols, mask=mask, other=0.0).to(tl.float32)
        h = x + r
        tl.store(H_ptr + row * stride + cols, h, mask=mask)
        if ROUND_H_DTYPE == 1:
            h = h.to(tl.bfloat16, fp_downcast_rounding="rtne").to(tl.float32)
        elif ROUND_H_DTYPE == 2:
            h = h.to(tl.float16, fp_downcast_rounding="rtne").to(tl.float32)
        w = tl.load(W_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        var = tl.sum(h * h, axis=0) / N
        rstd = tl.rsqrt(var + eps)
        y = h * rstd * (1.0 + w)
        tl.store(Y_ptr + row * stride + cols, y, mask=mask)

    @triton.jit
    def _rmsnorm_gated_kernel(
        X_ptr,
        G_ptr,
        W_ptr,
        Y_ptr,
        stride_x: tl.constexpr,
        N: tl.constexpr,
        eps: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        cols = tl.arange(0, BLOCK_N).to(tl.int64)
        mask = cols < N
        x = tl.load(X_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
        g = tl.load(G_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(W_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        var = tl.sum(x * x, axis=0) / N
        rstd = tl.rsqrt(var + eps)
        silu_g = g * tl.sigmoid(g)
        y = (x * rstd * w) * silu_g
        tl.store(Y_ptr + row * stride_x + cols, y, mask=mask)

    @triton.jit
    def _fused_swiglu_kernel(
        G_ptr,
        U_ptr,
        O_ptr,
        n_elements,
        BLOCK: tl.constexpr,
    ):
        # int64 offsets: 250k tokens x 9216 hidden = 2.304e9 > 2^31-1.
        pid = tl.program_id(0).to(tl.int64)
        offs = pid * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        mask = offs < n_elements
        g = tl.load(G_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(U_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        out = (g * tl.sigmoid(g)) * u
        tl.store(O_ptr + offs, out, mask=mask)

    @triton.jit
    def _fused_swiglu_pair_kernel(
        GU_ptr,     # [rows, 2 * I] contiguous
        O_ptr,      # [rows, I] contiguous
        I: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        pid_c = tl.program_id(1).to(tl.int64)
        offs = pid_c * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        mask = offs < I
        base_gu = row * (2 * I)
        g = tl.load(GU_ptr + base_gu + offs, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(GU_ptr + base_gu + I + offs, mask=mask, other=0.0).to(tl.float32)
        out = (g * tl.sigmoid(g)) * u
        tl.store(O_ptr + row * I + offs, out, mask=mask)

    @triton.jit
    def _conv1d_silu_decode_k4_kernel(
        X_ptr,       # [B, C]
        State_ptr,   # [B, C, 3] mutated in-place
        W_ptr,       # [C, 4]
        Out_ptr,     # [B, C]
        stride_xb,
        stride_sb,
        stride_sc,
        stride_sk,
        stride_wc,
        stride_wk,
        stride_ob,
        C,
        BLOCK_C: tl.constexpr,
    ):
        b = tl.program_id(0).to(tl.int64)
        pid_c = tl.program_id(1).to(tl.int64)
        offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
        mask_c = offs_c < C

        s_base = State_ptr + b * stride_sb + offs_c * stride_sc
        s0 = tl.load(s_base + 0 * stride_sk, mask=mask_c, other=0.0).to(tl.float32)
        s1 = tl.load(s_base + 1 * stride_sk, mask=mask_c, other=0.0).to(tl.float32)
        s2 = tl.load(s_base + 2 * stride_sk, mask=mask_c, other=0.0).to(tl.float32)
        x_val = tl.load(X_ptr + b * stride_xb + offs_c, mask=mask_c, other=0.0)
        x_f = x_val.to(tl.float32)

        # Shift causal conv window in-place: [s0, s1, s2] -> [s1, s2, x_val]
        tl.store(s_base + 0 * stride_sk, s1, mask=mask_c)
        tl.store(s_base + 1 * stride_sk, s2, mask=mask_c)
        tl.store(s_base + 2 * stride_sk, x_val, mask=mask_c)

        w_base = W_ptr + offs_c * stride_wc
        w0 = tl.load(w_base + 0 * stride_wk, mask=mask_c, other=0.0).to(tl.float32)
        w1 = tl.load(w_base + 1 * stride_wk, mask=mask_c, other=0.0).to(tl.float32)
        w2 = tl.load(w_base + 2 * stride_wk, mask=mask_c, other=0.0).to(tl.float32)
        w3 = tl.load(w_base + 3 * stride_wk, mask=mask_c, other=0.0).to(tl.float32)

        acc = w0 * s0 + w1 * s1 + w2 * s2 + w3 * x_f
        out = acc * tl.sigmoid(acc)
        tl.store(Out_ptr + b * stride_ob + offs_c, out, mask=mask_c)



    @triton.jit
    def _varlen_conv1d_silu_k4_kernel(
        X_ptr,       # [T, C] contiguous
        State_ptr,   # [B, C, 3] mutated in-place
        W_ptr,       # [C, 4] contiguous
        Cu_ptr,      # [B + 1] int64
        Out_ptr,     # [T, C] contiguous
        stride_xt,
        stride_sb,
        stride_sc,
        stride_sk,
        stride_wc,
        stride_wk,
        stride_ot,
        C,
        BLOCK_C: tl.constexpr,
    ):
        b = tl.program_id(0).to(tl.int64)
        pid_c = tl.program_id(1).to(tl.int64)
        offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
        mask_c = offs_c < C

        start = tl.load(Cu_ptr + b).to(tl.int64)
        end = tl.load(Cu_ptr + b + 1).to(tl.int64)

        s_base = State_ptr + b * stride_sb + offs_c * stride_sc
        s0 = tl.load(s_base + 0 * stride_sk, mask=mask_c, other=0.0).to(tl.float32)
        s1 = tl.load(s_base + 1 * stride_sk, mask=mask_c, other=0.0).to(tl.float32)
        s2 = tl.load(s_base + 2 * stride_sk, mask=mask_c, other=0.0).to(tl.float32)

        w_base = W_ptr + offs_c * stride_wc
        w0 = tl.load(w_base + 0 * stride_wk, mask=mask_c, other=0.0).to(tl.float32)
        w1 = tl.load(w_base + 1 * stride_wk, mask=mask_c, other=0.0).to(tl.float32)
        w2 = tl.load(w_base + 2 * stride_wk, mask=mask_c, other=0.0).to(tl.float32)
        w3 = tl.load(w_base + 3 * stride_wk, mask=mask_c, other=0.0).to(tl.float32)

        for t in range(start, end):
            x_f = tl.load(X_ptr + t * stride_xt + offs_c, mask=mask_c, other=0.0).to(tl.float32)
            acc = w0 * s0 + w1 * s1 + w2 * s2 + w3 * x_f
            out = acc / (1.0 + tl.extra.cuda.libdevice.exp(-acc))
            tl.store(Out_ptr + t * stride_ot + offs_c, out, mask=mask_c)
            s0 = s1
            s1 = s2
            s2 = x_f

        tl.store(s_base + 0 * stride_sk, s0, mask=mask_c)
        tl.store(s_base + 1 * stride_sk, s1, mask=mask_c)
        tl.store(s_base + 2 * stride_sk, s2, mask=mask_c)


def rmsnorm_zero_centered(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Zero-centered RMSNorm: ((x / rms(x)) * (1.0 + weight)).to(x.dtype)."""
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
    *,
    round_residual: bool = False,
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
        round_mode = 0
        if round_residual:
            round_mode = 1 if x.dtype == torch.bfloat16 else (2 if x.dtype == torch.float16 else 0)
        _fused_res_rmsnorm_zc_kernel[(x2d.shape[0],)](
            x2d, r2d, weight.contiguous(), h2d, y2d, n, n, eps, BLOCK_N=block_n, ROUND_H_DTYPE=round_mode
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
    """Gated DeltaNet output norm: RMSNorm(x) * weight * silu(gate) in a single fused kernel on CUDA."""
    if _HAS_TRITON and x.is_cuda and x.shape[-1] <= 4096:
        orig_shape = x.shape
        x2d = x.contiguous().view(-1, orig_shape[-1])
        g2d = gate.contiguous().view(-1, orig_shape[-1])
        out = torch.empty_like(x2d)
        n = orig_shape[-1]
        block_n = triton.next_power_of_2(n)
        _rmsnorm_gated_kernel[(x2d.shape[0],)](
            x2d, g2d, weight.contiguous(), out, n, n, eps, BLOCK_N=block_n
        )
        return out.view(orig_shape)

    in_dtype = x.dtype
    xf = x.float()
    normed = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    out = (weight * normed.to(in_dtype)) * F.silu(gate.float())
    return out.to(in_dtype)


def fused_swiglu(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """Fused `silu(gate) * up` with int64 element indexing for 250k+ token prompts."""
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


def fused_swiglu_pair(gate_up: torch.Tensor) -> torch.Tensor:
    """Fused `silu(gate_up[..., :I]) * gate_up[..., I:]` with zero intermediate split copies."""
    orig_shape = gate_up.shape
    half = orig_shape[-1] // 2
    if _HAS_TRITON and gate_up.is_cuda:
        gu2d = gate_up.contiguous().view(-1, half * 2)
        rows = gu2d.shape[0]
        out = torch.empty((rows, half), device=gate_up.device, dtype=gate_up.dtype)
        block = 1024
        grid = (rows, (half + block - 1) // block)
        _fused_swiglu_pair_kernel[grid](gu2d, out, I=half, BLOCK=block)
        return out.view(*orig_shape[:-1], half)
    g, u = torch.chunk(gate_up, 2, dim=-1)
    return (F.silu(g.float()) * u.float()).to(gate_up.dtype)


def conv1d_silu_decode_step(
    x_bc: torch.Tensor,
    conv_state: torch.Tensor,
    weight: torch.Tensor,
) -> torch.Tensor:
    """Single-token causal depthwise conv1d + SiLU updating `conv_state` [B, C, K-1] in-place."""
    B, C = x_bc.shape
    K = weight.shape[-1]
    if _HAS_TRITON and x_bc.is_cuda and K == 4 and conv_state.shape[-1] == 3:
        xc = x_bc.contiguous()
        w2 = weight[:, 0, :].contiguous()
        out = torch.empty_like(xc)
        block_c = 256
        grid = (B, (C + block_c - 1) // block_c)
        _conv1d_silu_decode_k4_kernel[grid](
            xc,
            conv_state,
            w2,
            out,
            xc.stride(0),
            conv_state.stride(0),
            conv_state.stride(1),
            conv_state.stride(2),
            w2.stride(0),
            w2.stride(1),
            out.stride(0),
            C,
            BLOCK_C=block_c,
            num_warps=4,
        )
        return out

    # Exact PyTorch fallback (CPU or K != 4)
    k_minus_1 = K - 1
    cat = torch.cat([conv_state, x_bc.unsqueeze(-1)], dim=-1)  # [B, C, K]
    conv_state.copy_(cat[:, :, -k_minus_1:])
    w = weight.squeeze(1)  # [C, K]
    acc = (cat.float() * w.float().unsqueeze(0)).sum(dim=-1)
    return F.silu(acc).to(x_bc.dtype)


def varlen_conv1d_silu(
    x_tc: torch.Tensor,
    conv_state: torch.Tensor,
    weight: torch.Tensor,
    cu_seqlens: torch.Tensor,
) -> torch.Tensor:
    """Packed varlen causal depthwise conv1d + SiLU updating `conv_state` [B, C, K-1] in-place.

    Args:
      x_tc:       [T, C] packed tokens across B sequences
      conv_state: [B, C, K-1] updated in-place to each sequence's final K-1 inputs
      weight:     [C, 1, K] conv1d weights
      cu_seqlens: [B + 1] int64 cumulative token offsets
    """
    T, C = x_tc.shape
    B = conv_state.shape[0]
    K = weight.shape[-1]
    if _HAS_TRITON and x_tc.is_cuda and K == 4 and conv_state.shape[-1] == 3:
        xc = x_tc.contiguous()
        w2 = weight[:, 0, :].contiguous()
        out = torch.empty_like(xc)
        block_c = 256
        grid = (B, (C + block_c - 1) // block_c)
        _varlen_conv1d_silu_k4_kernel[grid](
            xc,
            conv_state,
            w2,
            cu_seqlens,
            out,
            xc.stride(0),
            conv_state.stride(0),
            conv_state.stride(1),
            conv_state.stride(2),
            w2.stride(0),
            w2.stride(1),
            out.stride(0),
            C,
            BLOCK_C=block_c,
            num_warps=4,
        )
        return out

    # Exact PyTorch fallback (CPU or K != 4)
    k_minus_1 = K - 1
    out = torch.empty_like(x_tc)
    cu = cu_seqlens.tolist()
    for b_idx in range(B):
        s, e = cu[b_idx], cu[b_idx + 1]
        seq_len = e - s
        if seq_len <= 0:
            continue
        x_bcs = x_tc[s:e].transpose(0, 1).unsqueeze(0)  # [1, C, L]
        cat = torch.cat([conv_state[b_idx : b_idx + 1], x_bcs], dim=-1)
        conv_state[b_idx].copy_(cat[0, :, -k_minus_1:])
        y = F.conv1d(cat.to(weight.dtype), weight, bias=None, padding=0, groups=weight.shape[0])
        y = F.silu(y[0, :, -seq_len:].float()).to(x_tc.dtype).transpose(0, 1)
        out[s:e] = y
    return out
