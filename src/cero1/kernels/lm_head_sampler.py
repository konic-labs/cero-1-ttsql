"""Fused 248k LM-head projection + greedy / top-k / top-p sampler.

Avoids materializing large intermediate logit tensors across long sequences and uses a
split-vocab Triton GEMV+argmax fast path on CUDA for greedy single/small-batch decode.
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
    def _lm_head_argmax_chunk_kernel(
        H_ptr,  # [B, D]
        W_ptr,  # [V, D]
        Val_ptr,  # [B, N_CHUNKS] fp32
        Idx_ptr,  # [B, N_CHUNKS] int32
        stride_hb,
        stride_wv,
        V,
        D: tl.constexpr,
        BLOCK_V: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid_v = tl.program_id(0)
        pid_b = tl.program_id(1)

        offs_v = pid_v * BLOCK_V + tl.arange(0, BLOCK_V)
        mask_v = offs_v < V
        acc = tl.zeros([BLOCK_V], dtype=tl.float32)

        for k in range(0, D, BLOCK_D):
            offs_d = k + tl.arange(0, BLOCK_D)
            mask_d = offs_d < D
            h = tl.load(H_ptr + pid_b * stride_hb + offs_d, mask=mask_d, other=0.0).to(tl.float32)
            w = tl.load(
                W_ptr + offs_v[:, None] * stride_wv + offs_d[None, :],
                mask=mask_v[:, None] & mask_d[None, :],
                other=0.0,
            ).to(tl.float32)
            acc += tl.sum(w * h[None, :], axis=1)

        acc = tl.where(mask_v, acc, float("-inf"))
        max_val = tl.max(acc, axis=0)
        # First index achieving max_val inside the tile
        is_max = acc == max_val
        best_local = tl.min(tl.where(is_max, offs_v, V), axis=0)

        n_chunks = tl.num_programs(0)
        tl.store(Val_ptr + pid_b * n_chunks + pid_v, max_val)
        tl.store(Idx_ptr + pid_b * n_chunks + pid_v, best_local.to(tl.int32))


def _greedy_triton(hidden: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Chunked fused GEMV + argmax returning [B] int64 token IDs with ~0 logit VRAM."""
    B, D = hidden.shape
    V = weight.shape[0]
    block_v = 64
    block_d = 128
    n_chunks = (V + block_v - 1) // block_v
    vals = torch.empty((B, n_chunks), device=hidden.device, dtype=torch.float32)
    idxs = torch.empty((B, n_chunks), device=hidden.device, dtype=torch.int32)
    _lm_head_argmax_chunk_kernel[(n_chunks, B)](
        hidden.contiguous(),
        weight.contiguous(),
        vals,
        idxs,
        hidden.stride(0),
        weight.stride(0),
        V,
        D=D,
        BLOCK_V=block_v,
        BLOCK_D=block_d,
    )
    best_chunk = vals.argmax(dim=-1)
    return idxs.gather(dim=-1, index=best_chunk.unsqueeze(-1)).squeeze(-1).to(torch.long)


def _sample_from_logits(
    logits: torch.Tensor,
    *,
    temperature: float = 0.0,
    top_k: int = 0,
    top_p: float = 1.0,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    if temperature <= 0.0:
        return logits.argmax(dim=-1)
    scaled = logits.float() / float(temperature)
    if top_k > 0 and top_k < scaled.shape[-1]:
        top_vals, top_idx = torch.topk(scaled, k=top_k, dim=-1)
        probs = F.softmax(top_vals, dim=-1)
        if 0.0 < top_p < 1.0:
            cum = probs.cumsum(dim=-1)
            keep = (cum - probs) <= top_p
            probs = probs * keep
            probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        pick = torch.multinomial(probs, num_samples=1, generator=generator)
        return top_idx.gather(-1, pick).squeeze(-1)

    if 0.0 < top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(scaled, descending=True, dim=-1)
        probs = F.softmax(sorted_logits, dim=-1)
        cum = probs.cumsum(dim=-1)
        keep = (cum - probs) <= top_p
        probs = probs * keep
        probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        pick = torch.multinomial(probs, num_samples=1, generator=generator)
        return sorted_idx.gather(-1, pick).squeeze(-1)

    probs = F.softmax(scaled, dim=-1)
    return torch.multinomial(probs, num_samples=1, generator=generator).squeeze(-1)


def fused_lm_head_sample(
    hidden: torch.Tensor,
    lm_head_weight: torch.Tensor,
    *,
    temperature: float = 0.0,
    top_k: int = 0,
    top_p: float = 1.0,
    generator: torch.Generator | None = None,
    vocab_chunk: int = 32768,
) -> torch.Tensor:
    """Project final-token hidden states `[B, D]` through LM head `[V, D]` and sample `[B]` token IDs."""
    B = hidden.shape[0]
    V = lm_head_weight.shape[0]

    # Fast fused Triton GEMV+argmax on CUDA for B=1 decode (reads W once, zero [1, 248320] allocation).
    # For B >= 2, chunked cuBLAS GEMM below reads the 248k weight matrix once across all B rows.
    if _HAS_TRITON and hidden.is_cuda and temperature <= 0.0 and B == 1 and lm_head_weight.dtype in (
        torch.bfloat16,
        torch.float16,
        torch.float32,
    ):
        return _greedy_triton(hidden, lm_head_weight)

    if temperature <= 0.0 and V > vocab_chunk:
        # Chunked greedy argmax keeps peak logit memory tiny even on CPU / large B.
        best_val = torch.full((B,), float("-inf"), device=hidden.device, dtype=torch.float32)
        best_idx = torch.zeros((B,), device=hidden.device, dtype=torch.long)
        for start in range(0, V, vocab_chunk):
            end = min(V, start + vocab_chunk)
            logits_c = F.linear(hidden, lm_head_weight[start:end]).float()
            c_val, c_idx = logits_c.max(dim=-1)
            better = c_val > best_val
            best_val = torch.where(better, c_val, best_val)
            best_idx = torch.where(better, c_idx + start, best_idx)
        return best_idx

    logits = F.linear(hidden, lm_head_weight)
    return _sample_from_logits(
        logits, temperature=temperature, top_k=top_k, top_p=top_p, generator=generator
    )
