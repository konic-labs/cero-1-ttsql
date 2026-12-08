"""Public Triton kernels with exact PyTorch CPU/CUDA fallbacks for Cero-1."""

from cero1.kernels.fused_ops import (
    fused_residual_rmsnorm,
    fused_swiglu,
    rmsnorm_gated,
    rmsnorm_zero_centered,
)
from cero1.kernels.gdn_decode import gdn_decode_step
from cero1.kernels.lm_head_sampler import fused_lm_head_sample
from cero1.kernels.shared_prefix_attn import shared_prefix_attention

__all__ = [
    "rmsnorm_zero_centered",
    "fused_residual_rmsnorm",
    "rmsnorm_gated",
    "fused_swiglu",
    "gdn_decode_step",
    "shared_prefix_attention",
    "fused_lm_head_sample",
]
