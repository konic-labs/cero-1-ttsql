"""Public Triton kernels with exact PyTorch CPU/CUDA fallbacks for Cero-1."""

from cero1.kernels.fused_ops import (
    conv1d_silu_decode_step,
    fused_residual_rmsnorm,
    fused_swiglu,
    rmsnorm_gated,
    rmsnorm_zero_centered,
)
from cero1.kernels.gdn_decode import gdn_decode_step
from cero1.kernels.int8_linear import int8_weight_only_linear
from cero1.kernels.lm_head_sampler import fused_lm_head_sample
from cero1.kernels.shared_prefix_attn import shared_prefix_attention

__all__ = [
    "rmsnorm_zero_centered",
    "fused_residual_rmsnorm",
    "rmsnorm_gated",
    "fused_swiglu",
    "conv1d_silu_decode_step",
    "gdn_decode_step",
    "int8_weight_only_linear",
    "shared_prefix_attention",
    "fused_lm_head_sample",
]
