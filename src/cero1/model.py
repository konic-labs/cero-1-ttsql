"""Clean-room standalone PyTorch + Triton implementation of Cero-1, a 4B hybrid model.

Loads weights directly from Hugging Face safetensors checkpoints (either full multimodal
`model.language_model.*` checkpoints or exported text-only `model.*` checkpoints) with
zero `transformers` runtime dependency. Supports BF16/FP32 and stock per-channel INT8 weights.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open

from cero1.cache import HybridDecodeCache
from cero1.config import Qwen35Config
from cero1.kernels.fused_ops import (
    conv1d_silu_decode_step,
    fused_residual_rmsnorm,
    fused_swiglu,
    fused_swiglu_pair,
    rmsnorm_gated,
    rmsnorm_zero_centered,
)
from cero1.kernels.gdn_decode import gdn_decode_step, gdn_decode_step_fused
from cero1.kernels.int8_linear import int8_weight_only_linear
from cero1.kernels.shared_prefix_attn import shared_prefix_attention


_SLOW_PREFILL_WARNED = False


def _warn_slow_prefill(err: Exception) -> None:
    """The exact per-token loop gives the same tokens but is 20 to 40 times slower on long prompts. Say it once."""
    global _SLOW_PREFILL_WARNED
    if not _SLOW_PREFILL_WARNED:
        _SLOW_PREFILL_WARNED = True
        import sys

        print(
            f"cero1: fast GatedDeltaNet prefill unavailable ({type(err).__name__}: {err}); using the exact per-token loop, "
            "which is much slower on long prompts. Install it with: pip install 'fla-core>=0.6.1'",
            file=sys.stderr,
            flush=True,
        )


class StockInt8Linear(nn.Module):
    """Plain per-channel symmetric INT8 weight-only linear layer (stock 8-bit mode)."""

    def __init__(self, in_features: int, out_features: int) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.register_buffer("qweight", torch.empty((out_features, in_features), dtype=torch.int8))
        self.register_buffer("scale", torch.empty((out_features, 1), dtype=torch.float32))

    @classmethod
    def from_linear(cls, linear: nn.Linear) -> "StockInt8Linear":
        w = linear.weight.detach().float()
        max_abs = w.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
        scale = max_abs / torch.tensor(127.0, device=w.device, dtype=torch.float32)
        qw = torch.round(w / scale).clamp(-127, 127).to(torch.int8)
        mod = cls.__new__(cls)
        nn.Module.__init__(mod)
        mod.in_features = linear.in_features
        mod.out_features = linear.out_features
        mod.register_buffer("qweight", qw.contiguous())
        mod.register_buffer("scale", scale.contiguous())
        return mod

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return int8_weight_only_linear(x, self.qweight, self.scale)


class RotaryEmbedding(nn.Module):
    def __init__(self, config: Qwen35Config) -> None:
        super().__init__()
        dim = config.rotary_dim
        inv_freq = 1.0 / (config.rope_theta ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, position_ids: torch.Tensor, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        # position_ids: [B, S] -> cos, sin: [B, 1, S, rotary_dim]
        freqs = position_ids.unsqueeze(-1).float() * self.inv_freq.to(position_ids.device)
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos().to(dtype).unsqueeze(1), emb.sin().to(dtype).unsqueeze(1)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    h = x.shape[-1] // 2
    return torch.cat((-x[..., h:], x[..., :h]), dim=-1)


def apply_partial_rope(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    rdim = cos.shape[-1]
    q_rot, q_pass = q[..., :rdim], q[..., rdim:]
    k_rot, k_pass = k[..., :rdim], k[..., rdim:]
    q_out = torch.cat(((q_rot * cos) + (_rotate_half(q_rot) * sin), q_pass), dim=-1)
    k_out = torch.cat(((k_rot * cos) + (_rotate_half(k_rot) * sin), k_pass), dim=-1)
    return q_out, k_out


class GatedDeltaNetLayer(nn.Module):
    def __init__(self, config: Qwen35Config, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.num_k_heads = config.linear_num_key_heads
        self.num_v_heads = config.linear_num_value_heads
        self.head_k_dim = config.linear_key_head_dim
        self.head_v_dim = config.linear_value_head_dim
        self.key_dim = config.linear_key_dim
        self.value_dim = config.linear_value_dim
        self.conv_kernel = config.linear_conv_kernel_dim
        self.eps = config.rms_norm_eps

        self.qkv_dim = config.linear_qkv_dim
        self.in_proj_qkv = nn.Linear(config.hidden_size, config.linear_qkv_dim, bias=False)
        self.in_proj_z = nn.Linear(config.hidden_size, self.value_dim, bias=False)
        self.in_proj_b = nn.Linear(config.hidden_size, self.num_v_heads, bias=False)
        self.in_proj_a = nn.Linear(config.hidden_size, self.num_v_heads, bias=False)
        self.in_proj_all: nn.Module | None = None
        self.conv1d = nn.Conv1d(
            config.linear_qkv_dim,
            config.linear_qkv_dim,
            kernel_size=self.conv_kernel,
            groups=config.linear_qkv_dim,
            bias=False,
        )
        self.A_log = nn.Parameter(torch.zeros(self.num_v_heads))
        self.dt_bias = nn.Parameter(torch.ones(self.num_v_heads))
        self.norm_weight = nn.Parameter(torch.ones(self.head_v_dim))
        self.out_proj = nn.Linear(self.value_dim, config.hidden_size, bias=False)

    def fuse_projections(self) -> None:
        if self.in_proj_all is not None:
            return
        w_all = torch.cat(
            [self.in_proj_qkv.weight, self.in_proj_z.weight, self.in_proj_b.weight, self.in_proj_a.weight],
            dim=0,
        ).contiguous()
        with torch.device("meta"):
            fused = nn.Linear(w_all.shape[1], w_all.shape[0], bias=False)
        fused.weight = nn.Parameter(w_all, requires_grad=False)
        self.in_proj_all = fused
        self.in_proj_qkv = None  # type: ignore[assignment]
        self.in_proj_z = None  # type: ignore[assignment]
        self.in_proj_b = None  # type: ignore[assignment]
        self.in_proj_a = None  # type: ignore[assignment]

    def _conv1d_cached(self, x_bcs: torch.Tensor, conv_state: torch.Tensor) -> torch.Tensor:
        """Apply exact causal depthwise conv1d + SiLU updating `conv_state` [B, C, K-1] in-place."""
        seq_len = x_bcs.shape[-1]
        if seq_len == 1:
            return conv1d_silu_decode_step(x_bcs[:, :, 0], conv_state, self.conv1d.weight).unsqueeze(-1)
        k_minus_1 = self.conv_kernel - 1
        cat = torch.cat([conv_state, x_bcs], dim=-1)  # [B, C, K-1 + S]
        conv_state.copy_(cat[:, :, -k_minus_1:])
        w = self.conv1d.weight  # [C, 1, K]
        out = F.conv1d(cat.to(w.dtype), w, bias=None, padding=0, groups=w.shape[0])
        out = F.silu(out[:, :, -seq_len:].float()).to(x_bcs.dtype)
        return out

    def forward(self, hidden_states: torch.Tensor, cache: HybridDecodeCache) -> torch.Tensor:
        B, S, _ = hidden_states.shape
        if self.in_proj_all is not None:
            proj = self.in_proj_all(hidden_states)
            qkv_t, z_t, b, a = torch.split(
                proj, [self.qkv_dim, self.value_dim, self.num_v_heads, self.num_v_heads], dim=-1
            )
            qkv = qkv_t.transpose(1, 2)
            z = z_t.view(B, S, self.num_v_heads, self.head_v_dim)
        else:
            qkv = self.in_proj_qkv(hidden_states).transpose(1, 2)  # [B, C, S]
            z = self.in_proj_z(hidden_states).view(B, S, self.num_v_heads, self.head_v_dim)
            b = self.in_proj_b(hidden_states)
            a = self.in_proj_a(hidden_states)

        qkv = self._conv1d_cached(qkv, cache.conv_states[self.layer_idx]).transpose(1, 2)
        q, k, v = torch.split(qkv, [self.key_dim, self.key_dim, self.value_dim], dim=-1)
        q = q.view(B, S, self.num_k_heads, self.head_k_dim)
        k = k.view(B, S, self.num_k_heads, self.head_k_dim)
        v = v.view(B, S, self.num_v_heads, self.head_v_dim)

        state = cache.gdn_states[self.layer_idx]
        if S == 1:
            core_out = gdn_decode_step_fused(q, k, v, a, b, self.A_log, self.dt_bias, state)
        else:
            beta = b.sigmoid()
            g = -self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias.float())
            # Prefill path: use FLA chunk_gated_delta_rule on CUDA if available, else exact step loop.
            used_fla = False
            if q.is_cuda:
                try:
                    from fla.ops.gated_delta_rule import chunk_gated_delta_rule

                    core_out, final_state = chunk_gated_delta_rule(
                        q,
                        k,
                        v,
                        g=g,
                        beta=beta,
                        initial_state=state,
                        output_final_state=True,
                        use_qk_l2norm_in_kernel=True,
                    )
                    state.copy_(final_state.to(torch.float32))
                    used_fla = True
                except Exception as e:
                    used_fla = False
                    _warn_slow_prefill(e)
            if not used_fla:
                outs = []
                for t in range(S):
                    outs.append(
                        gdn_decode_step(
                            q[:, t : t + 1],
                            k[:, t : t + 1],
                            v[:, t : t + 1],
                            g[:, t : t + 1],
                            beta[:, t : t + 1],
                            state,
                        )
                    )
                core_out = torch.cat(outs, dim=1)

        normed = rmsnorm_gated(
            core_out.reshape(-1, self.head_v_dim), z.reshape(-1, self.head_v_dim), self.norm_weight, self.eps
        )
        return self.out_proj(normed.view(B, S, self.value_dim))


class GatedAttentionLayer(nn.Module):
    def __init__(self, config: Qwen35Config, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.scaling = self.head_dim**-0.5
        self.eps = config.rms_norm_eps

        self.q_out_dim = self.num_heads * self.head_dim * 2
        self.kv_out_dim = self.num_kv_heads * self.head_dim
        self.q_proj = nn.Linear(config.hidden_size, self.q_out_dim, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, self.kv_out_dim, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, self.kv_out_dim, bias=False)
        self.qkv_proj: nn.Module | None = None
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, config.hidden_size, bias=False)
        self.q_norm_weight = nn.Parameter(torch.zeros(self.head_dim))
        self.k_norm_weight = nn.Parameter(torch.zeros(self.head_dim))

    def fuse_projections(self) -> None:
        if self.qkv_proj is not None:
            return
        w_all = torch.cat([self.q_proj.weight, self.k_proj.weight, self.v_proj.weight], dim=0).contiguous()
        with torch.device("meta"):
            fused = nn.Linear(w_all.shape[1], w_all.shape[0], bias=False)
        fused.weight = nn.Parameter(w_all, requires_grad=False)
        self.qkv_proj = fused
        self.q_proj = None  # type: ignore[assignment]
        self.k_proj = None  # type: ignore[assignment]
        self.v_proj = None  # type: ignore[assignment]

    def forward(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        cache: HybridDecodeCache,
    ) -> torch.Tensor:
        B, S, _ = hidden_states.shape
        if self.qkv_proj is not None:
            qkv = self.qkv_proj(hidden_states)
            q_raw, k_raw, v_raw = torch.split(qkv, [self.q_out_dim, self.kv_out_dim, self.kv_out_dim], dim=-1)
        else:
            q_raw = self.q_proj(hidden_states)
            k_raw = self.k_proj(hidden_states)
            v_raw = self.v_proj(hidden_states)

        q_and_gate = q_raw.view(B, S, self.num_heads, self.head_dim * 2)
        q, gate = torch.chunk(q_and_gate, 2, dim=-1)
        gate = gate.reshape(B, S, self.num_heads * self.head_dim)

        q = rmsnorm_zero_centered(q, self.q_norm_weight, self.eps).transpose(1, 2)  # [B, H_q, S, D]
        k = rmsnorm_zero_centered(
            k_raw.view(B, S, self.num_kv_heads, self.head_dim),
            self.k_norm_weight,
            self.eps,
        ).transpose(1, 2)
        v = v_raw.view(B, S, self.num_kv_heads, self.head_dim).transpose(1, 2)

        q, k = apply_partial_rope(q, k, cos, sin)
        k_priv, v_priv = cache.append_kv(self.layer_idx, k, v)
        k_shared = cache.shared_k.get(self.layer_idx)
        v_shared = cache.shared_v.get(self.layer_idx)

        priv_mask = cache.priv_valid_mask[:, : k_priv.shape[2]] if cache.priv_valid_mask is not None else None
        attn_out = shared_prefix_attention(
            q,
            k_shared,
            v_shared,
            k_priv,
            v_priv,
            scale=self.scaling,
            causal_priv=True,
            priv_valid_mask=priv_mask,
        )
        attn_out = attn_out.transpose(1, 2).reshape(B, S, self.num_heads * self.head_dim)
        attn_out = attn_out * torch.sigmoid(gate)
        return self.o_proj(attn_out)


class SwiGLUMLP(nn.Module):
    def __init__(self, config: Qwen35Config) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.gate_up_proj: nn.Module | None = None
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)

    def fuse_projections(self) -> None:
        if self.gate_up_proj is not None:
            return
        w_all = torch.cat([self.gate_proj.weight, self.up_proj.weight], dim=0).contiguous()
        with torch.device("meta"):
            fused = nn.Linear(w_all.shape[1], w_all.shape[0], bias=False)
        fused.weight = nn.Parameter(w_all, requires_grad=False)
        self.gate_up_proj = fused
        self.gate_proj = None  # type: ignore[assignment]
        self.up_proj = None  # type: ignore[assignment]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.gate_up_proj is not None:
            return self.down_proj(fused_swiglu_pair(self.gate_up_proj(x)))
        return self.down_proj(fused_swiglu(self.gate_proj(x), self.up_proj(x)))


class DecoderBlock(nn.Module):
    def __init__(self, config: Qwen35Config, layer_idx: int) -> None:
        super().__init__()
        self.layer_type = config.layer_types[layer_idx]
        self.eps = config.rms_norm_eps
        self.input_layernorm_weight = nn.Parameter(torch.zeros(config.hidden_size))
        self.post_attention_layernorm_weight = nn.Parameter(torch.zeros(config.hidden_size))
        if self.layer_type == "linear_attention":
            self.mixer: nn.Module = GatedDeltaNetLayer(config, layer_idx)
        else:
            self.mixer = GatedAttentionLayer(config, layer_idx)
        self.mlp = SwiGLUMLP(config)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        cache: HybridDecodeCache,
    ) -> torch.Tensor:
        normed = rmsnorm_zero_centered(hidden_states, self.input_layernorm_weight, self.eps)
        if self.layer_type == "linear_attention":
            mixed = self.mixer(normed, cache)
        else:
            mixed = self.mixer(normed, cos, sin, cache)
        hidden_states, post_normed = fused_residual_rmsnorm(
            mixed, hidden_states, self.post_attention_layernorm_weight, self.eps
        )
        return hidden_states + self.mlp(post_normed)


class CeroQwen35Model(nn.Module):
    """Standalone inference-only Cero-1 text model (4B hybrid)."""

    def __init__(self, config: Qwen35Config) -> None:
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList([DecoderBlock(config, i) for i in range(config.num_hidden_layers)])
        self.norm_weight = nn.Parameter(torch.zeros(config.hidden_size))
        self.rotary_emb = RotaryEmbedding(config)
        self._lm_head_weight: nn.Parameter | None = None

    @property
    def lm_head_weight(self) -> torch.Tensor:
        if self._lm_head_weight is not None:
            return self._lm_head_weight
        return self.embed_tokens.weight

    @torch.no_grad()
    def forward_hidden(
        self,
        input_ids: torch.Tensor,
        cache: HybridDecodeCache,
        *,
        prefill_chunk: int = 32768,
        last_only: bool = False,
    ) -> torch.Tensor:
        """Run one prefill or decode step through all layers and advance `cache.priv_len`."""
        B, S = input_ids.shape
        if S > prefill_chunk > 0:
            chunks = []
            for s0 in range(0, S, prefill_chunk):
                s1 = min(S, s0 + prefill_chunk)
                h_c = self.forward_hidden(input_ids[:, s0:s1], cache, prefill_chunk=prefill_chunk, last_only=False)
                if last_only:
                    if s1 == S:
                        return h_c[:, -1:, :]
                else:
                    chunks.append(h_c)
            return torch.cat(chunks, dim=1)
        if cache.pos_offsets is not None:
            pos_ids = cache.pos_offsets.unsqueeze(1) + torch.arange(
                S, device=input_ids.device, dtype=torch.long
            ).unsqueeze(0)
        else:
            start_pos = cache.seq_len
            pos_ids = (
                (torch.arange(S, device=input_ids.device, dtype=torch.long) + start_pos).unsqueeze(0).expand(B, -1)
            )

        if cache.priv_valid_mask is not None:
            cache.priv_valid_mask[:, cache.priv_len : cache.priv_len + S] = True
        hidden = self.embed_tokens(input_ids)
        cos, sin = self.rotary_emb(pos_ids, hidden.dtype)
        for layer in self.layers:
            hidden = layer(hidden, cos, sin, cache)
        hidden = rmsnorm_zero_centered(hidden, self.norm_weight, self.config.rms_norm_eps)
        cache.advance(S)
        return hidden[:, -1:, :] if last_only else hidden

    def fuse_projections(self) -> None:
        """Pack per-layer input projections (QKV, GDN in_proj, MLP gate+up) to reduce decode kernel launches."""
        for layer in self.layers:
            layer.mixer.fuse_projections()
            layer.mlp.fuse_projections()

    @staticmethod
    def _quantize_block_int8(layer: DecoderBlock) -> None:
        if isinstance(layer.mixer, GatedDeltaNetLayer):
            names = (
                ("in_proj_all", "out_proj")
                if layer.mixer.in_proj_all is not None
                else ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a", "out_proj")
            )
            for name in names:
                setattr(layer.mixer, name, StockInt8Linear.from_linear(getattr(layer.mixer, name)))
        else:
            names = (
                ("qkv_proj", "o_proj")
                if layer.mixer.qkv_proj is not None
                else ("q_proj", "k_proj", "v_proj", "o_proj")
            )
            for name in names:
                setattr(layer.mixer, name, StockInt8Linear.from_linear(getattr(layer.mixer, name)))
        mlp_names = (
            ("gate_up_proj", "down_proj")
            if layer.mlp.gate_up_proj is not None
            else ("gate_proj", "up_proj", "down_proj")
        )
        for name in mlp_names:
            setattr(layer.mlp, name, StockInt8Linear.from_linear(getattr(layer.mlp, name)))

    def quantize_int8_stock(self) -> None:
        """Apply stock per-channel INT8 weight-only quantization to all linear layers."""
        for layer in self.layers:
            self._quantize_block_int8(layer)

    @staticmethod
    def _strip_prefix(k: str) -> str:
        if k.startswith("model.language_model."):
            return k[len("model.language_model.") :]
        if k.startswith("model."):
            return k[len("model.") :]
        return k

    @staticmethod
    def _as_param(t: torch.Tensor, *, dtype: torch.dtype, clone: bool = False) -> nn.Parameter:
        out = t.to(dtype=dtype)
        if clone and out is t:
            out = out.clone()
        return nn.Parameter(out, requires_grad=False)

    @classmethod
    def from_hf_state_dict(
        cls,
        config: Qwen35Config,
        state_dict: dict[str, torch.Tensor],
        *,
        dtype: torch.dtype = torch.bfloat16,
    ) -> "CeroQwen35Model":
        """Load directly from a Hugging Face state dict, in its text-only or full multimodal layout."""
        normed_sd = {cls._strip_prefix(k): v for k, v in state_dict.items()}
        target_dev = normed_sd["embed_tokens.weight"].device
        with torch.device("meta"):
            model = cls(config)
        model.rotary_emb = RotaryEmbedding(config).to(device=target_dev, dtype=dtype)

        with torch.no_grad():
            model.embed_tokens.weight = cls._as_param(normed_sd["embed_tokens.weight"], dtype=dtype, clone=True)
            model.norm_weight = cls._as_param(normed_sd["norm.weight"], dtype=dtype, clone=True)
            if "lm_head.weight" in normed_sd and not config.tie_word_embeddings:
                model._lm_head_weight = cls._as_param(normed_sd["lm_head.weight"], dtype=dtype, clone=True)

            for i, blk in enumerate(model.layers):
                pfx = f"layers.{i}."
                blk.input_layernorm_weight = cls._as_param(normed_sd[f"{pfx}input_layernorm.weight"], dtype=dtype, clone=True)
                blk.post_attention_layernorm_weight = cls._as_param(
                    normed_sd[f"{pfx}post_attention_layernorm.weight"], dtype=dtype, clone=True
                )
                blk.mlp.gate_proj.weight = cls._as_param(normed_sd[f"{pfx}mlp.gate_proj.weight"], dtype=dtype, clone=True)
                blk.mlp.up_proj.weight = cls._as_param(normed_sd[f"{pfx}mlp.up_proj.weight"], dtype=dtype, clone=True)
                blk.mlp.down_proj.weight = cls._as_param(normed_sd[f"{pfx}mlp.down_proj.weight"], dtype=dtype, clone=True)

                if isinstance(blk.mixer, GatedDeltaNetLayer):
                    lp = f"{pfx}linear_attn."
                    blk.mixer.in_proj_qkv.weight = cls._as_param(normed_sd[f"{lp}in_proj_qkv.weight"], dtype=dtype, clone=True)
                    blk.mixer.in_proj_z.weight = cls._as_param(normed_sd[f"{lp}in_proj_z.weight"], dtype=dtype, clone=True)
                    blk.mixer.in_proj_b.weight = cls._as_param(normed_sd[f"{lp}in_proj_b.weight"], dtype=dtype, clone=True)
                    blk.mixer.in_proj_a.weight = cls._as_param(normed_sd[f"{lp}in_proj_a.weight"], dtype=dtype, clone=True)
                    blk.mixer.conv1d.weight = cls._as_param(normed_sd[f"{lp}conv1d.weight"], dtype=dtype, clone=True)
                    blk.mixer.A_log = nn.Parameter(normed_sd[f"{lp}A_log"].float().clone(), requires_grad=False)
                    blk.mixer.dt_bias = nn.Parameter(normed_sd[f"{lp}dt_bias"].float().clone(), requires_grad=False)
                    blk.mixer.norm_weight = cls._as_param(normed_sd[f"{lp}norm.weight"], dtype=dtype, clone=True)
                    blk.mixer.out_proj.weight = cls._as_param(normed_sd[f"{lp}out_proj.weight"], dtype=dtype, clone=True)
                else:
                    ap = f"{pfx}self_attn."
                    blk.mixer.q_proj.weight = cls._as_param(normed_sd[f"{ap}q_proj.weight"], dtype=dtype, clone=True)
                    blk.mixer.k_proj.weight = cls._as_param(normed_sd[f"{ap}k_proj.weight"], dtype=dtype, clone=True)
                    blk.mixer.v_proj.weight = cls._as_param(normed_sd[f"{ap}v_proj.weight"], dtype=dtype, clone=True)
                    blk.mixer.o_proj.weight = cls._as_param(normed_sd[f"{ap}o_proj.weight"], dtype=dtype, clone=True)
                    blk.mixer.q_norm_weight = cls._as_param(normed_sd[f"{ap}q_norm.weight"], dtype=dtype, clone=True)
                    blk.mixer.k_norm_weight = cls._as_param(normed_sd[f"{ap}k_norm.weight"], dtype=dtype, clone=True)
        model.eval()
        return model

    @classmethod
    def from_pretrained(
        cls,
        model_dir: str | Path,
        *,
        device: str | torch.device = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        quant: str = "none",
        fuse_projections: bool = True,
    ) -> "CeroQwen35Model":
        if quant not in ("none", "int8"):
            raise ValueError(f"Unsupported quant={quant!r}; expected 'none' or 'int8'")
        root = Path(model_dir)
        config = Qwen35Config.from_pretrained(root)
        target_dev = torch.device(device)
        st_device = str(target_dev) if target_dev.type in ("cpu", "cuda") else "cpu"

        index_file = root / "model.safetensors.index.json"
        if index_file.is_file():
            weight_map: dict[str, str] = json.loads(index_file.read_text(encoding="utf-8"))["weight_map"]
            shard_files = sorted(set(weight_map.values()))
        else:
            shard_files = ["model.safetensors"]

        # Stream weights directly to target_dev layer by layer to avoid CPU random init,
        # duplicate host copies, and BF16 peak VRAM spikes during INT8 loading.
        handles = [safe_open(root / sf, framework="pt", device=st_device) for sf in shard_files]
        key_loc: dict[str, tuple[Any, str]] = {}
        for fh in handles:
            for k in fh.keys():
                if k.startswith("model.visual.") or k.startswith("mtp."):
                    continue
                key_loc[cls._strip_prefix(k)] = (fh, k)

        def _get(nk: str, dt: torch.dtype = dtype) -> torch.Tensor:
            fh, rk = key_loc[nk]
            t = fh.get_tensor(rk)
            if t.device != target_dev or t.dtype != dt:
                t = t.to(device=target_dev, dtype=dt)
            return t

        with torch.device("meta"):
            model = cls(config)
        model.rotary_emb = RotaryEmbedding(config).to(device=target_dev, dtype=dtype)

        with torch.no_grad():
            model.embed_tokens.weight = nn.Parameter(_get("embed_tokens.weight"), requires_grad=False)
            model.norm_weight = nn.Parameter(_get("norm.weight"), requires_grad=False)
            if "lm_head.weight" in key_loc and not config.tie_word_embeddings:
                model._lm_head_weight = nn.Parameter(_get("lm_head.weight"), requires_grad=False)

            for i, blk in enumerate(model.layers):
                pfx = f"layers.{i}."
                blk.input_layernorm_weight = nn.Parameter(_get(f"{pfx}input_layernorm.weight"), requires_grad=False)
                blk.post_attention_layernorm_weight = nn.Parameter(
                    _get(f"{pfx}post_attention_layernorm.weight"), requires_grad=False
                )
                blk.mlp.gate_proj.weight = nn.Parameter(_get(f"{pfx}mlp.gate_proj.weight"), requires_grad=False)
                blk.mlp.up_proj.weight = nn.Parameter(_get(f"{pfx}mlp.up_proj.weight"), requires_grad=False)
                blk.mlp.down_proj.weight = nn.Parameter(_get(f"{pfx}mlp.down_proj.weight"), requires_grad=False)

                if isinstance(blk.mixer, GatedDeltaNetLayer):
                    lp = f"{pfx}linear_attn."
                    blk.mixer.in_proj_qkv.weight = nn.Parameter(_get(f"{lp}in_proj_qkv.weight"), requires_grad=False)
                    blk.mixer.in_proj_z.weight = nn.Parameter(_get(f"{lp}in_proj_z.weight"), requires_grad=False)
                    blk.mixer.in_proj_b.weight = nn.Parameter(_get(f"{lp}in_proj_b.weight"), requires_grad=False)
                    blk.mixer.in_proj_a.weight = nn.Parameter(_get(f"{lp}in_proj_a.weight"), requires_grad=False)
                    blk.mixer.conv1d.weight = nn.Parameter(_get(f"{lp}conv1d.weight"), requires_grad=False)
                    blk.mixer.A_log = nn.Parameter(_get(f"{lp}A_log", dt=torch.float32), requires_grad=False)
                    blk.mixer.dt_bias = nn.Parameter(_get(f"{lp}dt_bias", dt=torch.float32), requires_grad=False)
                    blk.mixer.norm_weight = nn.Parameter(_get(f"{lp}norm.weight"), requires_grad=False)
                    blk.mixer.out_proj.weight = nn.Parameter(_get(f"{lp}out_proj.weight"), requires_grad=False)
                else:
                    ap = f"{pfx}self_attn."
                    blk.mixer.q_proj.weight = nn.Parameter(_get(f"{ap}q_proj.weight"), requires_grad=False)
                    blk.mixer.k_proj.weight = nn.Parameter(_get(f"{ap}k_proj.weight"), requires_grad=False)
                    blk.mixer.v_proj.weight = nn.Parameter(_get(f"{ap}v_proj.weight"), requires_grad=False)
                    blk.mixer.o_proj.weight = nn.Parameter(_get(f"{ap}o_proj.weight"), requires_grad=False)
                    blk.mixer.q_norm_weight = nn.Parameter(_get(f"{ap}q_norm.weight"), requires_grad=False)
                    blk.mixer.k_norm_weight = nn.Parameter(_get(f"{ap}k_norm.weight"), requires_grad=False)

                if fuse_projections:
                    blk.mixer.fuse_projections()
                    blk.mlp.fuse_projections()
                if quant == "int8":
                    cls._quantize_block_int8(blk)

        handles.clear()
        model.eval()
        return model
