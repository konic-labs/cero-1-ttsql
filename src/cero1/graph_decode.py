"""Schema-independent CUDA-Graph B=1 greedy decode runner for the Cero-1 model.

Captures one CUDA Graph for the whole decode step (all 32 hybrid layers, the 248k greedy LM head
and the GPU cursor advance). Shared and private KV caches are bound through small GPU pointer tables
before decoding, so the graph is never recaptured for a new schema, prefix length (0 to 250k+)
or private buffer size, and no KV memory is duplicated.
"""

from __future__ import annotations

import torch

from cero1.cache import HybridDecodeCache, PrimedSchemaState
from cero1.kernels.b1_decode_attn import (
    B1_TOTAL_SPLITS,
    b1_decode_attention_ptr,
    qk_norm_rope_write_kv_b1,
    write_kv_slot_ptr,
)
from cero1.kernels.batched_decode_attn import (
    batched_decode_attention_ptr,
    batched_qk_norm_rope_write_kv,
    batched_total_splits,
    set_mask_slot_ptr,
)
from cero1.kernels.fused_ops import fused_residual_rmsnorm, rmsnorm_zero_centered
from cero1.kernels.lm_head_sampler import fused_lm_head_sample
from cero1.model import CeroQwen35Model, GatedAttentionLayer, apply_partial_rope


class B1CUDAGraphRunner:
    """Single-capture CUDA Graph runner for B=1 greedy decode across any schema/length."""

    def __init__(
        self,
        model: CeroQwen35Model,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> None:
        if dtype not in (torch.bfloat16, torch.float16):
            raise ValueError(f"B1CUDAGraphRunner requires bfloat16 or float16, got {dtype}")
        self.model = model
        self.device = device
        self.dtype = dtype
        cfg = model.config

        self.attn_layer_indices = [
            i for i, lt in enumerate(cfg.layer_types) if lt != "linear_attention"
        ]
        self._layer_to_ord = {li: idx for idx, li in enumerate(self.attn_layer_indices)}
        n_attn = len(self.attn_layer_indices)
        self.total_splits = B1_TOTAL_SPLITS

        # Static GDN states bound into the CUDA Graph (reused in-place for every B=1 request).
        self.conv_states: dict[int, torch.Tensor] = {}
        self.gdn_states: dict[int, torch.Tensor] = {}
        for i, ltype in enumerate(cfg.layer_types):
            if ltype == "linear_attention":
                self.conv_states[i] = torch.zeros(
                    (1, cfg.linear_qkv_dim, cfg.linear_conv_kernel_dim - 1),
                    device=device,
                    dtype=dtype,
                )
                self.gdn_states[i] = torch.zeros(
                    (1, cfg.linear_num_value_heads, cfg.linear_key_head_dim, cfg.linear_value_head_dim),
                    device=device,
                    dtype=torch.float32,
                )

        # Lightweight cache handle exposing only the static GDN states during graph replay.
        self._graph_gdn_cache = _StaticGDNCache(self.conv_states, self.gdn_states)

        # Tiny dummy KV buffer used during capture and as safe fallback when shared_len == 0.
        self._dummy_kv = torch.zeros(
            (1, cfg.num_key_value_heads, 4, cfg.head_dim), device=device, dtype=dtype
        )

        # Static GPU metadata & pointer tables bound into the captured CUDA Graph.
        self.tok_in = torch.zeros((1, 1), dtype=torch.long, device=device)
        self.pos_in = torch.zeros((1, 1), dtype=torch.long, device=device)
        self.priv_slot = torch.zeros((1,), dtype=torch.int32, device=device)
        self.priv_len = torch.ones((1,), dtype=torch.int32, device=device)
        self.shared_len = torch.zeros((1,), dtype=torch.int32, device=device)
        self.shared_stride_h = torch.zeros((1,), dtype=torch.int64, device=device)
        self.priv_stride_h = torch.zeros((1,), dtype=torch.int64, device=device)
        self.next_tok = torch.zeros((1,), dtype=torch.long, device=device)

        self.shared_k_ptrs = torch.zeros((n_attn,), dtype=torch.int64, device=device)
        self.shared_v_ptrs = torch.zeros((n_attn,), dtype=torch.int64, device=device)
        self.priv_k_ptrs = torch.zeros((n_attn,), dtype=torch.int64, device=device)
        self.priv_v_ptrs = torch.zeros((n_attn,), dtype=torch.int64, device=device)

        # Static Split-K scratch buffers (~1 MB total).
        self._o_part = torch.empty(
            (cfg.num_attention_heads, self.total_splits, cfg.head_dim),
            dtype=torch.float32,
            device=device,
        )
        self._lse_part = torch.empty(
            (cfg.num_attention_heads, self.total_splits),
            dtype=torch.float32,
            device=device,
        )
        self._q_buf = torch.empty(
            (1, cfg.num_attention_heads, 1, cfg.head_dim),
            dtype=dtype,
            device=device,
        )
        self._attn_out = torch.empty(
            (1, cfg.num_attention_heads, 1, cfg.head_dim),
            dtype=dtype,
            device=device,
        )

        self.graph = torch.cuda.CUDAGraph()
        self._capture()

    def _decode_step_ops(self) -> None:
        """One complete B=1, S=1 forward pass + greedy LM-head argmax + GPU cursor advance."""
        m = self.model
        hidden = m.embed_tokens(self.tok_in)
        cos, sin = m.rotary_emb(self.pos_in, hidden.dtype)
        rdim = m.config.rotary_dim
        layers = m.layers
        n_layers = len(layers)

        normed = rmsnorm_zero_centered(hidden, layers[0].input_layernorm_weight, layers[0].eps)
        for idx, layer in enumerate(layers):
            if layer.layer_type == "linear_attention":
                mixed = layer.mixer(normed, self._graph_gdn_cache)
            else:
                attn: GatedAttentionLayer = layer.mixer  # type: ignore[assignment]
                layer_ord = self._layer_to_ord[attn.layer_idx]
                if attn.qkv_proj is not None and (rdim & (rdim - 1) == 0):
                    qkv = attn.qkv_proj(normed).contiguous()
                    q = qk_norm_rope_write_kv_b1(
                        qkv,
                        attn.q_norm_weight,
                        attn.k_norm_weight,
                        cos,
                        sin,
                        self._q_buf,
                        self.priv_k_ptrs,
                        self.priv_v_ptrs,
                        self.priv_stride_h,
                        self.priv_slot,
                        layer_ord,
                        num_heads=attn.num_heads,
                        num_kv_heads=attn.num_kv_heads,
                        head_dim=attn.head_dim,
                        rotary_dim=rdim,
                        eps=attn.eps,
                    )
                    attn_out = b1_decode_attention_ptr(
                        q,
                        self.shared_k_ptrs,
                        self.shared_v_ptrs,
                        self.priv_k_ptrs,
                        self.priv_v_ptrs,
                        self.shared_len,
                        self.priv_len,
                        self.shared_stride_h,
                        self.priv_stride_h,
                        attn.scaling,
                        self._o_part,
                        self._lse_part,
                        self._attn_out,
                        layer_ord,
                        attn.num_kv_heads,
                        total_splits=self.total_splits,
                        gate_src=qkv,
                        gate_stride_h=attn.head_dim * 2,
                        gate_offset=attn.head_dim,
                    )
                    mixed = attn.o_proj(attn_out.reshape(1, 1, attn.num_heads * attn.head_dim))
                else:
                    if attn.qkv_proj is not None:
                        qkv = attn.qkv_proj(normed)
                        q_raw, k_raw, v_raw = torch.split(
                            qkv, [attn.q_out_dim, attn.kv_out_dim, attn.kv_out_dim], dim=-1
                        )
                    else:
                        q_raw = attn.q_proj(normed)
                        k_raw = attn.k_proj(normed)
                        v_raw = attn.v_proj(normed)

                    q_and_gate = q_raw.view(1, 1, attn.num_heads, attn.head_dim * 2)
                    q, gate = torch.chunk(q_and_gate, 2, dim=-1)
                    gate = gate.reshape(1, 1, attn.num_heads * attn.head_dim)

                    q = rmsnorm_zero_centered(q, attn.q_norm_weight, attn.eps).transpose(1, 2)
                    k = rmsnorm_zero_centered(
                        k_raw.view(1, 1, attn.num_kv_heads, attn.head_dim),
                        attn.k_norm_weight,
                        attn.eps,
                    ).transpose(1, 2)
                    v = v_raw.view(1, 1, attn.num_kv_heads, attn.head_dim).transpose(1, 2)
                    q, k = apply_partial_rope(q, k, cos, sin)

                    write_kv_slot_ptr(
                        k,
                        v,
                        self.priv_k_ptrs,
                        self.priv_v_ptrs,
                        self.priv_stride_h,
                        self.priv_slot,
                        layer_ord,
                    )
                    attn_out = b1_decode_attention_ptr(
                        q,
                        self.shared_k_ptrs,
                        self.shared_v_ptrs,
                        self.priv_k_ptrs,
                        self.priv_v_ptrs,
                        self.shared_len,
                        self.priv_len,
                        self.shared_stride_h,
                        self.priv_stride_h,
                        attn.scaling,
                        self._o_part,
                        self._lse_part,
                        self._attn_out,
                        layer_ord,
                        attn.num_kv_heads,
                        total_splits=self.total_splits,
                    )
                    attn_out = attn_out.transpose(1, 2).reshape(1, 1, attn.num_heads * attn.head_dim)
                    mixed = attn.o_proj(attn_out * torch.sigmoid(gate))

            hidden, post_normed = fused_residual_rmsnorm(
                mixed, hidden, layer.post_attention_layernorm_weight, layer.eps
            )
            mlp_out = layer.mlp(post_normed)
            if idx + 1 < n_layers:
                nxt = layers[idx + 1]
                hidden, normed = fused_residual_rmsnorm(
                    mlp_out, hidden, nxt.input_layernorm_weight, nxt.eps, round_residual=True
                )
            else:
                hidden, normed = fused_residual_rmsnorm(
                    mlp_out, hidden, m.norm_weight, m.config.rms_norm_eps, round_residual=True
                )

        picked = fused_lm_head_sample(normed[:, -1, :], m.lm_head_weight, temperature=0.0)
        self.next_tok.copy_(picked)
        self.tok_in.copy_(picked.view(1, 1))
        self.pos_in.add_(1)
        self.priv_slot.add_(1)
        self.priv_len.add_(1)

    @torch.no_grad()
    def _capture(self) -> None:
        dummy_ptr = self._dummy_kv.data_ptr()
        dummy_stride_h = self._dummy_kv.stride(1)
        self.shared_k_ptrs.fill_(dummy_ptr)
        self.shared_v_ptrs.fill_(dummy_ptr)
        self.priv_k_ptrs.fill_(dummy_ptr)
        self.priv_v_ptrs.fill_(dummy_ptr)
        self.shared_len.fill_(2)
        self.shared_stride_h.fill_(dummy_stride_h)
        self.priv_stride_h.fill_(dummy_stride_h)

        s = torch.cuda.Stream(device=self.device)
        s.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(s):
            for _ in range(2):
                self.tok_in.zero_()
                self.pos_in.fill_(2)
                self.priv_slot.zero_()
                self.priv_len.fill_(1)
                self._decode_step_ops()
            self.tok_in.zero_()
            self.pos_in.fill_(2)
            self.priv_slot.zero_()
            self.priv_len.fill_(1)
            with torch.cuda.graph(self.graph, stream=s):
                self._decode_step_ops()
        torch.cuda.current_stream(self.device).wait_stream(s)

    def make_prefill_cache(self, primed: PrimedSchemaState | None, max_priv_len: int) -> HybridDecodeCache:
        """Create a B=1 HybridDecodeCache that shares this runner's static GDN states."""
        cfg = self.model.config
        cache = HybridDecodeCache.__new__(HybridDecodeCache)
        cache.config = cfg
        cache.batch_size = 1
        cache.max_priv_len = max_priv_len
        cache.device = self.device
        cache.dtype = self.dtype
        cache.prefix_len = primed.prefix_len if primed is not None else 0
        cache.priv_len = 0
        cache.priv_valid_mask = None
        cache.pos_offsets = None
        cache.shared_k = {}
        cache.shared_v = {}
        cache.priv_k = {}
        cache.priv_v = {}
        cache.conv_states = self.conv_states
        cache.gdn_states = self.gdn_states

        for i, ltype in enumerate(cfg.layer_types):
            if ltype == "linear_attention":
                if primed is not None and i in primed.conv_states:
                    self.conv_states[i].copy_(primed.conv_states[i])
                    self.gdn_states[i].copy_(primed.gdn_states[i])
                else:
                    self.conv_states[i].zero_()
                    self.gdn_states[i].zero_()
            else:
                if primed is not None and i in primed.shared_k:
                    cache.shared_k[i] = primed.shared_k[i]
                    cache.shared_v[i] = primed.shared_v[i]
                cache.priv_k[i] = torch.empty(
                    (1, cfg.num_key_value_heads, max_priv_len, cfg.head_dim),
                    device=self.device,
                    dtype=self.dtype,
                )
                cache.priv_v[i] = torch.empty(
                    (1, cfg.num_key_value_heads, max_priv_len, cfg.head_dim),
                    device=self.device,
                    dtype=self.dtype,
                )
        return cache

    def arm(self, cache: HybridDecodeCache, first_tok: torch.Tensor) -> None:
        """Bind `cache` KV pointers and initial decode cursors before replaying the graph."""
        dummy_ptr = self._dummy_kv.data_ptr()
        sk_list: list[int] = []
        sv_list: list[int] = []
        pk_list: list[int] = []
        pv_list: list[int] = []
        s_len = 0
        s_stride_h = self._dummy_kv.stride(1)
        p_stride_h = 0

        for li in self.attn_layer_indices:
            pk = cache.priv_k[li]
            pv = cache.priv_v[li]
            if not pk.is_contiguous():
                pk = pk.contiguous()
                cache.priv_k[li] = pk
            if not pv.is_contiguous():
                pv = pv.contiguous()
                cache.priv_v[li] = pv
            pk_list.append(pk.data_ptr())
            pv_list.append(pv.data_ptr())
            p_stride_h = pk.stride(1)

            sk = cache.shared_k.get(li)
            sv = cache.shared_v.get(li)
            if sk is not None and sv is not None and sk.shape[2] > 0:
                if not sk.is_contiguous():
                    sk = sk.contiguous()
                    cache.shared_k[li] = sk
                if not sv.is_contiguous():
                    sv = sv.contiguous()
                    cache.shared_v[li] = sv
                sk_list.append(sk.data_ptr())
                sv_list.append(sv.data_ptr())
                s_len = sk.shape[2]
                s_stride_h = sk.stride(1)
            else:
                sk_list.append(dummy_ptr)
                sv_list.append(dummy_ptr)

        self.shared_k_ptrs.copy_(torch.tensor(sk_list, dtype=torch.int64), non_blocking=True)
        self.shared_v_ptrs.copy_(torch.tensor(sv_list, dtype=torch.int64), non_blocking=True)
        self.priv_k_ptrs.copy_(torch.tensor(pk_list, dtype=torch.int64), non_blocking=True)
        self.priv_v_ptrs.copy_(torch.tensor(pv_list, dtype=torch.int64), non_blocking=True)
        self.shared_len.fill_(s_len)
        self.shared_stride_h.fill_(s_stride_h)
        self.priv_stride_h.fill_(p_stride_h)

        self.tok_in.copy_(first_tok.view(1, 1))
        self.pos_in.fill_(cache.prefix_len + cache.priv_len)
        self.priv_slot.fill_(cache.priv_len)
        self.priv_len.fill_(cache.priv_len + 1)

    def step(self) -> torch.Tensor:
        """Replay one complete decode step on GPU and return `[1]` next token tensor."""
        self.graph.replay()
        return self.next_tok


class _StaticGDNCache:
    """Minimal cache view supplying static GDN states during CUDA Graph capture/replay."""

    __slots__ = ("conv_states", "gdn_states")

    def __init__(self, conv_states: dict[int, torch.Tensor], gdn_states: dict[int, torch.Tensor]) -> None:
        self.conv_states = conv_states
        self.gdn_states = gdn_states


BATCHED_GRAPH_BUCKETS: tuple[int, ...] = (2, 4, 8, 16, 32, 64, 128)


def select_batch_bucket(batch_size: int) -> int | None:
    """Return smallest supported CUDA-Graph batch bucket >= batch_size, or None if > max bucket."""
    if batch_size < 2:
        return None
    for b in BATCHED_GRAPH_BUCKETS:
        if batch_size <= b:
            return b
    return None


class BatchedCUDAGraphRunner:
    """Single-capture schema-independent CUDA Graph runner for batched greedy decode (B >= 2).

    Binds shared schema KV, per-row private KV, and optional ragged `priv_valid_mask` via GPU
    pointer tables, and shares static GDN/conv backing buffers up to `batch_size`.
    """

    def __init__(
        self,
        model: CeroQwen35Model,
        batch_size: int,
        *,
        device: torch.device,
        dtype: torch.dtype,
        conv_pool: dict[int, torch.Tensor] | None = None,
        gdn_pool: dict[int, torch.Tensor] | None = None,
    ) -> None:
        if dtype not in (torch.bfloat16, torch.float16):
            raise ValueError(f"BatchedCUDAGraphRunner requires bfloat16 or float16, got {dtype}")
        if batch_size < 2:
            raise ValueError(f"BatchedCUDAGraphRunner requires batch_size >= 2, got {batch_size}")
        self.model = model
        self.batch_size = batch_size
        self.device = device
        self.dtype = dtype
        cfg = model.config

        self.attn_layer_indices = [
            i for i, lt in enumerate(cfg.layer_types) if lt != "linear_attention"
        ]
        self._layer_to_ord = {li: idx for idx, li in enumerate(self.attn_layer_indices)}
        n_attn = len(self.attn_layer_indices)
        g_q = cfg.num_attention_heads // cfg.num_key_value_heads
        self.total_splits = batched_total_splits(batch_size, g_q)

        # Static GDN states bound into this bucket's CUDA Graph (optionally sliced from a shared pool).
        self.conv_states: dict[int, torch.Tensor] = {}
        self.gdn_states: dict[int, torch.Tensor] = {}
        for i, ltype in enumerate(cfg.layer_types):
            if ltype == "linear_attention":
                if conv_pool is not None and i in conv_pool:
                    self.conv_states[i] = conv_pool[i][:batch_size]
                else:
                    self.conv_states[i] = torch.zeros(
                        (batch_size, cfg.linear_qkv_dim, cfg.linear_conv_kernel_dim - 1),
                        device=device,
                        dtype=dtype,
                    )
                if gdn_pool is not None and i in gdn_pool:
                    self.gdn_states[i] = gdn_pool[i][:batch_size]
                else:
                    self.gdn_states[i] = torch.zeros(
                        (batch_size, cfg.linear_num_value_heads, cfg.linear_key_head_dim, cfg.linear_value_head_dim),
                        device=device,
                        dtype=torch.float32,
                    )
        self._graph_gdn_cache = _StaticGDNCache(self.conv_states, self.gdn_states)

        # Dummy KV & mask buffers for capture / unprimed fallback.
        self._dummy_shared_kv = torch.zeros(
            (1, cfg.num_key_value_heads, 4, cfg.head_dim), device=device, dtype=dtype
        )
        self._dummy_priv_kv = torch.zeros(
            (batch_size, cfg.num_key_value_heads, 4, cfg.head_dim), device=device, dtype=dtype
        )

        # Static GPU metadata & pointer tables.
        self.tok_in = torch.zeros((batch_size, 1), dtype=torch.long, device=device)
        self.pos_in = torch.zeros((batch_size, 1), dtype=torch.long, device=device)
        self.priv_slot = torch.zeros((1,), dtype=torch.int32, device=device)
        self.priv_len = torch.ones((1,), dtype=torch.int32, device=device)
        self.shared_len = torch.zeros((1,), dtype=torch.int32, device=device)
        self.shared_stride_h = torch.zeros((1,), dtype=torch.int64, device=device)
        self.priv_stride_b = torch.zeros((1,), dtype=torch.int64, device=device)
        self.priv_stride_h = torch.zeros((1,), dtype=torch.int64, device=device)
        self.priv_mask_ptr = torch.zeros((1,), dtype=torch.int64, device=device)
        self.priv_mask_stride_b = torch.zeros((1,), dtype=torch.int64, device=device)
        self.next_tok = torch.zeros((batch_size,), dtype=torch.long, device=device)

        self.shared_k_ptrs = torch.zeros((n_attn,), dtype=torch.int64, device=device)
        self.shared_v_ptrs = torch.zeros((n_attn,), dtype=torch.int64, device=device)
        self.priv_k_ptrs = torch.zeros((n_attn,), dtype=torch.int64, device=device)
        self.priv_v_ptrs = torch.zeros((n_attn,), dtype=torch.int64, device=device)

        # Static attention scratch buffers (~4 MB total).
        m_size = batch_size * g_q
        self._q_grouped = torch.empty(
            (cfg.num_key_value_heads, m_size, cfg.head_dim), dtype=dtype, device=device
        )
        self._o_part = torch.empty(
            (cfg.num_key_value_heads, self.total_splits, m_size, cfg.head_dim),
            dtype=torch.float32,
            device=device,
        )
        self._lse_part = torch.empty(
            (cfg.num_key_value_heads, self.total_splits, m_size),
            dtype=torch.float32,
            device=device,
        )
        self._attn_out = torch.empty(
            (batch_size, 1, cfg.num_attention_heads * cfg.head_dim),
            dtype=dtype,
            device=device,
        )

        # Keep padded private KV/mask buffers alive while replaying B < batch_size.
        self._armed_refs: list[torch.Tensor] = []

        self.graph = torch.cuda.CUDAGraph()
        self._capture()

    def _decode_step_ops(self) -> None:
        m = self.model
        rdim = m.config.rotary_dim
        layers = m.layers
        n_layers = len(layers)

        set_mask_slot_ptr(self.priv_mask_ptr, self.priv_mask_stride_b, self.priv_slot, self.batch_size)
        hidden = m.embed_tokens(self.tok_in)
        cos, sin = m.rotary_emb(self.pos_in, hidden.dtype)

        normed = rmsnorm_zero_centered(hidden, layers[0].input_layernorm_weight, layers[0].eps)
        for idx, layer in enumerate(layers):
            if layer.layer_type == "linear_attention":
                mixed = layer.mixer(normed, self._graph_gdn_cache)
            else:
                attn: GatedAttentionLayer = layer.mixer  # type: ignore[assignment]
                layer_ord = self._layer_to_ord[attn.layer_idx]
                qkv = attn.qkv_proj(normed).contiguous()
                q_grouped = batched_qk_norm_rope_write_kv(
                    qkv,
                    attn.q_norm_weight,
                    attn.k_norm_weight,
                    cos,
                    sin,
                    self._q_grouped,
                    self.priv_k_ptrs,
                    self.priv_v_ptrs,
                    self.priv_stride_b,
                    self.priv_stride_h,
                    self.priv_slot,
                    layer_ord,
                    num_heads=attn.num_heads,
                    num_kv_heads=attn.num_kv_heads,
                    head_dim=attn.head_dim,
                    rotary_dim=rdim,
                    eps=attn.eps,
                )
                attn_out = batched_decode_attention_ptr(
                    q_grouped,
                    qkv,
                    self.shared_k_ptrs,
                    self.shared_v_ptrs,
                    self.priv_k_ptrs,
                    self.priv_v_ptrs,
                    self.shared_len,
                    self.priv_len,
                    self.shared_stride_h,
                    self.priv_stride_b,
                    self.priv_stride_h,
                    self.priv_mask_ptr,
                    self.priv_mask_stride_b,
                    attn.scaling,
                    self._o_part,
                    self._lse_part,
                    self._attn_out,
                    layer_ord,
                    batch_cap=self.batch_size,
                    num_heads=attn.num_heads,
                    num_kv_heads=attn.num_kv_heads,
                    total_splits=self.total_splits,
                )
                mixed = attn.o_proj(attn_out)

            hidden, post_normed = fused_residual_rmsnorm(
                mixed, hidden, layer.post_attention_layernorm_weight, layer.eps
            )
            mlp_out = layer.mlp(post_normed)
            if idx + 1 < n_layers:
                nxt = layers[idx + 1]
                hidden, normed = fused_residual_rmsnorm(
                    mlp_out, hidden, nxt.input_layernorm_weight, nxt.eps, round_residual=True
                )
            else:
                hidden, normed = fused_residual_rmsnorm(
                    mlp_out, hidden, m.norm_weight, m.config.rms_norm_eps, round_residual=True
                )

        picked = fused_lm_head_sample(normed[:, -1, :], m.lm_head_weight, temperature=0.0)
        self.next_tok.copy_(picked)
        self.tok_in.copy_(picked.view(self.batch_size, 1))
        self.pos_in.add_(1)
        self.priv_slot.add_(1)
        self.priv_len.add_(1)

    @torch.no_grad()
    def _capture(self) -> None:
        ds_ptr = self._dummy_shared_kv.data_ptr()
        dp_ptr = self._dummy_priv_kv.data_ptr()
        self.shared_k_ptrs.fill_(ds_ptr)
        self.shared_v_ptrs.fill_(ds_ptr)
        self.priv_k_ptrs.fill_(dp_ptr)
        self.priv_v_ptrs.fill_(dp_ptr)
        self.shared_len.fill_(2)
        self.shared_stride_h.fill_(self._dummy_shared_kv.stride(1))
        self.priv_stride_b.fill_(self._dummy_priv_kv.stride(0))
        self.priv_stride_h.fill_(self._dummy_priv_kv.stride(1))
        self.priv_mask_ptr.zero_()
        self.priv_mask_stride_b.zero_()

        s = torch.cuda.Stream(device=self.device)
        s.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(s):
            for _ in range(2):
                self.tok_in.zero_()
                self.pos_in.fill_(2)
                self.priv_slot.zero_()
                self.priv_len.fill_(1)
                self._decode_step_ops()
            self.tok_in.zero_()
            self.pos_in.fill_(2)
            self.priv_slot.zero_()
            self.priv_len.fill_(1)
            with torch.cuda.graph(self.graph, stream=s):
                self._decode_step_ops()
        torch.cuda.current_stream(self.device).wait_stream(s)

    def make_prefill_cache(
        self,
        primed: PrimedSchemaState | None,
        batch_size: int,
        max_priv_len: int,
    ) -> HybridDecodeCache:
        """Create a batched HybridDecodeCache aliasing this runner's static GDN/conv states (zero copy)."""
        if batch_size > self.batch_size:
            raise ValueError(f"batch_size={batch_size} exceeds runner bucket={self.batch_size}")
        cfg = self.model.config
        cache = HybridDecodeCache.__new__(HybridDecodeCache)
        cache.config = cfg
        cache.batch_size = batch_size
        cache.max_priv_len = max_priv_len
        cache.device = self.device
        cache.dtype = self.dtype
        cache.prefix_len = primed.prefix_len if primed is not None else 0
        cache.priv_len = 0
        cache.priv_valid_mask = None
        cache.pos_offsets = None
        cache.shared_k = {}
        cache.shared_v = {}
        cache.priv_k = {}
        cache.priv_v = {}
        cache.conv_states = {}
        cache.gdn_states = {}

        for i, ltype in enumerate(cfg.layer_types):
            if ltype == "linear_attention":
                cs = self.conv_states[i][:batch_size]
                gs = self.gdn_states[i][:batch_size]
                if primed is not None and i in primed.conv_states:
                    cs.copy_(primed.conv_states[i].to(self.device).expand(batch_size, -1, -1))
                    gs.copy_(primed.gdn_states[i].to(self.device).expand(batch_size, -1, -1, -1))
                else:
                    cs.zero_()
                    gs.zero_()
                if batch_size < self.batch_size:
                    self.conv_states[i][batch_size:].zero_()
                    self.gdn_states[i][batch_size:].zero_()
                cache.conv_states[i] = cs
                cache.gdn_states[i] = gs
            else:
                if primed is not None and i in primed.shared_k:
                    cache.shared_k[i] = primed.shared_k[i].to(self.device)
                    cache.shared_v[i] = primed.shared_v[i].to(self.device)
                cache.priv_k[i] = torch.empty(
                    (batch_size, cfg.num_key_value_heads, max_priv_len, cfg.head_dim),
                    device=self.device,
                    dtype=self.dtype,
                )
                cache.priv_v[i] = torch.empty(
                    (batch_size, cfg.num_key_value_heads, max_priv_len, cfg.head_dim),
                    device=self.device,
                    dtype=self.dtype,
                )
        return cache

    def arm(self, cache: HybridDecodeCache, first_tok: torch.Tensor) -> None:
        """Bind `cache` (batch B <= batch_size) KV/mask pointers and sync GDN states before replay."""
        B = cache.batch_size
        if B > self.batch_size:
            raise ValueError(f"Cache batch_size={B} exceeds runner bucket={self.batch_size}")
        self._armed_refs = []

        # Skip copy when cache already aliases this runner's static GDN/conv buffers (make_prefill_cache).
        for li in self.conv_states:
            if cache.conv_states[li].data_ptr() != self.conv_states[li].data_ptr():
                self.conv_states[li][:B].copy_(cache.conv_states[li])
            if cache.gdn_states[li].data_ptr() != self.gdn_states[li].data_ptr():
                self.gdn_states[li][:B].copy_(cache.gdn_states[li])
            if B < self.batch_size:
                self.conv_states[li][B:].zero_()
                self.gdn_states[li][B:].zero_()

        dummy_s_ptr = self._dummy_shared_kv.data_ptr()
        sk_list: list[int] = []
        sv_list: list[int] = []
        pk_list: list[int] = []
        pv_list: list[int] = []
        s_len = 0
        s_stride_h = self._dummy_shared_kv.stride(1)
        p_stride_b = 0
        p_stride_h = 0

        for li in self.attn_layer_indices:
            pk = cache.priv_k[li]
            pv = cache.priv_v[li]
            if B < self.batch_size:
                # Pad private KV to batch_size so rows [B..batch_size) stay in-bounds & zeroed.
                pk_pad = torch.zeros(
                    (self.batch_size, pk.shape[1], pk.shape[2], pk.shape[3]),
                    device=self.device,
                    dtype=self.dtype,
                )
                pv_pad = torch.zeros_like(pk_pad)
                pk_pad[:B].copy_(pk)
                pv_pad[:B].copy_(pv)
                pk, pv = pk_pad, pv_pad
                self._armed_refs.extend((pk, pv))
            else:
                if not pk.is_contiguous():
                    pk = pk.contiguous()
                    cache.priv_k[li] = pk
                if not pv.is_contiguous():
                    pv = pv.contiguous()
                    cache.priv_v[li] = pv
            pk_list.append(pk.data_ptr())
            pv_list.append(pv.data_ptr())
            p_stride_b = pk.stride(0)
            p_stride_h = pk.stride(1)

            sk = cache.shared_k.get(li)
            sv = cache.shared_v.get(li)
            if sk is not None and sv is not None and sk.shape[2] > 0:
                if not sk.is_contiguous():
                    sk = sk.contiguous()
                    cache.shared_k[li] = sk
                if not sv.is_contiguous():
                    sv = sv.contiguous()
                    cache.shared_v[li] = sv
                sk_list.append(sk.data_ptr())
                sv_list.append(sv.data_ptr())
                s_len = sk.shape[2]
                s_stride_h = sk.stride(1)
            else:
                sk_list.append(dummy_s_ptr)
                sv_list.append(dummy_s_ptr)

        self.shared_k_ptrs.copy_(torch.tensor(sk_list, dtype=torch.int64), non_blocking=True)
        self.shared_v_ptrs.copy_(torch.tensor(sv_list, dtype=torch.int64), non_blocking=True)
        self.priv_k_ptrs.copy_(torch.tensor(pk_list, dtype=torch.int64), non_blocking=True)
        self.priv_v_ptrs.copy_(torch.tensor(pv_list, dtype=torch.int64), non_blocking=True)
        self.shared_len.fill_(s_len)
        self.shared_stride_h.fill_(s_stride_h)
        self.priv_stride_b.fill_(p_stride_b)
        self.priv_stride_h.fill_(p_stride_h)

        if cache.priv_valid_mask is not None:
            pm = cache.priv_valid_mask
            if B < self.batch_size:
                pm_pad = torch.zeros((self.batch_size, pm.shape[1]), dtype=torch.bool, device=self.device)
                pm_pad[:B].copy_(pm)
                pm_pad[B:, : max(1, cache.priv_len)] = True
                pm = pm_pad
                self._armed_refs.append(pm)
            elif not pm.is_contiguous():
                pm = pm.contiguous()
                cache.priv_valid_mask = pm
            self.priv_mask_ptr.fill_(pm.data_ptr())
            self.priv_mask_stride_b.fill_(pm.stride(0))
        else:
            self.priv_mask_ptr.zero_()
            self.priv_mask_stride_b.zero_()

        self.tok_in[:B, 0].copy_(first_tok)
        if B < self.batch_size:
            self.tok_in[B:].zero_()
        if cache.pos_offsets is not None:
            self.pos_in[:B, 0].copy_(cache.pos_offsets)
            if B < self.batch_size:
                self.pos_in[B:].fill_(cache.prefix_len + cache.priv_len)
        else:
            self.pos_in.fill_(cache.prefix_len + cache.priv_len)

        self.priv_slot.fill_(cache.priv_len)
        self.priv_len.fill_(cache.priv_len + 1)

    def step(self) -> torch.Tensor:
        """Replay one complete batched decode step on GPU and return `[batch_size]` next token tensor."""
        self.graph.replay()
        return self.next_tok

    def release(self) -> None:
        """Drop any temporary padded KV/mask references held during replay."""
        self._armed_refs.clear()
