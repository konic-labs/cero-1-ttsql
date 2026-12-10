"""Hybrid GatedDeltaNet + GQA cache with shared-schema prime-and-fork and disk persistence."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

from cero1.config import Qwen35Config


@dataclass
class PrimedSchemaState:
    """Immutable primed state after running a shared schema prefix once (B=1).

    - `conv_states`: dict[layer_idx -> Tensor[1, qkv_dim, kernel_size - 1]]
    - `gdn_states`:  dict[layer_idx -> Tensor[1, H_v, D_k, D_v]] (fp32)
    - `shared_k`:    dict[layer_idx -> Tensor[1, H_kv, L_schema, D]]
    - `shared_v`:    dict[layer_idx -> Tensor[1, H_kv, L_schema, D]]
    """

    schema_hash: str
    model_fingerprint: str
    prefix_len: int
    last_hidden: torch.Tensor  # [1, 1, hidden_size]
    conv_states: dict[int, torch.Tensor] = field(default_factory=dict)
    gdn_states: dict[int, torch.Tensor] = field(default_factory=dict)
    shared_k: dict[int, torch.Tensor] = field(default_factory=dict)
    shared_v: dict[int, torch.Tensor] = field(default_factory=dict)

    def to(self, device: torch.device | str) -> "PrimedSchemaState":
        dev = torch.device(device)
        return PrimedSchemaState(
            schema_hash=self.schema_hash,
            model_fingerprint=self.model_fingerprint,
            prefix_len=self.prefix_len,
            last_hidden=self.last_hidden.to(dev),
            conv_states={k: v.to(dev) for k, v in self.conv_states.items()},
            gdn_states={k: v.to(dev) for k, v in self.gdn_states.items()},
            shared_k={k: v.to(dev) for k, v in self.shared_k.items()},
            shared_v={k: v.to(dev) for k, v in self.shared_v.items()},
        )

    def save_disk(self, cache_dir: str | Path) -> Path:
        root = Path(cache_dir)
        root.mkdir(parents=True, exist_ok=True)
        path = root / f"{self.model_fingerprint}_{self.schema_hash}.pt"
        tmp = root / f".tmp_{self.model_fingerprint}_{self.schema_hash}.pt"
        payload = {
            "version": 1,
            "schema_hash": self.schema_hash,
            "model_fingerprint": self.model_fingerprint,
            "prefix_len": self.prefix_len,
            "last_hidden": self.last_hidden.cpu(),
            "conv_states": {k: v.cpu() for k, v in self.conv_states.items()},
            "gdn_states": {k: v.cpu() for k, v in self.gdn_states.items()},
            "shared_k": {k: v.cpu() for k, v in self.shared_k.items()},
            "shared_v": {k: v.cpu() for k, v in self.shared_v.items()},
        }
        torch.save(payload, tmp)
        tmp.rename(path)
        return path

    @classmethod
    def load_disk(
        cls,
        cache_dir: str | Path,
        model_fingerprint: str,
        schema_hash: str,
        device: torch.device | str = "cpu",
    ) -> "PrimedSchemaState | None":
        path = Path(cache_dir) / f"{model_fingerprint}_{schema_hash}.pt"
        if not path.is_file():
            return None
        raw = torch.load(path, map_location="cpu", weights_only=True)
        if raw.get("version") != 1:
            return None
        state = cls(
            schema_hash=raw["schema_hash"],
            model_fingerprint=raw["model_fingerprint"],
            prefix_len=int(raw["prefix_len"]),
            last_hidden=raw["last_hidden"],
            conv_states=raw["conv_states"],
            gdn_states=raw["gdn_states"],
            shared_k=raw["shared_k"],
            shared_v=raw["shared_v"],
        )
        return state.to(device)


class HybridDecodeCache:
    """Mutable per-batch cache supporting zero-copy shared schema KV + preallocated private KV."""

    def __init__(
        self,
        config: Qwen35Config,
        batch_size: int,
        max_priv_len: int,
        device: torch.device,
        dtype: torch.dtype,
        *,
        primed: PrimedSchemaState | None = None,
    ) -> None:
        self.config = config
        self.batch_size = batch_size
        self.max_priv_len = max_priv_len
        self.device = device
        self.dtype = dtype

        self.prefix_len = primed.prefix_len if primed is not None else 0
        self.priv_len = 0
        self.priv_valid_mask: torch.Tensor | None = None  # Optional [B, max_priv_len] bool for ragged suffixes
        self.pos_offsets: torch.Tensor | None = None  # Optional [B] int64 exact RoPE positions per seq

        # Zero-copy shared schema KV references (never duplicated across batch_size!)
        self.shared_k: dict[int, torch.Tensor] = {}
        self.shared_v: dict[int, torch.Tensor] = {}

        # Per-batch mutable private KV ring buffers & GDN states
        self.priv_k: dict[int, torch.Tensor] = {}
        self.priv_v: dict[int, torch.Tensor] = {}
        self.conv_states: dict[int, torch.Tensor] = {}
        self.gdn_states: dict[int, torch.Tensor] = {}

        k_minus_1 = config.linear_conv_kernel_dim - 1
        for i, ltype in enumerate(config.layer_types):
            if ltype == "linear_attention":
                if primed is not None and i in primed.conv_states:
                    self.conv_states[i] = primed.conv_states[i].to(device).repeat(batch_size, 1, 1).contiguous()
                    self.gdn_states[i] = primed.gdn_states[i].to(device).repeat(batch_size, 1, 1, 1).contiguous()
                else:
                    self.conv_states[i] = torch.zeros(
                        (batch_size, config.linear_qkv_dim, k_minus_1), device=device, dtype=dtype
                    )
                    self.gdn_states[i] = torch.zeros(
                        (
                            batch_size,
                            config.linear_num_value_heads,
                            config.linear_key_head_dim,
                            config.linear_value_head_dim,
                        ),
                        device=device,
                        dtype=torch.float32,
                    )
            else:
                if primed is not None and i in primed.shared_k:
                    # ZERO-COPY shared reference [1, H_kv, L_schema, D]
                    self.shared_k[i] = primed.shared_k[i].to(device)
                    self.shared_v[i] = primed.shared_v[i].to(device)
                self.priv_k[i] = torch.empty(
                    (batch_size, config.num_key_value_heads, max_priv_len, config.head_dim),
                    device=device,
                    dtype=dtype,
                )
                self.priv_v[i] = torch.empty(
                    (batch_size, config.num_key_value_heads, max_priv_len, config.head_dim),
                    device=device,
                    dtype=dtype,
                )

    @property
    def seq_len(self) -> int:
        return self.prefix_len + self.priv_len

    def append_kv(self, layer_idx: int, k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Write new private K, V `[B, H_kv, S, D]` and return active private slice `[B, H_kv, priv_len+S, D]`."""
        s = k.shape[2]
        end = self.priv_len + s
        if end > self.max_priv_len:
            raise RuntimeError(f"Private KV cache overflow: {end} > max_priv_len={self.max_priv_len}")
        self.priv_k[layer_idx][:, :, self.priv_len : end, :] = k
        self.priv_v[layer_idx][:, :, self.priv_len : end, :] = v
        return self.priv_k[layer_idx][:, :, :end, :], self.priv_v[layer_idx][:, :, :end, :]

    def advance(self, n_tokens: int) -> None:
        self.priv_len += n_tokens
        if self.pos_offsets is not None:
            self.pos_offsets += n_tokens

    def to_primed_state(
        self,
        schema_hash: str,
        model_fingerprint: str,
        last_hidden: torch.Tensor,
        *,
        consume: bool = False,
    ) -> PrimedSchemaState:
        """Freeze a B=1 unprimed prefill cache into an immutable PrimedSchemaState.

        When `consume=True` and `priv_len == max_priv_len`, transfers ownership of the
        backing KV buffers directly to avoid duplicating multi-GB long-context KV tensors.
        """
        if self.batch_size != 1 or self.prefix_len != 0:
            raise ValueError("to_primed_state requires a B=1 unprimed prefill cache")
        reuse_kv = consume and self.priv_len == self.max_priv_len
        shared_k = {
            k: (v.detach() if reuse_kv else v[:, :, : self.priv_len, :].detach().clone())
            for k, v in self.priv_k.items()
        }
        shared_v = {
            k: (v.detach() if reuse_kv else v[:, :, : self.priv_len, :].detach().clone())
            for k, v in self.priv_v.items()
        }
        if consume:
            self.priv_k.clear()
            self.priv_v.clear()
        return PrimedSchemaState(
            schema_hash=schema_hash,
            model_fingerprint=model_fingerprint,
            prefix_len=self.priv_len,
            last_hidden=last_hidden.detach().clone(),
            conv_states={k: v.detach().clone() for k, v in self.conv_states.items()},
            gdn_states={k: v.detach().clone() for k, v in self.gdn_states.items()},
            shared_k=shared_k,
            shared_v=shared_v,
        )


def compute_schema_hash(prompt_prefix_ids: list[int]) -> str:
    h = hashlib.sha256()
    h.update(",".join(map(str, prompt_prefix_ids)).encode("ascii"))
    return h.hexdigest()[:16]


def compute_model_fingerprint(model_dir: str | Path) -> str:
    p = Path(model_dir).resolve()
    h = hashlib.sha256()
    h.update(str(p).encode("utf-8"))
    cfg = p / "config.json"
    if cfg.is_file():
        h.update(cfg.read_bytes())
    for sf in sorted(p.glob("*.safetensors")):
        st = sf.stat()
        h.update(f"{sf.name}:{st.st_size}:{st.st_mtime_ns}".encode("utf-8"))
    return h.hexdigest()[:12]
