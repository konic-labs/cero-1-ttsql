"""Model configuration loader for standalone Cero-1 inference (4B hybrid architecture)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class Qwen35Config:
    vocab_size: int = 248320
    hidden_size: int = 2560
    intermediate_size: int = 9216
    num_hidden_layers: int = 32
    num_attention_heads: int = 16
    num_key_value_heads: int = 4
    head_dim: int = 256
    linear_num_key_heads: int = 16
    linear_num_value_heads: int = 32
    linear_key_head_dim: int = 128
    linear_value_head_dim: int = 128
    linear_conv_kernel_dim: int = 4
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10_000_000.0
    partial_rotary_factor: float = 0.25
    tie_word_embeddings: bool = True
    eos_token_id: int = 248046
    max_position_embeddings: int = 262144
    layer_types: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.layer_types:
            types = tuple(
                "full_attention" if (i + 1) % 4 == 0 else "linear_attention" for i in range(self.num_hidden_layers)
            )
            object.__setattr__(self, "layer_types", types)

    @property
    def rotary_dim(self) -> int:
        return int(self.head_dim * self.partial_rotary_factor)

    @property
    def num_kv_groups(self) -> int:
        return self.num_attention_heads // self.num_key_value_heads

    @property
    def linear_key_dim(self) -> int:
        return self.linear_num_key_heads * self.linear_key_head_dim

    @property
    def linear_value_dim(self) -> int:
        return self.linear_num_value_heads * self.linear_value_head_dim

    @property
    def linear_qkv_dim(self) -> int:
        return 2 * self.linear_key_dim + self.linear_value_dim

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "Qwen35Config":
        tc = raw.get("text_config", raw)
        rope = tc.get("rope_parameters") or {}
        rope_theta = float(rope.get("rope_theta", tc.get("rope_theta", 10_000_000.0)))
        partial = float(rope.get("partial_rotary_factor", tc.get("partial_rotary_factor", 0.25)))
        num_layers = int(tc["num_hidden_layers"])
        raw_types = tc.get("layer_types")
        if raw_types:
            layer_types = tuple(str(t) for t in raw_types)
        else:
            interval = int(tc.get("full_attention_interval", 4))
            layer_types = tuple(
                "full_attention" if (i + 1) % interval == 0 else "linear_attention" for i in range(num_layers)
            )
        eos = tc.get("eos_token_id")
        if isinstance(eos, list):
            eos = int(eos[0]) if eos else 248046
        elif eos is None:
            eos = 248046
        return cls(
            vocab_size=int(tc["vocab_size"]),
            hidden_size=int(tc["hidden_size"]),
            intermediate_size=int(tc["intermediate_size"]),
            num_hidden_layers=num_layers,
            num_attention_heads=int(tc["num_attention_heads"]),
            num_key_value_heads=int(tc["num_key_value_heads"]),
            head_dim=int(tc.get("head_dim", int(tc["hidden_size"]) // int(tc["num_attention_heads"]))),
            linear_num_key_heads=int(tc.get("linear_num_key_heads", 16)),
            linear_num_value_heads=int(tc.get("linear_num_value_heads", 32)),
            linear_key_head_dim=int(tc.get("linear_key_head_dim", 128)),
            linear_value_head_dim=int(tc.get("linear_value_head_dim", 128)),
            linear_conv_kernel_dim=int(tc.get("linear_conv_kernel_dim", 4)),
            rms_norm_eps=float(tc.get("rms_norm_eps", 1e-6)),
            rope_theta=rope_theta,
            partial_rotary_factor=partial,
            tie_word_embeddings=bool(tc.get("tie_word_embeddings", True)),
            eos_token_id=int(eos),
            max_position_embeddings=int(tc.get("max_position_embeddings", 262144)),
            layer_types=layer_types,
        )

    @classmethod
    def from_pretrained(cls, model_dir: str | Path) -> "Qwen35Config":
        cfg_path = Path(model_dir) / "config.json"
        return cls.from_dict(json.loads(cfg_path.read_text(encoding="utf-8")))
