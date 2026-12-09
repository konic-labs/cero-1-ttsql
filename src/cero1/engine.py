"""High-level Cero-1 inference engine: prime-and-fork, disk schema cache, Hydragen batching, on-demand VRAM."""

from __future__ import annotations

import gc
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import torch
from tokenizers import Tokenizer

from cero1.chat import load_chat_template, normalize_messages, parse_tool_calls, render_chat
from cero1.cache import (
    HybridDecodeCache,
    PrimedSchemaState,
    compute_model_fingerprint,
    compute_schema_hash,
)
from cero1.kernels.lm_head_sampler import fused_lm_head_sample
from cero1.model import CeroQwen35Model
from cero1.parse import ParsedOutput, parse_output

DEFAULT_SYSTEM_PROMPT = (
    "You turn questions into SQL. Write one read-only query in the given dialect, using only the given schema. "
    "Start with a short comment that explains your plan, unless comments are off. "
    "If the schema cannot answer the question, write only a comment that ends with UNANSWERABLE: and what is missing."
)


@dataclass(frozen=True)
class GenerationConfig:
    max_new_tokens: int = 512
    temperature: float = 0.0
    top_k: int = 0
    top_p: float = 1.0
    comments: bool = True


@dataclass(frozen=True)
class QueryResult:
    raw_text: str
    parsed: ParsedOutput
    prompt_tokens: int
    generated_tokens: int
    prefill_ms: float
    decode_ms: float
    cache_hit: bool


def format_schema_prefix(schema_ddl: str, dialect: str = "sqlite", system_prompt: str = DEFAULT_SYSTEM_PROMPT) -> str:
    """Shared cacheable prompt prefix (system + dialect + schema). Identical across all questions on a DB."""
    return (
        f"<|im_start|>system\n{system_prompt}<|im_end|>\n"
        f"<|im_start|>user\nDialect: {dialect}\nSchema:\n{schema_ddl.strip()}\n\n"
    )


def format_question_suffix(question: str, *, comments: bool = True, evidence: str = "") -> str:
    """Question-specific suffix placed AFTER the shared schema prefix (Qwen3.5 thinking off)."""
    parts = [f"Comments: {'on' if comments else 'off'}"]
    if evidence.strip():
        parts.append(f"Notes: {evidence.strip()}")
    parts.append(f"Question: {question.strip()}")
    body = "\n".join(parts)
    return f"{body}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"



def format_chat_messages(messages: Sequence[dict[str, Any]], *, enable_thinking: bool = False) -> str:
    """Format OpenAI-style chat messages using Qwen3.5 chat template tokens."""
    chunks: list[str] = []
    for m in messages:
        role = str(m.get("role", "user"))
        raw = m.get("content", "")
        if isinstance(raw, list):
            content = "".join(str(p.get("text", "")) for p in raw if isinstance(p, dict))
        else:
            content = "" if raw is None else str(raw)
        chunks.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
    chunks.append("<|im_start|>assistant\n" if enable_thinking else "<|im_start|>assistant\n<think>\n\n</think>\n\n")
    return "".join(chunks)


def split_cacheable_chat_prefix(full_prompt: str) -> tuple[str, str]:
    """Split a formatted Cero-1 prompt into shared schema prefix and question suffix."""
    for marker in ("\n\nComments:", "\nComments:", "\nQuestion:"):
        idx = full_prompt.rfind(marker)
        if idx > 0:
            cut = idx + (2 if marker.startswith("\n\n") else 1)
            return full_prompt[:cut], full_prompt[cut:]
    return "", full_prompt


class CeroEngine:
    """Standalone Cero-1 runtime with single-schema prime-and-fork, disk cache, and on-demand VRAM."""

    def __init__(
        self,
        model: CeroQwen35Model,
        tokenizer: Tokenizer | Any,
        *,
        device: str | torch.device = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        model_fingerprint: str = "inmemory",
        cache_dir: str | Path | None = None,
        idle_unload_s: float = 0.0,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.target_device = torch.device(device)
        self.dtype = dtype
        self.model_fingerprint = model_fingerprint
        self.chat_template: str | None = None
        self.cache_dir = Path(cache_dir) if cache_dir is not None else Path.home() / ".cache" / "cero1" / "schemas"
        self.idle_unload_s = float(idle_unload_s)

        self._lock = threading.RLock()
        self._on_gpu = self.target_device.type == "cuda" and next(model.parameters()).device.type == "cuda"
        self._last_used = time.monotonic()
        self._active_schema_hash: str | None = None
        self._active_primed: PrimedSchemaState | None = None

        self._stop_watchdog = threading.Event()
        self._watchdog_thread: threading.Thread | None = None
        if self.idle_unload_s > 0.0 and self.target_device.type == "cuda":
            self._watchdog_thread = threading.Thread(target=self._idle_loop, daemon=True)
            self._watchdog_thread.start()

    @classmethod
    def from_pretrained(
        cls,
        model_dir: str | Path,
        *,
        device: str | torch.device = "auto",
        dtype: torch.dtype | None = None,
        quant: str = "none",
        cache_dir: str | Path | None = None,
        idle_unload_s: float = 0.0,
    ) -> "CeroEngine":
        root = Path(model_dir)
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else torch.device(device)
        dt = dtype if dtype is not None else (torch.bfloat16 if dev.type == "cuda" else torch.float32)
        model = CeroQwen35Model.from_pretrained(root, device=dev, dtype=dt, quant=quant)
        tok = Tokenizer.from_file(str(root / "tokenizer.json"))
        fp = compute_model_fingerprint(root)
        eng = cls(
            model,
            tok,
            device=dev,
            dtype=dt,
            model_fingerprint=fp,
            cache_dir=cache_dir,
            idle_unload_s=idle_unload_s,
        )
        eng.chat_template = load_chat_template(root)
        return eng

    def _encode(self, text: str) -> list[int]:
        if hasattr(self.tokenizer, "encode"):
            out = self.tokenizer.encode(text)
            if hasattr(out, "ids"):
                return list(out.ids)
            return list(out)
        raise TypeError("Unsupported tokenizer")

    def _decode(self, ids: Sequence[int]) -> str:
        return str(self.tokenizer.decode(list(ids), skip_special_tokens=True))

    def _stop_ids(self) -> set[int]:
        ids: set[int] = {int(self.model.config.eos_token_id)}
        if hasattr(self.tokenizer, "token_to_id"):
            for tok in ("<|im_end|>", "<|endoftext|>"):
                tid = self.tokenizer.token_to_id(tok)
                if tid is not None:
                    ids.add(int(tid))
        return ids

    def offload_to_cpu(self) -> None:
        """Move model weights and active primed schema state off GPU VRAM to host RAM."""
        with self._lock:
            self.model.to("cpu")
            if self._active_primed is not None:
                self._active_primed = self._active_primed.to("cpu")
            self._on_gpu = False
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def ensure_loaded(self) -> None:
        """Ensure model weights are resident on target device (reloads after idle offload)."""
        with self._lock:
            self._last_used = time.monotonic()
            if self.target_device.type == "cuda" and not self._on_gpu:
                self.model.to(self.target_device)
                if self._active_primed is not None:
                    self._active_primed = self._active_primed.to(self.target_device)
                self._on_gpu = True

    def _idle_loop(self) -> None:
        while not self._stop_watchdog.wait(timeout=max(1.0, min(10.0, self.idle_unload_s / 4.0))):
            with self._lock:
                if self._on_gpu and (time.monotonic() - self._last_used) >= self.idle_unload_s:
                    self.offload_to_cpu()

    def close(self) -> None:
        self._stop_watchdog.set()
        if self._watchdog_thread is not None:
            self._watchdog_thread.join(timeout=2.0)

    @torch.no_grad()
    def prime_schema_ids(
        self,
        prefix_ids: list[int],
        *,
        use_disk_cache: bool = True,
    ) -> tuple[PrimedSchemaState, bool, float]:
        """Prime a schema prefix once (or load from RAM/disk cache). Returns `(state, cache_hit, ms)`."""
        with self._lock:
            self.ensure_loaded()
            t0 = time.perf_counter()
            shash = compute_schema_hash(prefix_ids)

            if self._active_schema_hash == shash and self._active_primed is not None:
                return self._active_primed, True, (time.perf_counter() - t0) * 1000.0

            if use_disk_cache and self.cache_dir is not None:
                loaded = PrimedSchemaState.load_disk(
                    self.cache_dir, self.model_fingerprint, shash, device=self.target_device
                )
                if loaded is not None:
                    self._active_schema_hash = shash
                    self._active_primed = loaded
                    return loaded, True, (time.perf_counter() - t0) * 1000.0

            p_tensor = torch.tensor([prefix_ids], dtype=torch.long, device=self.target_device)
            cache = HybridDecodeCache(
                self.model.config,
                batch_size=1,
                max_priv_len=len(prefix_ids),
                device=self.target_device,
                dtype=self.dtype,
            )
            hidden = self.model.forward_hidden(p_tensor, cache, last_only=True)
            primed = cache.to_primed_state(shash, self.model_fingerprint, hidden[:, -1:, :])
            if use_disk_cache and self.cache_dir is not None:
                primed.save_disk(self.cache_dir)

            self._active_schema_hash = shash
            self._active_primed = primed
            return primed, False, (time.perf_counter() - t0) * 1000.0

    def prime_schema(
        self,
        schema_ddl: str,
        *,
        dialect: str = "sqlite",
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        use_disk_cache: bool = True,
    ) -> tuple[PrimedSchemaState, bool, float]:
        prefix_ids = self._encode(format_schema_prefix(schema_ddl, dialect=dialect, system_prompt=system_prompt))
        return self.prime_schema_ids(prefix_ids, use_disk_cache=use_disk_cache)

    @torch.no_grad()
    def generate_from_primed(
        self,
        primed: PrimedSchemaState,
        suffix_ids_batch: Sequence[list[int]],
        *,
        gen_cfg: GenerationConfig = GenerationConfig(),
        eos_id: int | None = None,
        on_token: Callable[[int, int], bool | None] | None = None,
    ) -> tuple[list[list[int]], float, float]:
        """Generate completions for B questions sharing one PrimedSchemaState using Hydragen batched attention."""
        with self._lock:
            self.ensure_loaded()
            B = len(suffix_ids_batch)
            if B == 0:
                return [], 0.0, 0.0
            stop_ids = self._stop_ids() if eos_id is None else ({int(eos_id)} if eos_id >= 0 else set())
            max_q = max(len(s) for s in suffix_ids_batch)
            max_priv = max_q + gen_cfg.max_new_tokens + 1

            t_pre = time.perf_counter()
            same_len = len({len(s) for s in suffix_ids_batch}) == 1
            if same_len:
                cache = HybridDecodeCache(
                    self.model.config,
                    batch_size=B,
                    max_priv_len=max_priv,
                    device=self.target_device,
                    dtype=self.dtype,
                    primed=primed,
                )
                s_tensor = torch.tensor(suffix_ids_batch, dtype=torch.long, device=self.target_device)
                h = self.model.forward_hidden(s_tensor, cache, last_only=True)
                last_h = h[:, -1, :]  # [B, D]
            else:
                # Exact ragged suffix prefill: each short question suffix runs cleanly with zero pad tokens
                # reusing zero-copy shared schema KV, then merges into one Hydragen decode cache.
                cache = HybridDecodeCache(
                    self.model.config,
                    batch_size=B,
                    max_priv_len=max_priv,
                    device=self.target_device,
                    dtype=self.dtype,
                    primed=primed,
                )
                cache.priv_valid_mask = torch.zeros((B, max_priv), dtype=torch.bool, device=self.target_device)
                cache.pos_offsets = torch.empty((B,), dtype=torch.long, device=self.target_device)
                last_h_list: list[torch.Tensor] = []

                for b_idx, s_ids in enumerate(suffix_ids_batch):
                    sub_cache = HybridDecodeCache(
                        self.model.config,
                        batch_size=1,
                        max_priv_len=len(s_ids),
                        device=self.target_device,
                        dtype=self.dtype,
                        primed=primed,
                    )
                    sub_t = torch.tensor([s_ids], dtype=torch.long, device=self.target_device)
                    sub_h = self.model.forward_hidden(sub_t, sub_cache, last_only=True)
                    last_h_list.append(sub_h[:, -1, :])

                    q_len = len(s_ids)
                    cache.priv_valid_mask[b_idx, :q_len] = True
                    cache.pos_offsets[b_idx] = primed.prefix_len + q_len
                    for li, ltype in enumerate(self.model.config.layer_types):
                        if ltype == "linear_attention":
                            cache.conv_states[li][b_idx].copy_(sub_cache.conv_states[li][0])
                            cache.gdn_states[li][b_idx].copy_(sub_cache.gdn_states[li][0])
                        else:
                            cache.priv_k[li][b_idx, :, :q_len, :].copy_(sub_cache.priv_k[li][0, :, :q_len, :])
                            cache.priv_v[li][b_idx, :, :q_len, :].copy_(sub_cache.priv_v[li][0, :, :q_len, :])

                cache.priv_len = max_q
                last_h = torch.cat(last_h_list, dim=0)  # [B, D]
            prefill_ms = (time.perf_counter() - t_pre) * 1000.0

            t_dec = time.perf_counter()
            generated: list[list[int]] = [[] for _ in range(B)]
            finished = [False] * B

            next_tok = fused_lm_head_sample(
                last_h,
                self.model.lm_head_weight,
                temperature=gen_cfg.temperature,
                top_k=gen_cfg.top_k,
                top_p=gen_cfg.top_p,
            )

            if not stop_ids:
                # Zero host-sync decode loop (used in fixed-length benchmarks / eos_id=-1).
                tok_buf = torch.empty((B, gen_cfg.max_new_tokens), dtype=torch.long, device=self.target_device)
                for step in range(gen_cfg.max_new_tokens):
                    tok_buf[:, step] = next_tok
                    if step + 1 >= gen_cfg.max_new_tokens:
                        break
                    step_in = next_tok.unsqueeze(1)
                    h_step = self.model.forward_hidden(step_in, cache)
                    next_tok = fused_lm_head_sample(
                        h_step[:, -1, :],
                        self.model.lm_head_weight,
                        temperature=gen_cfg.temperature,
                        top_k=gen_cfg.top_k,
                        top_p=gen_cfg.top_p,
                    )
                if self.target_device.type == "cuda":
                    torch.cuda.synchronize()
                decode_ms = (time.perf_counter() - t_dec) * 1000.0
                generated = tok_buf.tolist()
            else:
                for step in range(gen_cfg.max_new_tokens):
                    tok_list = next_tok.tolist()
                    all_done = True
                    for b_idx, tid in enumerate(tok_list):
                        if not finished[b_idx]:
                            if tid in stop_ids:
                                finished[b_idx] = True
                            else:
                                generated[b_idx].append(int(tid))
                                if on_token is not None and on_token(b_idx, int(tid)) is False:
                                    finished[b_idx] = True
                                else:
                                    all_done = False
                    if all_done or step + 1 >= gen_cfg.max_new_tokens:
                        break
                    step_in = next_tok.unsqueeze(1)  # [B, 1]
                    h_step = self.model.forward_hidden(step_in, cache)
                    next_tok = fused_lm_head_sample(
                        h_step[:, -1, :],
                        self.model.lm_head_weight,
                        temperature=gen_cfg.temperature,
                        top_k=gen_cfg.top_k,
                        top_p=gen_cfg.top_p,
                    )
                decode_ms = (time.perf_counter() - t_dec) * 1000.0
            self._last_used = time.monotonic()
            return generated, prefill_ms, decode_ms

    def query_batch(
        self,
        schema_ddl: str,
        questions: Sequence[str],
        *,
        dialect: str = "sqlite",
        evidences: Sequence[str] | None = None,
        gen_cfg: GenerationConfig = GenerationConfig(),
        use_disk_cache: bool = True,
    ) -> list[QueryResult]:
        primed, hit, prime_ms = self.prime_schema(schema_ddl, dialect=dialect, use_disk_cache=use_disk_cache)
        evs = list(evidences) if evidences is not None else [""] * len(questions)
        suffix_ids = [
            self._encode(format_question_suffix(q, comments=gen_cfg.comments, evidence=ev))
            for q, ev in zip(questions, evs)
        ]
        gen_ids_list, suf_ms, dec_ms = self.generate_from_primed(primed, suffix_ids, gen_cfg=gen_cfg)
        out: list[QueryResult] = []
        for s_ids, g_ids in zip(suffix_ids, gen_ids_list):
            text = self._decode(g_ids)
            out.append(
                QueryResult(
                    raw_text=text,
                    parsed=parse_output(text, dialect=dialect),
                    prompt_tokens=primed.prefix_len + len(s_ids),
                    generated_tokens=len(g_ids),
                    prefill_ms=round(prime_ms + suf_ms, 2),
                    decode_ms=round(dec_ms, 2),
                    cache_hit=hit,
                )
            )
        return out

    def query(
        self,
        schema_ddl: str,
        question: str,
        *,
        dialect: str = "sqlite",
        evidence: str = "",
        gen_cfg: GenerationConfig = GenerationConfig(),
        use_disk_cache: bool = True,
    ) -> QueryResult:
        return self.query_batch(
            schema_ddl,
            [question],
            dialect=dialect,
            evidences=[evidence],
            gen_cfg=gen_cfg,
            use_disk_cache=use_disk_cache,
        )[0]

    def chat_complete(
        self,
        messages: Sequence[dict[str, Any]],
        *,
        tools: Sequence[dict[str, Any]] | None = None,
        gen_cfg: GenerationConfig = GenerationConfig(),
        n: int = 1,
        use_disk_cache: bool = True,
        enable_thinking: bool = False,
        on_token: Callable[[int, int], bool | None] | None = None,
    ) -> dict[str, Any]:
        """OpenAI-compatible chat completion: the model's own chat template, tool calls, shared-prefix caching."""
        msgs = normalize_messages(messages)
        tools = list(tools) if tools else None
        if self.chat_template is not None:
            full_prompt = render_chat(self.chat_template, msgs, tools=tools, enable_thinking=enable_thinking)
        elif tools:
            raise ValueError("tool calling needs the model's chat_template.jinja")
        else:
            full_prompt = format_chat_messages(msgs, enable_thinking=enable_thinking)

        sys_idx = full_prompt.find("<|im_end|>\n")
        sys_end = sys_idx + len("<|im_end|>\n")
        if (tools or len(msgs) > 2) and full_prompt.startswith("<|im_start|>system\n") and sys_idx > 0 and sys_end < len(full_prompt):
            # Agent and multi-turn chats: the system block (prompt and tools) is what every turn shares.
            prefix_str, suffix_str = full_prompt[:sys_end], full_prompt[sys_end:]
            use_disk_cache = False
        else:
            prefix_str, suffix_str = split_cacheable_chat_prefix(full_prompt)
        n = max(1, int(n))

        if prefix_str:
            prefix_ids = self._encode(prefix_str)
            suffix_ids = self._encode(suffix_str)
        else:
            all_ids = self._encode(full_prompt)
            if len(all_ids) > 16:
                prefix_ids, suffix_ids = all_ids[:-16], all_ids[-16:]
            else:
                prefix_ids, suffix_ids = all_ids[: max(1, len(all_ids) - 1)], all_ids[max(1, len(all_ids) - 1) :]

        prompt_tokens = len(prefix_ids) + len(suffix_ids)
        limit = int(getattr(self.model.config, "max_position_embeddings", 0) or 262144)
        if prompt_tokens + gen_cfg.max_new_tokens > limit:
            raise ValueError(
                f"prompt ({prompt_tokens} tokens) plus max_tokens ({gen_cfg.max_new_tokens}) exceeds the context window ({limit})"
            )

        primed, hit, prime_ms = self.prime_schema_ids(prefix_ids, use_disk_cache=use_disk_cache)
        gen_ids_list, suf_ms, dec_ms = self.generate_from_primed(
            primed,
            [suffix_ids] * n,
            gen_cfg=gen_cfg,
            on_token=on_token,
        )
        choices = []
        raws: list[str] = []
        comp_tokens = 0
        for idx, g_ids in enumerate(gen_ids_list):
            comp_tokens += len(g_ids)
            raw = self._decode(g_ids)
            raws.append(raw)
            content, calls = parse_tool_calls(raw, tools) if tools else (raw, [])
            message: dict[str, Any] = {"role": "assistant", "content": content.strip() if calls else content}
            if calls:
                message["tool_calls"] = calls
                if not message["content"]:
                    message["content"] = None
            if len(g_ids) >= gen_cfg.max_new_tokens:
                finish_reason = "length"
            else:
                finish_reason = "tool_calls" if calls else "stop"
            choices.append({"index": idx, "message": message, "finish_reason": finish_reason})
        return {
            "id": f"chatcmpl-{int(time.time() * 1000)}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": self.model_fingerprint,
            "choices": choices,
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": comp_tokens,
                "total_tokens": prompt_tokens + comp_tokens,
            },
            "cero1_meta": {
                "cache_hit": hit,
                "cached_prompt_tokens": len(prefix_ids) if hit else 0,
                "prefill_ms": round(prime_ms + suf_ms, 2),
                "decode_ms": round(dec_ms, 2),
                "raw_text": raws,
            },
        }
