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
from cero1.graph_decode import B1CUDAGraphRunner, BatchedCUDAGraphRunner, select_batch_bucket
from cero1.kernels.b1_decode_attn import HAS_TRITON as _HAS_B1_GRAPH_TRITON
from cero1.kernels.lm_head_sampler import fused_lm_head_sample
from cero1.model import CeroQwen35Model, preload_fla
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
    """Question-specific suffix, placed after the shared schema prefix (thinking off)."""
    parts = [f"Comments: {'on' if comments else 'off'}"]
    if evidence.strip():
        parts.append(f"Notes: {evidence.strip()}")
    parts.append(f"Question: {question.strip()}")
    body = "\n".join(parts)
    return f"{body}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


def format_chat_messages(messages: Sequence[dict[str, Any]], *, enable_thinking: bool = False) -> str:
    """Format OpenAI-style chat messages using the model's chat template tokens."""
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
        quant: str = "none",
        model_fingerprint: str = "inmemory",
        cache_dir: str | Path | None = None,
        idle_unload_s: float = 0.0,
        use_cuda_graph: bool = True,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.target_device = torch.device(device)
        self.dtype = dtype
        self.quant = quant
        self.model_fingerprint = model_fingerprint
        self.chat_template: str | None = None
        # Opt-in disk cache: only persist primed schema states when --cache-dir is explicitly provided.
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self.idle_unload_s = float(idle_unload_s)
        self.use_cuda_graph = bool(use_cuda_graph)

        self._lock = threading.RLock()
        self._on_gpu = self.target_device.type == "cuda" and next(model.parameters()).device.type == "cuda"
        self._last_used = time.monotonic()
        self._active_schema_hash: str | None = None
        self._active_primed: PrimedSchemaState | None = None
        self._b1_graph_runner: B1CUDAGraphRunner | None = None
        self._batched_graph_runners: dict[int, BatchedCUDAGraphRunner] = {}
        self._batched_conv_pool: dict[int, torch.Tensor] = {}
        self._batched_gdn_pool: dict[int, torch.Tensor] = {}
        self._batched_pool_cap: int = 0
        self._prefill_warmed = False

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
        use_cuda_graph: bool = True,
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
            quant=quant,
            model_fingerprint=fp,
            cache_dir=cache_dir,
            idle_unload_s=idle_unload_s,
            use_cuda_graph=use_cuda_graph,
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

    def _sync(self) -> None:
        if self.target_device.type == "cuda":
            torch.cuda.synchronize(self.target_device)

    def _check_context_limit(self, prompt_tokens: int, max_new_tokens: int = 0) -> None:
        limit = int(getattr(self.model.config, "max_position_embeddings", 0) or 262144)
        if prompt_tokens + max_new_tokens > limit:
            raise ValueError(
                f"prompt ({prompt_tokens} tokens) plus max_tokens ({max_new_tokens}) exceeds the context window ({limit})"
            )

    def offload_to_cpu(self) -> None:
        """Move model weights and active primed schema state off GPU VRAM to host RAM."""
        with self._lock:
            self._b1_graph_runner = None
            self._batched_graph_runners.clear()
            self._batched_conv_pool.clear()
            self._batched_gdn_pool.clear()
            self._batched_pool_cap = 0
            self.model.to("cpu")
            if self._active_primed is not None:
                self._active_primed = self._active_primed.to("cpu")
            self._on_gpu = False
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def _get_b1_graph_runner(self) -> B1CUDAGraphRunner | None:
        if (
            not self.use_cuda_graph
            or self.target_device.type != "cuda"
            or self.dtype not in (torch.bfloat16, torch.float16)
            or self.quant not in ("none", "int8")
            or not _HAS_B1_GRAPH_TRITON
        ):
            return None
        if self._b1_graph_runner is None:
            self._b1_graph_runner = B1CUDAGraphRunner(
                self.model,
                device=self.target_device,
                dtype=self.dtype,
            )
        return self._b1_graph_runner

    def _get_batched_graph_runner(self, batch_size: int) -> BatchedCUDAGraphRunner | None:
        if (
            not self.use_cuda_graph
            or self.target_device.type != "cuda"
            or self.dtype not in (torch.bfloat16, torch.float16)
            or self.quant not in ("none", "int8")
            or not _HAS_B1_GRAPH_TRITON
        ):
            return None
        rdim = self.model.config.rotary_dim
        if (rdim & (rdim - 1)) != 0:
            return None
        # Ensure projections are fused (batched graph kernel reads fused qkv_proj).
        for layer in self.model.layers:
            if layer.layer_type != "linear_attention" and layer.mixer.qkv_proj is None:
                return None
        bucket = select_batch_bucket(batch_size)
        if bucket is None:
            return None
        runner = self._batched_graph_runners.get(bucket)
        if runner is None:
            if bucket > self._batched_pool_cap:
                # Grow the single shared GDN/conv backing pool to `bucket` and drop older
                # graphs bound to the smaller pool so total pool VRAM never exceeds 1x max bucket.
                self._batched_graph_runners.clear()
                self._batched_conv_pool.clear()
                self._batched_gdn_pool.clear()
                cfg = self.model.config
                for i, ltype in enumerate(cfg.layer_types):
                    if ltype == "linear_attention":
                        self._batched_conv_pool[i] = torch.zeros(
                            (bucket, cfg.linear_qkv_dim, cfg.linear_conv_kernel_dim - 1),
                            device=self.target_device,
                            dtype=self.dtype,
                        )
                        self._batched_gdn_pool[i] = torch.zeros(
                            (bucket, cfg.linear_num_value_heads, cfg.linear_key_head_dim, cfg.linear_value_head_dim),
                            device=self.target_device,
                            dtype=torch.float32,
                        )
                self._batched_pool_cap = bucket
            runner = BatchedCUDAGraphRunner(
                self.model,
                bucket,
                device=self.target_device,
                dtype=self.dtype,
                conv_pool=self._batched_conv_pool,
                gdn_pool=self._batched_gdn_pool,
            )
            self._batched_graph_runners[bucket] = runner
        return runner

    def warmup_b1_decode_graph(self) -> None:
        """Pre-capture the single schema-independent B=1 CUDA Graph decode step on GPU."""
        with self._lock:
            self.ensure_loaded()
            self._get_b1_graph_runner()

    def ensure_loaded(self) -> None:
        """Ensure model weights are resident on target device (reloads after idle offload)."""
        with self._lock:
            self._last_used = time.monotonic()
            if self.target_device.type == "cuda" and not self._on_gpu:
                self.model.to(self.target_device)
                if self._active_primed is not None:
                    self._active_primed = self._active_primed.to(self.target_device)
                self._on_gpu = True
            if self.target_device.type == "cuda" and not self._prefill_warmed:
                self._prefill_warmed = True
                preload_fla()
                # Warm prefill Triton/FLA kernels once on a tiny 4-token dummy input so
                # first-call prime_ms/prefill_ms measures prompt reading, not kernel loading.
                with torch.no_grad():
                    w_ids = torch.zeros((1, 4), dtype=torch.long, device=self.target_device)
                    w_cache = HybridDecodeCache(
                        self.model.config,
                        batch_size=1,
                        max_priv_len=4,
                        device=self.target_device,
                        dtype=self.dtype,
                    )
                    self.model.forward_hidden(w_ids, w_cache, last_only=True)
                    self._sync()

    def _idle_loop(self) -> None:
        while not self._stop_watchdog.wait(timeout=max(1.0, min(10.0, self.idle_unload_s / 4.0))):
            with self._lock:
                if self._on_gpu and (time.monotonic() - self._last_used) >= self.idle_unload_s:
                    self.offload_to_cpu()

    def close(self) -> None:
        self._stop_watchdog.set()
        if self._watchdog_thread is not None:
            self._watchdog_thread.join(timeout=2.0)
        self._b1_graph_runner = None
        self._batched_graph_runners.clear()
        self._batched_conv_pool.clear()
        self._batched_gdn_pool.clear()
        self._batched_pool_cap = 0

    @torch.no_grad()
    def prime_schema_ids(
        self,
        prefix_ids: list[int],
        *,
        use_disk_cache: bool = True,
    ) -> tuple[PrimedSchemaState, bool, float]:
        """Prime a schema prefix once (or load from RAM/disk cache). Returns `(state, cache_hit, ms)`."""
        self._check_context_limit(len(prefix_ids), 0)
        with self._lock:
            self.ensure_loaded()
            self._sync()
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

            # Release previous primed schema KV before allocating a new long-context prefill cache.
            self._active_schema_hash = None
            self._active_primed = None
            p_tensor = torch.tensor([prefix_ids], dtype=torch.long, device=self.target_device)
            cache = HybridDecodeCache(
                self.model.config,
                batch_size=1,
                max_priv_len=len(prefix_ids),
                device=self.target_device,
                dtype=self.dtype,
            )
            hidden = self.model.forward_hidden(p_tensor, cache, last_only=True)
            primed = cache.to_primed_state(shash, self.model_fingerprint, hidden[:, -1:, :], consume=True)
            if use_disk_cache and self.cache_dir is not None:
                primed.save_disk(self.cache_dir)

            self._active_schema_hash = shash
            self._active_primed = primed
            self._sync()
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

            self._check_context_limit(primed.prefix_len + max_q, gen_cfg.max_new_tokens)
            runner: B1CUDAGraphRunner | None = None
            if B == 1 and gen_cfg.temperature <= 0.0 and gen_cfg.max_new_tokens > 1 and max_q > 0:
                runner = self._get_b1_graph_runner()

            self._sync()
            t_pre = time.perf_counter()
            if runner is not None:
                cache = runner.make_prefill_cache(primed, max_priv)
                s_tensor = torch.tensor(suffix_ids_batch, dtype=torch.long, device=self.target_device)
                h = self.model.forward_hidden(s_tensor, cache, last_only=True)
                self._sync()
                prefill_ms = (time.perf_counter() - t_pre) * 1000.0

                t_dec = time.perf_counter()
                next_tok = fused_lm_head_sample(
                    h[:, -1, :],
                    self.model.lm_head_weight,
                    temperature=0.0,
                )
                if not stop_ids:
                    tok_buf = torch.empty((1, gen_cfg.max_new_tokens), dtype=torch.long, device=self.target_device)
                    tok_buf[:, 0] = next_tok
                    runner.arm(cache, next_tok)
                    for step in range(1, gen_cfg.max_new_tokens):
                        tok_buf[:, step] = runner.step()
                    torch.cuda.synchronize()
                    decode_ms = (time.perf_counter() - t_dec) * 1000.0
                    self._last_used = time.monotonic()
                    return tok_buf.tolist(), prefill_ms, decode_ms

                gen_0: list[int] = []
                tid = int(next_tok.item())
                if tid not in stop_ids:
                    gen_0.append(tid)
                    keep_going = True if on_token is None else (on_token(0, tid) is not False)
                    if keep_going:
                        runner.arm(cache, next_tok)
                        for _ in range(1, gen_cfg.max_new_tokens):
                            tid = int(runner.step().item())
                            if tid in stop_ids:
                                break
                            gen_0.append(tid)
                            if on_token is not None and on_token(0, tid) is False:
                                break
                decode_ms = (time.perf_counter() - t_dec) * 1000.0
                self._last_used = time.monotonic()
                return [gen_0], prefill_ms, decode_ms

            batched_runner = (
                self._get_batched_graph_runner(B)
                if (B >= 2 and gen_cfg.temperature <= 0.0 and gen_cfg.max_new_tokens > 1)
                else None
            )

            def _alloc_batch_cache() -> HybridDecodeCache:
                if batched_runner is not None:
                    return batched_runner.make_prefill_cache(primed, B, max_priv)
                return HybridDecodeCache(
                    self.model.config,
                    batch_size=B,
                    max_priv_len=max_priv,
                    device=self.target_device,
                    dtype=self.dtype,
                    primed=primed,
                )

            self._sync()
            t_pre = time.perf_counter()
            same_len = len({len(s) for s in suffix_ids_batch}) == 1
            if same_len:
                cache = _alloc_batch_cache()
                s_tensor = torch.tensor(suffix_ids_batch, dtype=torch.long, device=self.target_device)
                h = self.model.forward_hidden(s_tensor, cache, last_only=True)
                last_h = h[:, -1, :]  # [B, D]
            elif all(len(s) > 0 for s in suffix_ids_batch) and (B * max_q <= 131072):
                # Packed varlen ragged suffix prefill: runs all B variable-length suffixes in one
                # batched forward pass with zero pad tokens in linear/GDN/shared-prefix-attention ops.
                cache = _alloc_batch_cache()
                last_h = self.model.forward_hidden_ragged(list(suffix_ids_batch), cache)
            else:
                # Fallback per-sequence ragged suffix prefill (empty suffixes or extreme length skew).
                cache = _alloc_batch_cache()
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
                            # The padding between this row's suffix and the longest one is masked out of attention,
                            # but masked probabilities are 0 and 0 * NaN = NaN: never leave uninitialized memory there.
                            cache.priv_k[li][b_idx, :, q_len:max_q, :].zero_()
                            cache.priv_v[li][b_idx, :, q_len:max_q, :].zero_()

                cache.priv_len = max_q
                last_h = torch.cat(last_h_list, dim=0)  # [B, D]
            self._sync()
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

            if batched_runner is not None:
                if not stop_ids:
                    tok_buf = torch.empty((B, gen_cfg.max_new_tokens), dtype=torch.long, device=self.target_device)
                    tok_buf[:, 0] = next_tok
                    batched_runner.arm(cache, next_tok)
                    for step in range(1, gen_cfg.max_new_tokens):
                        tok_buf[:, step] = batched_runner.step()[:B]
                    self._sync()
                    batched_runner.release()
                    decode_ms = (time.perf_counter() - t_dec) * 1000.0
                    generated = tok_buf.tolist()
                    self._last_used = time.monotonic()
                    return generated, prefill_ms, decode_ms

                armed = False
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
                    if not armed:
                        batched_runner.arm(cache, next_tok)
                        armed = True
                    next_tok = batched_runner.step()[:B]
                self._sync()
                batched_runner.release()
                decode_ms = (time.perf_counter() - t_dec) * 1000.0
                self._last_used = time.monotonic()
                return generated, prefill_ms, decode_ms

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
        if evidences is not None and len(evidences) != len(questions):
            raise ValueError(f"evidences length ({len(evidences)}) must match questions length ({len(questions)})")
        prefix_ids = self._encode(format_schema_prefix(schema_ddl, dialect=dialect))
        evs = list(evidences) if evidences is not None else [""] * len(questions)
        suffix_ids = [
            self._encode(format_question_suffix(q, comments=gen_cfg.comments, evidence=ev))
            for q, ev in zip(questions, evs)
        ]
        max_q = max((len(s) for s in suffix_ids), default=0)
        self._check_context_limit(len(prefix_ids) + max_q, gen_cfg.max_new_tokens)
        primed, hit, prime_ms = self.prime_schema_ids(prefix_ids, use_disk_cache=use_disk_cache)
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

    def _prepare_chat_prompt(
        self,
        messages: Sequence[dict[str, Any]],
        *,
        tools: Sequence[dict[str, Any]] | None = None,
        use_disk_cache: bool = True,
        enable_thinking: bool = False,
    ) -> tuple[list[int], list[int], list[dict[str, Any]] | None, bool]:
        msgs = normalize_messages(messages)
        tools_list = list(tools) if tools else None
        if self.chat_template is not None:
            full_prompt = render_chat(self.chat_template, msgs, tools=tools_list, enable_thinking=enable_thinking)
        elif tools_list:
            raise ValueError("tool calling needs the model's chat_template.jinja")
        else:
            full_prompt = format_chat_messages(msgs, enable_thinking=enable_thinking)

        sys_idx = full_prompt.find("<|im_end|>\n")
        sys_end = sys_idx + len("<|im_end|>\n")
        if (
            (tools_list or len(msgs) > 2)
            and full_prompt.startswith("<|im_start|>system\n")
            and sys_idx > 0
            and sys_end < len(full_prompt)
        ):
            prefix_str, suffix_str = full_prompt[:sys_end], full_prompt[sys_end:]
            use_disk_cache = False
        else:
            prefix_str, suffix_str = split_cacheable_chat_prefix(full_prompt)

        if prefix_str:
            prefix_ids = self._encode(prefix_str)
            suffix_ids = self._encode(suffix_str)
        else:
            all_ids = self._encode(full_prompt)
            if len(all_ids) > 16:
                prefix_ids, suffix_ids = all_ids[:-16], all_ids[-16:]
            else:
                prefix_ids, suffix_ids = all_ids[: max(1, len(all_ids) - 1)], all_ids[max(1, len(all_ids) - 1) :]
        return prefix_ids, suffix_ids, tools_list, use_disk_cache

    def _build_chat_response(
        self,
        gen_ids_list: Sequence[list[int]],
        *,
        prompt_tokens: int,
        prefix_len: int,
        max_new_tokens: int,
        tools: list[dict[str, Any]] | None,
        hit: bool,
        prefill_ms: float,
        decode_ms: float,
    ) -> dict[str, Any]:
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
            if len(g_ids) >= max_new_tokens:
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
                "cached_prompt_tokens": prefix_len if hit else 0,
                "prefill_ms": round(prefill_ms, 2),
                "decode_ms": round(decode_ms, 2),
                "raw_text": raws,
            },
        }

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
        prefix_ids, suffix_ids, tools_list, use_disk_cache = self._prepare_chat_prompt(
            messages, tools=tools, use_disk_cache=use_disk_cache, enable_thinking=enable_thinking
        )
        n = max(1, int(n))
        prompt_tokens = len(prefix_ids) + len(suffix_ids)
        self._check_context_limit(prompt_tokens, gen_cfg.max_new_tokens)

        primed, hit, prime_ms = self.prime_schema_ids(prefix_ids, use_disk_cache=use_disk_cache)
        gen_ids_list, suf_ms, dec_ms = self.generate_from_primed(
            primed,
            [suffix_ids] * n,
            gen_cfg=gen_cfg,
            on_token=on_token,
        )
        return self._build_chat_response(
            gen_ids_list,
            prompt_tokens=prompt_tokens,
            prefix_len=len(prefix_ids),
            max_new_tokens=gen_cfg.max_new_tokens,
            tools=tools_list,
            hit=hit,
            prefill_ms=prime_ms + suf_ms,
            decode_ms=dec_ms,
        )
