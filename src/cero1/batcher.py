"""Opt-in dynamic micro-batching scheduler on a single persistent GPU worker thread.

Coalesces concurrent greedy /v1/sql and /v1/chat/completions (streaming and non-streaming)
requests that share an identical cached schema prefix into one packed varlen prefill +
bucketed CUDA-Graph batched decode call, while executing all non-batchable GPU work
(/v1/prime, /v1/sql/batch, temperature > 0, n > 1) on the exact same GPU worker thread.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from concurrent.futures import Future
from dataclasses import dataclass
from typing import Any, Callable, Sequence

from cero1.cache import compute_schema_hash
from cero1.engine import (
    CeroEngine,
    GenerationConfig,
    QueryResult,
    format_question_suffix,
    format_schema_prefix,
)
from cero1.parse import parse_output


@dataclass
class _RawWork:
    fn: Callable[..., Any]
    args: tuple[Any, ...]
    kwargs: dict[str, Any]
    future: Future[Any]


@dataclass
class _BatchItem:
    prefix_key: str
    prefix_ids: list[int]
    suffix_ids: list[int]
    max_new_tokens: int
    use_disk_cache: bool
    on_token: Callable[[int, int], bool | None] | None
    build_result: Callable[[list[int], int, float, float, bool], Any]
    future: Future[Any]


class DynamicBatcher:
    """Single-worker GPU scheduler with opt-in same-schema micro-batching."""

    def __init__(
        self,
        engine: CeroEngine,
        *,
        max_batch_size: int = 64,
        coalesce_ms: float = 2.0,
    ) -> None:
        self.engine = engine
        self.max_batch_size = max(1, int(max_batch_size))
        self.coalesce_s = max(0.0, float(coalesce_ms)) / 1000.0
        self._cond = threading.Condition()
        self._queue: deque[_RawWork | _BatchItem] = deque()
        self._stopped = False
        self._thread = threading.Thread(target=self._worker_loop, name="cero1-gpu-batcher", daemon=True)
        self._thread.start()

    def submit(self, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Future[Any]:
        """Run any callable directly on the persistent GPU worker thread (ThreadPoolExecutor-compatible)."""
        fut: Future[Any] = Future()
        with self._cond:
            if self._stopped:
                fut.set_exception(RuntimeError("DynamicBatcher is shut down"))
                return fut
            self._queue.append(_RawWork(fn=fn, args=args, kwargs=kwargs, future=fut))
            self._cond.notify()
        return fut

    def submit_query(
        self,
        schema_ddl: str,
        question: str,
        *,
        dialect: str = "sqlite",
        evidence: str = "",
        gen_cfg: GenerationConfig = GenerationConfig(),
        use_disk_cache: bool = True,
    ) -> Future[QueryResult]:
        if gen_cfg.temperature > 0.0:
            return self.submit(
                self.engine.query,
                schema_ddl,
                question,
                dialect=dialect,
                evidence=evidence,
                gen_cfg=gen_cfg,
                use_disk_cache=use_disk_cache,
            )

        prefix_ids = self.engine._encode(format_schema_prefix(schema_ddl, dialect=dialect))
        suffix_ids = self.engine._encode(
            format_question_suffix(question, comments=gen_cfg.comments, evidence=evidence)
        )
        prefix_key = compute_schema_hash(prefix_ids)
        self.engine._check_context_limit(len(prefix_ids) + len(suffix_ids), gen_cfg.max_new_tokens)

        def _build(g_ids: list[int], prompt_tokens: int, prefill_ms: float, decode_ms: float, hit: bool) -> QueryResult:
            text = self.engine._decode(g_ids)
            return QueryResult(
                raw_text=text,
                parsed=parse_output(text, dialect=dialect),
                prompt_tokens=prompt_tokens,
                generated_tokens=len(g_ids),
                prefill_ms=round(prefill_ms, 2),
                decode_ms=round(decode_ms, 2),
                cache_hit=hit,
            )

        return self._enqueue_batch_item(
            _BatchItem(
                prefix_key=prefix_key,
                prefix_ids=prefix_ids,
                suffix_ids=suffix_ids,
                max_new_tokens=gen_cfg.max_new_tokens,
                use_disk_cache=use_disk_cache,
                on_token=None,
                build_result=_build,
                future=Future(),
            )
        )

    def submit_chat(
        self,
        messages: Sequence[dict[str, Any]],
        *,
        tools: Sequence[dict[str, Any]] | None = None,
        gen_cfg: GenerationConfig = GenerationConfig(),
        n: int = 1,
        use_disk_cache: bool = True,
        enable_thinking: bool = False,
        on_token: Callable[[int, int], bool | None] | None = None,
    ) -> Future[dict[str, Any]]:
        if gen_cfg.temperature > 0.0 or int(n) != 1:
            return self.submit(
                self.engine.chat_complete,
                messages,
                tools=tools,
                gen_cfg=gen_cfg,
                n=n,
                use_disk_cache=use_disk_cache,
                enable_thinking=enable_thinking,
                on_token=on_token,
            )

        prefix_ids, suffix_ids, tools_list, use_disk_cache = self.engine._prepare_chat_prompt(
            messages, tools=tools, use_disk_cache=use_disk_cache, enable_thinking=enable_thinking
        )
        prefix_key = compute_schema_hash(prefix_ids)
        self.engine._check_context_limit(len(prefix_ids) + len(suffix_ids), gen_cfg.max_new_tokens)

        def _build(
            g_ids: list[int], prompt_tokens: int, prefill_ms: float, decode_ms: float, hit: bool
        ) -> dict[str, Any]:
            return self.engine._build_chat_response(
                [g_ids],
                prompt_tokens=prompt_tokens,
                prefix_len=len(prefix_ids),
                max_new_tokens=gen_cfg.max_new_tokens,
                tools=tools_list,
                hit=hit,
                prefill_ms=prefill_ms,
                decode_ms=decode_ms,
            )

        return self._enqueue_batch_item(
            _BatchItem(
                prefix_key=prefix_key,
                prefix_ids=prefix_ids,
                suffix_ids=suffix_ids,
                max_new_tokens=gen_cfg.max_new_tokens,
                use_disk_cache=use_disk_cache,
                on_token=on_token,
                build_result=_build,
                future=Future(),
            )
        )

    def _enqueue_batch_item(self, item: _BatchItem) -> Future[Any]:
        with self._cond:
            if self._stopped:
                item.future.set_exception(RuntimeError("DynamicBatcher is shut down"))
                return item.future
            self._queue.append(item)
            self._cond.notify()
        return item.future

    def shutdown(self, wait: bool = True) -> None:
        with self._cond:
            self._stopped = True
            self._cond.notify_all()
        if wait and self._thread.is_alive():
            self._thread.join(timeout=10.0)

    def _pop_next_batch(self) -> _RawWork | list[_BatchItem] | None:
        with self._cond:
            while not self._queue and not self._stopped:
                self._cond.wait()
            if not self._queue:
                return None

            head = self._queue.popleft()
            if isinstance(head, _RawWork):
                return head

            batch: list[_BatchItem] = [head]
            if self.coalesce_s > 0.0 and not self._queue and self.max_batch_size > 1:
                deadline = time.monotonic() + self.coalesce_s
                while not self._queue and not self._stopped:
                    rem = deadline - time.monotonic()
                    if rem <= 0.0:
                        break
                    self._cond.wait(timeout=rem)

            # Drain all compatible items sharing head's schema prefix, preserving FIFO for others.
            remaining: deque[_RawWork | _BatchItem] = deque()
            while self._queue:
                cand = self._queue.popleft()
                if (
                    isinstance(cand, _BatchItem)
                    and cand.prefix_key == head.prefix_key
                    and len(batch) < self.max_batch_size
                ):
                    batch.append(cand)
                else:
                    remaining.append(cand)
            self._queue = remaining
            return batch

    def _run_batch(self, batch: list[_BatchItem]) -> None:
        try:
            first = batch[0]
            use_disk_cache = any(it.use_disk_cache for it in batch)
            primed, hit, prime_ms = self.engine.prime_schema_ids(
                first.prefix_ids, use_disk_cache=use_disk_cache
            )
            max_toks = max(it.max_new_tokens for it in batch)
            counts = [0] * len(batch)
            has_callbacks = any(it.on_token is not None for it in batch)
            hetero_limits = len({it.max_new_tokens for it in batch}) > 1

            on_token_cb: Callable[[int, int], bool | None] | None = None
            if has_callbacks or hetero_limits:

                def _dispatch(b_idx: int, tid: int) -> bool:
                    it = batch[b_idx]
                    if counts[b_idx] >= it.max_new_tokens:
                        return False
                    counts[b_idx] += 1
                    keep = True
                    if it.on_token is not None:
                        keep = it.on_token(0, tid) is not False
                    return keep and (counts[b_idx] < it.max_new_tokens)

                on_token_cb = _dispatch

            gen_ids_list, suf_ms, dec_ms = self.engine.generate_from_primed(
                primed,
                [it.suffix_ids for it in batch],
                gen_cfg=GenerationConfig(max_new_tokens=max_toks, temperature=0.0),
                on_token=on_token_cb,
            )
            prefill_ms = prime_ms + suf_ms
            for it, g_ids in zip(batch, gen_ids_list):
                trimmed = g_ids[: it.max_new_tokens]
                prompt_tokens = primed.prefix_len + len(it.suffix_ids)
                try:
                    res = it.build_result(trimmed, prompt_tokens, prefill_ms, dec_ms, hit)
                except Exception as exc:  # noqa: BLE001
                    it.future.set_exception(exc)
                else:
                    it.future.set_result(res)
        except Exception as exc:  # noqa: BLE001
            for it in batch:
                if not it.future.done():
                    it.future.set_exception(exc)

    def _worker_loop(self) -> None:
        while True:
            work = self._pop_next_batch()
            if work is None:
                return
            if isinstance(work, _RawWork):
                try:
                    res = work.fn(*work.args, **work.kwargs)
                except Exception as exc:  # noqa: BLE001
                    work.future.set_exception(exc)
                else:
                    work.future.set_result(res)
            else:
                self._run_batch(work)
