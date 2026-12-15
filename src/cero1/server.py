"""Lean stdlib HTTP server for Cero-1 (/health, /v1/models, /v1/chat/completions, /v1/sql, /v1/sql/batch, /v1/prime)."""

from __future__ import annotations

import json
import math
import queue
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from cero1.batcher import DynamicBatcher
from cero1.chat import ContentStreamer
from cero1.engine import CeroEngine, GenerationConfig

SUPPORTED_DIALECTS = ("sqlite", "postgresql", "spark")


class BadRequest(ValueError):
    """A request the server refuses with 400 and a message that names the problem."""


def _text(body: dict[str, Any], key: str) -> str:
    if key not in body:
        raise BadRequest(f"missing required field '{key}'")
    value = body[key]
    if not isinstance(value, str) or not value.strip():
        raise BadRequest(f"'{key}' must be a non-empty string")
    return value


def _text_list(body: dict[str, Any], key: str) -> list[str]:
    if key not in body:
        raise BadRequest(f"missing required field '{key}'")
    value = body[key]
    if not isinstance(value, list) or not value or not all(isinstance(v, str) and v.strip() for v in value):
        raise BadRequest(f"'{key}' must be a non-empty list of non-empty strings")
    return value


def _dialect(body: dict[str, Any]) -> str:
    dialect = body.get("dialect", "sqlite")
    if dialect not in SUPPORTED_DIALECTS:
        raise BadRequest(f"unsupported dialect {dialect!r}; use one of: {', '.join(SUPPORTED_DIALECTS)}")
    return dialect


def _evidences(body: dict[str, Any], n_questions: int) -> list[str] | None:
    evs = body.get("evidences")
    if evs is None:
        return None
    if not isinstance(evs, list) or len(evs) != n_questions or not all(e is None or isinstance(e, str) for e in evs):
        raise BadRequest(f"'evidences' must be a list of {n_questions} strings (or nulls), one per question")
    return [e or "" for e in evs]


def _integer_setting(body: dict[str, Any], key: str, default: int, minimum: int) -> int:
    value = body.get(key)
    if value is None:
        return default
    if type(value) is not int or value < minimum:
        raise BadRequest(f"'{key}' must be an integer of at least {minimum}")
    return value


def _float_setting(body: dict[str, Any], key: str, default: float) -> float:
    value = body.get(key)
    if value is None:
        return default
    if type(value) not in (int, float):
        raise BadRequest(f"'{key}' must be a finite number")
    try:
        if math.isfinite(value):
            return float(value)
    except OverflowError:
        pass
    raise BadRequest(f"'{key}' must be a finite number")


def _generation_config(body: dict[str, Any], *, chat: bool = False) -> GenerationConfig:
    max_key = "max_completion_tokens" if chat and body.get("max_completion_tokens") is not None else "max_tokens"
    temperature = _float_setting(body, "temperature", 0.0)
    top_p = _float_setting(body, "top_p", 1.0)
    if temperature < 0:
        raise BadRequest("'temperature' must be non-negative")
    if not 0 < top_p <= 1:
        raise BadRequest("'top_p' must be greater than 0 and at most 1")
    return GenerationConfig(
        max_new_tokens=_integer_setting(body, max_key, 512, 1),
        temperature=temperature,
        top_k=_integer_setting(body, "top_k", 0, 0) if chat else 0,
        top_p=top_p,
        comments=True if chat else bool(body.get("comments", True)),
    )


class _Server(ThreadingHTTPServer):
    # socketserver's default listen backlog is 5: a burst of new connections (for example 32 clients at
    # once) overflowed it and clients saw "connection reset by peer".
    request_queue_size = 1024
    daemon_threads = True


def make_handler(
    engine: CeroEngine,
    served_model_name: str | None = None,
    request_log: str | None = None,
    gpu_executor: ThreadPoolExecutor | DynamicBatcher | None = None,
    dynamic_batch: bool = False,
):
    name = served_model_name or engine.model_fingerprint
    log_lock = threading.Lock()
    if gpu_executor is not None:
        executor: ThreadPoolExecutor | DynamicBatcher = gpu_executor
    elif dynamic_batch:
        executor = DynamicBatcher(engine)
    else:
        executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="cero1-gpu")
    batcher = executor if isinstance(executor, DynamicBatcher) else None

    class CeroRequestHandler(BaseHTTPRequestHandler):
        def _send_json(self, status: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                body = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                raise BadRequest("request body is not valid JSON") from None
            if not isinstance(body, dict):
                raise BadRequest("request body must be a JSON object")
            return body

        def do_GET(self) -> None:
            if self.path == "/health":
                self._send_json(200, {"status": "ok", "model": engine.model_fingerprint})
            elif self.path == "/v1/models":
                self._send_json(
                    200,
                    {
                        "object": "list",
                        "data": [
                            {
                                "id": name,
                                "object": "model",
                                "owned_by": "cero1",
                            }
                        ],
                    },
                )
            else:
                self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:
            try:
                body = self._read_json()
                if self.path == "/v1/prime":
                    state, hit, ms = executor.submit(
                        engine.prime_schema,
                        _text(body, "schema"),
                        dialect=_dialect(body),
                        use_disk_cache=bool(body.get("use_disk_cache", True)),
                    ).result()
                    self._send_json(
                        200,
                        {
                            "schema_hash": state.schema_hash,
                            "prefix_tokens": state.prefix_len,
                            "cache_hit": hit,
                            "prime_ms": round(ms, 2),
                        },
                    )
                elif self.path == "/v1/sql":
                    gcfg = _generation_config(body)
                    schema, question, dialect = _text(body, "schema"), _text(body, "question"), _dialect(body)
                    if batcher is not None:
                        res = batcher.submit_query(
                            schema,
                            question,
                            dialect=dialect,
                            evidence=body.get("evidence", ""),
                            gen_cfg=gcfg,
                        ).result()
                    else:
                        res = executor.submit(
                            engine.query,
                            schema,
                            question,
                            dialect=dialect,
                            evidence=body.get("evidence", ""),
                            gen_cfg=gcfg,
                        ).result()
                    self._send_json(
                        200,
                        {
                            "kind": res.parsed.kind,
                            "sql": res.parsed.sql,
                            "comment": res.parsed.comment,
                            "reason": res.parsed.reason,
                            "raw_text": res.raw_text,
                            "prompt_tokens": res.prompt_tokens,
                            "generated_tokens": res.generated_tokens,
                            "prefill_ms": res.prefill_ms,
                            "decode_ms": res.decode_ms,
                            "cache_hit": res.cache_hit,
                        },
                    )
                elif self.path == "/v1/sql/batch":
                    gcfg = _generation_config(body)
                    schema = _text(body, "schema")
                    questions = _text_list(body, "questions")
                    results = executor.submit(
                        engine.query_batch,
                        schema,
                        questions,
                        dialect=_dialect(body),
                        evidences=_evidences(body, len(questions)),
                        gen_cfg=gcfg,
                    ).result()
                    self._send_json(
                        200,
                        {
                            "results": [
                                {
                                    "kind": r.parsed.kind,
                                    "sql": r.parsed.sql,
                                    "comment": r.parsed.comment,
                                    "reason": r.parsed.reason,
                                    "raw_text": r.raw_text,
                                    "generated_tokens": r.generated_tokens,
                                }
                                for r in results
                            ],
                            "cache_hit": results[0].cache_hit if results else False,
                            "decode_ms": results[0].decode_ms if results else 0.0,
                        },
                    )
                elif self.path == "/v1/chat/completions":
                    self._chat(body)
                else:
                    self._send_json(404, {"error": f"unknown route {self.path}"})
            except (ValueError, TypeError) as exc:  # includes BadRequest and the engine's input checks
                self._send_json(400, {"error": str(exc)})
            except Exception as exc:
                self._send_json(500, {"error": f"internal error: {type(exc).__name__}: {exc}"})

        def _chat(self, body: dict[str, Any]) -> None:
            t0 = time.time()
            msgs = body.get("messages")
            if not isinstance(msgs, list) or not msgs:
                raise BadRequest("missing required field 'messages' (a non-empty list)")
            ctk = body.get("chat_template_kwargs") or {}
            kw: dict[str, Any] = {
                "tools": body.get("tools") or None,
                "gen_cfg": _generation_config(body, chat=True),
                "enable_thinking": bool(ctk.get("enable_thinking", False)),
                "use_disk_cache": bool(body.get("use_disk_cache", True)),
            }
            if body.get("stream"):
                self._stream(body, kw, t0)
                return
            try:
                if batcher is not None:
                    resp = batcher.submit_chat(body["messages"], n=int(body.get("n", 1)), **kw).result()
                else:
                    resp = executor.submit(engine.chat_complete, body["messages"], n=int(body.get("n", 1)), **kw).result()
            except Exception as exc:
                self._log(body, {"error": str(exc)}, t0)
                raise
            resp["model"] = name
            self._send_json(200, resp)
            self._log(body, resp, t0)

        def _stream(self, body: dict[str, Any], kw: dict[str, Any], t0: float) -> None:
            tokens: queue.Queue = queue.Queue()
            cancel = threading.Event()
            out: dict[str, Any] = {}

            def on_token(_b: int, tid: int) -> bool:
                tokens.put(tid)
                return not cancel.is_set()

            if batcher is not None:
                done_ev = threading.Event()
                try:
                    raw_fut = batcher.submit_chat(body["messages"], n=1, on_token=on_token, **kw)

                    def _on_done(f) -> None:
                        try:
                            out["resp"] = f.result()
                        except Exception as exc:  # reported to the client as an SSE error event
                            out["err"] = exc
                        finally:
                            tokens.put(None)
                            done_ev.set()

                    raw_fut.add_done_callback(_on_done)
                except Exception as exc:
                    out["err"] = exc
                    tokens.put(None)
                    done_ev.set()
                worker_fut = type("_DoneWait", (), {"result": staticmethod(done_ev.wait)})()
            else:
                def run() -> None:
                    try:
                        out["resp"] = engine.chat_complete(body["messages"], n=1, on_token=on_token, **kw)
                    except Exception as exc:  # reported to the client as an SSE error event
                        out["err"] = exc
                    finally:
                        tokens.put(None)

                worker_fut = executor.submit(run)
            cid, created = f"chatcmpl-{int(time.time() * 1000)}", int(time.time())
            include_usage = bool((body.get("stream_options") or {}).get("include_usage"))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            alive = True

            def send(obj: dict[str, Any]) -> None:
                nonlocal alive
                if not alive:
                    return
                try:
                    self.wfile.write(b"data: " + json.dumps(obj, ensure_ascii=False).encode("utf-8") + b"\n\n")
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    alive = False
                    cancel.set()

            def chunk(delta: dict[str, Any], finish: str | None = None) -> dict[str, Any]:
                return {
                    "id": cid,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": name,
                    "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
                }

            send(chunk({"role": "assistant", "content": ""}))
            ids: list[int] = []
            streamer = ContentStreamer()
            done = False
            while not done:
                items = [tokens.get()]
                while True:
                    try:
                        items.append(tokens.get_nowait())
                    except queue.Empty:
                        break
                for it in items:
                    if it is None:
                        done = True
                    else:
                        ids.append(it)
                if ids and alive and not streamer.stopped:
                    delta = streamer.feed(engine._decode(ids))
                    if delta:
                        send(chunk({"content": delta}))
            worker_fut.result()
            if "err" in out:
                send({"error": {"message": str(out["err"]), "type": "server_error"}})
                self._log(body, {"error": str(out["err"])}, t0)
            else:
                resp = out["resp"]
                resp["model"] = name
                choice = resp["choices"][0]
                calls = choice["message"].get("tool_calls") or []
                rest = streamer.finish(resp["cero1_meta"]["raw_text"][0], bool(calls))
                if rest:
                    send(chunk({"content": rest}))
                for i, c in enumerate(calls):
                    send(
                        chunk(
                            {"tool_calls": [{"index": i, "id": c["id"], "type": "function", "function": c["function"]}]}
                        )
                    )
                send(chunk({}, choice["finish_reason"]))
                if include_usage:
                    send(
                        {
                            "id": cid,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": name,
                            "choices": [],
                            "usage": resp["usage"],
                        }
                    )
                self._log(body, resp, t0)
            if alive:
                try:
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    pass

        def _log(self, body: dict[str, Any], resp: dict[str, Any], t0: float) -> None:
            if request_log is None:
                return
            msgs = body.get("messages") or []
            last = msgs[-1] if msgs else {}
            text = last.get("content")
            if isinstance(text, list):
                text = " ".join(str(p.get("text", "")) for p in text if isinstance(p, dict))
            rec: dict[str, Any] = {
                "ts": round(t0, 3),
                "secs": round(time.time() - t0, 3),
                "stream": bool(body.get("stream")),
                "n_messages": len(msgs),
                "last_role": last.get("role"),
                "last_content": str(text or "")[:4000],
                "tools": [str((t.get("function") or t).get("name")) for t in (body.get("tools") or [])],
                "max_tokens": body.get("max_completion_tokens") or body.get("max_tokens"),
                "temperature": body.get("temperature"),
            }
            if "error" in resp:
                rec["error"] = resp["error"]
            else:
                ch, meta = resp["choices"][0], resp["cero1_meta"]
                rec.update(
                    finish_reason=ch["finish_reason"],
                    content=ch["message"].get("content"),
                    tool_calls=ch["message"].get("tool_calls"),
                    raw_text=meta["raw_text"][0],
                    usage=resp["usage"],
                    cache_hit=meta["cache_hit"],
                    prefill_ms=meta["prefill_ms"],
                    decode_ms=meta["decode_ms"],
                )
            with log_lock, open(request_log, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

        def log_message(self, fmt: str, *args: Any) -> None:
            ts = time.strftime("%H:%M:%S")
            print(f"[cero1 {ts}] {fmt % args}", flush=True)

    return CeroRequestHandler


def serve_http(
    engine: CeroEngine,
    host: str = "127.0.0.1",
    port: int = 8080,
    served_model_name: str | None = None,
    request_log: str | None = None,
    dynamic_batch: bool = False,
) -> None:
    gpu_executor: ThreadPoolExecutor | DynamicBatcher = (
        DynamicBatcher(engine)
        if dynamic_batch
        else ThreadPoolExecutor(max_workers=1, thread_name_prefix="cero1-gpu")
    )
    server = _Server(
        (host, port),
        make_handler(engine, served_model_name, request_log, gpu_executor, dynamic_batch=dynamic_batch),
    )
    print(
        f"[cero1] serving on http://{host}:{port} (model={engine.model_fingerprint}, dynamic_batch={dynamic_batch})",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        gpu_executor.shutdown(wait=True)
        engine.close()
