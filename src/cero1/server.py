"""Lean stdlib HTTP server for Cero-1 (/health, /v1/sql, /v1/sql/batch, /v1/prime)."""

from __future__ import annotations

import json
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from cero1.engine import CeroEngine, GenerationConfig


def make_handler(engine: CeroEngine):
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
            return json.loads(raw.decode("utf-8"))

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
                                "id": engine.model_fingerprint,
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
                    state, hit, ms = engine.prime_schema(
                        body["schema"],
                        dialect=body.get("dialect", "sqlite"),
                        use_disk_cache=bool(body.get("use_disk_cache", True)),
                    )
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
                    gcfg = GenerationConfig(
                        max_new_tokens=int(body.get("max_tokens", 512)),
                        temperature=float(body.get("temperature", 0.0)),
                        top_p=float(body.get("top_p", 1.0)),
                        comments=bool(body.get("comments", True)),
                    )
                    res = engine.query(
                        body["schema"],
                        body["question"],
                        dialect=body.get("dialect", "sqlite"),
                        evidence=body.get("evidence", ""),
                        gen_cfg=gcfg,
                    )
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
                    gcfg = GenerationConfig(
                        max_new_tokens=int(body.get("max_tokens", 512)),
                        temperature=float(body.get("temperature", 0.0)),
                        top_p=float(body.get("top_p", 1.0)),
                        comments=bool(body.get("comments", True)),
                    )
                    results = engine.query_batch(
                        body["schema"],
                        body["questions"],
                        dialect=body.get("dialect", "sqlite"),
                        evidences=body.get("evidences"),
                        gen_cfg=gcfg,
                    )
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
                    gcfg = GenerationConfig(
                        max_new_tokens=int(body.get("max_tokens", 512)),
                        temperature=float(body.get("temperature", 0.0)),
                        top_k=int(body.get("top_k", 0)),
                        top_p=float(body.get("top_p", 1.0)),
                    )
                    ctk = body.get("chat_template_kwargs") or {}
                    resp = engine.chat_complete(
                        body["messages"],
                        gen_cfg=gcfg,
                        n=int(body.get("n", 1)),
                        use_disk_cache=bool(body.get("use_disk_cache", True)),
                        enable_thinking=bool(ctk.get("enable_thinking", False)),
                    )
                    self._send_json(200, resp)
                else:
                    self._send_json(404, {"error": f"unknown route {self.path}"})
            except Exception as exc:
                self._send_json(400, {"error": str(exc)})

        def log_message(self, fmt: str, *args: Any) -> None:
            ts = time.strftime("%H:%M:%S")
            print(f"[cero1 {ts}] {fmt % args}", flush=True)

    return CeroRequestHandler


def serve_http(engine: CeroEngine, host: str = "127.0.0.1", port: int = 8080) -> None:
    server = ThreadingHTTPServer((host, port), make_handler(engine))
    print(f"[cero1] serving on http://{host}:{port} (model={engine.model_fingerprint})", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        engine.close()
