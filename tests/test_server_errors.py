"""Request validation and error codes of the HTTP server, driven with a stand-in engine (no model, no GPU)."""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request

import pytest

from cero1.server import _Server, make_handler


class _Engine:
    model_fingerprint = "test"

    def query(self, *args, **kwargs):
        raise RuntimeError("boom")

    def query_batch(self, *args, **kwargs):
        raise AssertionError("not reached")

    def prime_schema(self, *args, **kwargs):
        raise AssertionError("not reached")


@pytest.fixture(scope="module")
def base_url():
    server = _Server(("127.0.0.1", 0), make_handler(_Engine()))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


def _post(url: str, data: bytes) -> tuple[int, dict]:
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, json.load(r)
    except urllib.error.HTTPError as err:
        return err.code, json.load(err)


@pytest.mark.parametrize(
    ("path", "field", "value"),
    [
        ("/v1/sql", "max_tokens", 0),
        ("/v1/sql", "max_tokens", 1.5),
        ("/v1/sql/batch", "temperature", -0.1),
        ("/v1/sql/batch", "top_p", 1.1),
        ("/v1/chat/completions", "max_completion_tokens", 0),
        ("/v1/chat/completions", "temperature", "nan"),
        ("/v1/chat/completions", "top_k", -1),
    ],
)
def test_invalid_generation_settings_name_the_field(base_url, path, field, value):
    body = {
        "schema": SCHEMA, "question": "How many?", "questions": ["How many?"],
        "messages": [{"role": "user", "content": "Count orders"}], field: value,
    }
    status, payload = _post(base_url + path, json.dumps(body).encode())
    assert status == 400
    assert field in payload["error"]


SCHEMA = "CREATE TABLE t (id INTEGER);"


@pytest.mark.parametrize(
    ("path", "body", "message"),
    [
        ("/v1/sql", {"schema": SCHEMA}, "missing required field 'question'"),
        ("/v1/sql", {"question": "How many?"}, "missing required field 'schema'"),
        ("/v1/sql", {"schema": SCHEMA, "question": "  "}, "'question' must be a non-empty string"),
        ("/v1/sql", {"schema": SCHEMA, "question": "How many?", "dialect": "mysql"}, "unsupported dialect 'mysql'"),
        ("/v1/sql/batch", {"schema": SCHEMA, "questions": []}, "'questions' must be a non-empty list"),
        (
            "/v1/sql/batch",
            {"schema": SCHEMA, "questions": ["a?", "b?"], "evidences": ["x"]},
            "'evidences' must be a list of 2 strings",
        ),
        ("/v1/prime", {}, "missing required field 'schema'"),
        ("/v1/chat/completions", {"model": "m"}, "missing required field 'messages'"),
    ],
)
def test_bad_requests_get_400_with_a_clear_message(base_url, path, body, message):
    status, payload = _post(base_url + path, json.dumps(body).encode())
    assert status == 400
    assert message in payload["error"]


def test_invalid_json_gets_400(base_url):
    status, payload = _post(base_url + "/v1/sql", b"{not json")
    assert status == 400
    assert payload["error"] == "request body is not valid JSON"


def test_engine_failure_gets_500(base_url):
    status, payload = _post(base_url + "/v1/sql", json.dumps({"schema": SCHEMA, "question": "How many?"}).encode())
    assert status == 500
    assert "internal error" in payload["error"]


def test_listen_backlog_is_large():
    assert _Server.request_queue_size >= 128
