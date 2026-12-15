"""The playground can be pointed at a mistyped endpoint or a reverse proxy."""

import sqlite3
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from cero1.playground.app import Playground, PlaygroundError


@pytest.fixture
def stub(tmp_path):
    replies = {}

    class Handler(BaseHTTPRequestHandler):
        def reply(self):
            status, body = replies[self.path]
            self.send_response(status)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        do_GET = do_POST = reply

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        pg = Playground(f"http://127.0.0.1:{server.server_port}", tmp_path / "work")
        path = tmp_path / "shop.db"
        with sqlite3.connect(path) as conn:
            conn.execute("CREATE TABLE products (id INTEGER)")
        db = pg.add_file(path)
        try:
            yield pg, db, replies
        finally:
            server.shutdown()
            thread.join()


@pytest.mark.parametrize("body", [b"<html>Proxy login</html>", b"[]", b'{"data":[null]}', b'{"data":{}}'])
def test_status_handles_an_endpoint_that_does_not_serve_a_model_catalog(stub, body):
    pg, _, replies = stub
    replies["/v1/models"] = (200, body)
    assert pg.status()["reachable"] is False


@pytest.mark.parametrize("body", [b"<html>Proxy login</html>", b"null", b"{}"])
def test_ask_reports_a_malformed_success_response_as_an_upstream_error(stub, body):
    pg, db, replies = stub
    replies["/v1/sql"] = (200, body)
    with pytest.raises(PlaygroundError, match="valid SQL response") as exc:
        pg.ask(db, "How many products?")
    assert exc.value.status == 502


@pytest.mark.parametrize("body", [b'["Gateway timeout"]', b"<html>Gateway timeout</html>"])
def test_ask_preserves_an_upstream_http_error_with_a_non_object_body(stub, body):
    pg, db, replies = stub
    replies["/v1/sql"] = (504, body)
    with pytest.raises(PlaygroundError, match="Gateway Timeout") as exc:
        pg.ask(db, "How many products?")
    assert exc.value.status == 502
