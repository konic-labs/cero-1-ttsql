"""The playground: sample data, read-only runs, and a question asked through the real server.

The model is the only fake here. FakeEngine stands in for CeroEngine and replies with the two answers the
real model gave for the model card's example; everything else (serve_http, the parser, the playground
backend) is the real code. These tests have not run against the real model.
"""

import hashlib
import http.client
import json
import socket
import sqlite3
import threading
import time

import pytest

from cero1.engine import QueryResult
from cero1.parse import parse_output
from cero1.playground import app
from cero1.playground.app import Database, Playground, PlaygroundError, create_server, read_schema, run_sql
from cero1.playground.samples import SAMPLES, build_samples
from cero1.server import serve_http

# The model's own replies to the model card's example, recorded on 10 Dec 2026.
RECORDED_REPLIES = {
    "How many customers are from Germany?": (
        "/* Select from customers table; filter by country = 'Germany'; count the number of customers. */\n"
        "SELECT COUNT(*) FROM customers WHERE country = 'Germany'"
    ),
    "What is the average delivery time per carrier?": (
        "/* The schema does not contain any table or column related to delivery time or carriers.\n"
        "UNANSWERABLE: No table contains delivery time or carrier information. */"
    ),
}
CUSTOMERS_DDL = "CREATE TABLE customers (id INTEGER PRIMARY KEY, name TEXT, country TEXT)"


class FakeEngine:
    """Stands in for CeroEngine.query: returns real QueryResult objects from recorded replies."""

    model_fingerprint = "fake-engine"

    def __init__(self) -> None:
        self.calls: list[dict] = []

    def query(self, schema, question, dialect="sqlite", evidence="", gen_cfg=None):
        self.calls.append({"schema": schema, "question": question, "dialect": dialect, "evidence": evidence})
        raw = RECORDED_REPLIES[question]
        return QueryResult(raw, parse_output(raw, dialect), 40, 30, 1.0, 2.0, False)

    def close(self) -> None:
        pass


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _call(port, method, path, body=None, headers=None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    data = json.dumps(body).encode() if isinstance(body, dict) else body
    hdrs = {"Content-Type": "application/json"} if isinstance(body, dict) else {}
    hdrs.update(headers or {})
    conn.request(method, path, body=data, headers=hdrs)
    resp = conn.getresponse()
    raw = resp.read()
    conn.close()
    ctype = resp.getheader("Content-Type", "")
    return resp.status, (json.loads(raw) if ctype.startswith("application/json") else raw), resp


def _digest(path):
    con = sqlite3.connect(path)
    h = hashlib.sha256()
    for name, sql in con.execute("SELECT name, sql FROM sqlite_master WHERE type = 'table' ORDER BY name"):
        h.update(sql.encode())
        for row in con.execute(f'SELECT * FROM "{name}" ORDER BY rowid'):
            h.update(repr(row).encode())
    con.close()
    return h.hexdigest()


@pytest.fixture()
def samples(tmp_path):
    return build_samples(tmp_path / "samples")


@pytest.fixture()
def model_server():
    engine = FakeEngine()
    port = _free_port()
    threading.Thread(target=serve_http, args=(engine,), kwargs={"port": port}, daemon=True).start()
    for _ in range(100):
        try:
            if _call(port, "GET", "/health")[0] == 200:
                break
        except OSError:
            time.sleep(0.05)
    return engine, f"http://127.0.0.1:{port}"


@pytest.fixture()
def playground(tmp_path, model_server):
    engine, url = model_server
    db_path = tmp_path / "shop.db"
    con = sqlite3.connect(db_path)
    con.execute(CUSTOMERS_DDL)
    con.executemany(
        "INSERT INTO customers VALUES (?, ?, ?)", [(1, "Anna", "Germany"), (2, "Ben", "France"), (3, "Lena", "Germany")]
    )
    con.commit()
    con.close()
    pg = Playground(url, tmp_path / "work")
    shop = pg.add_file(db_path)
    server = create_server(pg, 0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield engine, server.server_address[1], shop, db_path
    server.shutdown()
    server.server_close()


def test_samples_are_synthetic_and_the_same_every_build(tmp_path, samples):
    again = build_samples(tmp_path / "again")
    assert set(samples) == {s.key for s in SAMPLES}
    for key, path in samples.items():
        assert _digest(path) == _digest(again[key])
        db = Database(id=key, title=key, path=path, kind="sample", immutable=True)
        schema = read_schema(db)
        assert schema["tables"] and all(t["rows"] for t in schema["tables"])
        assert schema["ddl"].startswith("CREATE TABLE")


@pytest.mark.parametrize("immutable", [False, True])
def test_run_sql_reads_and_never_writes(tmp_path, samples, immutable):
    path = samples["magaza"]
    before = path.read_bytes()
    db = Database(id="m", title="m", path=path, kind="file", immutable=immutable)

    assert run_sql(db, "SELECT COUNT(*) FROM kategoriler")["rows"] == [[10]]
    assert run_sql(db, "WITH t AS (SELECT 1 AS a) SELECT a FROM t")["rows"] == [[1]]

    refused = [
        "INSERT INTO kategoriler VALUES (99, 'x', NULL)",
        "UPDATE urunler SET stok_adedi = 0",
        "DELETE FROM iadeler",
        "DROP TABLE iadeler",
        "CREATE TABLE z (a)",
        f"ATTACH DATABASE '{tmp_path / 'attached.db'}' AS other",
        f"VACUUM INTO '{tmp_path / 'copy.db'}'",
        "PRAGMA journal_mode = WAL",
        "SELECT 1; SELECT 2",
        "",
    ]
    for sql in refused:
        with pytest.raises(PlaygroundError):
            run_sql(db, sql)
    assert path.read_bytes() == before
    assert not (tmp_path / "attached.db").exists()
    assert not (tmp_path / "copy.db").exists()


def test_run_sql_caps_rows_and_time(samples, monkeypatch):
    db = Database(id="t", title="t", path=samples["telco"], kind="sample", immutable=True)
    monkeypatch.setattr(app, "ROW_LIMIT", 5)
    result = run_sql(db, "SELECT call_id FROM calls")
    assert len(result["rows"]) == 5 and result["truncated"]

    monkeypatch.setattr(app, "RUN_SECONDS", 0.2)
    with pytest.raises(PlaygroundError, match="Stopped after"):
        run_sql(db, "WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n) SELECT COUNT(*) FROM n")


def test_ask_answers_with_sql_then_runs_it(playground):
    engine, port, shop, _ = playground
    status, answer, _ = _call(
        port, "POST", "/api/ask", {"id": shop.id, "question": "How many customers are from Germany?"}
    )
    assert status == 200
    assert answer["kind"] == "sql"
    assert answer["comment"].startswith("Select from customers table")
    assert answer["sql"] == "SELECT COUNT(*) FROM customers WHERE country = 'Germany'"
    assert engine.calls[-1]["schema"] == CUSTOMERS_DDL + ";"
    assert engine.calls[-1]["dialect"] == "sqlite"

    status, rows, _ = _call(port, "POST", "/api/run", {"id": shop.id, "sql": answer["sql"]})
    assert status == 200 and rows["columns"] == ["COUNT(*)"] and rows["rows"] == [[2]]


def test_ask_shows_a_refusal(playground):
    _, port, shop, _ = playground
    question = "What is the average delivery time per carrier?"
    status, answer, _ = _call(port, "POST", "/api/ask", {"id": shop.id, "question": question, "notes": "none"})
    assert status == 200
    assert answer["kind"] == "unanswerable"
    assert answer["sql"] == ""
    assert answer["reason"] == "No table contains delivery time or carrier information."


def test_ask_says_when_the_model_server_is_down(tmp_path, samples):
    pg = Playground(f"http://127.0.0.1:{_free_port()}", tmp_path / "work")
    db = pg.add_file(samples["bank"])
    with pytest.raises(PlaygroundError, match="not reachable") as err:
        pg.ask(db, "How many branches are there?")
    assert err.value.status == 503


def test_only_this_page_may_call(playground):
    _, port, shop, _ = playground
    status, _, resp = _call(port, "GET", "/")
    assert status == 200 and "script-src 'self'" in resp.getheader("Content-Security-Policy")
    assert resp.getheader("Access-Control-Allow-Origin") is None

    assert _call(port, "GET", "/api/databases", headers={"Host": "evil.example"})[0] == 403
    body = {"id": shop.id, "sql": "SELECT 1"}
    assert _call(port, "POST", "/api/run", body, headers={"Origin": "http://evil.example"})[0] == 403
    assert _call(port, "POST", "/api/run", body, headers={"Origin": f"http://localhost:{port}"})[0] == 200
    assert _call(port, "POST", "/api/run", b"{}", headers={"Content-Type": "text/plain"})[0] == 415
    assert _call(port, "GET", "/../pyproject.toml")[0] == 404
    assert _call(port, "GET", "/api/schema?id=nope")[0] == 404


def test_open_uploads_a_copy(playground):
    _, port, _, db_path = playground
    data = db_path.read_bytes()
    headers = {"Content-Type": "application/octet-stream", "X-File-Name": "my%20shop.db"}
    status, db, _ = _call(port, "POST", "/api/open", data, headers=headers)
    assert status == 200 and db["kind"] == "upload" and db["title"] == "my shop.db"
    status, schema, _ = _call(port, "GET", f"/api/schema?id={db['id']}")
    assert status == 200 and [t["name"] for t in schema["tables"]] == ["customers"]
    assert db_path.read_bytes() == data

    assert _call(port, "POST", "/api/open", b"not a database", headers=headers)[0] == 400
