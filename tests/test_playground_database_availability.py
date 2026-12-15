"""Local databases can be moved or unmounted while a playground tab is open."""

import http.client
import json
import sqlite3
import threading

import pytest

from cero1.playground.app import Playground, create_server


@pytest.mark.parametrize(
    ("method", "path", "fields"),
    [
        ("GET", "/api/schema?id={id}", None),
        ("POST", "/api/ask", {"question": "How many items are there?"}),
        ("POST", "/api/run", {"sql": "SELECT * FROM items"}),
    ],
)
def test_playground_reports_when_a_registered_file_is_removed(tmp_path, method, path, fields):
    db_path = tmp_path / "items.db"
    with sqlite3.connect(db_path) as db:
        db.execute("CREATE TABLE items (id INTEGER)")
    playground = Playground("http://127.0.0.1:8080", tmp_path / "work")
    selected = playground.add_file(db_path)
    db_path.unlink()
    with create_server(playground, 0) as server:
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        connection = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=5)
        try:
            body = json.dumps({"id": selected.id, **fields}) if fields is not None else None
            connection.request(method, path.format(id=selected.id), body, {"Content-Type": "application/json"})
            response = connection.getresponse()
            assert response.status == 400
            assert json.load(response)["error"].startswith("Could not open this database:")
        finally:
            connection.close()
            server.shutdown()
            thread.join()
