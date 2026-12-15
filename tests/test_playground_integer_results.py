"""SQLite INTEGER columns can contain values outside JavaScript's safe integer range."""

import sqlite3

from cero1.playground.app import Database, run_sql


def test_query_results_preserve_64_bit_integer_ids(tmp_path):
    path = tmp_path / "items.db"
    with sqlite3.connect(path) as conn:
        conn.execute("CREATE TABLE items (id INTEGER PRIMARY KEY, weight REAL)")
        ids = [-9223372036854775808, -9007199254740991, 9007199254740991, 9223372036854775807]
        conn.executemany("INSERT INTO items VALUES (?, 1.5)", [(i,) for i in ids])
    db = Database(id="items", title="Items", path=path, kind="file")

    result = run_sql(db, "SELECT id, weight FROM items ORDER BY id")
    assert result["rows"] == [
        ["-9223372036854775808", 1.5],
        [-9007199254740991, 1.5],
        [9007199254740991, 1.5],
        ["9223372036854775807", 1.5],
    ]
