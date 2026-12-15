"""Use real SQLite files to verify the playground's schema projection."""

import sqlite3

from cero1.playground.app import Database, read_ddl, read_schema


def test_schema_hides_only_names_with_the_reserved_prefix(tmp_path):
    path = tmp_path / "inventory.db"
    with sqlite3.connect(path) as conn:
        conn.execute("CREATE TABLE sqliteInventory (id INTEGER PRIMARY KEY AUTOINCREMENT)")
        conn.execute("INSERT INTO sqliteInventory DEFAULT VALUES")
    db = Database(id="inventory", title="Inventory", path=path, kind="file")

    schema = read_schema(db)
    assert [table["name"] for table in schema["tables"]] == ["sqliteInventory"]
    assert schema["tables"][0]["rows"] == 1
    assert "sqliteInventory" in read_ddl(db)
    assert "sqlite_sequence" not in read_ddl(db)


def test_schema_shows_generated_columns_that_queries_can_read(tmp_path):
    path = tmp_path / "items.db"
    with sqlite3.connect(path) as conn:
        conn.execute(
            "CREATE TABLE items (price INTEGER, qty INTEGER, "
            "total INTEGER AS (price * qty) VIRTUAL, "
            "label TEXT AS ('x' || qty) STORED)"
        )
    db = Database(id="items", title="Items", path=path, kind="file")

    schema = read_schema(db)
    assert [c["name"] for c in schema["tables"][0]["columns"]] == ["price", "qty", "total", "label"]
