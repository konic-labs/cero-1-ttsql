import pytest

from cero1.cli import _read_schema, main


def test_read_schema_accepts_long_inline_text(tmp_path):
    long_schema = "CREATE TABLE orders (id INTEGER PRIMARY KEY, customer_id INTEGER, total REAL);\n" * 40
    assert _read_schema(long_schema) == long_schema

    schema_file = tmp_path / "schema.sql"
    schema_file.write_text("CREATE TABLE customers (id INTEGER PRIMARY KEY);", encoding="utf-8")
    assert _read_schema(str(schema_file)) == "CREATE TABLE customers (id INTEGER PRIMARY KEY);"


def test_read_schema_rejects_a_missing_file(tmp_path):
    with pytest.raises(SystemExit, match="no such file"):
        _read_schema(str(tmp_path / "schema.sql"))
    with pytest.raises(SystemExit, match="no such file"):
        _read_schema("schema.sql")


def test_read_schema_rejects_an_empty_file(tmp_path):
    empty = tmp_path / "empty.sql"
    empty.write_text("  \n", encoding="utf-8")
    with pytest.raises(SystemExit, match="empty"):
        _read_schema(str(empty))


def test_prime_requires_cache_dir(capsys):
    with pytest.raises(SystemExit):
        main(["prime", "--model", "konic-labs/cero-1-ttsql", "--schema", "CREATE TABLE t (id INTEGER);"])
    assert "--cache-dir" in capsys.readouterr().err
