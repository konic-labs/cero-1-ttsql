from cero1.cli import _read_schema


def test_read_schema_accepts_long_inline_text(tmp_path):
    long_schema = "CREATE TABLE orders (id INTEGER PRIMARY KEY, customer_id INTEGER, total REAL);\n" * 40
    assert _read_schema(long_schema) == long_schema

    schema_file = tmp_path / "schema.sql"
    schema_file.write_text("CREATE TABLE customers (id INTEGER PRIMARY KEY);", encoding="utf-8")
    assert _read_schema(str(schema_file)) == "CREATE TABLE customers (id INTEGER PRIMARY KEY);"
