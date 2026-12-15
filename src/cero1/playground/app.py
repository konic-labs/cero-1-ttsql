"""The playground's local backend: serves the page, reads schemas, asks the model server, runs SQL read-only.

It listens on 127.0.0.1 only. The page talks to this backend alone, and this backend calls the model
server's POST /v1/sql, so the model server needs no CORS headers.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import sqlite3
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import webbrowser
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from cero1.playground.samples import SAMPLES, build_samples

DEFAULT_SERVER = "http://127.0.0.1:8080"
DEFAULT_PORT = 8765
ROW_LIMIT = 1000
RUN_SECONDS = 15
COUNT_SECONDS = 2
UPLOAD_LIMIT = 256 * 1024 * 1024
ASK_TIMEOUT_SECONDS = 900
SQLITE_HEADER = b"SQLite format 3\x00"

STATIC_DIR = Path(__file__).resolve().parent / "static"
STATIC_FILES = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/app.css": ("app.css", "text/css; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
    "/fonts/InterTight.ttf": ("fonts/InterTight.ttf", "font/ttf"),
    "/fonts/GeistMono.ttf": ("fonts/GeistMono.ttf", "font/ttf"),
    "/fonts/Newsreader.ttf": ("fonts/Newsreader.ttf", "font/ttf"),
}
PAGE_POLICY = (
    "default-src 'none'; script-src 'self'; style-src 'self'; font-src 'self'; img-src 'self' data:; "
    "connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
)

# The sqlite3 authorizer actions a read-only query needs. Every other action, such as ATTACH,
# PRAGMA or any write, is denied.
READ_ACTIONS = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION, sqlite3.SQLITE_RECURSIVE}


class PlaygroundError(Exception):
    """An error to show on the page as it is, with the HTTP status to send."""

    def __init__(self, message: str, status: int = 400) -> None:
        super().__init__(message)
        self.status = status


@dataclass(frozen=True)
class Database:
    """A database the page can pick: a sample, a file given with --db, or a copy uploaded from the page."""

    id: str
    title: str
    path: Path
    kind: str
    about: str = ""
    questions: tuple[str, ...] = ()
    immutable: bool = False

    def describe(self) -> dict[str, Any]:
        return {"id": self.id, "title": self.title, "kind": self.kind, "about": self.about, "questions": self.questions}


def _authorize(action: int, *_args: Any) -> int:
    return sqlite3.SQLITE_OK if action in READ_ACTIONS else sqlite3.SQLITE_DENY


def _quote(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _cell(value: Any) -> Any:
    if isinstance(value, bytes):
        return f"<{len(value)} bytes>"
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    return value


def connect_read_only(db: Database) -> sqlite3.Connection:
    """Open a database so that nothing can change it: a mode=ro URI, then PRAGMA query_only."""
    query = "mode=ro&immutable=1" if db.immutable else "mode=ro"
    con = sqlite3.connect(f"{db.path.resolve().as_uri()}?{query}", uri=True)
    con.execute("PRAGMA query_only = ON")
    return con


def _limit_time(con: sqlite3.Connection, seconds: float) -> None:
    deadline = time.monotonic() + seconds
    con.set_progress_handler(lambda: int(time.monotonic() > deadline), 10_000)


def _schema_objects(con: sqlite3.Connection) -> list[tuple[str, str, str]]:
    return con.execute(
        "SELECT type, name, sql FROM sqlite_master WHERE type IN ('table', 'view') "
        "AND sql IS NOT NULL AND name NOT LIKE 'sqlite_%' ORDER BY rowid"
    ).fetchall()


def _ddl(objects: list[tuple[str, str, str]]) -> str:
    return "\n\n".join(sql.strip().rstrip(";") + ";" for _kind, _name, sql in objects)


def read_ddl(db: Database) -> str:
    """The schema as the model sees it: the CREATE TABLE and CREATE VIEW statements, in file order."""
    con = connect_read_only(db)
    try:
        return _ddl(_schema_objects(con))
    except sqlite3.Error as exc:
        raise PlaygroundError(f"Could not read this database: {exc}") from exc
    finally:
        con.close()


def read_schema(db: Database) -> dict[str, Any]:
    """The schema as the model sees it, and as the page lists it: tables, columns, keys and row counts."""
    con = connect_read_only(db)
    try:
        objects = _schema_objects(con)
        tables = []
        for kind, name, _sql in objects:
            quoted = _quote(name)
            refs = {}
            if kind == "table":
                for fk in con.execute(f"PRAGMA foreign_key_list({quoted})"):
                    refs[fk[3]] = f"{fk[2]}.{fk[4]}" if fk[4] else fk[2]
            columns = [
                {"name": c[1], "type": c[2], "pk": bool(c[5]), "references": refs.get(c[1])}
                for c in con.execute(f"PRAGMA table_info({quoted})")
            ]
            _limit_time(con, COUNT_SECONDS)
            try:
                rows = con.execute(f"SELECT COUNT(*) FROM {quoted}").fetchone()[0]
            except sqlite3.Error:
                rows = None
            con.set_progress_handler(None, 0)
            tables.append({"name": name, "kind": kind, "rows": rows, "columns": columns})
    except sqlite3.Error as exc:
        raise PlaygroundError(f"Could not read this database: {exc}") from exc
    finally:
        con.close()
    return {"id": db.id, "title": db.title, "ddl": _ddl(objects), "tables": tables}


def run_sql(db: Database, sql: str) -> dict[str, Any]:
    """Run one query read-only: reads only, one statement, at most ROW_LIMIT rows and RUN_SECONDS seconds."""
    if not sql.strip():
        raise PlaygroundError("Write a query first.")
    con = connect_read_only(db)
    con.set_authorizer(_authorize)
    _limit_time(con, RUN_SECONDS)
    start = time.perf_counter()
    try:
        cur = con.execute(sql)
        columns = [d[0] for d in cur.description or []]
        rows = cur.fetchmany(ROW_LIMIT + 1)
    except (sqlite3.Error, sqlite3.Warning) as exc:
        message = str(exc)
        if "interrupted" in message:
            message = f"Stopped after {RUN_SECONDS} s."
        elif "not authorized" in message or "authorization denied" in message:
            message = "The playground runs read-only queries only: one SELECT or WITH, no changes."
        raise PlaygroundError(message) from exc
    finally:
        con.close()
    return {
        "columns": columns,
        "rows": [[_cell(v) for v in row] for row in rows[:ROW_LIMIT]],
        "truncated": len(rows) > ROW_LIMIT,
        "ms": round((time.perf_counter() - start) * 1000, 1),
    }


class Playground:
    """The databases on offer and the model server to ask."""

    def __init__(self, server_url: str, work_dir: Path) -> None:
        self.server_url = server_url.rstrip("/")
        self.work_dir = work_dir
        self.databases: dict[str, Database] = {}
        self._lock = threading.Lock()
        self._uploads = itertools.count(1)

    def _add(self, prefix: str, **fields: Any) -> Database:
        with self._lock:
            db = Database(id=f"{prefix}-{len(self.databases) + 1}", **fields)
            self.databases[db.id] = db
        return db

    def add_samples(self) -> None:
        paths = build_samples(self.work_dir / "samples")
        for sample in SAMPLES:
            self._add(
                "sample",
                title=sample.title,
                path=paths[sample.key],
                kind="sample",
                about=sample.about,
                questions=sample.questions,
                immutable=True,
            )

    def add_file(self, path: Path) -> Database:
        path = path.expanduser()
        try:
            with open(path, "rb") as fh:
                header = fh.read(len(SQLITE_HEADER))
        except OSError as exc:
            raise PlaygroundError(f"Cannot open {path}: {exc.strerror}") from exc
        if header != SQLITE_HEADER:
            raise PlaygroundError(f"{path} is not a SQLite database.")
        return self._add("file", title=path.name, path=path, kind="file", about=str(path.resolve()))

    def add_upload(self, name: str, data: bytes) -> Database:
        if not data.startswith(SQLITE_HEADER):
            raise PlaygroundError("That file is not a SQLite database.")
        uploads = self.work_dir / "uploads"
        uploads.mkdir(parents=True, exist_ok=True)
        path = uploads / f"{next(self._uploads)}.db"
        path.write_bytes(data)
        title = Path(name).name[:120] or "database"
        return self._add(
            "upload", title=title, path=path, kind="upload", about="A copy; the original is untouched", immutable=True
        )

    def get(self, db_id: str) -> Database:
        db = self.databases.get(db_id)
        if db is None:
            raise PlaygroundError("Unknown database.", 404)
        return db

    def status(self) -> dict[str, Any]:
        try:
            with urllib.request.urlopen(self.server_url + "/v1/models", timeout=2) as resp:
                models = json.loads(resp.read())
            entries = models.get("data") if isinstance(models, dict) else None
            if not isinstance(entries, list) or (entries and not isinstance(entries[0], dict)):
                raise ValueError("Invalid model catalog")
            model = entries[0].get("id") if entries else None
            return {"server": self.server_url, "reachable": True, "model": model}
        except (OSError, ValueError):
            return {"server": self.server_url, "reachable": False, "model": None}

    def ask(self, db: Database, question: str, notes: str = "") -> dict[str, Any]:
        """Ask the model server for one query on this database's schema, in the trained prompt format."""
        if not question.strip():
            raise PlaygroundError("Write a question first.")
        body = {"schema": read_ddl(db), "question": question.strip(), "dialect": "sqlite", "comments": True}
        if notes.strip():
            body["evidence"] = notes.strip()
        request = urllib.request.Request(
            self.server_url + "/v1/sql",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=ASK_TIMEOUT_SECONDS) as resp:
                answer = json.loads(resp.read())
            if not isinstance(answer, dict) or answer.get("kind") not in ("sql", "unanswerable", "invalid"):
                raise ValueError("Invalid SQL response")
            return answer
        except urllib.error.HTTPError as exc:
            detail = exc.reason
            with exc:
                try:
                    error = json.loads(exc.read())
                    if isinstance(error, dict):
                        detail = error.get("error") or detail
                except ValueError:
                    pass
            raise PlaygroundError(f"The model server returned an error: {detail}", 502) from exc
        except ValueError as exc:
            raise PlaygroundError("The model server did not return a valid SQL response.", 502) from exc
        except OSError as exc:
            raise PlaygroundError(
                f"The model server at {self.server_url} is not reachable. Start it with "
                "`cero1 serve --model konic-labs/cero-1-ttsql`, or point --server at it.",
                503,
            ) from exc


def make_handler(playground: Playground):
    class PlaygroundHandler(BaseHTTPRequestHandler):
        server_version = "cero1-playground"

        def _origins(self) -> set[str]:
            port = self.server.server_address[1]
            return {f"127.0.0.1:{port}", f"localhost:{port}"}

        def _send(self, status: int, body: bytes, content_type: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            if content_type.startswith("text/html"):
                self.send_header("Content-Security-Policy", PAGE_POLICY)
            self.end_headers()
            self.wfile.write(body)

        def _json(self, status: int, payload: Any) -> None:
            self._send(
                status, json.dumps(payload, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8"
            )

        def _checked(self) -> bool:
            # Only this machine may call: the Host must be our own address, which blocks DNS rebinding,
            # and an Origin, when a browser sends one, must be this page.
            origin = self.headers.get("Origin")
            if self.headers.get("Host") not in self._origins():
                self._json(403, {"error": "This playground answers on 127.0.0.1 only."})
                return False
            if origin is not None and origin.removeprefix("http://") not in self._origins():
                self._json(403, {"error": "Requests from other sites are refused."})
                return False
            return True

        def _read_body(self, limit: int) -> bytes:
            length = int(self.headers.get("Content-Length") or 0)
            if length > limit:
                raise PlaygroundError("The file is too large: the limit is 256 MB.", 413)
            return self.rfile.read(length)

        def do_GET(self) -> None:
            if not self._checked():
                return
            url = urllib.parse.urlsplit(self.path)
            try:
                if url.path in STATIC_FILES:
                    name, content_type = STATIC_FILES[url.path]
                    self._send(200, (STATIC_DIR / name).read_bytes(), content_type)
                elif url.path == "/api/databases":
                    self._json(200, [db.describe() for db in playground.databases.values()])
                elif url.path == "/api/schema":
                    db_id = urllib.parse.parse_qs(url.query).get("id", [""])[0]
                    self._json(200, read_schema(playground.get(db_id)))
                elif url.path == "/api/status":
                    self._json(200, playground.status())
                else:
                    self._json(404, {"error": "Not found."})
            except PlaygroundError as exc:
                self._json(exc.status, {"error": str(exc)})

        def do_POST(self) -> None:
            if not self._checked():
                return
            route = urllib.parse.urlsplit(self.path).path
            content_type = (self.headers.get("Content-Type") or "").split(";")[0].strip().lower()
            try:
                if route == "/api/open":
                    if content_type != "application/octet-stream":
                        raise PlaygroundError("Send the file as application/octet-stream.", 415)
                    name = urllib.parse.unquote(self.headers.get("X-File-Name") or "database")
                    db = playground.add_upload(name, self._read_body(UPLOAD_LIMIT))
                    self._json(200, db.describe())
                    return
                if content_type != "application/json":
                    raise PlaygroundError("Send JSON.", 415)
                body = json.loads(self._read_body(1024 * 1024) or b"{}")
                if not isinstance(body, dict):
                    raise PlaygroundError("Send a JSON object.")
                if route == "/api/ask":
                    db = playground.get(str(body.get("id", "")))
                    self._json(200, playground.ask(db, str(body.get("question", "")), str(body.get("notes", ""))))
                elif route == "/api/run":
                    self._json(200, run_sql(playground.get(str(body.get("id", ""))), str(body.get("sql", ""))))
                else:
                    self._json(404, {"error": "Not found."})
            except PlaygroundError as exc:
                self._json(exc.status, {"error": str(exc)})
            except ValueError:
                self._json(400, {"error": "The request was not valid JSON."})

        def log_message(self, fmt: str, *args: Any) -> None:
            print(f"[playground {time.strftime('%H:%M:%S')}] {fmt % args}", flush=True)

    return PlaygroundHandler


def create_server(playground: Playground, port: int = DEFAULT_PORT) -> ThreadingHTTPServer:
    """A server for the playground on 127.0.0.1. Port 0 picks a free port."""
    server = ThreadingHTTPServer(("127.0.0.1", port), make_handler(playground))
    server.daemon_threads = True
    return server


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="cero1-playground",
        description="A local web playground for Cero-1-ttSQL: pick a database, ask a question, run the SQL read-only",
    )
    parser.add_argument("--server", default=DEFAULT_SERVER, help="Address of a running `cero1 serve` to ask")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="Port for the playground page on 127.0.0.1")
    parser.add_argument(
        "--db", action="append", default=[], metavar="PATH", help="A SQLite file to open read-only; repeat for more"
    )
    parser.add_argument("--open", action="store_true", help="Open the page in your browser")
    args = parser.parse_args(argv)

    with tempfile.TemporaryDirectory(prefix="cero1-playground-") as tmp:
        playground = Playground(args.server, Path(tmp))
        try:
            for path in args.db:
                playground.add_file(Path(path))
        except PlaygroundError as exc:
            parser.error(str(exc))
        playground.add_samples()
        server = create_server(playground, args.port)
        url = f"http://127.0.0.1:{server.server_address[1]}/"
        print(f"[playground] open {url} (model server: {playground.server_url})", flush=True)
        if args.open and not webbrowser.open(url):
            port = server.server_address[1]
            print(
                f"[playground] no browser here. On a remote machine, run `ssh -L {port}:127.0.0.1:{port} <this-host>` "
                f"on your computer, then open {url} there (keep the same port on both ends)",
                flush=True,
            )
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
