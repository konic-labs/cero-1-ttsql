"""Output parser for Cero-1 SQL and UNANSWERABLE refusal responses."""

from __future__ import annotations

import re
from dataclasses import dataclass

_COMMENT_RE = re.compile(r"\A/\*(.*?)\*/\s*", re.S)
_SQL_START_RE = re.compile(r"\A\(*\s*(select|with)\b", re.I)
_SQLGLOT_DIALECT = {"sqlite": "sqlite", "postgresql": "postgres", "spark": "spark"}


@dataclass(frozen=True)
class ParsedOutput:
    kind: str  # "sql" | "unanswerable" | "invalid"
    sql: str = ""
    comment: str = ""
    reason: str = ""


def parse_output(text: str, dialect: str = "sqlite") -> ParsedOutput:
    body = text.strip()
    comment = ""
    m = _COMMENT_RE.match(body)
    if m:
        comment = m.group(1).strip()
        body = body[m.end() :].strip()
        if "/*" in comment:
            return ParsedOutput("invalid", comment=comment, reason="nested comment")

    if not body:
        last_line = comment.splitlines()[-1].strip() if comment else ""
        if last_line.startswith("UNANSWERABLE:") and last_line[len("UNANSWERABLE:") :].strip():
            return ParsedOutput(
                "unanswerable",
                comment=comment,
                reason=last_line[len("UNANSWERABLE:") :].strip(),
            )
        return ParsedOutput("invalid", comment=comment, reason="no query and no refusal")

    if "UNANSWERABLE:" in comment:
        return ParsedOutput("invalid", comment=comment, reason="both refusal and query")
    if not _SQL_START_RE.match(body):
        return ParsedOutput("invalid", comment=comment, reason="does not start with SELECT or WITH")

    try:
        import sqlglot
        from sqlglot import exp

        stmts = [s for s in sqlglot.parse(body, read=_SQLGLOT_DIALECT.get(dialect, "sqlite")) if s is not None]
        if len(stmts) != 1 or not isinstance(stmts[0], exp.Query):
            return ParsedOutput("invalid", sql=body, comment=comment, reason="not a single SELECT/WITH query")
    except ImportError:
        pass
    except Exception as exc:
        return ParsedOutput("invalid", sql=body, comment=comment, reason=f"parse error: {str(exc)[:120]}")

    return ParsedOutput("sql", sql=body.rstrip().rstrip(";").rstrip(), comment=comment)
