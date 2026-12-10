"""OpenAI chat support: the model's own chat template, tool-call parsing and streaming deltas.

Tools are rendered by the model's `chat_template.jinja`, exactly as Hugging Face and vLLM render them.
The model answers a tool call in this XML form, which is parsed back into OpenAI `tool_calls`:

    <tool_call>
    <function=NAME>
    <parameter=ARG>
    value
    </parameter>
    </function>
    </tool_call>
"""

from __future__ import annotations

import ast
import json
import re
import uuid
from pathlib import Path
from typing import Any, Sequence

TOOL_OPEN = "<tool_call>"
FUNC_OPEN = "<function="
_CALL_RE = re.compile(r"<tool_call>(.*?)(?:</tool_call>|\Z)", re.S)
_FUNC_RE = re.compile(r"<function=([^>\n]+)>(.*?)(?:</function>|\Z)", re.S)
_PARAM_RE = re.compile(r"<parameter=([^>\n]+)>(.*?)(?:</parameter>|(?=<parameter=)|\Z)", re.S)


def load_chat_template(model_dir: str | Path) -> str | None:
    root = Path(model_dir)
    path = root / "chat_template.jinja"
    if path.exists():
        return path.read_text(encoding="utf-8")
    cfg = root / "tokenizer_config.json"
    if cfg.exists():
        tpl = json.loads(cfg.read_text(encoding="utf-8")).get("chat_template")
        if isinstance(tpl, str) and tpl:
            return tpl
    return None


def _compile(template: str):
    from jinja2.ext import loopcontrols
    from jinja2.sandbox import ImmutableSandboxedEnvironment

    def raise_exception(message: str) -> None:
        raise ValueError(message)

    def tojson(
        x: Any, ensure_ascii: bool = False, indent: int | None = None, separators=None, sort_keys: bool = False
    ) -> str:
        return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)

    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[loopcontrols])
    env.filters["tojson"] = tojson
    env.globals["raise_exception"] = raise_exception
    return env.from_string(template)


_COMPILED: dict[int, Any] = {}


def render_chat(
    template: str,
    messages: Sequence[dict[str, Any]],
    *,
    tools: Sequence[dict[str, Any]] | None = None,
    enable_thinking: bool = False,
) -> str:
    key = hash(template)
    if key not in _COMPILED:
        _COMPILED[key] = _compile(template)
    return _COMPILED[key].render(
        messages=list(messages),
        tools=list(tools) if tools else None,
        add_generation_prompt=True,
        enable_thinking=enable_thinking,
    )


def normalize_messages(messages: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """OpenAI request messages to what the template expects: `developer` is `system`, tool arguments are dicts."""
    out: list[dict[str, Any]] = []
    for m in messages:
        m = dict(m)
        if m.get("role") == "developer":
            m["role"] = "system"
        if m.get("content") is None:
            m["content"] = ""
        calls = m.get("tool_calls")
        if calls:
            fixed = []
            for c in calls:
                c = dict(c)
                fn = dict(c.get("function") or {})
                args = fn.get("arguments")
                if isinstance(args, str):
                    try:
                        parsed = json.loads(args) if args.strip() else {}
                    except json.JSONDecodeError:
                        parsed = {"arguments": args}
                    fn["arguments"] = parsed if isinstance(parsed, dict) else {"arguments": parsed}
                c["function"] = fn
                fixed.append(c)
            m["tool_calls"] = fixed
        out.append(m)
    return out


def _param_schemas(tools: Sequence[dict[str, Any]] | None) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for t in tools or []:
        fn = t.get("function", t)
        props = ((fn.get("parameters") or {}).get("properties")) or {}
        out[str(fn.get("name"))] = props
    return out


def _convert(value: str, schema: dict[str, Any] | None) -> Any:
    if value.startswith("\n"):
        value = value[1:]
    if value.endswith("\n"):
        value = value[:-1]
    typ = (schema or {}).get("type")
    if isinstance(typ, list):
        typ = next((x for x in typ if x != "null"), None)
    text = value.strip()
    if typ == "string":
        return value
    if typ == "integer":
        try:
            return int(text)
        except ValueError:
            return value
    if typ == "number":
        try:
            f = float(text)
            return int(f) if f.is_integer() and "." not in text and "e" not in text.lower() else f
        except ValueError:
            return value
    if typ == "boolean":
        if text.lower() in ("true", "false"):
            return text.lower() == "true"
        return value
    if typ in ("object", "array") or (typ is None and text[:1] in ("{", "[")):
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            try:
                return ast.literal_eval(text)
            except (ValueError, SyntaxError):
                return value
    return value


def tool_start(text: str) -> int:
    """Index where the first tool call begins, or -1."""
    i = text.find(TOOL_OPEN)
    j = text.find(FUNC_OPEN)
    cands = [x for x in (i, j) if x >= 0]
    return min(cands) if cands else -1


def parse_tool_calls(text: str, tools: Sequence[dict[str, Any]] | None) -> tuple[str, list[dict[str, Any]]]:
    """Split raw model text into (content before any call, OpenAI tool_calls)."""
    start = tool_start(text)
    if start < 0:
        return text, []
    content, rest = text[:start], text[start:]
    blocks = _CALL_RE.findall(rest) if rest.startswith(TOOL_OPEN) else [rest]
    schemas = _param_schemas(tools)
    calls: list[dict[str, Any]] = []
    for block in blocks:
        for name, body in _FUNC_RE.findall(block):
            name = name.strip()
            props = schemas.get(name, {})
            args = {p.strip(): _convert(v, props.get(p.strip())) for p, v in _PARAM_RE.findall(body)}
            calls.append(
                {
                    "id": f"call_{uuid.uuid4().hex[:24]}",
                    "type": "function",
                    "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)},
                }
            )
    return content, calls


class ContentStreamer:
    """Turns the growing decoded text into safe content deltas: stops at a tool call, holds back partial tags and bytes."""

    def __init__(self) -> None:
        self.emitted = 0
        self.stopped = False

    def feed(self, text: str) -> str:
        if self.stopped:
            return ""
        cut = len(text)
        start = tool_start(text)
        if start >= 0:
            cut, self.stopped = start, True
        else:
            k = text.rfind("<")
            if k >= 0 and (TOOL_OPEN.startswith(text[k:]) or FUNC_OPEN.startswith(text[k:])):
                cut = k
        while cut > self.emitted and text[cut - 1] == "�":
            cut -= 1
        if cut <= self.emitted:
            return ""
        delta = text[self.emitted : cut]
        self.emitted = cut
        return delta

    def finish(self, text: str, has_calls: bool) -> str:
        start = tool_start(text)
        content = text[:start] if start >= 0 else text
        rest = content[self.emitted :] if len(content) > self.emitted else ""
        self.emitted = max(self.emitted, len(content))
        return rest.rstrip() if has_calls else rest
