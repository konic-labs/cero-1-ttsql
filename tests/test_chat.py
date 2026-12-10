"""CPU tests for chat rendering, tool-call parsing and streaming deltas."""

import json
import os
from pathlib import Path

import pytest

from cero1.chat import ContentStreamer, load_chat_template, normalize_messages, parse_tool_calls, render_chat

MODEL = os.environ.get("CERO1_MODEL_DIR", "")

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": "Run a shell command",
            "parameters": {
                "type": "object",
                "properties": {"command": {"type": "string"}, "timeout": {"type": "number"}},
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit",
            "description": "Edit a file",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}, "edits": {"type": "array"}},
                "required": ["path", "edits"],
            },
        },
    },
]

AGENT_MESSAGES = [
    {"role": "system", "content": "You are a coding assistant. <ünlü ğ> & stuff"},
    {"role": "user", "content": [{"type": "text", "text": "Count the orders in shop.db"}]},
    {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": "call_1",
                "type": "function",
                "function": {
                    "name": "bash",
                    "arguments": json.dumps({"command": "sqlite3 shop.db 'select count(*) from orders'"}),
                },
            }
        ],
    },
    {"role": "tool", "tool_call_id": "call_1", "content": "42"},
]


@pytest.mark.skipif(not MODEL, reason="set CERO1_MODEL_DIR to compare with transformers")
@pytest.mark.parametrize("case", ["sql", "agent"])
def test_render_matches_transformers(case):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL)
    tpl = load_chat_template(MODEL)
    if case == "sql":
        msgs, tools = (
            [
                {"role": "system", "content": "You turn questions into SQL."},
                {"role": "user", "content": "Dialect: sqlite\nSchema:\nCREATE TABLE t (a INT);\n\nQuestion: How many?"},
            ],
            None,
        )
    else:
        msgs, tools = AGENT_MESSAGES, TOOLS
    norm = normalize_messages(msgs)
    ours = render_chat(tpl, norm, tools=tools, enable_thinking=False)
    ref = tok.apply_chat_template(norm, tools=tools, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    assert ours == ref


def test_parse_tool_calls_typed():
    raw = (
        'I will check.\n\n<tool_call>\n<function=bash>\n<parameter=command>\nsqlite3 shop.db "select 1"\n</parameter>\n'
        "<parameter=timeout>\n30\n</parameter>\n</function>\n</tool_call>\n<tool_call>\n<function=edit>\n"
        '<parameter=path>\na.sql\n</parameter>\n<parameter=edits>\n[{"oldText": "x", "newText": "y"}]\n</parameter>\n'
        "</function>\n</tool_call>"
    )
    content, calls = parse_tool_calls(raw, TOOLS)
    assert content.strip() == "I will check."
    assert [c["function"]["name"] for c in calls] == ["bash", "edit"]
    a0 = json.loads(calls[0]["function"]["arguments"])
    assert a0 == {"command": 'sqlite3 shop.db "select 1"', "timeout": 30}
    assert json.loads(calls[1]["function"]["arguments"])["edits"] == [{"oldText": "x", "newText": "y"}]


def test_parse_unterminated_and_bare():
    _, calls = parse_tool_calls("<tool_call>\n<function=bash>\n<parameter=command>\nls -la", TOOLS)
    assert json.loads(calls[0]["function"]["arguments"]) == {"command": "ls -la"}
    content, calls = parse_tool_calls("ok <function=bash>\n<parameter=command>\npwd\n</parameter>\n</function>", TOOLS)
    assert content == "ok " and calls[0]["function"]["name"] == "bash"
    content, calls = parse_tool_calls("SELECT 1; -- a < b", TOOLS)
    assert calls == [] and content == "SELECT 1; -- a < b"


def test_streamer_holds_partial_tags_and_bytes():
    s = ContentStreamer()
    out = s.feed("Hello <")
    assert out == "Hello "
    out += s.feed("Hello <tool")
    assert out == "Hello "
    out += s.feed("Hello <tool_call>\n<function=bash>")
    assert out == "Hello " and s.stopped
    assert s.finish("Hello <tool_call>\n<function=bash>", True) == ""

    s = ContentStreamer()
    assert s.feed("a < b and ç�") == "a < b and ç"
    assert s.feed("a < b and çş") == "ş"
    assert s.finish("a < b and çş", False) == ""
    s = ContentStreamer()
    assert s.feed("x <") == "x "
    assert s.finish("x <", False) == "<"
