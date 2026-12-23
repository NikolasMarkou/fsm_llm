"""Rewrite the states of JSON files into the 6.0 shape, where ``conversation`` is a form.

The settings that sat flat on a state (``purpose``, ``response_instructions``, the
extraction fields, ``say``) move into its ``conversation`` object. A state that holds another
form, and a silent state that extracts nothing, get none. FSM files, executable documents
(templates and variant patches included) and any JSON with states inside are read.

    python scripts/convert_to_conversation_form.py FILE_OR_DIRECTORY...

A file is written in place, with its key order and indent; a second run changes nothing.
Exit code 1 when a file cannot be read or a state cannot be converted: such a state holds
another form AND speaks or extracts, so its text needs a state of its own.
"""

from __future__ import annotations

import json
import re
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

VERSION = "6.0"
FORMS = ("llm", "call", "parallel", "wait", "synthesize", "retry")
RESULTS = {
    "llm": "completion_result",
    "call": "call_result",
    "parallel": "parallel_result",
    "wait": "wait_result",
    "synthesize": "synthesis_result",
}
EXTRACTION = (
    "extraction_instructions",
    "required_context_keys",
    "field_extractions",
    "classification_extractions",
)
MOVED = (
    "purpose",
    "response_instructions",
    "say",
    "extraction_retries",
    "extraction_confidence_threshold",
    *EXTRACTION,
)
# A variant patch names a field of a state by its path.
PATCHED = re.compile(rf"^(/states/[^/]+|.*/\$value/[^/]+)/({'|'.join(MOVED)})(?=/|$)")


def nodes(value: Any) -> Iterator[dict[str, Any]]:
    """Every object inside *value*, itself included."""
    if isinstance(value, dict):
        yield value
    for child in value.values() if isinstance(value, dict) else value:
        if isinstance(child, (dict, list)):
            yield from nodes(child)


def is_state(node: dict[str, Any]) -> bool:
    """A state of the old shape: every one held these three keys."""
    return {"id", "description", "purpose"} <= node.keys()


def closed_keys(document: Any) -> set[str]:
    """The keys no extraction may write: handler-only names and result keys."""
    closed: set[str] = set()
    for node in nodes(document):
        listed = node.get("handler_only_keys")
        closed.update(k for k in listed or () if isinstance(k, str))
        for form, default in RESULTS.items():
            if isinstance(config := node.get(form), dict):
                closed.add(str(config.get("result_key") or default))
    return closed


def extracts(state: dict[str, Any], closed: set[str]) -> bool:
    """Whether *state* extracts: by a field, or by a key one of its edges requires."""
    edges = state.get("transitions") or []
    wanted = [n.get("requires_context_keys") for n in nodes(edges)]
    return any(state.get(name) for name in EXTRACTION) or any(
        key not in closed for keys in wanted for key in keys or ()
    )


def convert_state(state: dict[str, Any], closed: set[str]) -> str:
    """Convert *state* in place and return what was done, ``""`` when nothing was."""
    moved = {name: value for name, value in state.items() if name in MOVED}
    if not moved:
        return ""
    if state.get("conversation") is not None:
        return "NOT CONVERTED: it holds a conversation and flat fields beside it"
    speaks = moved.get("say") or moved.get("response_instructions") != ""
    form = next((name for name in FORMS if state.get(name) is not None), None)
    done = "conversation"
    if form is not None:
        if (
            moved.get("say")
            or moved.get("response_instructions")
            or any(map(moved.get, EXTRACTION))
        ):
            return f"NOT CONVERTED: a {form} state that also speaks or extracts"
        done = f"{form}, no longer replies by default" if speaks else form
    elif not speaks and not extracts(state, closed):
        done = "no form"
    items = list(state.items())
    state.clear()
    for name, value in items:
        if name not in moved:
            state[name] = value
        elif done == "conversation":
            state["conversation"] = moved
    return done


def convert(document: Any) -> list[str]:
    """Convert every state of *document* in place; one line per change."""
    closed = closed_keys(document)
    lines = []
    for node in list(nodes(document)):
        states = node.get("states")
        table = list(states.values()) if isinstance(states, dict) else []
        found = [s for s in table if isinstance(s, dict) and set(MOVED) & s.keys()]
        for state in [*found, *([node] if is_state(node) else [])]:
            if done := convert_state(state, closed):
                lines.append(f"state {state.get('id')!r}: {done}")
        if "op" in node and isinstance(path := node.get("path"), str):
            node["path"] = PATCHED.sub(r"\1/conversation/\2", path)
            if node["path"] != path:
                lines.append(f"patch path {node['path']}")
        if "initial_state" in node and re.fullmatch(
            r"[1-5]\.[0-9]+", str(node.get("version"))
        ):
            node["version"] = VERSION
            lines.append(f"version {VERSION}")
    return lines


def dump(value: Any, text: str, indent: str | None, pad: str = "") -> str:
    """*value* as JSON; a list or object the file *text* held on one line stays on one."""
    escaped = "\\u" in text
    marks = (", ", ": ") if '": ' in text else (",", ":")
    line = json.dumps(value, ensure_ascii=escaped, separators=marks)
    if indent is None or not isinstance(value, (dict, list)) or line in text:
        return line
    deeper = pad + indent
    if isinstance(value, dict):
        rows = [
            f"{json.dumps(k, ensure_ascii=escaped)}: {dump(v, text, indent, deeper)}"
            for k, v in value.items()
        ]
    else:
        rows = [dump(v, text, indent, deeper) for v in value]
    left, right = "{}" if isinstance(value, dict) else "[]"
    body = f",\n{deeper}".join(rows)
    return f"{left}\n{deeper}{body}\n{pad}{right}" if rows else left + right


def convert_text(text: str) -> tuple[str, list[str]]:
    """The converted text of one JSON file and what changed; *text* itself when nothing did."""
    document = json.loads(text)
    lines = convert(document) if isinstance(document, (dict, list)) else []
    if all("NOT CONVERTED" in line for line in lines):
        return text, lines
    found = re.search(r"\n([ \t]+)\S", text)
    tail = text[len(text.rstrip()) :]
    return dump(document, text, found[1] if found else None) + tail, lines


def main(arguments: list[str]) -> int:
    """Convert the files (every ``*.json`` of a directory) and print each change."""
    if not arguments:
        print(__doc__)
        return 2
    failed = False
    for given in map(Path, arguments):
        for path in sorted(given.rglob("*.json")) if given.is_dir() else [given]:
            try:
                text = path.read_text(encoding="utf-8")
                converted, lines = convert_text(text)
            except (OSError, ValueError, RecursionError) as error:
                print(f"{path}: not read ({type(error).__name__}: {error})")
                failed = True
                continue
            if converted != text:
                path.write_text(converted, encoding="utf-8")
            for line in lines:
                print(f"{path}: {line}")
                failed = failed or "NOT CONVERTED" in line
    return int(failed)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
