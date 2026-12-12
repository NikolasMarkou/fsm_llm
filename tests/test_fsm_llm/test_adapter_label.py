"""One rule gives the adapter label of an executable document, and no other module reads it."""

from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Any

import pytest

from fsm_llm.core.definitions import executable as ex
from fsm_llm.core.definitions.executable import parse_executable

_SRC = Path(ex.__file__).resolve().parents[2]

#: The rule itself, the 1.x converter, and a design-session file, which keeps a ``kind`` of its
#: own.
_MAY_READ_KIND = {
    "core/definitions/executable.py",
    "core/verify/upgrade.py",
    "agents/meta_design/store.py",
}
_DOCUMENT_NAMES = {"data", "doc", "document", "envelope"}


@pytest.mark.parametrize(
    ("document", "label"),
    [
        ({"kind": "workflow"}, "workflow"),
        ({"kind": "no-such-kind"}, "no-such-kind"),
        ({"kind": ""}, ""),
        ({"kind": 5}, ""),
        ({"kind": None}, ""),
        ({"name": "an FSM", "states": {}}, None),
        ({}, None),
        (["kind"], None),
        (None, None),
    ],
)
def test_label_of_a_raw_value(document: Any, label: str | None) -> None:
    assert ex.adapter_label(document) == label


@pytest.mark.parametrize(
    ("path", "label"),
    [
        ("agents/patterns/react.json", "pattern"),
        ("reasoning/strategies/analytical.json", "strategy"),
        ("monitor/workflows/demo_linear.json", "workflow"),
    ],
)
def test_label_of_a_shipped_document_raw_and_parsed(path: str, label: str) -> None:
    document = json.loads((_SRC / path).read_text(encoding="utf-8"))
    assert ex.adapter_label(document) == label
    assert ex.adapter_label(parse_executable(document)) == label


def _name(node: ast.expr) -> str:
    if isinstance(node, ast.Attribute):
        return node.attr
    return node.id if isinstance(node, ast.Name) else ""


def _is_kind(node: ast.expr) -> bool:
    return isinstance(node, ast.Constant) and node.value == "kind"


def _document_read_of_kind(node: ast.AST) -> ast.expr | None:
    """The receiver when *node* reads the ``kind`` of something, else ``None``."""
    if isinstance(node, ast.Attribute) and node.attr == "kind":
        return node.value
    if isinstance(node, ast.Subscript) and _is_kind(node.slice):
        return node.value if isinstance(node.ctx, ast.Load) else None
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
        if node.func.attr == "get" and node.args and _is_kind(node.args[0]):
            return node.func.value
    if isinstance(node, ast.Compare) and _is_kind(node.left):
        return node.comparators[0]
    return None


def test_no_other_module_reads_the_kind_of_a_document() -> None:
    found = []
    for path in sorted(_SRC.rglob("*.py")):
        where = path.relative_to(_SRC).as_posix()
        if where in _MAY_READ_KIND:
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            receiver = _document_read_of_kind(node)
            if receiver is not None and _name(receiver) in _DOCUMENT_NAMES:
                found.append(f"{where}:{node.lineno}")
    assert not found, f"read a document's kind through adapter_label: {found}"
