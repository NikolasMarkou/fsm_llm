"""The identity recipe of an FSM definition is ONE core function (F1)."""

from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Any

import pytest

from fsm_llm import API
from fsm_llm.core.definitions import (
    FSMDefinition,
    definition_digest,
)
from tests.test_fsm_llm import kind_corpus as kc

_SRC = Path(__file__).resolve().parents[2] / "src" / "fsm_llm"


def _two_states(name: str, **definition_fields: Any) -> dict[str, Any]:
    return kc._fsm(
        name,
        "a",
        kc._state("a", transitions=[kc._go("b")]),
        kc._state("b", response_instructions="Bye."),
        **definition_fields,
    )


_DEFINITIONS = {
    "plain": _two_states("Plain"),
    "classification": kc._plain_fsm(),
    "completion": kc._tool_fsm(),
    "synthesize": kc._synth_fsm(),
    "handler_only_keys": _two_states("HandlerOnly", handler_only_keys=["note"]),
}


class TestOneIdPerDefinition:
    @pytest.mark.parametrize("name", sorted(_DEFINITIONS))
    def test_a_dict_an_object_and_a_file_give_one_id(self, name: str, tmp_path: Path):
        data = _DEFINITIONS[name]
        path = tmp_path / "fsm.json"
        path.write_text(json.dumps(data, indent=2), encoding="utf-8")
        ids = {
            API.process_fsm_definition(shape)[1]
            for shape in (data, FSMDefinition(**data), str(path))
        }
        assert len(ids) == 1


class TestDefaultsAreNotHashed:
    """D-030 of plan 944e2692: a field at its default, given or omitted, is not hashed."""

    def test_explicit_default_equals_omitted_and_a_non_default_differs(self):
        base = _DEFINITIONS["plain"]
        default = FSMDefinition.model_fields["version"].default
        omitted = definition_digest(FSMDefinition(**base))
        assert definition_digest(FSMDefinition(**base, version=default)) == omitted
        assert definition_digest(FSMDefinition(**base, persona="A pirate")) != omitted


_OLD_SHAPES = {
    "one expression": "def f(d):\n return hashlib.sha256(json.dumps("
    "d.model_dump(exclude_defaults=True), sort_keys=True).encode()).hexdigest()\n",
    "split": "def f(d):\n text = json.dumps(d.model_dump(exclude_defaults=True))\n"
    " return hashlib.sha256(text.encode()).hexdigest(), text\n",
}
_NOT_THE_RECIPE = (
    "def f(d, ops):\n d.model_dump(exclude_defaults=True)\n"
    " return hashlib.sha256(json.dumps(ops).encode()).hexdigest()\n"
)


def _named(call: ast.AST, attr: str) -> bool:
    return (
        isinstance(call, ast.Call)
        and isinstance(call.func, ast.Attribute)
        and call.func.attr == attr
    )


def _default_free_dump(node: ast.AST) -> bool:
    return _named(node, "model_dump") and any(
        k.arg == "exclude_defaults" for k in node.keywords
    )


def _inline_recipes(source: str) -> list[str]:
    """Functions that call ``sha256`` and ``json.dumps`` a default-free ``model_dump``."""
    found = []
    for fn in ast.walk(ast.parse(source)):
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        calls = [n for n in ast.walk(fn) if isinstance(n, ast.Call)]
        hashes = any(_named(c, "sha256") for c in calls)
        dumps = any(
            _named(c, "dumps") and any(_default_free_dump(n) for n in ast.walk(c))
            for c in calls
        )
        if hashes and dumps:
            found.append(fn.name)
    return found


class TestOneRecipe:
    def test_the_detector_sees_both_old_shapes_and_not_other_hashing(self):
        assert {k: _inline_recipes(v) for k, v in _OLD_SHAPES.items()} == {
            "one expression": ["f"],
            "split": ["f"],
        }
        assert _inline_recipes(_NOT_THE_RECIPE) == []

    def test_no_module_outside_core_hashes_a_definition_dump(self):
        offenders = [
            f"{path.relative_to(_SRC).as_posix()}::{name}"
            for path in sorted(_SRC.rglob("*.py"))
            if path.relative_to(_SRC).parts[0] != "core"
            for name in _inline_recipes(path.read_text(encoding="utf-8"))
        ]
        assert offenders == []
