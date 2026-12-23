"""``scripts/convert_to_conversation_form.py``: files of the shape before 6.0 rewritten."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

from fsm_llm.core.definitions import FSMDefinition

_SCRIPT = (
    Path(__file__).resolve().parents[2] / "scripts" / "convert_to_conversation_form.py"
)
_SPEC = importlib.util.spec_from_file_location("convert_to_conversation_form", _SCRIPT)
assert _SPEC is not None and _SPEC.loader is not None
script = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(script)

_OLD = """{
    "name": "Old",
    "description": "d",
    "version": "5.0",
    "initial_state": "ask",
    "states": {
        "ask": {
            "id": "ask",
            "description": "Ask",
            "purpose": "Learn the city",
            "required_context_keys": ["city"],
            "response_instructions": "Ask for the city",
            "transitions": [{"target_state": "work", "description": "go"}]
        },
        "work": {
            "id": "work",
            "description": "Work",
            "purpose": "Run it",
            "response_instructions": "",
            "call": {"target": "t", "on_failure": "end"},
            "transitions": [
                {"target_state": "route", "description": "ok", "priority": 1, "conditions": [
                    {"description": "ok", "logic": {"==": [{"var": "call_result.status"}, "ok"]}}]},
                {"target_state": "end", "description": "no", "priority": 2, "conditions": [
                    {"description": "no", "logic": {"in": [{"var": "call_result.status"}, ["failed", "aborted"]]}}]}
            ]
        },
        "route": {
            "id": "route",
            "description": "Route",
            "purpose": "Route",
            "response_instructions": "",
            "transitions": [{"target_state": "end", "description": "on"}]
        },
        "end": {"id": "end", "description": "End", "purpose": "End", "say": "Caf\u00e9, bye."}
    }
}
"""


def _convert(tmp_path: Path, text: str) -> tuple[int, Path]:
    path = tmp_path / "fsm.json"
    path.write_text(text, encoding="utf-8")
    return script.main([str(tmp_path)]), path


def test_a_file_is_converted_in_place_and_loads(tmp_path: Path, capsys: Any) -> None:
    code, path = _convert(tmp_path, _OLD)
    text = path.read_text(encoding="utf-8")
    data = json.loads(text)
    states = data["states"]
    assert code == 0 and data["version"] == "6.0"
    assert states["ask"]["conversation"] == {
        "purpose": "Learn the city",
        "required_context_keys": ["city"],
        "response_instructions": "Ask for the city",
    }
    assert list(states["ask"]) == ["id", "description", "conversation", "transitions"]
    assert list(states["work"]) == ["id", "description", "call", "transitions"]
    assert list(states["route"]) == ["id", "description", "transitions"]
    assert states["end"]["conversation"]["say"] == "Caf\u00e9, bye."
    # the indent, the one-line lists and the text of the file are kept
    assert '\n            "conversation": {\n' in text and '["city"]' in text
    assert "Caf\u00e9" in text and text.endswith("}\n")
    FSMDefinition(**data)
    printed = capsys.readouterr().out
    assert "state 'route': no form" in printed and "state 'work': call" in printed


def test_a_second_run_changes_nothing(tmp_path: Path, capsys: Any) -> None:
    _, path = _convert(tmp_path, _OLD)
    first = path.read_text(encoding="utf-8")
    capsys.readouterr()
    assert script.main([str(path)]) == 0
    assert path.read_text(encoding="utf-8") == first and capsys.readouterr().out == ""


def test_an_edge_that_requires_a_free_key_keeps_the_extraction() -> None:
    gate = {"description": "c", "requires_context_keys": ["city"]}
    state = {
        "id": "s",
        "description": "d",
        "purpose": "p",
        "response_instructions": "",
        "transitions": [{"target_state": "e", "conditions": [gate]}],
    }
    for listed, held in (([], True), (["city"], False)):
        document = {"handler_only_keys": listed, "states": {"s": dict(state)}}
        script.convert(document)
        assert ("conversation" in document["states"]["s"]) is held


def test_a_variant_patch_names_the_new_path() -> None:
    patch = {"op": "replace", "path": "/states/s/purpose", "value": "q"}
    arrival = {"op": "add", "path": "/states/s/set/purpose", "value": 1}
    document = {"variants": {"v": [patch, arrival]}}
    script.convert(document)
    assert patch["path"] == "/states/s/conversation/purpose"
    assert arrival["path"] == "/states/s/set/purpose"


def test_a_form_that_also_speaks_is_left_alone_and_fails_the_run(
    tmp_path: Path, capsys: Any
) -> None:
    old = json.loads(_OLD)
    old["states"]["work"]["response_instructions"] = "Working on it"
    code, path = _convert(tmp_path, json.dumps(old, indent=2))
    assert code == 1 and "NOT CONVERTED" in capsys.readouterr().out
    work = json.loads(path.read_text(encoding="utf-8"))["states"]["work"]
    assert work["response_instructions"] == "Working on it"
