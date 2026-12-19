"""``fsm-llm-validate --upgrade`` on an executable document: a 1.x file is converted, loaded
and replaced atomically; every failure leaves the file as it was.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pytest

from fsm_llm.core.definitions.executable import ENVELOPE_1X_REFUSAL
from fsm_llm.core.verify.cli import main
from fsm_llm.core.verify.upgrade import convert_envelope, upgrade_executable_file
from fsm_llm.logging import logger


def _state(sid: str, targets: tuple[str, ...] = ()) -> dict[str, Any]:
    return {
        "id": sid,
        "description": "d",
        "purpose": "p",
        "response_instructions": "say",
        "transitions": [{"target_state": t, "description": "go"} for t in targets],
    }


def _fsm() -> dict[str, Any]:
    states = {"start": _state("start", ("end",)), "end": _state("end")}
    return {"name": "m", "description": "d", "initial_state": "start", "states": states}


def _doc(kind: str = "fsm", body: Any = None, **header: Any) -> dict[str, Any]:
    """A 1.x document: a ``kind`` and no ``schema_version``."""
    return {
        "schema": "fsm-llm/executable",
        "kind": kind,
        "id": "mini",
        "name": "Mini",
        "description": "d",
        "body": {"fsm": _fsm()} if body is None else body,
        **header,
    }


#: one loadable 1.x document of every kind, and a preset
_LOADABLE = {
    "fsm": _doc(),
    "strategy": _doc("strategy", {"fsm": _fsm(), "strategy": {"solution_key": "s"}}),
    "procedure": _doc("procedure", {"fsm": _fsm(), "provenance": {"goal": "g"}}),
    "template": _doc("pattern", {"fsm": _fsm(), "run": {"agent_type": "mini"}}),
    "preset": _doc("pattern", {"extends": "react"}),
}


def _write(path: Path, document: Any) -> bytes:
    path.write_text(json.dumps(document), encoding="utf-8")
    return path.read_bytes()


def _validate(path: Path, capsys, upgrade_it: bool = True) -> tuple[int, dict]:
    code = main(str(path), upgrade=upgrade_it)
    return code, json.loads(capsys.readouterr().out)


@pytest.fixture()
def seen():
    records: list[str] = []
    sink = logger.add(lambda m: records.append(str(m)), level="INFO")
    yield records
    logger.remove(sink)


def _untouched(path: Path, before: bytes) -> None:
    assert path.read_bytes() == before
    assert os.listdir(path.parent) == [path.name]  # no temp file left behind


class TestAConversion:
    def test_without_upgrade_a_1x_document_is_only_read_and_refused(
        self, tmp_path, capsys
    ):
        path = tmp_path / "doc.json"
        before = _write(path, _doc())

        code, report = _validate(path, capsys, upgrade_it=False)

        assert code == 1 and report["errors"] == [f"[schema] {ENVELOPE_1X_REFUSAL}"]
        _untouched(path, before)


class TestARefusalLeavesTheFile:
    def _refused(self, path: Path, before: bytes, capsys, seen) -> dict:
        code, report = _validate(path, capsys)

        assert code == 1
        _untouched(path, before)
        assert [m for m in seen if "Not upgrading" in m]
        return report

    def test_the_converter_refuses(self, tmp_path, capsys, seen):
        path = tmp_path / "doc.json"
        hooks = {"hooks": [{"hook": "agents.gone", "at": "after_run"}]}
        before = _write(path, _doc("pattern", {"fsm": _fsm(), "run": hooks}))

        report = self._refused(path, before, capsys, seen)

        assert report["is_valid"] is False
        assert any("agents.gone" in line for line in report["errors"])

    def test_a_missing_file_is_a_refusal(self, tmp_path):
        result = upgrade_executable_file(str(tmp_path / "gone.json"))

        assert result.rewritten is False and result.refusal is not None
        assert os.listdir(tmp_path) == []

    def test_an_invalid_2_0_document_fails_and_is_not_written(self, tmp_path, capsys):
        path = tmp_path / "doc.json"
        before = _write(path, {**convert_envelope(_doc()), "body": {}})

        code, report = _validate(path, capsys)

        assert code == 1 and report["is_valid"] is False
        _untouched(path, before)


class TestAFileOfAWindowsEditor:
    """A 1.x file with a byte order mark: the registry reads one, so the command it names must too."""

    def test_an_fsm_file_with_one_is_refused_as_the_loader_refuses_it(
        self, tmp_path, capsys
    ):
        path = tmp_path / "fsm.json"
        path.write_text(json.dumps({**_fsm(), "version": "4.3"}), encoding="utf-8-sig")
        before = path.read_bytes()

        code, report = _validate(path, capsys)

        assert code == 1 and "not a valid JSON file" in report["errors"][0]
        _untouched(path, before)


class TestACopyOfAShippedPatternUnderANewId:
    """``run.agent_type`` only named the agent: it is dropped, with a note, and the copy runs."""

    @staticmethod
    def _copy(tmp_path: Path, label: str) -> Path:
        document = _doc(
            "pattern",
            {
                "fsm": _fsm(),
                "run": {"agent_type": label},
            },
        )
        path = tmp_path / "mini.json"
        _write(path, document)
        return path
