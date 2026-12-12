"""``fsm-llm-validate --upgrade`` on an executable document: a 1.x file is converted, loaded
and replaced atomically; every failure leaves the file as it was.
"""

from __future__ import annotations

import json
import os
import stat
from pathlib import Path
from typing import Any

import pytest

from fsm_llm.core.definitions.executable import ENVELOPE_1X_REFUSAL
from fsm_llm.core.verify import executable as loader
from fsm_llm.core.verify import upgrade
from fsm_llm.core.verify.cli import main
from fsm_llm.core.verify.upgrade import convert_envelope, upgrade_executable_file
from fsm_llm.logging import logger
from tests.conftest import symlink_or_skip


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


_STEP = {"type": "AutoStep", "step_id": "a", "name": "A", "next_step_id": ""}

#: one loadable 1.x document of every kind, and a preset
_LOADABLE = {
    "fsm": _doc(),
    "strategy": _doc("strategy", {"fsm": _fsm(), "strategy": {"solution_key": "s"}}),
    "procedure": _doc("procedure", {"fsm": _fsm(), "provenance": {"goal": "g"}}),
    "template": _doc("pattern", {"fsm": _fsm(), "run": {"agent_type": "mini"}}),
    "preset": _doc("pattern", {"extends": "react"}),
    "workflow": _doc(
        "workflow",
        {"initial_step_id": "a", "steps": {"a": _STEP}},
        requires={"tools": "none"},
    ),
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
    @pytest.mark.parametrize("kind", sorted(_LOADABLE))
    def test_a_1x_document_is_rewritten_as_2_0(self, tmp_path, capsys, kind):
        path = tmp_path / "doc.json"
        document = _LOADABLE[kind]
        _write(path, document)

        code, report = _validate(path, capsys)

        assert code == 0 and report["is_valid"] is True
        written = json.loads(path.read_text(encoding="utf-8"))
        assert written == convert_envelope(document)
        assert list(written)[:2] == ["schema", "schema_version"]
        assert os.listdir(tmp_path) == ["doc.json"]
        after, stamp = path.read_bytes(), path.stat().st_mtime_ns
        assert upgrade_executable_file(str(path)) == upgrade.UpgradeResult(False, None)
        assert (path.read_bytes(), path.stat().st_mtime_ns) == (after, stamp)

    def test_a_2_0_document_is_nothing_to_do(self, tmp_path, capsys, seen):
        path = tmp_path / "doc.json"
        # not the layout a rewrite would write, so a rewrite would show
        before = _write(path, convert_envelope(_doc()))
        stamp = path.stat().st_mtime_ns

        code, _ = _validate(path, capsys)

        assert code == 0
        _untouched(path, before)
        assert path.stat().st_mtime_ns == stamp
        assert [m for m in seen if "Nothing to do" in m]

    def test_without_upgrade_a_1x_document_is_only_read_and_refused(
        self, tmp_path, capsys
    ):
        path = tmp_path / "doc.json"
        before = _write(path, _doc())

        code, report = _validate(path, capsys, upgrade_it=False)

        assert code == 1 and report["errors"] == [f"[schema] {ENVELOPE_1X_REFUSAL}"]
        _untouched(path, before)

    def test_a_link_is_kept_and_its_target_is_rewritten(self, tmp_path, capsys):
        target = tmp_path / "real.json"
        _write(target, _doc())
        link = tmp_path / "link.json"
        symlink_or_skip(link, target)

        code, _ = _validate(link, capsys)

        assert code == 0 and link.is_symlink()
        assert "kind" not in json.loads(target.read_text(encoding="utf-8"))

    @pytest.mark.skipif(os.name == "nt", reason="POSIX file modes")
    def test_the_mode_of_the_file_is_kept(self, tmp_path, capsys):
        path = tmp_path / "doc.json"
        _write(path, _doc())
        path.chmod(0o640)

        code, _ = _validate(path, capsys)

        assert code == 0 and "kind" not in json.loads(path.read_text("utf-8"))
        assert stat.S_IMODE(path.stat().st_mode) == 0o640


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

    def test_the_converted_document_does_not_load(self, tmp_path, capsys, seen):
        path = tmp_path / "doc.json"
        body = _fsm()
        body["states"]["lost"] = _state("lost")  # no edge reaches it
        before = _write(path, _doc(body={"fsm": body}))

        report = self._refused(path, before, capsys, seen)

        assert any(line.startswith("[body]") for line in report["errors"])
        assert [m for m in seen if "does not load" in m]

    def test_a_repeated_key(self, tmp_path, capsys, seen):
        path = tmp_path / "doc.json"
        text = json.dumps(_doc()).replace('"id": "mini"', '"id": "a", "id": "mini"')
        path.write_text(text, encoding="utf-8")

        report = self._refused(path, path.read_bytes(), capsys, seen)

        # the file cannot be read for a rewrite, so the report is that of the file as it is
        assert report["errors"] == [f"[schema] {ENVELOPE_1X_REFUSAL}"]
        assert [m for m in seen if "duplicate" in m]

    def test_a_lone_surrogate_cannot_be_written(self, tmp_path, capsys, seen):
        path = tmp_path / "doc.json"
        before = _write(path, _doc(metadata={"note": "\ud800"}))

        code, _ = _validate(path, capsys)

        assert code == 1
        _untouched(path, before)

    @pytest.mark.parametrize(
        ("module", "name", "error"),
        [
            (upgrade, "convert_envelope", RuntimeError("converter broke")),
            (loader, "load_executable", RuntimeError("loader broke")),
            (os, "replace", OSError("no replace")),
            (os, "fsync", OSError("no fsync")),
            (os, "chmod", PermissionError("no chmod")),
        ],
        ids=["convert", "load", "replace", "fsync", "chmod"],
    )
    def test_an_injected_failure(self, tmp_path, monkeypatch, module, name, error):
        path = tmp_path / "doc.json"
        before = _write(path, _doc())

        def broken(*args: Any, **kwargs: Any) -> Any:
            raise error

        with monkeypatch.context() as patched:
            patched.setattr(module, name, broken)
            result = upgrade_executable_file(str(path))

        assert result.rewritten is False and str(error) in (result.refusal or "")
        _untouched(path, before)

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
