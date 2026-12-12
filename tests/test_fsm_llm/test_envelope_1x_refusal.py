"""Envelope 2.0 is the one format that is read: a 1.x document is refused in one line that names
the command which rewrites it, on the loader and on the surfaces that load files.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Any

import pytest

from fsm_llm.core.definitions import executable as ex
from fsm_llm.core.verify.executable import load_executable
from fsm_llm.engine.executables import ExecutableRegistry
from fsm_llm.engine.executables.directory import load_directory_registry

from .test_upgrade_executable import _LOADABLE

_SRC = Path(ex.__file__).resolve().parents[2]
_LINE = (
    "[schema] this is a 1.x executable document, which this release does not read: "
    "convert it with `fsm-llm-validate --fsm <file> --upgrade`"
)
_OLD = {
    **_LOADABLE,
    "versioned": {**_LOADABLE["fsm"], "schema_version": "1.0"},
    "no kind": {
        "schema": "fsm-llm/executable",
        "schema_version": "1.2",
        "id": "mini",
        "body": {},
    },
}


@pytest.mark.parametrize("origin", ["operator", "model"])
@pytest.mark.parametrize("name", sorted(_OLD))
def test_a_1x_document_is_refused_in_one_line(name: str, origin: str) -> None:
    envelope, report = load_executable(_OLD[name], origin=origin)

    assert envelope is None
    assert (report.errors, report.warnings) == ([_LINE], [])


def test_the_format_read_is_2_0_only() -> None:
    assert ex.ENVELOPE_SCHEMA_VERSION_DEFAULT == "2.0"
    assert ex.ENVELOPE_SCHEMA_VERSION_OLDEST == "2.0"


def _file(directory: Path, document: Any) -> Path:
    directory.mkdir(exist_ok=True)
    path = directory / "old.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    return path


@pytest.mark.parametrize("name", sorted(_OLD))
def test_the_reload_report_names_the_file_and_the_command(
    tmp_path: Path, name: str
) -> None:
    path = _file(tmp_path / "exe", _OLD[name])
    registry = ExecutableRegistry([path.parent])

    report = registry.reload()

    assert report.failed == {str(path): (f"invalid executable document: {_LINE}",)}
    assert registry.list() == []


def test_the_directory_loader_prints_the_file_and_the_command(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = _file(tmp_path / "exe", _OLD["fsm"])

    load_directory_registry(path.parent, [], prog="prog")

    (line,) = [x for x in capsys.readouterr().err.splitlines() if "prog:" in x]
    assert line == f"prog: warning: {path}: invalid executable document: {_LINE}"


def test_a_preset_over_a_1x_file_says_the_base_is_the_one_to_convert(
    tmp_path: Path,
) -> None:
    base = {**_OLD["template"], "id": "my_base", "name": "my_base"}
    preset = {
        "schema": "fsm-llm/executable",
        "schema_version": "2.0",
        "id": "my_preset",
        "body": {"extends": "my_base"},
    }
    _file(tmp_path / "exe", base)
    (tmp_path / "exe" / "preset.json").write_text(json.dumps(preset), "utf-8")

    report = ExecutableRegistry([tmp_path / "exe"]).reload()

    (problem,) = report.failed[str(tmp_path / "exe" / "preset.json")]
    assert problem.endswith("(its base may be a 1.x document: convert that file first)")


def _upgrade_imports() -> dict[str, set[str]]:
    """``module -> names`` for every import of ``core.verify.upgrade`` in the package."""
    found: dict[str, set[str]] = {}
    for path in sorted(_SRC.rglob("*.py")):
        where = path.relative_to(_SRC).as_posix()
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            names: list[str] = []
            if isinstance(node, ast.ImportFrom):
                if (node.module or "").split(".")[-1] == "upgrade":
                    names = [a.name for a in node.names]
                else:
                    names = [a.name for a in node.names if a.name == "upgrade"]
            elif isinstance(node, ast.Import):
                names = [a.name for a in node.names if a.name.endswith(".upgrade")]
            if names:
                found.setdefault(where, set()).update(names)
    return found


def test_only_the_validate_command_reaches_the_converter() -> None:
    assert _upgrade_imports() == {
        "core/verify/__init__.py": {"UpgradeResult", "upgrade_fsm_file"},
        "core/verify/cli.py": {"upgrade_executable_file", "upgrade_fsm_file"},
    }
    named = [
        path.relative_to(_SRC).as_posix()
        for path in _SRC.rglob("*.py")
        if any(
            (isinstance(node, ast.Name) and node.id == "convert_envelope")
            or (isinstance(node, ast.Attribute) and node.attr == "convert_envelope")
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
        )
    ]
    assert named == ["core/verify/upgrade.py"]
