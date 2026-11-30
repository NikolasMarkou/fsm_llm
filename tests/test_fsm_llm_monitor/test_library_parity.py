"""Step 20.1 (D-078, review-iter-2 concern 1): ``valid`` of the library means the registry loads it.

``check_executable`` is V1 to V7, and V2 of a workflow (building each step class) runs only in the
workflows adapter, so a save and a list called a document valid that the registry refused at run
time. The server passes ``adapter_problems`` (the registry's own refusal) to the save, the check and
the list. Six hand-written shapes the step classes refuse are the probe rows; every row runs through
the HTTP route and then asks the REAL registry whether it serves the file.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from fsm_llm.core.executable_library import executables_path
from fsm_llm.engine.executables.directory import load_directory_registry
from tests.test_fsm_llm_monitor.test_library_executables import (
    _registry,
    _save,
    _serve,
    _workflow,
)

pytestmark = pytest.mark.usefixtures("reset_app")

_PART = [{"label": "Original request", "key": "text"}]


def _edited(**changes: Any) -> dict[str, Any]:
    doc = copy.deepcopy(_workflow())
    step = doc["body"]["steps"]["think"]
    step.update(changes)
    return doc


# The six documents of the review: a workflow step class refuses each at load.
_SIX = {
    "internal-return": lambda: _edited(returns={"_approval_granted": "answer"}),
    "label-newline": lambda: _edited(
        inputs={}, input_parts={"problem_statement": [{"label": "a\nb", "key": "text"}]}
    ),
    "label-200": lambda: _edited(
        inputs={},
        input_parts={"problem_statement": [{"label": "L" * 200, "key": "text"}]},
    ),
    "input-twice": lambda: _edited(input_parts={"problem_statement": _PART}),
    "extra-part-field": lambda: _edited(
        inputs={},
        input_parts={"problem_statement": [{**_PART[0], "colour": "red"}]},
    ),
    "empty-parts": lambda: _edited(inputs={}, input_parts={"problem_statement": []}),
}


@pytest.fixture
def lib(tmp_path: Path) -> Path:
    return tmp_path / "lib"


@pytest.fixture
def client(lib: Path) -> TestClient:
    return _serve(lib)


def _served(lib: Path, name: str) -> bool:
    """Does the registry the server and ``fsm-llm-run`` build serve ``name``?"""
    folder = executables_path(lib)
    registry = load_directory_registry([folder], _registry(lib).list(), prog="t")
    return name in {e.id for e in registry.list()}


def _hand_written(lib: Path, name: str, doc: dict[str, Any]) -> None:
    folder = executables_path(lib)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{name}.json").write_text(json.dumps({**doc, "id": name}), "utf-8")


class TestAStepClassRefusalIsASaveRefusal:
    @pytest.mark.parametrize("shape", list(_SIX))
    def test_the_save_route_refuses_it_with_a_readable_line_and_writes_nothing(
        self, client: TestClient, lib: Path, shape: str
    ) -> None:
        resp = _save(client, "doc", _SIX[shape](), "workflow")
        assert resp.status_code == 400, resp.text
        assert "does not load" in resp.json()["detail"]
        assert not (lib / "executables" / "doc.json").exists()

    def test_the_good_one_is_saved_listed_valid_and_served(
        self, client: TestClient, lib: Path
    ) -> None:
        assert _save(client, "doc", _workflow(), "workflow").status_code == 200
        rows = client.get("/api/library").json()["executables"]
        assert [(r["name"], r["valid"]) for r in rows] == [("doc", True)]
        assert _served(lib, "doc")


class TestAListedDocumentIsOneTheRegistryServes:
    @pytest.mark.parametrize("shape", list(_SIX))
    def test_a_hand_written_file_the_registry_refuses_is_listed_invalid(
        self, client: TestClient, lib: Path, shape: str
    ) -> None:
        _hand_written(lib, "doc", _SIX[shape]())
        assert not _served(lib, "doc")  # the premise: the real registry refuses it
        rows = client.get("/api/library").json()["executables"]
        assert [(r["name"], r["valid"]) for r in rows] == [("doc", False)]

    @pytest.mark.parametrize("shape", list(_SIX))
    def test_the_check_of_that_saved_file_and_of_the_document_agree(
        self, client: TestClient, lib: Path, shape: str
    ) -> None:
        _hand_written(lib, "doc", _SIX[shape]())
        for body in (
            {"kind": "workflow", "library_name": "doc"},
            {"kind": "workflow", "document": _SIX[shape]()},
        ):
            verdict = client.post("/api/fsm/validate", json=body).json()
            assert verdict["is_valid"] is False
            assert verdict["errors"], verdict


class TestTheLibraryRoutesAreClosed:
    """Verifier concern 4: ``POST /api/workflow/launch`` took an unknown field (``path``) and
    answered a 400 about something else (that row is in ``test_library_executables.py``). The
    three request models of this plan refuse a stray field at once, before anything is read."""

    def test_a_save_and_a_check_refuse_a_stray_field(self, client, lib):
        body = {
            "name": "doc",
            "kind": "workflow",
            "document": _workflow(),
            "path": "/x",
        }
        assert client.post("/api/library", json=body).status_code == 422
        assert not (lib / "executables").exists()
        check = {"kind": "workflow", "document": _workflow(), "allow": ["x"]}
        assert client.post("/api/fsm/validate", json=check).status_code == 422

    def test_the_known_fields_still_work(self, client):
        body = {"kind": "workflow", "document": _workflow()}
        assert client.post("/api/fsm/validate", json=body).json()["is_valid"] is True


class TestAnErrorIsSaidOnce:
    """Verifier concern 3: an invalid workflow document came back with the same line under
    ``errors`` and under ``warnings``; ``warnings`` is for warnings (and flow findings)."""

    def test_an_invalid_document_has_each_problem_once_and_no_warning(self, client):
        for doc in (_workflow("nosuch.target"), _SIX["internal-return"]()):
            verdict = client.post(
                "/api/fsm/validate", json={"kind": "workflow", "document": doc}
            ).json()
            assert verdict["is_valid"] is False and len(verdict["errors"]) == 1
            assert verdict["warnings"] == []

    def test_a_refused_name_is_listed_in_check_as_an_error_only(self, client):
        verdict = client.post(
            "/api/fsm/validate",
            json={"kind": "workflow", "document": _workflow("nosuch.target")},
        ).json()
        assert [(c["code"], c["severity"]) for c in verdict["check"]] == [
            ("model", "error")
        ]

    def test_a_flow_error_is_still_shown_as_a_warning_and_not_as_an_error(self):
        from fsm_llm.core.verify.check import CheckFinding, CheckReport

        report = CheckReport(
            "x",
            (
                CheckFinding("error", "cycle-no-exit", "a", "a loops"),
                CheckFinding("error", "model", "", "a refused name"),
                CheckFinding("warning", "silent-state", "b", "b is silent"),
            ),
        )
        verdict = report.as_verdict()
        assert verdict["errors"] == ["a refused name"]
        assert verdict["warnings"] == ["a loops", "b is silent"]
