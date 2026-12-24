"""Plan 276ef57a iteration 2, step 16.1: the monitor serves the library's executables.

``fsm-llm-monitor --library DIR`` also serves ``DIR/executables`` (the workflows and agent presets
that ``fsm-llm-meta --library`` and ``fsm-llm-run --library`` use): ONE registry (built-ins, then
``--executables DIR``, then the library directory, which the first save may still have to create),
library rows in ``GET /api/library`` and ``GET /api/agent/types``, a save and a check that run the
model-origin rules against the SERVER's allow-list, a launch by id that renders the document's
``contract.input_templates`` and never gives a library agent a stub tool. A workflow is a graph of
``call`` states (label ``fsm``): it is saved and checked here, not launched.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, ClassVar

import pytest
from fastapi.testclient import TestClient

from fsm_llm.agents.pattern_files import load_document
from fsm_llm.core.codes import Status
from fsm_llm.core.executable_library import executables_path
from fsm_llm.core.results import RunResult
from fsm_llm.engine.executables import default_registry
from fsm_llm.engine.executables.directory import load_directory_registry
from fsm_llm.meta.builders.executables import compile_agent, compile_workflow
from fsm_llm_monitor.instance_manager import agent as agent_mod
from fsm_llm_monitor.server import app, configure, get_manager
from tests.conftest import symlink_or_skip
from tests.test_fsm_llm_monitor.support import _manager, run_main_cli
from tests.test_fsm_llm_monitor.test_library_routes import _detail, _good

pytestmark = pytest.mark.usefixtures("reset_app")

_TARGETS = {"reasoning.analytical": "problem_statement"}
_TEMPLATE = "Plan the answer in three steps for: {{request}}"


def _workflow(target: str = "reasoning.analytical") -> dict[str, Any]:
    return compile_workflow(
        "Flow",
        "analyse the text",
        [{"id": "think", "run": target, "reads": "input"}],
        _TARGETS,
    )


def _agent(base: str = "plan_execute", template: str = _TEMPLATE) -> dict[str, Any]:
    return compile_agent("Helper", "plans an answer", base, template, {})


def _registry(lib: Path, *directories: Path):
    """The registry ``__main__`` composes for ``--library lib`` (and ``--executables``)."""
    return load_directory_registry(
        list(directories),
        default_registry().list(),
        prog="t",
        lazy=[executables_path(lib)],
    )


def _serve(lib: Path, *, api_key: str | None = None, registry: Any = True):
    mgr = _manager()
    mgr.attach_library(lib)
    if registry is True:
        registry = _registry(lib)
    if registry is not None:
        mgr.attach_executables(registry)
    configure(manager=mgr, api_key=api_key)
    return TestClient(app)


@pytest.fixture
def lib(tmp_path):
    return tmp_path / "lib"


@pytest.fixture
def client(lib):
    return _serve(lib)


def _save(client, name, document, kind, **extra):
    return client.post(
        "/api/library",
        json={"name": name, "kind": kind, "document": document, **extra},
    )


def _stored(lib: Path, name: str) -> dict[str, Any]:
    return json.loads((lib / "executables" / f"{name}.json").read_text("utf-8"))


class _Recorder:
    """The agent ``create_agent`` builds: runs at once and keeps the task it was given."""

    runs: ClassVar[list[str]] = []

    def __init__(self, **kwargs):
        self.kwargs = kwargs

    def run(self, task):
        type(self).runs.append(task)
        return RunResult(status=Status.OK, answer="done")


@pytest.fixture
def recorder(monkeypatch):
    _Recorder.runs = []
    built: list[tuple[str, dict[str, Any]]] = []

    def make(pattern, **kwargs):
        built.append((pattern, kwargs))
        return _Recorder(**kwargs)

    monkeypatch.setattr(agent_mod, "create_agent", make)
    monkeypatch.setenv("LLM_MODEL", "stub/double")
    return built


_STUB = {"name": "lookup", "description": "d"}


def _launch(client, agent_type, task="the user text", **extra):
    return client.post(
        "/api/agent/launch", json={"agent_type": agent_type, "task": task, **extra}
    )


def _wait(client, instance_id):
    mgr = get_manager()
    mgr.get_instance(instance_id).thread.join(10)


class TestRegistryComposition:
    """``__main__`` builds one registry; the first save reloads it."""

    _run = staticmethod(run_main_cli)

    def test_the_directory_may_be_missing_and_the_first_save_makes_it_visible(
        self, lib, monkeypatch
    ):
        self._run(monkeypatch, "--library", str(lib))
        assert not lib.exists()
        assert "helper" not in {r["id"] for r in get_manager().agent_types()}
        client = TestClient(app)
        assert _save(client, "helper", _agent(), "agent").status_code == 200
        rows = {
            r["id"]: r for r in client.get("/api/agent/types").json()["agent_types"]
        }
        assert rows["helper"]["library"] and rows["helper"]["launchable"]

    def test_a_symlinked_executables_directory_is_one_line_and_exit_1(
        self, lib, tmp_path, monkeypatch, capsys
    ):
        outside = tmp_path / "outside"
        outside.mkdir()
        lib.mkdir()
        symlink_or_skip(lib / "executables", outside, target_is_directory=True)
        assert self._run(monkeypatch, "--library", str(lib)) == 1
        err = capsys.readouterr().err
        assert len(err.strip().splitlines()) == 1 and "link" in err


class TestListAndSave:
    def test_the_save_is_origin_model_a_target_off_the_list_is_refused(
        self, client, lib
    ):
        resp = _save(client, "bad", _workflow("hallucinated.thing"), "workflow")
        assert resp.status_code == 400
        assert "hallucinated.thing" in _detail(resp)
        assert not (lib / "executables" / "bad.json").exists()

    def test_an_agent_base_off_the_list_is_refused(self, client):
        resp = _save(client, "bad", _agent("react"), "agent")
        assert resp.status_code == 400

    def test_a_lifecycle_other_than_draft_is_refused(self, client):
        doc = _workflow()
        doc["lifecycle"] = "trusted"
        assert _save(client, "x", doc, "workflow").status_code == 400

    def test_a_symlinked_executables_directory_is_refused(self, client, lib, tmp_path):
        outside = tmp_path / "outside"
        outside.mkdir()
        lib.mkdir()
        symlink_or_skip(lib / "executables", outside, target_is_directory=True)
        assert _save(client, "x", _workflow(), "workflow").status_code == 400
        assert not list(outside.iterdir())

    def test_host_inputs_are_for_an_fsm_and_a_workflow_or_agent_refuses_them(
        self, client, lib
    ):
        for kind, doc in (("workflow", _workflow()), ("agent", _agent())):
            resp = client.post(
                "/api/library",
                json={"name": "x", "kind": kind, "document": doc, "inputs": ["a"]},
            )
            assert resp.status_code == 422 and "host keys of an FSM" in resp.text
            assert not (lib / "executables" / "x.json").exists()
        ok = client.post(
            "/api/library", json={"name": "b", "fsm_json": _good(), "inputs": []}
        )
        assert ok.status_code == 200


class TestValidate:
    def _check(self, client, **body):
        return client.post("/api/fsm/validate", json=body)

    def test_host_inputs_are_refused_for_a_workflow_or_agent_check(self, client):
        for kind, doc in (("workflow", _workflow()), ("agent", _agent())):
            resp = self._check(client, kind=kind, document=doc, inputs=["a"])
            assert resp.status_code == 400 and "host keys of an FSM" in _detail(resp)
        resp = self._check(client, kind="fsm", fsm_json=_good(), inputs=["a"])
        assert resp.status_code == 200

    def test_a_target_off_the_list_is_invalid_and_the_line_names_it(self, client):
        resp = self._check(
            client, kind="workflow", document=_workflow("hallucinated.thing")
        )
        assert resp.status_code == 200 and resp.json()["is_valid"] is False
        assert "hallucinated.thing" in " ".join(resp.json()["errors"])

    def test_a_saved_file_edited_by_hand_into_a_broken_one_is_invalid(
        self, client, lib
    ):
        _save(client, "flow", _workflow(), "workflow")
        doc = _stored(lib, "flow")
        doc["body"]["fsm"]["states"]["think"]["transitions"][0]["target_state"] = (
            "nowhere"
        )
        (lib / "executables" / "flow.json").write_text(json.dumps(doc), "utf-8")
        resp = self._check(client, kind="workflow", library_name="flow")
        assert resp.status_code == 200
        assert resp.json()["is_valid"] is False
        assert "nowhere" in " ".join(resp.json()["errors"])

    def test_a_name_that_is_a_path_is_400_and_a_missing_one_is_404(self, client):
        assert (
            self._check(client, kind="workflow", library_name="../x").status_code == 400
        )
        assert (
            self._check(client, kind="workflow", library_name="nope").status_code == 404
        )

    def test_an_fsm_with_a_workflow_kind_is_refused(self, client):
        resp = self._check(client, kind="workflow", fsm_json=_good())
        assert resp.status_code == 400


class TestLibraryAgents:
    def test_the_task_is_rendered_into_the_template_as_data(self, client, recorder):
        _save(client, "helper", _agent(), "agent")
        resp = _launch(client, "helper", "what is {{request}} and {{other}}?")
        assert resp.status_code == 200
        instance_id = resp.json()["instance_id"]
        _wait(client, instance_id)
        (task,) = _Recorder.runs
        assert task.startswith(_TEMPLATE.split("{{request}}")[0])
        assert "what is {{request}} and {{other}}?" in task  # never scanned again
        status = client.get(f"/api/agent/{instance_id}/status").json()
        assert status["task"] == "what is {{request}} and {{other}}?"

    def test_a_library_agent_gets_no_tools_whatever_the_form_sends(
        self, client, recorder
    ):
        _save(client, "helper", _agent(), "agent")
        resp = _launch(client, "helper", tools=[_STUB])
        _wait(client, resp.json()["instance_id"])
        ((pattern, kwargs),) = recorder
        assert pattern == "helper" and "tools" not in kwargs

    def test_a_library_file_over_a_tool_using_base_is_listed_and_not_launchable(
        self, lib, recorder
    ):
        (lib / "executables").mkdir(parents=True)
        document = {**load_document("react"), "id": "tooly"}
        (lib / "executables" / "tooly.json").write_text(json.dumps(document), "utf-8")
        client = _serve(lib)
        rows = {
            r["id"]: r for r in client.get("/api/agent/types").json()["agent_types"]
        }
        assert rows["tooly"]["library"] and not rows["tooly"]["launchable"]
        resp = _launch(client, "tooly", tools=[_STUB])
        assert resp.status_code == 400 and "Unknown agent type" in _detail(resp)
        assert recorder == [] and get_manager().list_instances(None) == []
