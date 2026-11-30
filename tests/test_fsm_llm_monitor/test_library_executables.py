"""Plan 276ef57a iteration 2, step 16.1 (D-058): the monitor serves the library's executables.

``fsm-llm-monitor --library DIR`` also serves ``DIR/executables`` (the workflows and agent presets
that ``fsm-llm-meta --library`` and ``fsm-llm-run --library`` use): ONE registry (built-ins, then
``--executables DIR``, then the library directory, which the first save may still have to create),
library rows in ``GET /api/library`` and ``GET /api/agent/types``, a save and a check that run the
model-origin rules against the SERVER's allow-list, a launch by id that renders the document's
``contract.input_templates`` and never gives a library agent a stub tool.

Step 16.2 (D-035, D-059) adds the launch of a library workflow by name (the last classes).

Interface contract of the doubles: ``_Recorder`` stands in for the agent ``create_agent`` builds (it
keeps the task it was run with); the library registry is built as ``__main__`` builds it. No model,
no network.
"""

from __future__ import annotations

import asyncio
import json
import sys
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar
from unittest import mock

import pytest
from fastapi.testclient import TestClient

import fsm_llm.agents.meta_builder as meta_builder
from fsm_llm.agents import pattern_files as pf
from fsm_llm.agents.meta_builders.executables import (
    compile_agent,
    compile_workflow,
    default_registry,
)
from fsm_llm.core.executable_library import executables_path
from fsm_llm.engine.executables.directory import load_directory_registry
from fsm_llm.monitor import __main__ as monitor_main
from fsm_llm.monitor.definitions import SaveLibraryRequest, ValidateFSMRequest
from fsm_llm.monitor.instance_manager import agent as agent_mod
from fsm_llm.monitor.server import app, configure, get_manager
from tests.conftest import symlink_or_skip
from tests.test_fsm_llm_monitor.support import _manager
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
        return mock.Mock(success=True, answer="done", trace=None, final_context={})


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


def _launch(client, agent_type, task="the user text"):
    return client.post(
        "/api/agent/launch", json={"agent_type": agent_type, "task": task}
    )


def _wait(client, instance_id):
    mgr = get_manager()
    mgr.get_instance(instance_id).thread.join(10)


class TestRegistryComposition:
    """``__main__`` builds one registry; the first save reloads it."""

    def _run(self, monkeypatch, *args):
        import uvicorn

        monkeypatch.setattr(sys, "argv", ["fsm-llm-monitor", "--no-browser", *args])
        monkeypatch.setattr(
            uvicorn.Server, "run", mock.Mock(side_effect=KeyboardInterrupt)
        )
        with pytest.raises(SystemExit) as stop:
            monitor_main.main_cli()
        return stop.value.code

    def test_a_library_file_saved_before_the_start_is_a_library_agent(
        self, lib, monkeypatch
    ):
        (lib / "executables").mkdir(parents=True)
        (lib / "executables" / "helper.json").write_text(
            json.dumps({**_agent(), "id": "helper"}), encoding="utf-8"
        )
        self._run(monkeypatch, "--library", str(lib))
        rows = {r["id"]: r for r in get_manager().agent_types()}
        assert rows["helper"]["library"] is True and rows["helper"]["launchable"]
        assert rows["react"]["library"] is False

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

    def test_the_executables_directory_and_the_library_are_both_served(
        self, lib, tmp_path, monkeypatch
    ):
        other = tmp_path / "own"
        other.mkdir()
        doc = pf.load_document("react")
        doc["id"] = "own_react"
        (other / "own_react.json").write_text(json.dumps(doc), encoding="utf-8")
        (lib / "executables").mkdir(parents=True)
        (lib / "executables" / "helper.json").write_text(
            json.dumps({**_agent(), "id": "helper"}), encoding="utf-8"
        )
        self._run(monkeypatch, "--library", str(lib), "--executables", str(other))
        rows = {r["id"]: r for r in get_manager().agent_types()}
        assert rows["own_react"]["library"] is False and rows["own_react"]["launchable"]
        assert rows["helper"]["library"] is True

    def test_a_file_named_like_a_strategy_is_treated_the_same_with_and_without_library(
        self, lib, tmp_path, monkeypatch, capsys
    ):
        """One list of the built-ins (D-058): the reserved ids do not depend on ``--library``."""
        other = tmp_path / "own"
        other.mkdir()
        doc = pf.load_document("react")
        doc["id"] = "reasoning.analytical"
        (other / "clash.json").write_text(json.dumps(doc), encoding="utf-8")
        seen = []
        for extra in ([], ["--library", str(lib)]):
            self._run(monkeypatch, "--executables", str(other), *extra)
            warnings = [
                line
                for line in capsys.readouterr().err.splitlines()
                if "reasoning.analytical" in line
            ]
            assert len(warnings) == 1 and "already served" in warnings[0]
            served = get_manager().executables.get("reasoning.analytical")
            seen.append(type(served).__name__)
        assert seen[0] == seen[1]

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

    def test_a_fresh_process_loads_a_library_workflow_as_a_workflow(self, lib):
        """The workflow kind is registered by the ``workflows.executable`` import of the
        composition itself: nothing else in a fresh process has imported it before the load."""
        import subprocess

        (lib / "executables").mkdir(parents=True)
        (lib / "executables" / "flow.json").write_text(
            json.dumps({**_workflow(), "id": "flow"}), encoding="utf-8"
        )
        script = (
            "import sys, json\n"
            "from unittest import mock\n"
            "import uvicorn\n"
            f"sys.argv = ['fsm-llm-monitor', '--no-browser', '--library', {str(lib)!r}]\n"
            "from fsm_llm.monitor.__main__ import main_cli\n"
            "with mock.patch.object(uvicorn.Server, 'run', side_effect=KeyboardInterrupt):\n"
            "    try:\n"
            "        main_cli()\n"
            "    except SystemExit:\n"
            "        pass\n"
            "from fsm_llm.monitor.server import get_manager\n"
            "print(json.dumps([e.id for e in get_manager().executables.list(kind='workflow')]))\n"
        )
        done = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        assert json.loads(done.stdout.strip().splitlines()[-1]) == ["flow"], done.stderr

    def test_without_the_flag_the_registry_is_the_old_one(self, monkeypatch):
        self._run(monkeypatch)
        assert get_manager().executables is None


class TestListAndSave:
    def test_the_list_has_executable_rows_with_kind_and_validity(self, client, lib):
        assert _save(client, "flow", _workflow(), "workflow").status_code == 200
        assert _save(client, "helper", _agent(), "agent").status_code == 200
        (lib / "executables" / "broken.json").write_text("{not json", encoding="utf-8")
        body = client.get("/api/library").json()
        assert body["fsms"] == []
        rows = {r["name"]: r for r in body["executables"]}
        assert (rows["flow"]["kind"], rows["flow"]["valid"]) == ("workflow", True)
        assert (rows["helper"]["kind"], rows["helper"]["valid"]) == ("pattern", True)
        assert rows["broken"]["valid"] is False

    def test_a_save_answers_name_relative_path_and_the_id_is_the_name(
        self, client, lib
    ):
        resp = _save(client, "My Flow", _workflow(), "workflow")
        assert resp.status_code == 200
        assert resp.json()["name"] == "my-flow"
        assert resp.json()["path"] == "executables/my-flow.json"
        assert _stored(lib, "my-flow")["id"] == "my-flow"

    def test_the_id_in_the_document_is_ignored(self, client, lib):
        resp = _save(client, "mine", {**_workflow(), "id": "react"}, "workflow")
        assert resp.status_code == 200 and _stored(lib, "mine")["id"] == "mine"

    def test_the_save_reloads_the_registry_so_the_agent_is_listed_at_once(self, client):
        before = client.get("/api/agent/types").json()["agent_types"]
        assert "helper" not in {r["id"] for r in before}
        assert _save(client, "helper", _agent(), "agent").status_code == 200
        after = client.get("/api/agent/types").json()["agent_types"]
        assert "helper" in {r["id"] for r in after}

    def test_an_overwrite_replaces_and_a_second_save_is_a_409(self, client, lib):
        assert _save(client, "helper", _agent(), "agent").status_code == 200
        again = _save(
            client, "helper", _agent("plan_execute", "Other: {{request}}"), "agent"
        )
        assert again.status_code == 409
        over = _save(
            client,
            "helper",
            _agent("plan_execute", "Other: {{request}}"),
            "agent",
            overwrite=True,
        )
        assert over.status_code == 200
        assert "Other:" in _stored(lib, "helper")["contract"]["input_templates"]["task"]

    def test_the_save_is_origin_model_a_target_off_the_list_is_refused(
        self, client, lib
    ):
        resp = _save(client, "bad", _workflow("hallucinated.thing"), "workflow")
        assert resp.status_code == 400
        assert "hallucinated.thing" in _detail(resp)
        assert not (lib / "executables" / "bad.json").exists()

    def test_the_allow_list_is_the_servers_a_request_field_cannot_widen_it(
        self, client, lib
    ):
        resp = _save(
            client,
            "bad",
            _workflow("hallucinated.thing"),
            "workflow",
            allow={"executables": ["hallucinated.thing"]},
            bases={"hallucinated.thing": None},
        )
        assert (
            resp.status_code == 422
        )  # a closed route: the stray field is refused (D-079)
        assert not (lib / "executables").exists()

    def test_an_agent_base_off_the_list_is_refused(self, client):
        resp = _save(client, "bad", _agent("react"), "agent")
        assert resp.status_code == 400

    @pytest.mark.parametrize("name", ["../x", "a/b", "..", "x.json", ""])
    def test_a_name_that_is_a_path_is_refused_and_writes_nothing(
        self, client, lib, tmp_path, name
    ):
        resp = _save(client, name, _workflow(), "workflow")
        assert resp.status_code == 400
        assert not (tmp_path / "x.json").exists()
        assert not (lib / "executables").exists()

    @pytest.mark.parametrize("name", ["react", "React", "DEBATE", "plan_execute"])
    def test_a_built_in_id_is_reserved_in_any_case(self, client, lib, name):
        resp = _save(client, name, _workflow(), "workflow")
        assert resp.status_code == 400
        assert "built-in" in _detail(resp)

    def test_an_id_of_the_executables_directory_is_reserved_too(self, lib, tmp_path):
        other = tmp_path / "own"
        other.mkdir()
        doc = pf.load_document("react")
        doc["id"] = "own_react"
        (other / "own_react.json").write_text(json.dumps(doc), encoding="utf-8")
        client = _serve(lib, registry=_registry(lib, other))
        resp = _save(client, "own_react", _workflow(), "workflow")
        assert resp.status_code == 400

    def test_a_document_of_another_envelope_kind_than_the_request_is_a_400(
        self, client, lib
    ):
        for kind, doc in (("workflow", _agent()), ("agent", _workflow())):
            resp = _save(client, "x", doc, kind)
            assert resp.status_code == 400 and "has kind" in _detail(resp)
        assert not (lib / "executables").exists()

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

    def test_no_library_is_404_for_a_save_of_each_kind(self, tmp_path):
        client = _serve(tmp_path / "x", registry=None)
        mgr = _manager()
        configure(manager=mgr)
        for kind, doc in (("workflow", _workflow()), ("agent", _agent())):
            resp = _save(client, "x", doc, kind)
            assert resp.status_code == 404 and _detail(resp) == "library not configured"

    def test_the_request_takes_the_document_of_its_kind_only(self, client):
        post = client.post
        assert (
            post("/api/library", json={"name": "x", "kind": "workflow"}).status_code
            == 422
        )
        assert (
            post(
                "/api/library",
                json={"name": "x", "kind": "workflow", "fsm_json": _good()},
            ).status_code
            == 422
        )
        assert (
            post(
                "/api/library",
                json={"name": "x", "kind": "fsm", "document": _workflow()},
            ).status_code
            == 422
        )
        assert (
            post(
                "/api/library",
                json={"name": "x", "kind": "robot", "document": _workflow()},
            ).status_code
            == 422
        )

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

    def test_the_fsm_save_is_unchanged(self, client, lib):
        resp = client.post("/api/library", json={"name": "bot", "fsm_json": _good()})
        assert resp.status_code == 200 and resp.json()["path"] == "fsms/bot.json"


class TestValidate:
    def _check(self, client, **body):
        return client.post("/api/fsm/validate", json=body)

    def test_host_inputs_are_refused_for_a_workflow_or_agent_check(self, client):
        for kind, doc in (("workflow", _workflow()), ("agent", _agent())):
            resp = self._check(client, kind=kind, document=doc, inputs=["a"])
            assert resp.status_code == 400 and "host keys of an FSM" in _detail(resp)
        resp = self._check(client, kind="fsm", fsm_json=_good(), inputs=["a"])
        assert resp.status_code == 200

    def test_a_good_document_is_valid_with_the_servers_rules(self, client):
        for kind, doc in (("workflow", _workflow()), ("agent", _agent())):
            resp = self._check(client, kind=kind, document=doc)
            assert resp.status_code == 200
            assert resp.json()["is_valid"] is True and resp.json()["errors"] == []

    def test_a_target_off_the_list_is_invalid_and_the_line_names_it(self, client):
        resp = self._check(
            client, kind="workflow", document=_workflow("hallucinated.thing")
        )
        assert resp.status_code == 200 and resp.json()["is_valid"] is False
        assert "hallucinated.thing" in " ".join(resp.json()["errors"])

    def test_a_saved_executable_is_checked_by_name(self, client):
        _save(client, "flow", _workflow(), "workflow")
        resp = self._check(client, kind="workflow", library_name="flow")
        assert resp.status_code == 200 and resp.json()["is_valid"] is True

    def test_a_saved_file_edited_by_hand_into_a_broken_one_is_invalid(
        self, client, lib
    ):
        _save(client, "flow", _workflow(), "workflow")
        doc = _stored(lib, "flow")
        doc["body"]["steps"]["think"]["target"] = "nobody.home"
        (lib / "executables" / "flow.json").write_text(json.dumps(doc), "utf-8")
        resp = self._check(client, kind="workflow", library_name="flow")
        assert resp.status_code == 200
        assert resp.json()["is_valid"] is False
        assert "nobody.home" in " ".join(resp.json()["errors"])

    def test_a_saved_name_is_checked_as_the_registry_loads_it_not_as_a_save_would(
        self, client, lib
    ):
        """A hand-placed file is operator input: a lifecycle a save refuses is fine there, and the
        same text sent as a ``document`` is refused (origin ``model``)."""
        doc = {**_workflow(), "id": "trusted-flow", "lifecycle": "trusted"}
        (lib / "executables").mkdir(parents=True)
        (lib / "executables" / "trusted-flow.json").write_text(
            json.dumps(doc), encoding="utf-8"
        )
        by_name = self._check(client, kind="workflow", library_name="trusted-flow")
        as_document = self._check(client, kind="workflow", document=doc)
        assert by_name.json()["is_valid"] is True
        assert as_document.json()["is_valid"] is False

    def test_a_name_that_is_a_path_is_400_and_a_missing_one_is_404(self, client):
        assert (
            self._check(client, kind="workflow", library_name="../x").status_code == 400
        )
        assert (
            self._check(client, kind="workflow", library_name="nope").status_code == 404
        )

    def test_exactly_one_source_of_the_three(self, client):
        for body in (
            {},
            {"kind": "workflow", "document": _workflow(), "library_name": "x"},
            {"kind": "workflow", "document": _workflow(), "fsm_json": _good()},
            {"fsm_json": _good(), "library_name": "x"},
        ):
            resp = self._check(client, **body)
            assert resp.status_code == 400 and "exactly one" in _detail(resp)

    def test_a_document_needs_its_kind(self, client):
        resp = self._check(client, document=_workflow())
        assert resp.status_code == 400 and "give its kind" in _detail(resp)

    def test_an_fsm_with_a_workflow_kind_is_refused(self, client):
        resp = self._check(client, kind="workflow", fsm_json=_good())
        assert resp.status_code == 400

    def test_a_document_needs_no_library(self, tmp_path):
        client = _serve(tmp_path / "none", registry=None)
        mgr = _manager()
        configure(manager=mgr)
        resp = self._check(client, kind="workflow", document=_workflow())
        assert resp.status_code == 200 and resp.json()["is_valid"] is True

    def test_a_saved_name_without_a_library_is_404(self):
        mgr = _manager()
        configure(manager=mgr)
        resp = self._check(TestClient(app), kind="workflow", library_name="x")
        assert resp.status_code == 404 and _detail(resp) == "library not configured"

    def test_the_fsm_check_is_unchanged(self, client):
        resp = self._check(client, fsm_json=_good())
        assert resp.status_code == 200 and resp.json()["is_valid"] is True


class TestTheGate:
    """Every executable branch of a gated route needs the API key."""

    def _calls(self, client, headers=None):
        return [
            client.get("/api/library", headers=headers),
            client.post(
                "/api/library",
                json={"name": "x", "kind": "workflow", "document": _workflow()},
                headers=headers,
            ),
            client.post(
                "/api/fsm/validate",
                json={"kind": "agent", "document": _agent()},
                headers=headers,
            ),
        ]

    def test_without_the_key_every_route_is_401(self, lib):
        client = _serve(lib, api_key="k")
        assert [r.status_code for r in self._calls(client)] == [401, 401, 401]
        assert not (lib / "executables").exists()

    def test_with_the_key_they_answer(self, lib):
        client = _serve(lib, api_key="k")
        assert [r.status_code for r in self._calls(client, {"X-API-Key": "k"})] == [
            200,
            200,
            200,
        ]


class TestLibraryAgents:
    def _put(self, lib, name, document):
        (lib / "executables").mkdir(parents=True, exist_ok=True)
        (lib / "executables" / f"{name}.json").write_text(
            json.dumps({**document, "id": name}), encoding="utf-8"
        )

    def test_the_task_is_rendered_into_the_template_as_data(self, lib, recorder):
        client = _serve(lib)
        _save(client, "helper", _agent(), "agent")
        resp = _launch(client, "helper", "what is {{request}} and {{other}}?")
        assert resp.status_code == 200
        _wait(client, resp.json()["instance_id"])
        (task,) = _Recorder.runs
        head = _TEMPLATE.split("{{request}}")[0]
        assert task.startswith(head)
        assert "what is {{request}} and {{other}}?" in task  # data: never rescanned
        assert (
            "Reply with the finished result" in task
        )  # the closing sentence of the compiler

    def test_the_status_keeps_what_the_user_typed(self, lib, recorder):
        client = _serve(lib)
        _save(client, "helper", _agent(), "agent")
        instance = _launch(client, "helper", "typed text").json()["instance_id"]
        _wait(client, instance)
        status = client.get(f"/api/agent/{instance}/status").json()
        assert status["task"] == "typed text"

    def test_a_template_of_several_placeholders_is_not_rendered(self, lib, recorder):
        client = _serve(lib)
        resp = client.post(
            "/api/agent/launch",
            json={
                "agent_type": "summarize",
                "task": "raw text",
                "tools": [{"name": "lookup", "description": "d"}],
            },
        )
        assert resp.status_code == 200
        _wait(client, resp.json()["instance_id"])
        assert _Recorder.runs == ["raw text"]

    def test_a_built_in_with_no_template_runs_the_text_as_given(self, lib, recorder):
        client = _serve(lib)
        instance = _launch(client, "plan_execute", "raw text").json()["instance_id"]
        _wait(client, instance)
        assert _Recorder.runs == ["raw text"]

    def test_a_library_agent_over_a_tool_using_base_is_listed_and_not_launchable(
        self, lib, recorder
    ):
        doc = pf.load_document("react")
        self._put(lib, "tooly", doc)
        client = _serve(lib)
        rows = {
            r["id"]: r for r in client.get("/api/agent/types").json()["agent_types"]
        }
        assert rows["tooly"]["library"] is True
        assert rows["tooly"]["launchable"] is False
        assert rows["tooly"]["needs_tools"] is True
        assert rows["tooly"]["takes_tools"] is False
        resp = client.post(
            "/api/agent/launch",
            json={
                "agent_type": "tooly",
                "task": "t",
                "tools": [{"name": "lookup", "description": "d"}],
            },
        )
        assert resp.status_code == 400 and "Unknown agent type" in _detail(resp)
        assert recorder == []
        assert get_manager().list_instances(None) == []

    def test_the_same_file_in_the_executables_directory_keeps_its_stubs(
        self, lib, tmp_path, recorder
    ):
        other = tmp_path / "own"
        other.mkdir()
        doc = pf.load_document("react")
        doc["id"] = "own_react"
        (other / "own_react.json").write_text(json.dumps(doc), encoding="utf-8")
        client = _serve(lib, registry=_registry(lib, other))
        rows = {
            r["id"]: r for r in client.get("/api/agent/types").json()["agent_types"]
        }
        assert rows["own_react"]["launchable"] is True
        resp = client.post(
            "/api/agent/launch",
            json={
                "agent_type": "own_react",
                "task": "t",
                "tools": [{"name": "lookup", "description": "d"}],
            },
        )
        assert resp.status_code == 200
        _wait(client, resp.json()["instance_id"])
        assert recorder[0][1].get("tools") is not None

    def test_a_library_agent_gets_no_tools_argument_whatever_the_form_sends(
        self, lib, recorder
    ):
        client = _serve(lib)
        _save(client, "helper", _agent(), "agent")
        row = {
            r["id"]: r for r in client.get("/api/agent/types").json()["agent_types"]
        }["helper"]
        assert row["takes_tools"] is False and row["needs_tools"] is False
        resp = client.post(
            "/api/agent/launch",
            json={
                "agent_type": "helper",
                "task": "t",
                "tools": [{"name": "lookup", "description": "d"}],
            },
        )
        _wait(client, resp.json()["instance_id"])
        pattern, kwargs = recorder[0]
        assert pattern == "helper" and "tools" not in kwargs

    def test_a_library_row_is_decided_by_the_file_not_by_the_id(self, lib, recorder):
        self._put(lib, "react2", pf.load_document("react"))
        client = _serve(lib)
        rows = {
            r["id"]: r for r in client.get("/api/agent/types").json()["agent_types"]
        }
        assert rows["react2"]["launchable"] is False

    def test_a_library_document_cannot_replace_a_built_in_in_the_rows(self, lib):
        self._put(lib, "react", _agent())
        client = _serve(lib)
        rows = {
            r["id"]: r for r in client.get("/api/agent/types").json()["agent_types"]
        }
        assert rows["react"]["library"] is False and rows["react"]["launchable"]


class TestAttachLibraryAfterTheRowsWereRead:
    def test_the_rows_are_rebuilt_so_the_library_flag_follows_the_directory(self, lib):
        (lib / "executables").mkdir(parents=True)
        (lib / "executables" / "helper.json").write_text(
            json.dumps({**_agent(), "id": "helper"}), encoding="utf-8"
        )
        mgr = _manager()
        mgr.attach_executables(_registry(lib))
        assert {r["id"]: r["library"] for r in mgr.agent_types()}["helper"] is False
        mgr.attach_library(lib)
        assert {r["id"]: r["library"] for r in mgr.agent_types()}["helper"] is True


class TestTheBuilderGetsTheServersRegistry:
    class _Capture:
        configs: ClassVar[list[dict[str, Any]]] = []

        def __init__(self, config=None, **kwargs):
            type(self).configs.append(kwargs)

        def start(self, message):
            return "hello"

        def is_complete(self):
            return False

        def get_internal_state(self):
            return {}

    def _start(self, client):
        """Start a session and drop it again: the session table is module state shared with other files."""
        resp = client.post("/api/builder/start", json={"model": "x/y"})
        client.delete(f"/api/builder/{resp.json()['session_id']}")
        return resp

    def test_with_a_library_the_attached_registry_is_passed(self, lib, monkeypatch):
        self._Capture.configs = []
        monkeypatch.setattr(meta_builder, "MetaBuilderAgent", self._Capture)
        client = _serve(lib)
        assert self._start(client).status_code == 200
        assert self._Capture.configs == [{"registry": get_manager().executables}]

    def test_without_a_library_nothing_is_passed(self, tmp_path, monkeypatch):
        self._Capture.configs = []
        monkeypatch.setattr(meta_builder, "MetaBuilderAgent", self._Capture)
        mgr = _manager()
        mgr.attach_executables(_registry(tmp_path / "lib"))
        configure(manager=mgr)
        assert self._start(TestClient(app)).status_code == 200
        assert self._Capture.configs == [{}]

    def test_with_a_library_and_no_attached_registry_nothing_is_passed(
        self, lib, monkeypatch
    ):
        self._Capture.configs = []
        monkeypatch.setattr(meta_builder, "MetaBuilderAgent", self._Capture)
        client = _serve(lib, registry=None)
        assert self._start(client).status_code == 200
        assert self._Capture.configs == [{}]


class TestTheRequestModels:
    def test_the_save_request_takes_the_document_of_its_kind(self):
        assert SaveLibraryRequest(name="x", fsm_json={}).kind == "fsm"
        assert SaveLibraryRequest(name="x", kind="agent", document={}).kind == "agent"
        for bad in (
            {"name": "x"},
            {"name": "x", "kind": "agent", "fsm_json": {}},
            {"name": "x", "kind": "fsm", "document": {}},
        ):
            with pytest.raises(ValueError):
                SaveLibraryRequest(**bad)

    def test_the_validate_request_defaults_to_an_fsm(self):
        assert ValidateFSMRequest(fsm_json={}).kind == "fsm"


# ---- 16.2: a library workflow launches on the stepped engine (D-035, D-059) ----------------------


class _Gate:
    """A step waits on it until the test opens it (no sleep decides an outcome)."""

    def __init__(self) -> None:
        self.opened = threading.Event()

    async def wait(self) -> None:
        while not self.opened.is_set():
            await asyncio.sleep(0.01)


def _step_code(gate: _Gate | None = None):
    from tests.test_fsm_llm_workflows.test_executable_step import _Code

    class _Seen(_Code):
        """A code-backed step that keeps the interface of the run context it was given."""

        llms: ClassVar[list[Any]] = []

        async def execute(self, inputs, objects, context, identity):
            self.llms.append(context.llm_interface)
            return await super().execute(inputs, objects, context, identity)

    return _Seen("code", barrier=gate, outputs={}, answer="the answer")


def _flow_doc(name: str, target: str = "code") -> dict[str, Any]:
    doc = compile_workflow(
        name,
        "one step",
        [{"id": "think", "run": target, "reads": "input"}],
        {target: "topic"},
    )
    return {**doc, "id": name}


def _put(lib: Path, name: str, doc: dict[str, Any]) -> None:
    (lib / "executables").mkdir(parents=True, exist_ok=True)
    (lib / "executables" / f"{name}.json").write_text(json.dumps(doc), "utf-8")


class _Engines:
    """Replaces ``WorkflowEngine`` of the workflow module: records how it was built and started."""

    built: ClassVar[list[dict[str, Any]]] = []
    starts: ClassVar[list[dict[str, Any]]] = []

    def __new__(cls, *args, **kwargs):
        from fsm_llm.workflows import WorkflowEngine

        class _Spy(WorkflowEngine):
            async def start(self, *a, **kw):
                _Engines.starts.append(kw)
                return await super().start(*a, **kw)

        cls.built.append(kwargs)
        return _Spy(*args, **kwargs)


@pytest.fixture
def served(lib, monkeypatch):
    """A library with the code-backed step registered, a model double, and a client that keeps its loop."""
    from fsm_llm.monitor.instance_manager import workflow as workflow_mod
    from fsm_llm.testing import MockLLM2Interface

    _Engines.built, _Engines.starts = [], []
    models: list[str] = []
    double = MockLLM2Interface()

    def interface(model=None, **kwargs):
        models.append(model)
        return double

    monkeypatch.setattr(workflow_mod, "LiteLLMInterface", interface)
    monkeypatch.setattr(workflow_mod, "WorkflowEngine", _Engines)
    monkeypatch.setenv("LLM_MODEL", "stub/double")
    code = _step_code()
    code.llms.clear()
    registry = _registry(lib)
    registry.register(code)
    mgr = _manager()
    mgr.attach_library(lib)
    mgr.attach_executables(registry)
    configure(manager=mgr)

    def put(name: str, doc: dict[str, Any]) -> None:
        _put(lib, name, doc)
        mgr.reload_executables()  # what a save does

    with TestClient(app) as client:
        yield SimpleNamespace(
            put=put,
            client=client,
            mgr=mgr,
            lib=lib,
            code=code,
            models=models,
            double=double,
            registry=registry,
        )


def _status(client, launched) -> dict[str, Any]:
    return client.get(
        f"/api/workflow/{launched['instance_id']}/status",
        params={"workflow_instance_id": launched["workflow_instance_id"]},
    ).json()


def _until(client, launched, wanted="completed", rounds=500) -> dict[str, Any]:
    import time

    for _ in range(rounds):
        status = _status(client, launched)
        if status["status"] == wanted:
            return status
        time.sleep(0.02)
    raise AssertionError(f"never {wanted}: {status}")


def _launch_workflow(client, **body):
    return client.post("/api/workflow/launch", json=body)


class TestALibraryWorkflowLaunches:
    def test_it_launches_by_name_runs_its_step_and_completes(self, served):
        served.put("flow", _flow_doc("flow"))
        resp = _launch_workflow(
            served.client, library_name="flow", initial_context={"text": "hello"}
        )
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body["instance_type"] == "workflow" and body["source"] == "library:flow"
        status = _until(served.client, body)
        assert served.code.runs[0]["inputs"] == {"topic": "hello"}
        assert status["context"]["executable_think_answer"] == "the answer"

    def test_the_run_gets_the_resolved_model_the_server_registry_and_a_budget(
        self, served
    ):
        from fsm_llm.constants import DEFAULT_RUN_MAX_SECONDS

        served.put("flow", _flow_doc("flow"))
        resp = _launch_workflow(
            served.client,
            library_name="flow",
            model="other/model",
            initial_context={"text": "x"},
        )
        assert resp.status_code == 200
        _until(served.client, resp.json())
        assert served.models == ["other/model"]
        (kwargs,) = _Engines.built
        context = kwargs["context"]
        assert context.llm_interface is served.double
        assert context.registry is served.registry
        assert context.max_seconds == DEFAULT_RUN_MAX_SECONDS == 900.0  # D-043
        assert served.code.llms == [served.double]  # the step's child saw it

    def test_the_source_names_the_file_not_the_typed_name(self, served):
        served.put("my-flow", _flow_doc("my-flow"))
        resp = _launch_workflow(
            served.client, library_name="My Flow", initial_context={"text": "x"}
        )
        assert resp.status_code == 200
        assert resp.json()["source"] == "library:my-flow"
        _until(served.client, resp.json())

    def test_the_model_falls_back_to_the_environment(self, served):
        served.put("flow", _flow_doc("flow"))
        resp = _launch_workflow(
            served.client, library_name="flow", initial_context={"text": "x"}
        )
        _until(served.client, resp.json())
        assert served.models == ["stub/double"]

    def test_no_model_anywhere_is_a_400_and_registers_nothing(
        self, served, monkeypatch
    ):
        monkeypatch.delenv("LLM_MODEL", raising=False)
        served.put("flow", _flow_doc("flow"))
        resp = _launch_workflow(served.client, library_name="flow")
        assert resp.status_code == 400 and "LLM_MODEL" in _detail(resp)
        assert served.mgr.list_instances(None) == []

    def test_the_launch_answers_while_a_step_is_still_running(self, served):
        gate = _Gate()
        slow = _step_code(gate)
        slow.id = "slow"
        served.registry.register(slow)
        served.put("flow", _flow_doc("flow", "slow"))
        resp = _launch_workflow(
            served.client, library_name="flow", initial_context={"text": "x"}
        )
        assert resp.status_code == 200
        assert _status(served.client, resp.json())["status"] == "running"
        assert _Engines.starts == [
            {
                "workflow_id": "flow",
                "initial_context": {"text": "x"},
                "instance_id": resp.json()["workflow_instance_id"],
                "wait": False,
            }
        ]
        gate.opened.set()
        _until(served.client, resp.json())

    def test_a_preset_still_runs_inside_the_request(self, served):
        resp = _launch_workflow(served.client, preset_id="demo_linear")
        assert resp.status_code == 200
        assert _Engines.starts[0]["wait"] is True
        assert _status(served.client, resp.json())["status"] == "completed"

    def test_the_status_events_come_from_the_engine_hook(self, served):
        served.put("flow", _flow_doc("flow"))
        resp = _launch_workflow(
            served.client, library_name="flow", initial_context={"text": "x"}
        )
        _until(served.client, resp.json())
        info = served.client.get(f"/api/instances/{resp.json()['instance_id']}").json()
        assert info["status"] == "completed"


class TestALibraryLaunchIsNarrow:
    def test_a_document_alone_is_still_refused_with_its_text(self, served):
        resp = _launch_workflow(served.client, definition_json=_flow_doc("x"))
        assert resp.status_code == 400
        assert "Custom workflow JSON is not supported" in _detail(resp)
        assert served.mgr.list_instances(None) == []

    @pytest.mark.parametrize(
        "other", [{"preset_id": "demo_linear"}, {"definition_json": {"a": 1}}]
    )
    def test_a_name_beside_another_source_is_a_400(self, served, other):
        served.put("flow", _flow_doc("flow"))
        resp = _launch_workflow(served.client, library_name="flow", **other)
        assert resp.status_code == 400 and "not several" in _detail(resp)

    @pytest.mark.parametrize("name", ["../x", "a/b", "..", "x.json", "/etc/passwd"])
    def test_a_path_is_a_bad_name_and_runs_nothing(self, served, name):
        resp = _launch_workflow(served.client, library_name=name)
        assert resp.status_code == 400
        assert served.mgr.list_instances(None) == []

    def test_an_unknown_name_is_404(self, served):
        assert _launch_workflow(served.client, library_name="nope").status_code == 404

    @pytest.mark.parametrize("name", ["react", "debate", "plan_execute"])
    def test_a_built_in_id_is_not_a_library_name(self, served, name):
        resp = _launch_workflow(served.client, library_name=name)
        assert resp.status_code == 404

    def test_an_executables_directory_id_is_not_a_library_name(self, lib, tmp_path):
        doc = pf.load_document("react")
        doc["id"] = "own_react"
        other = tmp_path / "own"
        other.mkdir()
        (other / "own_react.json").write_text(json.dumps(doc), encoding="utf-8")
        client = _serve(lib, registry=_registry(lib, other))
        assert _launch_workflow(client, library_name="own_react").status_code == 404

    def test_a_file_dropped_between_the_check_and_the_get_is_a_404(
        self, served, monkeypatch
    ):
        from fsm_llm.engine.executables import ExecutableNotFoundError

        served.put("flow", _flow_doc("flow"))

        def gone(ident, version=None):
            raise ExecutableNotFoundError(ident)

        monkeypatch.setattr(served.registry, "get", gone)
        resp = _launch_workflow(served.client, library_name="flow")
        assert resp.status_code == 404 and "flow" in _detail(resp)

    def test_an_agent_is_not_a_workflow(self, served):
        served.put("helper", {**_agent(), "id": "helper"})
        resp = _launch_workflow(served.client, library_name="helper")
        assert resp.status_code == 400 and "not a workflow" in _detail(resp)

    def test_a_workflow_that_needs_callables_is_refused(self, served):
        from importlib import resources

        text = (
            Path(str(resources.files("fsm_llm.monitor").joinpath("workflows")))
            / "demo_linear.json"
        ).read_text(encoding="utf-8")
        served.put("needy", {**json.loads(text), "id": "needy"})
        resp = _launch_workflow(served.client, library_name="needy")
        assert resp.status_code == 400 and "callables" in _detail(resp)

    def test_no_library_is_404(self, tmp_path):
        mgr = _manager()
        configure(manager=mgr)
        resp = _launch_workflow(TestClient(app), library_name="flow")
        assert resp.status_code == 404 and _detail(resp) == "library not configured"

    def test_the_launch_needs_the_key(self, lib):
        client = _serve(lib, api_key="k")
        resp = _launch_workflow(client, library_name="flow")
        assert resp.status_code == 401

    def test_the_request_cannot_carry_a_callable_registry_or_path(self, served):
        # before D-079 these fields were ignored; the route is closed now
        served.put("flow", _flow_doc("flow"))
        resp = _launch_workflow(
            served.client,
            library_name="flow",
            registry="x",
            callables={"a": "b"},
            path="/tmp/x.json",
            initial_context={"text": "x"},
        )
        assert resp.status_code == 422  # refused outright (D-079), no engine built
        assert _Engines.built == []


class TestAPresetTakesNoModel:
    """Hygiene item 14: ``model`` is read for a library workflow only; a preset has no model step, so
    a model sent with one is a 400 and not silently dropped (a blank one is as no model)."""

    def test_a_preset_launch_with_a_model_is_refused(self, lib):
        client = _serve(lib)
        resp = _launch_workflow(client, preset_id="demo_linear", model="x/y")
        assert resp.status_code == 400 and "library workflow" in _detail(resp)
        assert get_manager().list_instances() == []

    @pytest.mark.parametrize("model", [None, "", "  "])
    def test_no_model_or_a_blank_one_launches_the_preset(self, lib, model):
        client = _serve(lib)
        resp = _launch_workflow(client, preset_id="demo_linear", model=model)
        assert resp.status_code == 200, resp.text


class TestALibraryLaunchChecksTheCallersKeys:
    """Review of iteration 2, concern 4: ``fsm-llm-run --input`` refuses an undeclared or
    internal-prefixed name before any model call; the monitor launch did not (`bogus` stayed in the
    workflow context, a wrong key failed the run later). One validator, ``check_input_keys``."""

    @pytest.mark.parametrize(
        "context",
        [
            {"request": "hello"},
            {"text": "hello", "bogus": 1},
            {"text": "hello", "_approval_granted": True},
        ],
        ids=["wrong-key", "extra-key", "internal-key"],
    )
    def test_an_undeclared_or_internal_key_is_a_400_and_nothing_is_built(
        self, served, context
    ):
        served.put("flow", _flow_doc("flow"))
        resp = _launch_workflow(
            served.client, library_name="flow", initial_context=context
        )
        assert resp.status_code == 400, resp.text
        assert "declares no input" in resp.text or "reserved prefix" in resp.text
        assert served.models == [] and served.mgr.list_instances() == []
        assert served.code.runs == []

    def test_the_declared_key_still_launches(self, served):
        served.put("flow", _flow_doc("flow"))
        resp = _launch_workflow(
            served.client, library_name="flow", initial_context={"text": "hello"}
        )
        assert resp.status_code == 200, resp.text


class TestALaunchRefusesAStrayField:
    # verifier concern 4 (D-079): the route is closed
    def test_a_launch_with_a_path_is_refused_and_builds_nothing(self, served):
        served.put("flow", _flow_doc("flow"))
        resp = _launch_workflow(
            served.client, library_name="flow", path="/etc/passwd", label="x"
        )
        assert resp.status_code == 422 and "path" in resp.text
        assert served.models == [] and served.mgr.list_instances() == []
