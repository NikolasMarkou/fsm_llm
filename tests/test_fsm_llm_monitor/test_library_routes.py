"""Plan 276ef57a step 6: the monitor serves the FSM library (``fsm-llm-monitor --library DIR``).

``GET`` and ``POST /api/library``, ``POST /api/fsm/validate``, ``POST /api/fsm/launch`` with
``library_name``, the friendlier 504 and 400 texts and the clear refusal of a ``synthesize`` or
``call`` FSM. The store itself is ``core.fsm_library`` (its own tests are ``test_fsm_library.py``);
here only what the HTTP layer adds: the 404 without a library, the gate, the status of every
library code, the launch by name and the texts. No network: the model is a double.
"""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from fsm_llm import API
from fsm_llm.testing import MockLLM2Interface
from fsm_llm_monitor.instance_manager import fsm as fsm_mod
from fsm_llm_monitor.server import app, configure, get_manager
from tests.conftest import symlink_or_skip
from tests.state_shapes import raw_state
from tests.test_fsm_llm_monitor.support import _manager, run_main_cli

pytestmark = pytest.mark.usefixtures("reset_app")


def _state(state_id: str, **extra):
    return raw_state({"id": state_id, "description": "d", "purpose": "p", **extra})


def _good() -> dict:
    return {
        "name": "Greeter",
        "description": "Says hello",
        "initial_state": "start",
        "states": {
            "start": _state(
                "start",
                response_instructions="Greet the user",
                transitions=[
                    {"target_state": "end", "description": "go", "priority": 1}
                ],
            ),
            "end": _state("end", response_instructions="Say goodbye"),
        },
    }


def _cycle() -> dict:
    """Two states that point at each other: no terminal state. The visualizer draws it, the
    loader refuses it."""
    return {
        "name": "Loop",
        "description": "d",
        "initial_state": "a",
        "states": {
            "a": _state(
                "a",
                transitions=[{"target_state": "b", "description": "x", "priority": 1}],
            ),
            "b": _state(
                "b",
                transitions=[{"target_state": "a", "description": "x", "priority": 1}],
            ),
        },
    }


def _silent() -> dict:
    """Loads and validates, but the first state says nothing: a warning, not a refusal."""
    data = _good()
    del data["states"]["start"]["conversation"]["response_instructions"]
    return data


def _serve(library=None, *, api_key: str | None = None) -> TestClient:
    mgr = _manager()
    if library is not None:
        mgr.attach_library(library)
    configure(manager=mgr, api_key=api_key)
    return TestClient(app)


@pytest.fixture
def lib(tmp_path):
    return tmp_path / "lib"


@pytest.fixture
def client(lib):
    return _serve(lib)


@pytest.fixture
def bare():
    """A server with no library: for what does not depend on one."""
    return _serve()


def _detail(resp) -> str:
    return resp.json()["detail"]


def _save(client, name="greeter", data=None, **extra):
    return client.post(
        "/api/library",
        json={"name": name, "fsm_json": _good() if data is None else data, **extra},
    )


class TestNoLibraryConfigured:
    def test_the_manager_reports_none(self):
        assert _manager().library is None


class TestSaveListAndOverwrite:
    def test_list_shows_saved_fsms_and_a_broken_file_as_invalid(self, client, lib):
        _save(client, "b-bot")
        _save(client, "a-bot", _silent())
        (lib / "fsms" / "broken.json").write_text(
            json.dumps(_cycle()), encoding="utf-8"
        )
        rows = client.get("/api/library").json()["fsms"]
        assert [(r["name"], r["valid"], r["states"]) for r in rows] == [
            ("a-bot", True, 2),
            ("b-bot", True, 2),
            ("broken", False, 2),
        ]
        assert rows[0]["description"] == "Says hello"


class TestConfinement:
    def test_a_symlinked_fsms_directory_is_refused_everywhere(
        self, client, lib, tmp_path
    ):
        outside = tmp_path / "outside"
        outside.mkdir()
        lib.mkdir()
        symlink_or_skip(lib / "fsms", outside, target_is_directory=True)
        assert _save(client).status_code == 400
        assert client.get("/api/library").status_code == 400
        assert not list(outside.iterdir())

    def test_a_symlinked_file_is_not_overwritten_through_the_link(
        self, client, lib, tmp_path
    ):
        victim = tmp_path / "victim.json"
        victim.write_text("keep", encoding="utf-8")
        (lib / "fsms").mkdir(parents=True)
        symlink_or_skip(lib / "fsms" / "greeter.json", victim)
        assert _save(client, overwrite=True).status_code == 400
        assert victim.read_text(encoding="utf-8") == "keep"
        assert client.get("/api/library").json() == {
            "fsms": [],
            "executables": [],
        }  # a link is not listed


class TestValidate:
    def test_a_cycle_the_visualizer_draws_is_refused_by_the_check_and_the_launch(
        self, client
    ):
        assert client.post("/api/fsm/visualize", json=_cycle()).status_code == 200
        resp = client.post("/api/fsm/validate", json={"fsm_json": _cycle()})
        assert resp.status_code == 200
        body = resp.json()
        assert body["is_valid"] is False
        assert any("terminal state" in e for e in body["errors"])
        assert (
            client.post(
                "/api/fsm/launch", json={"fsm_json": _cycle(), "model": "m"}
            ).status_code
            == 400
        )

    def test_a_loader_error_is_still_an_error(self, client):
        body = client.post("/api/fsm/validate", json={"fsm_json": _cycle()}).json()
        assert body["is_valid"] is False and body["errors"]
        assert (
            body["check"] == []
        )  # the flow checks run only on a definition that loads

    def test_an_unknown_library_name_is_404(self, client):
        resp = client.post("/api/fsm/validate", json={"library_name": "nope"})
        assert resp.status_code == 404


@pytest.fixture
def scripted(monkeypatch):
    llm = MockLLM2Interface(extraction_data={}, response_text="Hello there!")
    real = API.from_definition

    def _from_definition(definition, **kwargs):
        return real(definition, llm_interface=llm)

    monkeypatch.setattr(fsm_mod.API, "from_definition", _from_definition)
    return llm


def _needs_a_host_key() -> dict:
    """Loads, and reads ``color``, which only the host's ``initial_context`` can supply."""
    data = _good()
    data["states"]["start"]["transitions"][0]["conditions"] = [
        {
            "description": "red",
            "logic": {"==": [{"var": "color"}, "red"]},
        }
    ]
    return data


class TestHostInputs:
    """Step 11: the validate and save routes take ``inputs`` (the context keys the host
    provides) so an FSM that reads ``initial_context`` is not called wrong."""


class TestLaunchByName:
    def test_an_unknown_name_is_404(self, client):
        resp = client.post(
            "/api/fsm/launch", json={"library_name": "nope", "model": "m"}
        )
        assert resp.status_code == 404


_GATE_CASES = [
    ("get", "/api/library", None),
    ("post", "/api/library", {"name": "x", "fsm_json": {}}),
    ("post", "/api/fsm/validate", {"fsm_json": {}}),
    ("post", "/api/fsm/launch", {"library_name": "x", "model": "m"}),
]


class TestGate:
    def test_every_route_needs_the_key_when_one_is_configured(self, lib):
        client = _serve(lib, api_key="s3cr3t")
        for method, path, body in _GATE_CASES:
            resp = client.request(method, path, json=body)
            assert resp.status_code == 401, f"{method.upper()} {path} was not gated"
        assert not lib.exists()

    def test_the_key_opens_them(self, lib):
        client = _serve(lib, api_key="s3cr3t")
        headers = {"X-API-Key": "s3cr3t"}
        assert client.get("/api/library", headers=headers).status_code == 200
        saved = client.post(
            "/api/library",
            json={"name": "greeter", "fsm_json": _good()},
            headers=headers,
        )
        assert saved.status_code == 200
        check = client.post(
            "/api/fsm/validate", json={"library_name": "greeter"}, headers=headers
        )
        assert check.json()["is_valid"] is True


def _kind_fsm(kind: str, target: str = "react") -> dict:
    """An FSM whose first state is of a kind the monitor has no executor for."""
    key = "synthesis_result" if kind == "synthesize" else "call_result"
    check = {"var": f"{key}.status"}
    spec = (
        {"synthesize": {"goal": "g", "return_keys": ["k"], "on_failure": "failed"}}
        if kind == "synthesize"
        else {"call": {"target": target, "on_failure": "failed"}}
    )

    def edge(target, priority, logic):
        return {
            "target_state": target,
            "description": target,
            "priority": priority,
            "conditions": [
                {
                    "description": "c",
                    "requires_context_keys": [key],
                    "logic": logic,
                }
            ],
        }

    return {
        "name": "K",
        "description": "d",
        "initial_state": "work",
        "states": {
            "work": _state(
                "work",
                **spec,
                transitions=[
                    edge("done", 1, {"==": [check, "ok"]}),
                    edge("failed", 2, {"in": [check, ["failed", "aborted"]]}),
                ],
            ),
            "done": _state("done", response_instructions="ok"),
            "failed": _state("failed", response_instructions="failed"),
        },
    }


class TestSynthesizeAndCallStatesAreRefusedClearly:
    def test_a_call_state_whose_target_is_no_frame_is_refused_at_launch(self, client):
        # Before step 5 this launched and the first step ended `failed/unknown_target`.
        assert _save(client, "caller", _kind_fsm("call")).status_code == 200
        resp = client.post(
            "/api/fsm/launch", json={"library_name": "caller", "model": "m"}
        )
        assert resp.status_code == 400
        assert "'work'" in resp.text and "'react'" in resp.text
        assert get_manager().list_instances(None) == []


class TestCliFlag:
    _run = staticmethod(run_main_cli)

    def test_a_directory_is_attached_and_a_missing_one_too(self, tmp_path, monkeypatch):
        self._run(monkeypatch, "--library", str(tmp_path))
        assert get_manager().library == tmp_path
        missing = tmp_path / "later"
        self._run(monkeypatch, "--library", str(missing))
        assert get_manager().library == missing and not missing.exists()
