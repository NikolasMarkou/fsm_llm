"""Plan 6790f902 step 4 (D-003, D-004): the six Steps routes of the monitor.

``GET /api/pipeline/catalog``, ``POST /api/pipeline`` (save), ``GET /api/pipeline/{name}`` (open),
``POST /api/pipeline/run``, ``GET /api/pipeline/run/{instance_id}`` (status) and
``POST /api/pipeline/run/{instance_id}/cancel``. The compile, the checks and the run are
``test_pipeline_targets.py`` and ``test_pipeline_run.py``; here only what the HTTP layer adds: the
gate, the 404 with no library, the status of each refusal and its text, the answer that returns
before the first model call, and the source scans that keep an operator source out of any request.

Interface contract of the doubles: ``_Model`` is the held ``ScriptedModel`` of
``test_pipeline_run.py`` (``hold()``, ``go()``, ``entered``); a tool file writes one line to
``lookup.calls`` beside itself each time its body runs. No network.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from pydantic import BaseModel

from fsm_llm.monitor import definitions
from fsm_llm.monitor.instance_manager import pipeline as run_module
from fsm_llm.monitor.pipeline import load_tools
from fsm_llm.monitor.server import app, configure, get_manager
from tests.test_fsm_llm_monitor.support import _NAME, _TWO, _WAIT, _manager, _Model

pytestmark = pytest.mark.usefixtures("reset_app")


def _serve(
    lib: Path | None = None,
    tools_dir: Path | None = None,
    *,
    api_key: str | None = None,
    **config: Any,
) -> TestClient:
    manager = _manager(**config)
    if lib is not None:
        manager.attach_library(lib)
    if tools_dir is not None:
        found, failed = load_tools(str(tools_dir))
        assert failed == ()
        manager.attach_tools(found)
    configure(manager=manager, api_key=api_key)
    return TestClient(app)


@pytest.fixture
def lib(tmp_path) -> Path:
    return tmp_path / "lib"


@pytest.fixture
def client(lib, tools_dir) -> TestClient:
    return _serve(lib, tools_dir)


@pytest.fixture
def model(monkeypatch):
    """The one interface a run builds, replaced by the held double."""
    double = _Model()
    monkeypatch.setattr(run_module, "LiteLLMInterface", lambda **settings: double)
    return double


def _body(cards=None, name=_NAME, **extra) -> dict[str, Any]:
    return {
        "name": name,
        "description": "a pipeline",
        "cards": _TWO if cards is None else cards,
        **extra,
    }


def _detail(resp) -> str:
    return resp.json()["detail"]


def _join(instance_id: str) -> None:
    run = get_manager()._get_fsm(instance_id).run
    run.thread.join(_WAIT)
    assert not run.thread.is_alive()


def _run(client, **more):
    return client.post(
        "/api/pipeline/run",
        json={"name": _NAME, "request": "Which database?", "model": "m", **more},
    )


_GATE_CASES = [
    ("get", "/api/pipeline/catalog", None),
    ("post", "/api/pipeline", _body()),
    ("get", f"/api/pipeline/{_NAME}", None),
    ("post", "/api/pipeline/run", {"name": _NAME, "request": "x"}),
    ("get", "/api/pipeline/run/abc", None),
    ("post", "/api/pipeline/run/abc/cancel", None),
]


class TestGate:
    def test_every_route_needs_the_key_when_one_is_configured(self, lib, tools_dir):
        client = _serve(lib, tools_dir, api_key="s3cr3t")
        for method, path, body in _GATE_CASES:
            resp = client.request(method, path, json=body)
            assert resp.status_code == 401, f"{method.upper()} {path} was not gated"
        assert not lib.exists()

    def test_the_key_opens_them(self, lib, tools_dir):
        client = _serve(lib, tools_dir, api_key="s3cr3t")
        headers = {"X-API-Key": "s3cr3t"}
        assert client.get("/api/pipeline/catalog", headers=headers).status_code == 200
        saved = client.post("/api/pipeline", json=_body(), headers=headers)
        assert saved.status_code == 200
        opened = client.get(f"/api/pipeline/{_NAME}", headers=headers)
        assert opened.status_code == 200 and opened.json()["name"] == _NAME
        # a gated route that finds nothing says 404, not 401
        assert client.get("/api/pipeline/run/abc", headers=headers).status_code == 404


class TestNoLibrary:
    def test_an_unknown_run_is_404_for_status_and_cancel(self, client):
        assert client.get("/api/pipeline/run/nope").status_code == 404
        assert client.post("/api/pipeline/run/nope/cancel").status_code == 404


class TestCatalog:
    def test_with_no_tools_flag_the_list_is_empty_and_says_so(self, lib):
        body = _serve(lib).get("/api/pipeline/catalog").json()
        assert body["tools"] == [] and body["tools_available"] is False
        assert any(a["id"] == "react" for a in body["agents"])


class TestSave:
    def test_the_name_catalog_is_refused_because_that_path_is_the_catalog(
        self, client, lib
    ):
        resp = client.post("/api/pipeline", json=_body(name="Catalog"))
        assert resp.status_code == 422
        assert "catalog" in json.dumps(resp.json())
        assert not lib.exists()


class TestOpen:
    def test_an_fsm_the_compiler_did_not_write_is_400_and_a_missing_name_404(
        self, client, lib
    ):
        (lib / "fsms").mkdir(parents=True)
        (lib / "fsms" / "plain.json").write_text('{"name": "plain"}', encoding="utf-8")
        resp = client.get("/api/pipeline/plain")
        assert resp.status_code == 400 and "not a Steps pipeline" in _detail(resp)
        assert client.get("/api/pipeline/ghost").status_code == 404


class TestRun:
    def test_a_cancel_stops_it_before_the_next_step(self, client, model):
        client.post("/api/pipeline", json=_body())
        model.hold()
        instance_id = _run(client).json()["instance_id"]
        assert model.entered.wait(_WAIT)
        cancel = client.post(f"/api/pipeline/run/{instance_id}/cancel")
        assert cancel.json() == {"instance_id": instance_id, "cancelled": True}
        assert client.post(f"/api/pipeline/run/{instance_id}/cancel").json() == {
            "instance_id": instance_id,
            "cancelled": False,
        }
        model.go()
        _join(instance_id)
        done = client.get(f"/api/pipeline/run/{instance_id}").json()
        assert done["status"] == "cancelled"
        assert done["steps"][-1]["status"] == "pending"
        # a run that is over is not cancelled again
        again = client.post(f"/api/pipeline/run/{instance_id}/cancel").json()
        assert again["cancelled"] is False

    def test_a_file_that_is_no_pipeline_is_400_and_a_missing_one_404(
        self, client, lib, model
    ):
        (lib / "fsms").mkdir(parents=True)
        (lib / "fsms" / "plain.json").write_text('{"name": "plain"}', encoding="utf-8")
        resp = client.post(
            "/api/pipeline/run", json={"name": "plain", "request": "x", "model": "m"}
        )
        assert resp.status_code == 400 and "not a Steps pipeline" in _detail(resp)
        gone = client.post(
            "/api/pipeline/run", json={"name": "ghost", "request": "x", "model": "m"}
        )
        assert gone.status_code == 404


# What a request model may not carry: a path, or an operator source (tools, targets, an allow-list,
# a catalog). Each exemption is a field that is NOT that: a name inside a folder the server
# resolves, a list of stub descriptions, a list of tool NAMES the save checks against the
# operator's own source. A stale exemption fails the test, so the list cannot rot.
_FORBIDDEN = re.compile(
    r"^(path|dir|directory|root|file|filename|tools|targets|allow|catalog)$"
    r"|_(path|dir|directory|root)$"
)
_EXEMPT = {
    # a file inside a skill folder; `resolve_within` checks it (the second class inherits it)
    ("SkillTextRequest", "path"),
    ("SaveSkillFileRequest", "path"),
    # stub tools: a name, a description, a canned reply
    ("LaunchAgentRequest", "tools"),
    # names, judged by `check_tool_steps` against the operator's `--tools`
    ("PipelineCard", "tools"),
}


def _models() -> dict[str, type[BaseModel]]:
    return {
        name: obj
        for name, obj in vars(definitions).items()
        if isinstance(obj, type)
        and issubclass(obj, BaseModel)
        and obj.__module__ == definitions.__name__
        and name.endswith(
            ("Request", "Card")
        )  # what a client sends; replies are not scanned
    }
