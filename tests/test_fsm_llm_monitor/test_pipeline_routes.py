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

import ast
import json
import re
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from pydantic import BaseModel

import fsm_llm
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
    def test_the_routes_that_need_one_are_404_and_say_why(self):
        client = _serve()
        calls = [
            client.get("/api/pipeline/catalog"),
            client.post("/api/pipeline", json=_body()),
            client.get(f"/api/pipeline/{_NAME}"),
            _run(client),
        ]
        for resp in calls:
            assert resp.status_code == 404
            assert _detail(resp) == "library not configured"

    def test_an_unknown_run_is_404_for_status_and_cancel(self, client):
        assert client.get("/api/pipeline/run/nope").status_code == 404
        assert client.post("/api/pipeline/run/nope/cancel").status_code == 404


class TestCatalog:
    def test_it_lists_the_agents_and_the_operator_tools_with_flagged(self, client):
        body = client.get("/api/pipeline/catalog").json()
        assert body["tools_available"] is True
        assert {t["name"]: t["flagged"] for t in body["tools"]} == {
            "lookup": False,
            "send_mail": True,
        }
        assert {t["name"] for t in body["tools"]} and all(
            set(t) == {"name", "description", "flagged"} for t in body["tools"]
        )
        by_id = {a["id"]: a for a in body["agents"]}
        assert by_id["react"]["takes_tools"] and by_id["orchestrator"]["takes_tools"]
        assert not by_id["reasoning.analytical"]["takes_tools"]

    def test_with_no_tools_flag_the_list_is_empty_and_says_so(self, lib):
        body = _serve(lib).get("/api/pipeline/catalog").json()
        assert body["tools"] == [] and body["tools_available"] is False
        assert any(a["id"] == "react" for a in body["agents"])


class TestSave:
    def test_it_saves_the_fsm_and_the_tool_presets_and_needs_no_model(
        self, client, lib, monkeypatch
    ):
        monkeypatch.delenv("LLM_MODEL", raising=False)
        resp = client.post("/api/pipeline", json=_body())
        assert resp.status_code == 200, resp.text
        assert resp.json()["name"] == _NAME
        assert resp.json()["presets"] == [f"{_NAME}-research"]
        assert (lib / "fsms" / f"{_NAME}.json").is_file()
        assert (lib / "executables" / f"{_NAME}-research.json").is_file()

    def test_a_pipeline_of_the_same_name_is_replaced(self, client, lib):
        assert client.post("/api/pipeline", json=_body()).status_code == 200
        again = _body(cards=[_TWO[1]], description="shorter")
        assert client.post("/api/pipeline", json=again).status_code == 200
        opened = client.get(f"/api/pipeline/{_NAME}").json()
        assert [c["id"] for c in opened["cards"]] == ["critique"]
        assert opened["description"] == "shorter"

    @pytest.mark.parametrize(
        "cards, words",
        [
            ([{"id": "a", "agent": "nope", "task": "t"}], ("step 'a'", "'nope'")),
            (
                [{"id": "a", "agent": "react", "task": "t", "tools": ["ghost"]}],
                ("step 'a'", "'ghost'"),
            ),
            (
                [{"id": "a", "agent": "react", "task": "t", "tools": ["send_mail"]}],
                ("step 'a'", "'send_mail'", "needs approval"),
            ),
            (
                [{"id": "a", "agent": "react", "task": "t"}],
                ("step 'a'", "at least one"),
            ),
            (
                [
                    {
                        "id": "a",
                        "agent": "reasoning.analytical",
                        "task": "t",
                        "tools": ["lookup"],
                    }
                ],
                ("step 'a'", "'reasoning.analytical'", "takes no tools"),
            ),
            (
                [
                    {"id": "a", "agent": "reasoning.analytical"},
                    {"id": "a", "agent": "reasoning.analytical"},
                ],
                ("'a'", "twice"),
            ),
            ([{"id": "Bad Id", "agent": "reasoning.analytical"}], ("'Bad Id'",)),
        ],
    )
    def test_a_refused_card_is_400_and_the_text_names_the_step_and_the_target_or_tool(
        self, client, lib, cards, words
    ):
        resp = client.post("/api/pipeline", json=_body(cards=cards))
        assert resp.status_code == 400, resp.text
        for word in words:
            assert word in _detail(resp)
        assert "pydantic.dev" not in _detail(resp)
        assert not (lib / "fsms").exists()

    def test_a_tool_step_with_no_tools_flag_says_so(self, lib):
        client = _serve(lib)
        resp = client.post("/api/pipeline", json=_body())
        assert resp.status_code == 400
        assert "step 'research'" in _detail(resp) and "--tools" in _detail(resp)

    def test_a_name_that_is_a_plain_fsm_is_409_and_the_file_is_unchanged(
        self, client, lib
    ):
        (lib / "fsms").mkdir(parents=True)
        plain = lib / "fsms" / f"{_NAME}.json"
        plain.write_text('{"name": "plain"}', encoding="utf-8")
        resp = client.post("/api/pipeline", json=_body())
        assert resp.status_code == 409
        assert _NAME in _detail(resp)
        assert plain.read_text(encoding="utf-8") == '{"name": "plain"}'
        assert not (lib / "executables").exists()

    def test_a_preset_name_that_belongs_to_another_executable_is_409(self, client, lib):
        (lib / "executables").mkdir(parents=True)
        other = lib / "executables" / f"{_NAME}-research.json"
        other.write_text("{}", encoding="utf-8")
        resp = client.post("/api/pipeline", json=_body())
        assert resp.status_code == 409
        assert f"{_NAME}-research" in _detail(resp)
        assert other.read_text(encoding="utf-8") == "{}"
        assert not (lib / "fsms" / f"{_NAME}.json").exists()

    def test_the_name_catalog_is_refused_because_that_path_is_the_catalog(
        self, client, lib
    ):
        resp = client.post("/api/pipeline", json=_body(name="Catalog"))
        assert resp.status_code == 422
        assert "catalog" in json.dumps(resp.json())
        assert not lib.exists()


class TestOpen:
    def test_the_saved_cards_come_back(self, client):
        client.post("/api/pipeline", json=_body())
        opened = client.get(f"/api/pipeline/{_NAME}")
        assert opened.status_code == 200
        assert opened.json() == {
            "name": _NAME,
            "description": "a pipeline",
            "cards": [
                {**_TWO[0], "tools": ["lookup"]},
                {**_TWO[1], "tools": []},
            ],
        }

    def test_an_fsm_the_compiler_did_not_write_is_400_and_a_missing_name_404(
        self, client, lib
    ):
        (lib / "fsms").mkdir(parents=True)
        (lib / "fsms" / "plain.json").write_text('{"name": "plain"}', encoding="utf-8")
        resp = client.get("/api/pipeline/plain")
        assert resp.status_code == 400 and "not a Steps pipeline" in _detail(resp)
        assert client.get("/api/pipeline/ghost").status_code == 404

    def test_a_name_that_is_no_file_name_is_400(self, client):
        assert client.get("/api/pipeline/..%2Fx").status_code in (400, 404)


class TestRun:
    def test_it_returns_before_the_first_model_call_and_the_status_follows_to_the_end(
        self, client, model
    ):
        client.post("/api/pipeline", json=_body())
        model.hold()
        resp = _run(client)
        assert resp.status_code == 200, resp.text
        started = resp.json()
        assert set(started) == {"instance_id", "name", "status"}
        assert started["name"] == _NAME and started["status"] == "running"
        assert model.entered.wait(_WAIT)  # the run is inside its first request
        seen = client.get(f"/api/pipeline/run/{started['instance_id']}").json()
        assert seen["status"] == "running" and seen["answer"] is None
        assert [s["status"] for s in seen["steps"]] == ["running", "pending"]
        model.go()
        _join(started["instance_id"])
        done = client.get(f"/api/pipeline/run/{started['instance_id']}").json()
        assert done["status"] == "completed" and done["error"] is None
        assert [s["status"] for s in done["steps"]] == ["ok", "ok"]
        assert done["answer"] and done["answer"] == done["steps"][-1]["answer"]
        assert set(done) == {
            "instance_id",
            "name",
            "status",
            "steps",
            "answer",
            "error",
            "budget",
        }

    def test_the_bounds_of_the_request_reach_the_interface(
        self, client, model, monkeypatch
    ):
        seen: dict[str, Any] = {}

        class Spy:
            def __call__(self, **settings):
                seen.update(settings)
                return model

        monkeypatch.setattr(run_module, "LiteLLMInterface", Spy())
        client.post("/api/pipeline", json=_body())
        resp = _run(client, max_tokens=555, seconds=7)
        _join(resp.json()["instance_id"])
        assert seen["max_tokens"] == 555 and seen["model"] == "m"

    def test_the_defaults_and_caps_are_the_documented_bounds(self):
        """Seconds per step 1800 (at most 7200) and 4000 tokens: an agent step runs far past
        the 120 s a plain agent launch allows, which is the point of a background run."""
        from fsm_llm.monitor.definitions import RunPipelineRequest

        request = RunPipelineRequest(name="p", request="x")
        assert (request.seconds, request.max_tokens) == (1800.0, 4000)
        RunPipelineRequest(name="p", request="x", seconds=7200)
        with pytest.raises(ValueError):
            RunPipelineRequest(name="p", request="x", seconds=7201)

    def test_the_token_cap_is_the_documented_one(self):
        from fsm_llm.monitor.constants import MAX_BUILDER_TOKENS
        from fsm_llm.monitor.definitions import RunPipelineRequest

        RunPipelineRequest(name="p", request="x", max_tokens=MAX_BUILDER_TOKENS)
        for bad in (MAX_BUILDER_TOKENS + 1, 0):
            with pytest.raises(ValueError):
                RunPipelineRequest(name="p", request="x", max_tokens=bad)
        root = Path(fsm_llm.__file__).parent
        readme = (root / "monitor" / "README.md").read_text(encoding="utf-8")
        cli = (root.parents[1] / "docs" / "cli.md").read_text(encoding="utf-8")
        for text in (readme, cli):
            assert f"at most {MAX_BUILDER_TOKENS}" in text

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

    def test_no_model_is_400_and_nothing_is_started(self, client, monkeypatch):
        monkeypatch.delenv("LLM_MODEL", raising=False)
        client.post("/api/pipeline", json=_body())
        resp = client.post(
            "/api/pipeline/run", json={"name": _NAME, "request": "Which database?"}
        )
        assert resp.status_code == 400
        assert "model" in _detail(resp).lower()
        assert get_manager().list_instances() == []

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

    def test_a_tool_the_operator_no_longer_offers_is_400_naming_it(
        self, client, lib, tmp_path, model
    ):
        client.post("/api/pipeline", json=_body())
        bare = _serve(lib)  # the same library, restarted with no --tools
        resp = _run(bare)
        assert resp.status_code == 400
        assert "--tools" in _detail(resp) or "lookup" in _detail(resp)
        assert "step" in _detail(resp)

    def test_a_full_house_is_429(self, lib, tools_dir, model):
        client = _serve(lib, tools_dir, max_running_agents=1)
        client.post("/api/pipeline", json=_body())
        model.hold()
        first = _run(client)
        assert first.status_code == 200
        assert model.entered.wait(_WAIT)
        second = _run(client)
        assert second.status_code == 429
        model.go()
        _join(first.json()["instance_id"])

    def test_status_of_an_instance_that_hosts_no_run_is_400(self, client, lib):
        (lib / "fsms").mkdir(parents=True)
        plain = {
            "name": "Greeter",
            "description": "d",
            "initial_state": "start",
            "states": {
                "start": {
                    "id": "start",
                    "description": "d",
                    "purpose": "p",
                    "response_instructions": "Greet",
                    "transitions": [
                        {"target_state": "end", "description": "go", "priority": 1}
                    ],
                },
                "end": {
                    "id": "end",
                    "description": "d",
                    "purpose": "p",
                    "response_instructions": "Bye",
                },
            },
        }
        (lib / "fsms" / "greeter.json").write_text(json.dumps(plain), encoding="utf-8")
        launched = client.post(
            "/api/fsm/launch", json={"library_name": "greeter", "model": "m"}
        )
        assert launched.status_code == 200, launched.text
        instance_id = launched.json()["instance_id"]
        for resp in (
            client.get(f"/api/pipeline/run/{instance_id}"),
            client.post(f"/api/pipeline/run/{instance_id}/cancel"),
        ):
            assert resp.status_code == 400
            assert "no pipeline run" in _detail(resp)


class TestRequestBounds:
    @pytest.mark.parametrize(
        "path, body",
        [
            ("/api/pipeline", _body(cards=[])),
            ("/api/pipeline", _body(cards=[_TWO[1]] * 21)),
            ("/api/pipeline", _body(cards=[{**_TWO[1], "task": "x" * 2001}])),
            ("/api/pipeline", _body(cards=[{**_TWO[1], "extra": 1}])),
            ("/api/pipeline", _body(cards=[{**_TWO[0], "tools": ["t"] * 51}])),
            ("/api/pipeline", _body(description="d" * 501)),
            ("/api/pipeline", _body(tools=["lookup"])),
            ("/api/pipeline", _body(path="/etc")),
            ("/api/pipeline/run", {"name": _NAME, "request": ""}),
            ("/api/pipeline/run", {"name": _NAME, "request": "x" * 20_001}),
            ("/api/pipeline/run", {"name": _NAME, "request": "x", "seconds": 0}),
            ("/api/pipeline/run", {"name": _NAME, "request": "x", "seconds": 1e9}),
            ("/api/pipeline/run", {"name": _NAME, "request": "x", "max_tokens": 0}),
            ("/api/pipeline/run", {"name": _NAME, "request": "x", "targets": ["a"]}),
            ("/api/pipeline/run", {"name": _NAME, "request": "x", "allow": ["a"]}),
        ],
    )
    def test_a_request_out_of_bounds_or_with_a_stray_field_is_422_and_saves_nothing(
        self, client, lib, path, body
    ):
        assert client.post(path, json=body).status_code == 422
        assert not lib.exists()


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


class TestNoOperatorSourceInARequest:
    def test_no_model_of_the_monitor_has_a_path_or_operator_source_field(self):
        found = {
            (name, field)
            for name, cls in _models().items()
            for field in cls.model_fields
            if _FORBIDDEN.search(field)
        }
        assert found == _EXEMPT

    def test_the_request_models_of_the_steps_routes_are_in_that_scan(self):
        models = _models()
        for name in ("SavePipelineRequest", "RunPipelineRequest", "PipelineCard"):
            assert name in models

    def test_no_route_module_defines_a_model_of_its_own(self):
        server = Path(fsm_llm.__file__).parent / "monitor" / "server"
        for path in server.glob("*.py"):
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                if isinstance(node, ast.ClassDef):
                    bases = {ast.unparse(b) for b in node.bases}
                    assert not bases & {"BaseModel", "pydantic.BaseModel"}, (
                        f"{path.name}: {node.name}"
                    )

    def test_attach_tools_is_called_only_by_the_start_up_path(self):
        root = Path(fsm_llm.__file__).parent
        calls: set[tuple[str, str]] = set()
        for path in root.rglob("*.py"):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for fn in ast.walk(tree):
                if not isinstance(fn, ast.FunctionDef | ast.AsyncFunctionDef):
                    continue
                for node in ast.walk(fn):
                    if (
                        isinstance(node, ast.Call)
                        and isinstance(node.func, ast.Attribute)
                        and node.func.attr in {"attach_tools", "_attach_all"}
                    ):
                        calls.add((path.relative_to(root).as_posix(), fn.name))
        # `_attach_all` is the one place that attaches; `__main__._attach` and the manager's
        # `_successor` are its only callers; no route and no other module reaches either
        assert calls == {
            ("monitor/instance_manager/manager.py", "_attach_all"),
            ("monitor/instance_manager/manager.py", "_successor"),
            ("monitor/__main__.py", "_attach"),
        }
