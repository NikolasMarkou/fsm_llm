"""Plan 276ef57a step 6: the monitor serves the FSM library (``fsm-llm-monitor --library DIR``).

``GET`` and ``POST /api/library``, ``POST /api/fsm/validate``, ``POST /api/fsm/launch`` with
``library_name``, the friendlier 504 and 400 texts and the clear refusal of a ``synthesize`` or
``call`` FSM. The store itself is ``core.fsm_library`` (its own tests are ``test_fsm_library.py``);
here only what the HTTP layer adds: the 404 without a library, the gate, the status of every
library code, the launch by name and the texts. No network: the model is a double.
"""

from __future__ import annotations

import copy
import json
from unittest import mock

import pytest
from fastapi.testclient import TestClient

from fsm_llm import API
from fsm_llm.core.definitions import FSMDefinition
from fsm_llm.core.verify.check import check_fsm
from fsm_llm.core.verify.validator import validate_fsm_from_file
from fsm_llm.monitor.instance_manager import fsm as fsm_mod
from fsm_llm.monitor.server import app, configure, get_manager
from fsm_llm.monitor.server.support import LLM_TIMEOUT_DETAIL, _clean_detail
from fsm_llm.runtime import EventLog
from fsm_llm.testing import MockLLM2Interface
from tests.conftest import symlink_or_skip
from tests.test_fsm_llm.test_check_fsm import REPO, _example_fsms
from tests.test_fsm_llm_monitor.support import _manager, run_main_cli

pytestmark = pytest.mark.usefixtures("reset_app")


def _state(state_id: str, **extra):
    return {"id": state_id, "description": "d", "purpose": "p", **extra}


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
    del data["states"]["start"]["response_instructions"]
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
    def test_every_library_route_is_404_and_says_why(self):
        client = _serve()
        calls = [
            client.get("/api/library"),
            _save(client),
            client.post("/api/fsm/validate", json={"library_name": "x"}),
            client.post("/api/fsm/launch", json={"library_name": "x", "model": "m"}),
        ]
        for resp in calls:
            assert resp.status_code == 404
            assert _detail(resp) == "library not configured"

    def test_validate_of_given_json_needs_no_library(self):
        resp = _serve().post("/api/fsm/validate", json={"fsm_json": _good()})
        assert resp.status_code == 200 and resp.json()["is_valid"] is True

    def test_the_manager_reports_none(self):
        assert _manager().library is None


class TestSaveListAndOverwrite:
    def test_save_answers_name_relative_path_and_warnings(self, client, lib):
        resp = _save(client, "My Bot")
        assert resp.status_code == 200
        assert resp.json() == {
            "name": "my-bot",
            "path": "fsms/my-bot.json",
            "warnings": [],
        }
        assert (
            json.loads((lib / "fsms" / "my-bot.json").read_text(encoding="utf-8"))
            == _good()
        )

    def test_the_library_directory_is_created_by_the_first_save(self, client, lib):
        assert not lib.exists()
        assert client.get("/api/library").json() == {"fsms": [], "executables": []}
        assert not lib.exists()  # a list creates nothing
        assert _save(client).status_code == 200
        assert (lib / "fsms").is_dir()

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

    def test_warnings_come_back_with_a_save_that_succeeds(self, client, lib):
        resp = _save(client, "quiet", _silent())
        assert resp.status_code == 200
        assert any("response_instructions" in w for w in resp.json()["warnings"])
        assert (lib / "fsms" / "quiet.json").exists()

    def test_an_existing_name_is_409_and_the_file_is_unchanged(self, client, lib):
        _save(client)
        other = copy.deepcopy(_good())
        other["name"] = "Other"
        resp = _save(client, "greeter", other)
        assert resp.status_code == 409
        assert "greeter" in _detail(resp)
        assert (
            json.loads((lib / "fsms" / "greeter.json").read_text(encoding="utf-8"))[
                "name"
            ]
            == "Greeter"
        )

    def test_overwrite_true_replaces(self, client, lib):
        _save(client)
        other = copy.deepcopy(_good())
        other["name"] = "Other"
        assert _save(client, "greeter", other, overwrite=True).status_code == 200
        assert (
            json.loads((lib / "fsms" / "greeter.json").read_text(encoding="utf-8"))[
                "name"
            ]
            == "Other"
        )

    def test_an_fsm_that_does_not_load_is_400_with_no_file_and_a_clean_text(
        self, client, lib
    ):
        resp = _save(client, "loop", _cycle())
        assert resp.status_code == 400
        assert "terminal state" in _detail(resp)
        assert "pydantic.dev" not in _detail(resp) and "input_value" not in _detail(
            resp
        )
        assert not (lib / "fsms" / "loop.json").exists()

    def test_the_request_without_a_definition_is_a_422(self, client):
        assert client.post("/api/library", json={"name": "x"}).status_code == 422


class TestConfinement:
    @pytest.mark.parametrize(
        "name", ["../x", "/etc/passwd", "a/b", "a\x00b", "", "  ", ".hidden", "x" * 65]
    )
    def test_a_hostile_name_is_400_and_writes_nothing(
        self, client, lib, tmp_path, name
    ):
        resp = _save(client, name)
        assert resp.status_code == 400
        assert not list(tmp_path.rglob("*.json"))
        assert not lib.exists()

    @pytest.mark.parametrize("name", ["../x", "/etc/passwd", "a/b", "a\x00b"])
    def test_a_hostile_name_is_400_on_launch_and_validate_too(self, client, name):
        assert (
            client.post("/api/fsm/validate", json={"library_name": name}).status_code
            == 400
        )
        assert (
            client.post(
                "/api/fsm/launch", json={"library_name": name, "model": "m"}
            ).status_code
            == 400
        )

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

    def test_the_answer_is_the_validate_cli_shape_of_check_fsm(self, client):
        resp = client.post("/api/fsm/validate", json={"fsm_json": _silent()})
        assert resp.json() == check_fsm(_silent()).as_verdict()
        assert set(resp.json()) >= {"is_valid", "errors", "warnings", "info", "check"}
        assert resp.json()["warnings"]

    def test_a_library_name_is_read_from_the_library(self, client):
        _save(client, "quiet", _silent())
        body = client.post("/api/fsm/validate", json={"library_name": "quiet"}).json()
        assert body == check_fsm(_silent()).as_verdict()

    @pytest.mark.parametrize(
        "path", _example_fsms(), ids=lambda p: str(p.relative_to(REPO))
    )
    def test_is_valid_equals_the_fsm_llm_validate_verdict_for_every_shipped_fsm(
        self, client, path
    ):
        # review 3 of iteration 1: 10 of the 14 shipped FSMs came back invalid here while
        # `fsm-llm-validate` accepts them and the library list says `valid`
        data = json.loads(path.read_text(encoding="utf-8"))
        cli = validate_fsm_from_file(str(path)).is_valid
        body = client.post("/api/fsm/validate", json={"fsm_json": data}).json()
        assert body["is_valid"] is cli
        _save(client, "shipped", data)
        listed = {
            r["name"]: r["valid"] for r in client.get("/api/library").json()["fsms"]
        }
        assert listed.get("shipped", cli) is cli  # the list tells the same story
        by_name = client.post("/api/fsm/validate", json={"library_name": "shipped"})
        assert by_name.json()["is_valid"] is cli

    def test_a_flow_defect_is_listed_as_a_warning_and_never_flips_is_valid(
        self, client
    ):
        data = json.loads(
            (REPO / "examples/basic/simple_greeting/fsm.json").read_text("utf-8")
        )
        assert check_fsm(data).errors  # the check calls it wrong: an edge never fires
        body = client.post("/api/fsm/validate", json={"fsm_json": data}).json()
        assert body["is_valid"] is True and body["errors"] == []
        flow = [c for c in body["check"] if c["severity"] == "error"]
        assert flow and all(c["message"] in body["warnings"] for c in flow)
        assert {"severity", "code", "state", "message"} == set(flow[0])

    def test_a_loader_error_is_still_an_error(self, client):
        body = client.post("/api/fsm/validate", json={"fsm_json": _cycle()}).json()
        assert body["is_valid"] is False and body["errors"]
        assert (
            body["check"] == []
        )  # the flow checks run only on a definition that loads

    def test_an_unknown_library_name_is_404(self, client):
        resp = client.post("/api/fsm/validate", json={"library_name": "nope"})
        assert resp.status_code == 404

    @pytest.mark.parametrize(
        "body", [{}, {"fsm_json": {"a": 1}, "library_name": "x"}], ids=["none", "both"]
    )
    def test_exactly_one_source(self, client, body):
        resp = client.post("/api/fsm/validate", json=body)
        assert resp.status_code == 400
        assert "exactly one" in _detail(resp)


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

    def test_validate_without_inputs_calls_the_host_key_an_undeclared_read(
        self, client
    ):
        body = client.post("/api/fsm/validate", json={"fsm_json": _needs_a_host_key()})
        assert body.status_code == 200
        assert "undeclared-read" in {c["code"] for c in body.json()["check"]}

    def test_validate_with_inputs_does_not(self, client):
        resp = client.post(
            "/api/fsm/validate",
            json={"fsm_json": _needs_a_host_key(), "inputs": ["color"]},
        )
        assert resp.json()["check"] == []

    def test_validate_by_library_name_takes_inputs_too(self, client):
        client.post("/api/library", json={"name": "c", "fsm_json": _needs_a_host_key()})
        body = {"library_name": "c", "inputs": ["color"]}
        assert client.post("/api/fsm/validate", json=body).json()["check"] == []

    def test_save_without_inputs_warns_and_with_inputs_does_not(self, client):
        data = _needs_a_host_key()
        bare = client.post("/api/library", json={"name": "bare", "fsm_json": data})
        fed = client.post(
            "/api/library", json={"name": "fed", "fsm_json": data, "inputs": ["color"]}
        )
        assert bare.status_code == fed.status_code == 200
        assert bare.json()["warnings"] and fed.json()["warnings"] == []

    @pytest.mark.parametrize("bad", ["color", [1], ["k"] * 101])
    def test_a_malformed_inputs_value_is_a_422(self, client, bad):
        resp = client.post(
            "/api/fsm/validate", json={"fsm_json": _good(), "inputs": bad}
        )
        assert resp.status_code == 422


class TestLaunchByName:
    def test_a_saved_fsm_launches_and_talks(self, client, scripted):
        _save(client)
        launch = client.post(
            "/api/fsm/launch", json={"library_name": "greeter", "model": "m"}
        )
        assert launch.status_code == 200
        info = launch.json()
        assert info["instance_type"] == "fsm" and info["label"] == "Greeter"
        assert info["source"] == "library:greeter"
        iid = info["instance_id"]
        start = client.post(f"/api/fsm/{iid}/start", json={}).json()
        assert start["response"] == "Hello there!"
        said = client.post(
            f"/api/fsm/{iid}/converse",
            json={"message": "hi", "conversation_id": start["conversation_id"]},
        ).json()
        assert said["response"] == "Hello there!"
        assert said["current_state"] == "end" and said["is_terminal"] is True
        assert "hi" in {r.user_message for _, r in scripted.call_history}

    def test_the_fsm_that_runs_is_the_saved_one(self, client, monkeypatch):
        seen = []
        real = API.from_definition

        def _spy(definition, **kwargs):
            seen.append(definition)
            return real(definition, llm_interface=MockLLM2Interface())

        monkeypatch.setattr(fsm_mod.API, "from_definition", _spy)
        _save(client)
        client.post("/api/fsm/launch", json={"library_name": "greeter", "model": "m"})
        assert seen == [_good()]

    def test_an_unknown_name_is_404(self, client):
        resp = client.post(
            "/api/fsm/launch", json={"library_name": "nope", "model": "m"}
        )
        assert resp.status_code == 404

    @pytest.mark.parametrize(
        "extra",
        [{"preset_id": "basic/x.json"}, {"fsm_json": {"a": 1}}],
        ids=["preset", "json"],
    )
    def test_the_name_is_the_only_source(self, client, extra):
        _save(client)
        resp = client.post(
            "/api/fsm/launch", json={"library_name": "greeter", "model": "m", **extra}
        )
        assert resp.status_code == 400
        assert "not several" in _detail(resp)

    def test_a_stored_file_that_does_not_load_is_400(self, client, lib):
        (lib / "fsms").mkdir(parents=True)
        (lib / "fsms" / "loop.json").write_text(json.dumps(_cycle()), encoding="utf-8")
        resp = client.post(
            "/api/fsm/launch", json={"library_name": "loop", "model": "m"}
        )
        assert resp.status_code == 400
        assert "pydantic.dev" not in _detail(resp)

    def test_a_file_that_is_not_an_object_is_400(self, client, lib):
        (lib / "fsms").mkdir(parents=True)
        (lib / "fsms" / "list.json").write_text("[1, 2]", encoding="utf-8")
        resp = client.post(
            "/api/fsm/launch", json={"library_name": "list", "model": "m"}
        )
        assert resp.status_code == 400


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


class TestEventLogIsNeverWritten:
    def test_the_library_routes_touch_no_log_writer(self, client, lib, tmp_path):
        log = EventLog(tmp_path / "logs")
        get_manager().attach_event_log(log)
        boom = mock.Mock(side_effect=AssertionError("the monitor wrote the event log"))
        with (
            mock.patch.object(EventLog, "append", boom),
            mock.patch.object(EventLog, "append_batch", boom),
            mock.patch.object(EventLog, "open_existing", boom),
        ):
            assert _save(client).status_code == 200
            assert client.get("/api/library").status_code == 200
            body = {"library_name": "greeter"}
            assert client.post("/api/fsm/validate", json=body).status_code == 200
        boom.assert_not_called()


class TestFriendlierTexts:
    @pytest.mark.parametrize(
        "path, body, patched",
        [
            (
                "/api/fsm/x/converse",
                {"message": "hi", "conversation_id": "c"},
                "send_message",
            ),
            ("/api/fsm/x/start", {}, "start_conversation"),
        ],
    )
    def test_a_504_names_the_cause_and_the_remedy(self, bare, path, body, patched):
        with mock.patch.object(
            type(get_manager()), patched, side_effect=TimeoutError()
        ):
            resp = bare.post(path, json=body)
        assert resp.status_code == 504
        text = _detail(resp)
        assert text == LLM_TIMEOUT_DETAIL
        assert text.startswith("LLM operation timed out after 120 s")
        assert "may still be loading" in text and "retry" in text

    def test_a_pydantic_400_names_the_field_and_not_the_input(self, bare):
        data = _good()
        data["states"]["start"]["response_instructions"] = {"secret": "hunter2-token"}
        resp = bare.post("/api/fsm/launch", json={"fsm_json": data, "model": "m"})
        assert resp.status_code == 400
        text = _detail(resp)
        assert "response_instructions" in text
        for leaked in ("errors.pydantic.dev", "input_value", "input_type", "hunter2"):
            assert leaked not in text

    def test_the_cleaner_on_real_pydantic_messages(self):
        messages = []
        for data in (
            _cycle(),
            {**_good(), "states": "no"},
            {**_good(), "initial_state": 7, "persona": ["x"], "extra_field": 1},
        ):
            try:
                FSMDefinition(**data)
            except ValueError as exc:
                messages.append(str(exc))
        assert len(messages) == 3 and all("pydantic.dev" in m for m in messages)
        for message in messages:
            clean = _clean_detail(message)
            assert clean and "pydantic.dev" not in clean and "input_value" not in clean
            assert "input_type" not in clean and "[type=" not in clean
            assert (
                clean.splitlines()[0] == message.splitlines()[0]
            )  # the count line stays
        assert "terminal state" in _clean_detail(messages[0])
        assert "hunter2" not in _clean_detail(
            "1 validation error\nf\n  Bad [type=x, input_value='hunter2', input_type=str]"
        )

    def test_the_cleaner_leaves_other_text_alone(self):
        text = "State 'a' has an edge to 'b' [see docs]: fix it"
        assert _clean_detail(text) == text

    def test_a_cut_echo_is_cut_to_the_end_of_its_line(self):
        text = "bad\n  msg [type=x, input_value={'a': 1\nnext line"
        assert _clean_detail(text) == "bad\n  msg\nnext line"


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
    @pytest.mark.parametrize("kind", ["synthesize", "call"])
    def test_the_400_says_what_and_where_in_dashboard_words(self, bare, kind):
        resp = bare.post(
            "/api/fsm/launch", json={"fsm_json": _kind_fsm(kind), "model": "m"}
        )
        assert resp.status_code == 400
        text = _detail(resp)
        assert f"'{kind}' state ('work')" in text
        assert "cannot run" in text
        for python_advice in ("executors=", "targets=", "TargetResolver", "register_"):
            assert python_advice not in text
        assert get_manager().list_instances(None) == []

    def test_a_saved_fsm_with_a_call_state_launches_from_its_library(self, client):
        # `synthesize` (D-035) and, since plan b437dce8 step 31, `call` run under `--library`;
        # without a registry both stay refused (the row above, on the bare client). The target
        # must resolve to a frame: `react` is a pattern that needs tools, so since plan 6790f902
        # step 5 (D-005) its launch is refused by name (next row) instead of failing at run time.
        saved = _save(client, "caller", _kind_fsm("call", "reasoning.analytical"))
        assert saved.status_code == 200
        resp = client.post(
            "/api/fsm/launch", json={"library_name": "caller", "model": "m"}
        )
        assert resp.status_code == 200, resp.text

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

    def test_no_flag_means_no_library(self, monkeypatch):
        self._run(monkeypatch)
        assert get_manager().library is None

    def test_a_file_is_one_stderr_line_and_exit_1(self, tmp_path, monkeypatch, capsys):
        target = tmp_path / "file.txt"
        target.write_text("x", encoding="utf-8")
        assert self._run(monkeypatch, "--library", str(target)) == 1
        err = capsys.readouterr().err
        assert "--library" in err and "not a directory" in err
        assert len(err.strip().splitlines()) == 1

    def test_a_restarted_app_serves_the_same_library(self, tmp_path):
        mgr = _manager()
        mgr.attach_library(tmp_path)
        configure(manager=mgr)
        mgr.close()
        with TestClient(app) as client:  # the lifespan replaces the closed manager
            assert get_manager() is not mgr
            assert get_manager().library == tmp_path
            assert client.get("/api/library").status_code == 200
