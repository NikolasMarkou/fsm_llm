"""Plan 276ef57a iteration 2, step 16.3 (D-035, D-034, D-062): the monitor launches a host FSM with a
``synthesize`` state under ``--library``, and refuses a ``call`` state with the reason.

With a library attached the launch registers ONE ``SynthesizeExecutor`` built in server code: the
launch model, an ``FSMLibrary`` at ``DIR/synthesis``, the default policy with ``max_synthesis_seconds``
under the route cap, no reviewer, no simulator. Nothing of it comes from a request. With no library the
old refusal stays; a ``call`` state is refused with why and what to run instead. After a message the
monitor advances a host that sits on a settled synthesize state, so one message reaches the wrap-up.

Interface contract of the doubles: ``_Seams`` replaces ``API.from_definition`` of the launch (the cheap
model is a ``ScriptedRunnerLLM``, ``executors=`` passes through) and ``FSMSynthesizer`` of the launch
(the strong model is a ``ScriptedLLM``; the arguments the launch gave are kept in ``built``). No model,
no network.
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest

from fsm_llm import API
from fsm_llm import synthesis as synthesis_pkg
from fsm_llm.core.fsm_library import LibraryError as CoreLibraryError
from fsm_llm.monitor.constants import SYNTHESIS_MAX_SECONDS
from fsm_llm.monitor.instance_manager import fsm as fsm_mod
from fsm_llm.monitor.server import get_manager
from fsm_llm.monitor.server.support import (
    _LLM_OPERATION_TIMEOUT,
    _raise_http,
)
from fsm_llm.synthesis import FSMSynthesizer
from fsm_llm.synthesis import LibraryError as SynthesisLibraryError
from fsm_llm.testing import ScriptedLLM
from tests.test_fsm_llm_monitor.test_library_routes import _kind_fsm, _serve
from tests.test_fsm_llm_synthesis.conftest import ScriptedRunnerLLM, good_fsm
from tests.test_fsm_llm_synthesis.rig import CONTEXT, REPLIES, make_host

pytestmark = pytest.mark.usefixtures("reset_app")

_HOST = make_host()


class _Seams:
    """What the launch built: the arguments of its ``FSMSynthesizer`` and the two doubles."""

    def __init__(self, compile_replies: list[Any]) -> None:
        self.built: list[dict[str, Any]] = []
        self.api_kwargs: list[dict[str, Any]] = []
        self.cheap = ScriptedRunnerLLM({"answer": "42"}, dict(REPLIES))
        self.strong = ScriptedLLM(compile_replies, model="compiler")


@pytest.fixture
def seams(monkeypatch):
    seams = _Seams([json.dumps(good_fsm())])
    real_from = API.from_definition

    def from_definition(definition, **kwargs):
        seams.api_kwargs.append(kwargs)
        executors = kwargs.get("executors")
        return real_from(definition, llm_interface=seams.cheap, executors=executors)

    def synthesizer(**kwargs):
        seams.built.append(kwargs)
        return FSMSynthesizer(
            seams.strong,
            policy=kwargs.get("policy"),
            library=kwargs.get("library"),
            reviewer=kwargs.get("reviewer"),
            simulator=kwargs.get("simulator"),
        )

    monkeypatch.setattr(fsm_mod.API, "from_definition", from_definition)
    # `_build_api` imports the synthesis package when a host first needs it (D-079): the lookup
    # is then the package attribute
    monkeypatch.setattr(synthesis_pkg, "FSMSynthesizer", synthesizer)
    return seams


@pytest.fixture
def client(tmp_path):
    return _serve(tmp_path / "lib")


def _launch(client, definition=None, **extra):
    return client.post(
        "/api/fsm/launch",
        json={
            "fsm_json": _HOST if definition is None else definition,
            "model": "launch-model",
            **extra,
        },
    )


def _chat(client, instance_id, *messages):
    """Start a conversation and send *messages*; the greeting and each message's response body."""
    started = client.post(
        f"/api/fsm/{instance_id}/start", json={"initial_context": CONTEXT}
    )
    assert started.status_code == 200, started.text
    cid = started.json()["conversation_id"]
    turns = []
    for message in messages:
        resp = client.post(
            f"/api/fsm/{instance_id}/converse",
            json={"conversation_id": cid, "message": message},
        )
        assert resp.status_code == 200, resp.text
        turns.append(resp.json())
    return started.json()["response"], turns


class TestTheLaunchUnderALibrary:
    def test_three_messages_reach_the_hosts_wrap_up_and_the_result_record(
        self, client, seams
    ):
        launched = _launch(client)
        assert launched.status_code == 200, launched.text
        iid = launched.json()["instance_id"]

        greeting, turns = _chat(client, iid, "hi", "the answer is 42")

        assert greeting == "Hello"
        # the second turn obtains the procedure and the child greets in the same call
        assert turns[0]["response"] == "What is the answer?"
        assert turns[0]["is_terminal"] is False
        # the child's last reply, then the host's wrap-up from the SAME message (the step-on)
        assert turns[1]["response"] == "Thanks\nBooked!"
        assert (turns[1]["current_state"], turns[1]["is_terminal"]) == ("booked", True)
        assert len(seams.strong.requests) == 1
        (snapshot,) = client.get(f"/api/fsm/{iid}/conversations").json()
        assert snapshot["context_data"]["answer"] == "42"
        assert snapshot["context_data"]["synthesis_result"]["status"] == "ok"

    def test_a_compile_that_never_passes_routes_to_the_failure_state(
        self, client, seams
    ):
        seams.strong = ScriptedLLM(["not json"] * 6, model="compiler")
        iid = _launch(client).json()["instance_id"]
        _, turns = _chat(client, iid, "hi")
        assert (turns[0]["current_state"], turns[0]["response"]) == ("apology", "Sorry")
        (snapshot,) = client.get(f"/api/fsm/{iid}/conversations").json()
        assert snapshot["context_data"]["synthesis_result"]["status"] == "failed"

    def test_the_procedure_is_stored_under_the_library_synthesis_directory(
        self, client, seams, tmp_path
    ):
        iid = _launch(client).json()["instance_id"]
        _chat(client, iid, "hi")
        assert list((tmp_path / "lib" / "synthesis").rglob("*.json"))
        assert not list((tmp_path / "lib").glob("*.json"))


class TestWhatTheLaunchBuilds:
    def _built(self, client, seams, **extra) -> dict[str, Any]:
        assert _launch(client, **extra).status_code == 200
        (kwargs,) = seams.built
        return kwargs

    def test_the_synthesizer_runs_on_the_launch_model(self, client, seams, monkeypatch):
        monkeypatch.setenv("LLM_MODEL", "env-model")
        assert self._built(client, seams)["model"] == "launch-model"

    def test_the_model_falls_back_to_the_environment(self, client, seams, monkeypatch):
        monkeypatch.setenv("LLM_MODEL", "env-model")
        body = {"fsm_json": _HOST}
        assert client.post("/api/fsm/launch", json=body).status_code == 200
        assert seams.built[0]["model"] == "env-model"
        assert (
            seams.api_kwargs[-1]["model"] == "env-model"
        )  # one model for the host and the compile

    def test_the_policy_is_the_default_one_under_the_route_cap(self, client, seams):
        policy = self._built(client, seams)["policy"]
        assert policy.max_synthesis_seconds == SYNTHESIS_MAX_SECONDS
        assert SYNTHESIS_MAX_SECONDS < _LLM_OPERATION_TIMEOUT
        assert (policy.require_approval, policy.allowed_tools) == (False, frozenset())

    def test_no_reviewer_and_no_simulator(self, client, seams):
        kwargs = self._built(client, seams)
        assert "reviewer" not in kwargs and "simulator" not in kwargs

    def test_the_library_is_the_synthesis_directory_of_the_library(
        self, client, seams, tmp_path
    ):
        library = self._built(client, seams)["library"]
        assert library.root == (tmp_path / "lib" / "synthesis").resolve()

    def test_nothing_of_it_comes_from_the_request(self, client, seams, tmp_path):
        extras = {
            "reviewer": "approve",
            "policy": {"max_synthesis_seconds": 3000, "require_approval": True},
            "executors": ["x"],
            "synthesis_dir": str(tmp_path / "elsewhere"),
            "simulator": True,
        }
        kwargs = self._built(client, seams, **extras)
        assert kwargs["policy"].max_synthesis_seconds == SYNTHESIS_MAX_SECONDS
        assert "reviewer" not in kwargs and "simulator" not in kwargs
        assert kwargs["library"].root == (tmp_path / "lib" / "synthesis").resolve()
        assert not (tmp_path / "elsewhere").exists()

    def test_a_host_with_no_synthesize_state_builds_no_synthesizer(self, client, seams):
        plain = {
            "name": "P",
            "description": "d",
            "initial_state": "a",
            "states": {
                "a": {
                    "id": "a",
                    "description": "a",
                    "purpose": "p",
                    "response_instructions": "Say hi",
                }
            },
        }
        assert _launch(client, plain).status_code == 200
        assert seams.built == []
        assert seams.api_kwargs[0].get("executors") is None


class TestWithoutALibrary:
    def test_the_old_refusal_stays_and_no_synthesizer_is_built(self, seams):
        client = _serve()
        resp = _launch(client)
        assert resp.status_code == 400
        text = resp.json()["detail"]
        assert "'synthesize' state ('solve')" in text and "cannot run" in text
        for python_advice in ("executors=", "targets=", "TargetResolver"):
            assert python_advice not in text
        assert seams.built == [] and get_manager().list_instances(None) == []


class TestACallStateIsRefusedWithTheReason:
    @pytest.mark.parametrize("library", [False, True])
    def test_the_400_names_the_state_the_reason_and_the_remedy(
        self, tmp_path, seams, library
    ):
        client = _serve(tmp_path / "lib" if library else None)
        resp = _launch(client, _kind_fsm("call"))
        assert resp.status_code == 400
        text = resp.json()["detail"]
        assert "'call' state ('work')" in text
        assert "hands the chat to the child" in text
        assert "run loop" in text and "fsm-llm-run" in text
        assert seams.built == [] and get_manager().list_instances(None) == []

    def test_a_host_with_both_kinds_is_refused_as_a_call(self, client, seams):
        host = json.loads(json.dumps(_HOST))
        caller = json.loads(json.dumps(_kind_fsm("call")["states"]["work"]))
        caller["id"] = "caller"
        for edge in caller["transitions"]:
            edge["target_state"] = {"done": "booked", "failed": "apology"}[
                edge["target_state"]
            ]
        caller["call"]["on_failure"] = "apology"
        host["states"]["caller"] = caller
        host["states"]["start"]["transitions"].append(
            {"target_state": "caller", "description": "call", "priority": 5}
        )
        resp = _launch(client, host)
        assert resp.status_code == 400, resp.text
        assert "'call' state ('caller')" in resp.json()["detail"]
        assert get_manager().list_instances(None) == []


class TestTheSynthesisLibraryErrorIsMapped:
    def test_it_is_a_500_with_a_generic_text_and_never_the_path(self):
        from fastapi import HTTPException

        with pytest.raises(HTTPException) as caught:
            _raise_http(
                SynthesisLibraryError("cannot read /secret/dir/rec.json"), "act"
            )
        assert caught.value.status_code == 500
        assert caught.value.detail == "synthesis library error"

    def test_the_core_library_error_keeps_its_own_mapping(self):
        from fastapi import HTTPException

        with pytest.raises(HTTPException) as caught:
            _raise_http(CoreLibraryError("no such FSM", code="not_found"), "act")
        assert (caught.value.status_code, caught.value.detail) == (404, "no such FSM")
        assert not issubclass(SynthesisLibraryError, CoreLibraryError)
        assert not issubclass(CoreLibraryError, SynthesisLibraryError)

    def test_the_two_classes_share_one_root_and_stay_two_classes(self):
        from fsm_llm.core.fsm_library import LibraryFailure

        assert issubclass(CoreLibraryError, LibraryFailure)
        assert issubclass(SynthesisLibraryError, LibraryFailure)
        assert issubclass(CoreLibraryError, ValueError)
        assert not issubclass(SynthesisLibraryError, ValueError)

    def test_the_monitor_loads_no_synthesis_module_until_a_host_needs_one(self):
        """Review of iteration 2, concern 8: `support.py` and `instance_manager/fsm.py` imported
        the synthesis package at module level, so every monitor start loaded it. A fresh process."""
        import subprocess
        import sys

        code = (
            "import sys, fsm_llm.monitor.server, fsm_llm.monitor.__main__;"
            "import fsm_llm.monitor.instance_manager;"
            "print(sorted(m for m in sys.modules if m.startswith('fsm_llm.synthesis')))"
        )
        done = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, timeout=120
        )
        assert done.returncode == 0, done.stderr
        assert done.stdout.strip() == "[]"

    def test_a_synthesis_store_that_is_a_file_is_a_500_at_launch(
        self, client, seams, tmp_path
    ):
        (tmp_path / "lib").mkdir(exist_ok=True)
        (tmp_path / "lib" / "synthesis").write_text("not a directory", encoding="utf-8")
        resp = _launch(client)
        assert resp.status_code == 500
        assert resp.json()["detail"] == "synthesis library error"
        assert str(tmp_path) not in resp.text
        assert get_manager().list_instances(None) == []


class TestTheStepOnAfterAMessage:
    def test_the_synthesize_states_and_their_result_keys_are_read_at_launch(
        self, client, seams
    ):
        host = json.loads(json.dumps(_HOST))
        host["states"]["solve"]["synthesize"]["result_key"] = "made"
        for state in host["states"]["solve"]["transitions"]:
            for cond in state["conditions"]:
                cond["requires_context_keys"] = ["made"]
                cond["logic"] = json.loads(
                    json.dumps(cond["logic"]).replace("synthesis_result", "made")
                )
        iid = _launch(client, host).json()["instance_id"]
        assert get_manager()._get_fsm(iid).synthesize_keys == {"solve": "made"}
        _, turns = _chat(client, iid, "hi", "42")
        assert turns[1]["response"] == "Thanks\nBooked!"  # the custom key was read

    def test_a_host_with_no_synthesize_state_is_answered_untouched(self):
        api = MagicMock()
        inst = SimpleNamespace(api=api, synthesize_keys={})
        assert fsm_mod._step_on(inst, "c", "reply") == "reply"
        assert fsm_mod._step_on(inst, "c", "") == ""
        assert api.mock_calls == []  # not one read of the conversation

    def test_the_step_on_is_bounded_and_stops_on_a_pushed_frame(self):
        api = MagicMock()
        api.has_conversation_ended.return_value = False
        api.get_stack_depth.return_value = 1
        api.get_current_state.return_value = "solve"
        api.get_data.return_value = {"synthesis_result": {"status": "ok"}}
        api.advance.return_value.response = "more"
        inst = SimpleNamespace(api=api, synthesize_keys={"solve": "synthesis_result"})
        assert fsm_mod._step_on(inst, "c", "r") == "\n".join(
            ["r", "more", "more", "more"]
        )
        api.get_stack_depth.return_value = (
            2  # a child frame is on top: not the host's turn
        )
        api.advance.reset_mock()
        assert fsm_mod._step_on(inst, "c", "r") == "r"
        api.advance.assert_not_called()

    @pytest.mark.parametrize("status", ["running", None])
    def test_a_result_that_is_not_final_is_not_stepped_on(self, status):
        api = MagicMock()
        api.has_conversation_ended.return_value = False
        api.get_stack_depth.return_value = 1
        api.get_current_state.return_value = "solve"
        api.get_data.return_value = (
            {"synthesis_result": {"status": status}} if status else {}
        )
        inst = SimpleNamespace(api=api, synthesize_keys={"solve": "synthesis_result"})
        assert fsm_mod._step_on(inst, "c", "r") == "r"
        api.advance.assert_not_called()
