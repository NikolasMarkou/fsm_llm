"""Plan 276ef57a iteration 2, step 16.3 (D-035, D-034, D-062): the monitor launches a host FSM with a
``synthesize`` state under ``--library``, and refuses a ``call`` state with the reason.

With a library attached the launch registers ONE ``SynthesisRegistry`` built in server code: the
launch model, an ``FSMLibrary`` at ``DIR/synthesis``, the default policy with ``max_synthesis_seconds``
under the route cap, no reviewer, no simulator. Nothing of it comes from a request. With no library the
old refusal stays; a ``call`` state is refused with why and what to run instead. After a message the
monitor advances a host that sits on a settled synthesize state, so one message reaches the wrap-up.

Interface contract of the doubles: ``_Seams`` replaces ``API.from_definition`` of the launch (the cheap
model is a ``ScriptedRunnerLLM``, ``targets=`` and ``tools=`` pass through) and ``SynthesisRegistry`` of the launch
(the strong model is a ``ScriptedLLM``; the arguments the launch gave are kept in ``built``). No model,
no network.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from fsm_llm import API
from fsm_llm import synthesis as synthesis_pkg
from fsm_llm.core.fsm_library import LibraryError as CoreLibraryError
from fsm_llm.synthesis import LibraryError as SynthesisLibraryError
from fsm_llm.synthesis import SynthesisRegistry
from fsm_llm.testing import ScriptedLLM
from fsm_llm_monitor.instance_manager import fsm as fsm_mod
from fsm_llm_monitor.server import get_manager
from fsm_llm_monitor.server.support import (
    _raise_http,
)
from tests.test_fsm_llm_monitor.test_library_routes import _serve
from tests.test_fsm_llm_synthesis.conftest import ScriptedRunnerLLM, good_fsm
from tests.test_fsm_llm_synthesis.rig import CONTEXT, REPLIES, make_host

pytestmark = pytest.mark.usefixtures("reset_app")

_HOST = make_host()


class _Seams:
    """What the launch built: the arguments of its ``SynthesisRegistry`` and the two doubles."""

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
        options = {k: kwargs[k] for k in ("targets", "tools") if k in kwargs}
        return real_from(definition, llm_interface=seams.cheap, **options)

    def registry(**kwargs):
        seams.built.append(kwargs)
        return SynthesisRegistry(
            seams.strong,
            policy=kwargs.get("policy"),
            library=kwargs.get("library"),
            reviewer=kwargs.get("reviewer"),
            simulator=kwargs.get("simulator"),
        )

    monkeypatch.setattr(fsm_mod.API, "from_definition", from_definition)
    # `_build_api` imports the synthesis package when a host first needs it (D-079): the lookup
    # is then the package attribute
    monkeypatch.setattr(synthesis_pkg, "SynthesisRegistry", registry)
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
    def test_a_compile_that_never_passes_routes_to_the_failure_state(
        self, client, seams
    ):
        seams.strong = ScriptedLLM(["not json"] * 6, model="compiler")
        iid = _launch(client).json()["instance_id"]
        _, turns = _chat(client, iid, "hi")
        assert (turns[0]["current_state"], turns[0]["response"]) == ("apology", "Sorry")
        (snapshot,) = client.get(f"/api/fsm/{iid}/conversations").json()
        assert snapshot["context_data"]["synthesis_result"]["status"] == "failed"


class TestWhatTheLaunchBuilds:
    def _built(self, client, seams, **extra) -> dict[str, Any]:
        assert _launch(client, **extra).status_code == 200
        (kwargs,) = seams.built
        return kwargs


class TestWithoutALibrary:
    def test_the_old_refusal_stays_and_no_registry_is_built(self, seams):
        client = _serve()
        resp = _launch(client)
        assert resp.status_code == 400
        text = resp.json()["detail"]
        assert "'synthesize' state ('solve')" in text and "cannot run" in text
        for python_advice in ("executors=", "targets=", "TargetResolver"):
            assert python_advice not in text
        assert seams.built == [] and get_manager().list_instances(None) == []


class TestACallStateIsRefusedWithoutARegistry:
    """With no library and no ``--executables`` there is nowhere to resolve a target (plan
    b437dce8 step 31: with one, the state runs, ``test_runs_view.py``)."""


class TestTheSynthesisLibraryErrorIsMapped:
    def test_the_core_library_error_keeps_its_own_mapping(self):
        from fastapi import HTTPException

        with pytest.raises(HTTPException) as caught:
            _raise_http(CoreLibraryError("no such FSM", code="not_found"), "act")
        assert (caught.value.status_code, caught.value.detail) == (404, "no such FSM")
        assert not issubclass(SynthesisLibraryError, CoreLibraryError)
        assert not issubclass(CoreLibraryError, SynthesisLibraryError)
