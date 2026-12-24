"""Plan 32019baf steps 23 and 24: the monitor serves a role catalog (``--roles FILE``, ``attach_roles``)."""

from __future__ import annotations

import copy
import json

import pytest
from fastapi.testclient import TestClient

from fsm_llm import API, RoleCatalog
from fsm_llm.core.definitions import MissingExecutorError
from fsm_llm.testing import ScriptedLLM
from fsm_llm_monitor.instance_manager import agent as agent_mod
from fsm_llm_monitor.instance_manager import fsm as fsm_mod
from fsm_llm_monitor.instance_manager.roles import (
    role_error_text,
)
from fsm_llm_monitor.server import app, configure, get_manager
from tests.test_fsm_llm_monitor.support import (
    QuickAgent,
    _manager,
    run_main_cli,
)
from tests.test_fsm_llm_monitor.test_agent_types import _doc, _user_registry, _write

pytestmark = pytest.mark.usefixtures("reset_app")


def _catalog() -> RoleCatalog:
    return RoleCatalog({"strong": ScriptedLLM(["x"]), "fast": ScriptedLLM(["y"])})


def test_the_roles_flag_attaches_the_catalog_and_reads_no_key(tmp_path, monkeypatch):
    monkeypatch.delenv("ROLE_WIRING_KEY", raising=False)
    fast = {"model": "ollama_chat/m", "api_key_env": "ROLE_WIRING_KEY"}
    path = tmp_path / "roles.json"
    path.write_text(json.dumps({"connections": {"fast": fast}}), encoding="utf-8")
    run_main_cli(monkeypatch, "--roles", str(path))
    catalog = get_manager().roles
    assert catalog.facts()["connections"] == ["fast"]
    assert catalog.built_interfaces() == ()  # a key is read at the first use


# ---------------------------------------------------------------------------------------------
# Step 24: the launch
# ---------------------------------------------------------------------------------------------

_PIPELINE = {
    "name": "Pipeline",
    "description": "A greeting, then a draft written by a role",
    "initial_state": "start",
    "roles": {
        "writer": {"model": "writer", "persona": "A careful writer"},
    },
    "states": {
        "start": {
            "id": "start",
            "description": "Greet",
            "conversation": {
                "purpose": "Begin",
                "response_instructions": "Greet the user",
            },
            "transitions": [
                {"target_state": "draft", "description": "go", "priority": 100}
            ],
        },
        "draft": {
            "id": "draft",
            "description": "Write",
            "conversation": {
                "purpose": "Write a draft",
                "response_instructions": "Write the draft",
            },
            "role": "writer",
        },
    },
}


@pytest.fixture
def base(monkeypatch):
    """The launch's own interface is a double (and ``roles=`` still reaches ``API``)."""
    llm = ScriptedLLM(responses={"start": "Hello.", "draft": "from the base"})
    real = API.from_definition

    def from_definition(definition, **kwargs):
        kwargs.pop("model", None)
        kwargs.pop("temperature", None)
        return real(definition, llm_interface=llm, **kwargs)

    monkeypatch.setattr(fsm_mod.API, "from_definition", from_definition)
    return llm


def _launch(client, data, **extra):
    return client.post(
        "/api/fsm/launch", json={"fsm_json": data, "model": "m", **extra}
    )


def _serve(catalog=None):
    manager = _manager()
    if catalog is not None:
        manager.attach_roles(catalog)
    configure(manager=manager)
    return TestClient(app), manager


class TestAnFsmWhoseStateWearsARole:
    def test_a_persona_only_role_needs_no_catalog(self, base):
        calm = copy.deepcopy(_PIPELINE)
        calm["roles"] = {"writer": {"persona": "Calm"}}
        client, manager = _serve()
        assert _launch(client, calm).status_code == 200
        (managed,) = manager._instances.values()
        conversation_id, _ = manager.start_conversation(managed.instance_id)
        assert (
            client.get(f"/api/conversations/{conversation_id}").json().get("role")
            is None
        )
        manager.send_message(managed.instance_id, conversation_id, "go")
        body = client.get(f"/api/conversations/{conversation_id}").json()
        assert (body["current_state"], body["role"]) == ("draft", "writer")

    @pytest.mark.parametrize(
        ("catalog", "text"),
        [
            (None, "start the monitor with --roles FILE"),
            ({"other": ScriptedLLM()}, "that the --roles file does not define"),
        ],
        ids=["no-catalog", "no-connection"],
    )
    def test_a_connection_nobody_defines_refuses_the_launch(self, base, catalog, text):
        client, manager = _serve(catalog and RoleCatalog(catalog))
        resp = _launch(client, _PIPELINE)
        assert resp.status_code == 400
        assert "'writer'" in resp.json()["detail"] and text in resp.json()["detail"]
        assert manager.list_instances(None) == []

    def test_the_role_state_is_answered_by_its_own_connection(self, base):
        writer = ScriptedLLM(responses={"draft": "A draft."})
        client, manager = _serve(RoleCatalog({"writer": writer}))
        assert _launch(client, _PIPELINE).status_code == 200
        (managed,) = manager._instances.values()
        conversation_id, _ = manager.start_conversation(managed.instance_id)
        reply = manager.send_message(managed.instance_id, conversation_id, "go")
        assert reply["response"] == "A draft."
        assert len(base.calls("generate_response")) == 1  # the greeting only


class TestTheWordsOfARoleRefusal:
    @staticmethod
    def _error(**details):
        return MissingExecutorError(
            "core text", state_id="s", kind="conversation", details=details
        )

    def test_every_missing_kind_has_dashboard_words_and_no_python_advice(self):
        cases = {
            (
                "catalog",
                "connection",
            ): "this FSM has role 'r' that names connection 'x'; "
            "start the monitor with --roles FILE (state 's')",
            (
                "connection",
                None,
            ): "role 'r' names connection 'x' that the --roles file does not define",
            (
                "tool",
                None,
            ): "role 'r' names tool 'x' that the --roles file does not define",
            (
                "approval",
                None,
            ): "role 'r' names approval 'x' that the --roles file does not define",
            (
                "approval_for_tool",
                None,
            ): "role 'r' holds tool 'x' that needs approval, and no approval "
            "of the --roles file approves it (the monitor has no approver)",
        }
        for (missing, needs), expected in cases.items():
            details = {"role": "r", "missing": missing, "name": "x"}
            if needs:
                details["needs"] = needs
            assert role_error_text(self._error(**details)) == expected

    def test_an_error_that_names_no_role_is_not_a_role_refusal(self):
        assert role_error_text(self._error()) is None
        assert role_error_text(ValueError("x")) is None


class TestTheSnapshotOfADefinition:
    def _body(self, data):
        configure(manager=_manager())
        return TestClient(app).post("/api/fsm/load", json=data).json()

    def test_a_malformed_roles_table_is_ignored_not_a_failure(self):
        data = copy.deepcopy(_PIPELINE)
        data["roles"] = {
            "a": "text",
            "b": {"tools": [1], "model": 3, "max_seconds": True},
        }
        (role,) = self._body(data)["roles"]
        assert role == {
            "name": "b",
            "persona": None,
            "connection": None,
            "tools": None,
            "approval": None,
            "scope": None,
            "max_seconds": None,
        }


class TestAnAgentWhoseFsmHoldsARole:
    def _manager_with(self, tmp_path, monkeypatch, *, catalog=None):
        monkeypatch.setenv("LLM_MODEL", "stub/double")
        roled = _doc("user.roled", "debate")
        fsm = roled["body"]["fsm"]
        fsm["roles"] = {"judge": {"persona": "A strict judge", "model": "strong"}}
        fsm["states"]["judge"]["role"] = "judge"
        _write(tmp_path, "roled.json", roled)
        calm = _doc("user.calm", "debate")
        calm["body"]["fsm"]["roles"] = {"judge": {"persona": "A strict judge"}}
        calm["body"]["fsm"]["states"]["judge"]["role"] = "judge"
        _write(tmp_path, "calm.json", calm)
        manager = _manager()
        manager.attach_executables(_user_registry(tmp_path))
        if catalog is not None:
            manager.attach_roles(catalog)
        return manager

    def _spy(self, monkeypatch):
        calls = []

        def spy(pattern, **kwargs):
            calls.append((pattern, kwargs))
            return QuickAgent()

        monkeypatch.setattr(agent_mod, "create_agent", spy)
        return calls

    def test_with_no_catalog_the_launch_is_refused_in_words_and_starts_nothing(
        self, tmp_path, monkeypatch
    ):
        manager = self._manager_with(tmp_path, monkeypatch)
        calls = self._spy(monkeypatch)
        with pytest.raises(ValueError) as caught:
            manager.launch_agent(agent_type="user.roled", task="t")
        assert str(caught.value) == (
            "this agent has role 'judge' that names connection 'strong'; "
            "start the monitor with --roles FILE"
        )
        assert calls == [] and manager.list_instances(None) == []
