"""Plan 32019baf steps 23 and 24: the monitor serves a role catalog (``--roles FILE``, ``attach_roles``).

Step 23: the flag (a bad file is one stderr line and exit 1, before the server starts), the attach and
its read-only property, the restart copy of the lifespan (D-055), the ``roles`` key of
``/api/capabilities`` (names only, present only when a catalog is attached, so the capabilities of a
monitor with no catalog are byte for byte what they were) and the new fields of the snapshot models.
Step 24 (the launch) is the second half of this file. No model, no network: the catalog's
connections are ``ScriptedLLM`` doubles and the file's interfaces are never built.
"""

from __future__ import annotations

import copy
import json
import sys
from unittest import mock

import pytest
from fastapi.testclient import TestClient

from fsm_llm import API, RoleCatalog
from fsm_llm.core.definitions import MissingExecutorError
from fsm_llm.monitor import __main__ as monitor_main
from fsm_llm.monitor.definitions import (
    ConversationSnapshot,
    FSMSnapshot,
    RoleInfo,
    StateInfo,
)
from fsm_llm.monitor.instance_manager import agent as agent_mod
from fsm_llm.monitor.instance_manager import fsm as fsm_mod
from fsm_llm.monitor.instance_manager.roles import (
    build_role_catalog,
    role_error_text,
)
from fsm_llm.monitor.server import app, configure, get_manager
from fsm_llm.testing import ScriptedLLM
from tests.test_fsm_llm_monitor.support import QuickAgent, _manager
from tests.test_fsm_llm_monitor.test_agent_types import _doc, _user_registry, _write
from tests.test_fsm_llm_monitor.test_library_routes import _kind_fsm

pytestmark = pytest.mark.usefixtures("reset_app")

KEY_ENV = "ROLE_WIRING_KEY"


def _catalog() -> RoleCatalog:
    return RoleCatalog({"strong": ScriptedLLM(["x"]), "fast": ScriptedLLM(["y"])})


def _file(tmp_path, doc=None):
    path = tmp_path / "roles.json"
    path.write_text(
        json.dumps(
            doc
            or {
                "connections": {
                    "fast": {"model": "ollama_chat/m", "api_key_env": KEY_ENV},
                    "strong": {"model": "anthropic/claude-sonnet-4-20250514"},
                }
            }
        ),
        encoding="utf-8",
    )
    return path


class TestAttach:
    def test_there_is_no_catalog_until_one_is_attached(self):
        assert _manager().roles is None

    def test_an_attached_catalog_is_read_back_as_the_same_object(self):
        manager, catalog = _manager(), _catalog()
        manager.attach_roles(catalog)
        assert manager.roles is catalog

    def test_the_property_is_read_only(self):
        with pytest.raises(AttributeError):
            _manager().roles = _catalog()  # type: ignore[misc]

    @pytest.mark.parametrize("bad", [None, {"a": ScriptedLLM(["x"])}, "fast", 1])
    def test_only_a_role_catalog_is_taken(self, bad):
        manager = _manager()
        with pytest.raises(TypeError):
            manager.attach_roles(bad)
        assert manager.roles is None


class TestCapabilities:
    def test_a_monitor_with_no_catalog_answers_the_capabilities_it_always_did(self):
        caps = _manager().get_capabilities()
        assert set(caps) == {"fsm", "workflows", "agents", "agent_types"}

    def test_an_attached_catalog_adds_its_connection_names_sorted_and_nothing_else(
        self,
    ):
        manager = _manager()
        manager.attach_roles(_catalog())
        assert manager.get_capabilities()["roles"] == ["fast", "strong"]

    def test_the_route_answers_the_names(self):
        manager = _manager()
        manager.attach_roles(_catalog())
        configure(manager=manager)
        body = TestClient(app).get("/api/capabilities").json()
        assert body["roles"] == ["fast", "strong"]
        assert body["fsm"] is True

    def test_the_route_has_no_roles_key_without_a_catalog(self):
        configure(manager=_manager())
        assert "roles" not in TestClient(app).get("/api/capabilities").json()


class TestARestartKeepsTheCatalog:
    def test_the_lifespan_copies_it_to_the_fresh_manager(self):
        manager, catalog = _manager(), _catalog()
        manager.attach_roles(catalog)
        configure(manager=manager)
        manager.close()
        with TestClient(app) as client:  # the lifespan replaces the closed manager
            assert get_manager() is not manager
            assert get_manager().roles is catalog
            assert client.get("/api/capabilities").json()["roles"] == ["fast", "strong"]

    def test_a_manager_with_no_catalog_stays_without_one(self):
        manager = _manager()
        configure(manager=manager)
        manager.close()
        with TestClient(app):
            assert get_manager().roles is None


class TestTheFlag:
    def _run(self, monkeypatch, *args):
        import uvicorn

        monkeypatch.setattr(sys, "argv", ["fsm-llm-monitor", "--no-browser", *args])
        monkeypatch.setattr(
            uvicorn.Server, "run", mock.Mock(side_effect=KeyboardInterrupt)
        )
        with pytest.raises(SystemExit) as stop:
            monitor_main.main_cli()
        return stop.value.code

    def test_a_file_is_attached_as_a_catalog_that_reads_no_key_yet(
        self, tmp_path, monkeypatch
    ):
        monkeypatch.delenv(KEY_ENV, raising=False)
        self._run(monkeypatch, "--roles", str(_file(tmp_path)))
        catalog = get_manager().roles
        assert isinstance(catalog, RoleCatalog)
        assert catalog.facts()["connections"] == ["fast", "strong"]
        assert catalog.built_interfaces() == ()  # nothing was built, no key was read

    def test_no_flag_means_no_catalog(self, monkeypatch):
        self._run(monkeypatch)
        assert get_manager().roles is None

    @pytest.mark.parametrize(
        "make",
        [
            lambda tmp: tmp / "missing.json",
            lambda tmp: tmp,
            lambda tmp: _bad(tmp, "{not json"),
            lambda tmp: _bad(
                tmp, json.dumps({"connections": {"a": {"model": "m", "api_key": "k"}}})
            ),
            lambda tmp: _bad(tmp, json.dumps({"approvals": {"a": "flagged"}})),
        ],
        ids=["missing", "directory", "not-json", "inline-key", "unservable-approval"],
    )
    def test_a_bad_file_is_one_stderr_line_and_exit_1(
        self, tmp_path, monkeypatch, capsys, make
    ):
        target = make(tmp_path)
        assert self._run(monkeypatch, "--roles", str(target)) == 1
        err = capsys.readouterr().err
        assert "--roles" in err and "role file" in err
        assert len(err.strip().splitlines()) == 1
        assert str(tmp_path) not in err  # the path is never echoed
        assert get_manager().roles is None

    def test_a_bad_file_stops_before_the_server_starts(self, tmp_path, monkeypatch):
        import uvicorn

        run = mock.Mock()
        monkeypatch.setattr(uvicorn.Server, "run", run)
        monkeypatch.setattr(
            sys, "argv", ["fsm-llm-monitor", "--no-browser", "--roles", str(tmp_path)]
        )
        with pytest.raises(SystemExit) as stop:
            monitor_main.main_cli()
        assert stop.value.code == 1
        run.assert_not_called()


def _bad(tmp, text):
    path = tmp / "bad.json"
    path.write_text(text, encoding="utf-8")
    return path


class TestTheSnapshotModels:
    def test_a_conversation_snapshot_and_a_state_have_no_role_by_default(self):
        assert ConversationSnapshot(conversation_id="c").role is None
        assert StateInfo(state_id="s").role is None
        assert FSMSnapshot().roles == []

    def test_a_snapshot_with_no_role_dumps_with_neither_key_so_its_bytes_do_not_move(
        self,
    ):
        state = StateInfo(state_id="s").model_dump()
        assert "role" not in state
        # step 39.11 (A-04): the conversation snapshot too, in a dump and in the JSON of a route
        conversation = ConversationSnapshot(conversation_id="c")
        assert "role" not in conversation.model_dump()
        assert "role" not in conversation.model_dump_json()
        assert (
            ConversationSnapshot(conversation_id="c", role="r").model_dump()["role"]
            == "r"
        )
        assert "roles" not in FSMSnapshot(states=[StateInfo(state_id="s")]).model_dump()
        assert StateInfo(state_id="s", role="r").model_dump()["role"] == "r"
        named = FSMSnapshot(roles=[RoleInfo(name="r")]).model_dump()
        assert [r["name"] for r in named["roles"]] == ["r"]

    def test_a_role_info_holds_names_and_flags(self):
        info = RoleInfo(
            name="writer",
            persona="Writes",
            connection="strong",
            tools=["search"],
            approval="nobody",
            scope=["topic"],
            max_seconds=30.0,
        )
        assert info.model_dump() == {
            "name": "writer",
            "persona": "Writes",
            "connection": "strong",
            "tools": ["search"],
            "approval": "nobody",
            "scope": ["topic"],
            "max_seconds": 30.0,
        }

    def test_the_persona_is_one_line_stripped_of_controls_and_clipped_to_200(self):
        info = RoleInfo(name="r", persona="\x1b[31mred\x00\nline​" + "x" * 500)
        assert info.persona is not None
        assert len(info.persona) == 200
        assert info.persona.startswith("red line")
        assert not any(ch in info.persona for ch in "\x1b\x00\n​")

    @pytest.mark.parametrize("blank", ["", "   \n", "\x00\x1b"])
    def test_a_blank_persona_is_none(self, blank):
        assert RoleInfo(name="r", persona=blank).persona is None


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
            "purpose": "Begin",
            "response_instructions": "Greet the user",
            "transitions": [
                {"target_state": "draft", "description": "go", "priority": 100}
            ],
        },
        "draft": {
            "id": "draft",
            "description": "Write",
            "purpose": "Write a draft",
            "role": "writer",
            "response_instructions": "Write the draft",
        },
    },
}
_CALM = {
    **_PIPELINE,
    "roles": {"calm": {"persona": "Calm and brief", "instructions": "Keep it short"}},
    "states": {
        **_PIPELINE["states"],
        "draft": {
            **_PIPELINE["states"]["draft"],
            "role": "calm",
        },
    },
}
_PINNED_CALL_TEXT = (
    "this FSM has a 'call' state ('work'), which the monitor cannot run: a call hands the "
    "chat to the child and the next messages drive it, and a strategy is built for a run "
    "loop, not a chat; run the target with fsm-llm-run or as a workflow step"
)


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


class TestAPersonaOnlyRoleNeedsNoCatalog:
    def test_it_launches_and_the_conversation_names_the_role_of_its_state(self, base):
        client, manager = _serve()
        resp = _launch(client, _CALM)
        assert resp.status_code == 200, resp.text
        (managed,) = [i for i in manager._instances.values()]
        assert managed.state_roles == {"draft": "calm"}
        conversation_id, greeting = manager.start_conversation(managed.instance_id)
        assert greeting == "Hello."
        (snap,) = manager.get_fsm_conversations(managed.instance_id)
        assert snap.role is None  # the greeting state wears none
        manager.send_message(managed.instance_id, conversation_id, "go")
        (snap,) = manager.get_fsm_conversations(managed.instance_id)
        assert (snap.current_state, snap.role) == ("draft", "calm")
        body = client.get(f"/api/conversations/{conversation_id}").json()
        assert body["role"] == "calm"

    def test_a_definition_with_no_role_launches_as_before_with_no_state_roles(
        self, base
    ):
        plain = copy.deepcopy(_PIPELINE)
        del plain["roles"], plain["states"]["draft"]["role"]
        client, manager = _serve()
        assert _launch(client, plain).status_code == 200
        (managed,) = list(manager._instances.values())
        assert managed.state_roles == {}


class TestARoleThatNamesAConnection:
    def test_with_no_catalog_the_launch_is_a_400_in_dashboard_words(self, base):
        client, manager = _serve()
        resp = _launch(client, _PIPELINE)
        assert resp.status_code == 400
        text = resp.json()["detail"]
        assert text.startswith(
            "this FSM has role 'writer' that names connection 'writer'; "
            "start the monitor with --roles FILE"
        )
        assert "(state 'draft')" in text
        for python_advice in ("RoleCatalog", "roles=", "API(", "Python"):
            assert python_advice not in text
        assert manager.list_instances(None) == []

    def test_a_catalog_that_lacks_the_name_is_a_400_naming_the_name(self, base):
        client, manager = _serve(RoleCatalog({"other": ScriptedLLM()}))
        resp = _launch(client, _PIPELINE)
        assert resp.status_code == 400
        assert resp.json()["detail"] == (
            "role 'writer' names connection 'writer' that the --roles file does not define"
        )
        assert manager.list_instances(None) == []

    def test_with_the_catalog_the_role_state_is_answered_by_its_own_connection(
        self, base
    ):
        writer = ScriptedLLM(responses={"draft": "A draft."})
        client, manager = _serve(RoleCatalog({"writer": writer}))
        assert _launch(client, _PIPELINE).status_code == 200
        (managed,) = list(manager._instances.values())
        assert managed.state_roles == {"draft": "writer"}
        conversation_id, _ = manager.start_conversation(managed.instance_id)
        reply = manager.send_message(managed.instance_id, conversation_id, "go")
        assert reply["response"] == "A draft."
        assert len(writer.calls("generate_response")) == 1
        assert len(base.calls("generate_response")) == 1  # the greeting only
        (snap,) = manager.get_fsm_conversations(managed.instance_id)
        assert snap.role == "writer"

    def test_the_monitors_own_file_catalog_serves_the_same_launch(
        self, base, tmp_path, monkeypatch
    ):
        monkeypatch.delenv("ROLE_WIRING_KEY", raising=False)
        catalog = build_role_catalog(_file(tmp_path))
        client, _ = _serve(catalog)
        # the connection is only named: building the launch builds no interface and reads no key
        assert (
            _launch(
                client, {**_PIPELINE, "roles": {"writer": {"model": "fast"}}}
            ).status_code
            == 200
        )
        assert catalog.built_interfaces() == ()

    def test_the_catalog_is_taken_from_the_manager_at_launch_not_before(self, base):
        client, manager = _serve()
        assert _launch(client, _PIPELINE).status_code == 400
        manager.attach_roles(
            RoleCatalog({"writer": ScriptedLLM(responses={"draft": "x"})})
        )
        assert _launch(client, _PIPELINE).status_code == 200


class TestACallStateThatWearsARole:
    def _call_fsm(self, role="calm"):
        data = _kind_fsm("call")
        data["roles"] = {"calm": {"persona": "Calm"}}
        data["states"]["work"]["role"] = role
        return data

    def test_the_d034_text_is_first_and_unchanged_and_one_clause_names_the_role(self):
        client, manager = _serve()
        text = _launch(client, self._call_fsm()).json()["detail"]
        assert text.startswith(_PINNED_CALL_TEXT)
        assert text == (
            _PINNED_CALL_TEXT
            + " (the state wears role 'calm', which is shown and checked, not run)"
        )
        assert manager.list_instances(None) == []

    def test_a_call_state_with_no_role_keeps_the_d034_text_byte_for_byte(self):
        client, _ = _serve()
        text = _launch(client, _kind_fsm("call")).json()["detail"]
        assert text == _PINNED_CALL_TEXT

    def test_a_catalog_changes_neither_text(self):
        client, _ = _serve(RoleCatalog({"writer": ScriptedLLM()}))
        assert _launch(client, _kind_fsm("call")).json()["detail"] == _PINNED_CALL_TEXT
        assert (
            _launch(client, self._call_fsm())
            .json()["detail"]
            .startswith(_PINNED_CALL_TEXT)
        )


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

    def test_the_roles_table_is_names_and_flags_never_an_instruction_text(self):
        data = copy.deepcopy(_PIPELINE)
        secret = "INSTRUCTIONS-SENTINEL"
        data["roles"]["writer"].update(
            {
                "persona": "\x1b[31mWrites\x00 " + "p" * 400,
                "instructions": secret,
                "context_scope": {"read_keys": ["topic"]},
                "max_seconds": 30,
            }
        )
        body = self._body(data)
        (role,) = body["roles"]
        assert role["name"] == "writer" and role["connection"] == "writer"
        assert role["scope"] == ["topic"] and role["max_seconds"] == 30.0
        assert role["tools"] is None and role["approval"] is None
        assert len(role["persona"]) == 200 and "\x1b" not in role["persona"]
        assert secret not in json.dumps(body)
        roles_of_states = {s["state_id"]: s.get("role") for s in body["states"]}
        assert roles_of_states == {"start": None, "draft": "writer"}

    def test_a_definition_with_no_role_has_exactly_the_old_body(self):
        plain = {
            "name": "P",
            "initial_state": "a",
            "states": {"a": {"id": "a", "description": "d", "purpose": "p"}},
        }
        body = self._body(plain)
        assert "roles" not in body
        assert body["states"] == [
            {
                "state_id": "a",
                "description": "d",
                "purpose": "p",
                "is_initial": True,
                "is_terminal": True,
                "transition_count": 0,
                "transitions": [],
            }
        ]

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

    def test_the_row_says_which_agent_needs_a_catalog(self, tmp_path, monkeypatch):
        rows = {
            r["id"]: r for r in self._manager_with(tmp_path, monkeypatch).agent_types()
        }
        assert rows["user.roled"]["needs_roles"] is True
        assert rows["user.calm"]["needs_roles"] is False  # a persona needs no catalog
        assert rows["debate"]["needs_roles"] is False
        assert rows["user.roled"]["launchable"] is True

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

    def test_with_a_catalog_create_agent_gets_it(self, tmp_path, monkeypatch):
        catalog = RoleCatalog({"strong": ScriptedLLM()})
        manager = self._manager_with(tmp_path, monkeypatch, catalog=catalog)
        calls = self._spy(monkeypatch)
        manager.launch_agent(agent_type="user.roled", task="t").thread.join(10)
        ((pattern, kwargs),) = calls
        assert pattern == "user.roled" and kwargs["roles"] is catalog

    def test_a_roleless_agent_gets_no_roles_keyword_even_with_a_catalog(
        self, tmp_path, monkeypatch
    ):
        catalog = RoleCatalog({"strong": ScriptedLLM()})
        manager = self._manager_with(tmp_path, monkeypatch, catalog=catalog)
        calls = self._spy(monkeypatch)
        for agent_type in ("debate", "user.calm"):
            manager.launch_agent(agent_type=agent_type, task="t").thread.join(10)
        assert [c[0] for c in calls] == ["debate", "user.calm"]
        assert all("roles" not in kwargs for _, kwargs in calls)
