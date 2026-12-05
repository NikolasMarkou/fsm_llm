"""The monitor Builder and roles (plan 32019baf, step 30, D-018, D-019, D-021).

The Builder offers roles ONLY when the operator attached a catalog at start-up (``--roles FILE``,
``attach_roles``): its agent then holds the names-only facts of that catalog. With no catalog the
Builder is roles-off, as it always was, and no request field (``roles``, ``allow_roles``) can turn
it on. The scripted model is the one of ``test_builder_design.py``; nothing reaches a network.
"""

from __future__ import annotations

import json

import pytest

from fsm_llm import RoleCatalog
from fsm_llm.monitor.definitions import BuilderStartRequest
from fsm_llm.monitor.server import get_manager, routes_builder
from fsm_llm.testing import ScriptedLLM
from tests.test_fsm_llm_monitor.test_builder_design import _Rig

pytestmark = pytest.mark.usefixtures("reset_app")


@pytest.fixture
def rig(tmp_path, monkeypatch):
    r = _Rig(tmp_path, monkeypatch)
    yield r
    routes_builder._builder_sessions.clear()
    routes_builder._builder_busy.clear()
    routes_builder._builder_starting.clear()


_REPLY = {
    "name": "Bot",
    "description": "A bot",
    "roles": [{"name": "clerk", "persona": "Calm.", "model": "fast"}],
    "states": [
        {
            "state_id": "ask",
            "description": "Ask",
            "purpose": "Ask",
            "response_instructions": "Ask for the name",
            "role": "clerk",
        },
        {
            "state_id": "done",
            "description": "Close",
            "purpose": "Close",
            "response_instructions": "Confirm",
        },
    ],
    "transitions": [
        {"from_state": "ask", "target_state": "done", "description": "Name known"}
    ],
}


def _catalog() -> RoleCatalog:
    return RoleCatalog({"strong": ScriptedLLM(["x"]), "fast": ScriptedLLM(["y"])})


def _build(rig, **body):
    rig.script(json.dumps(_REPLY))
    sid = rig.start(**body)["session_id"]
    rig.client.post("/api/builder/send", json={"session_id": sid, "message": "a bot"})
    resp = rig.client.post(
        "/api/builder/send", json={"session_id": sid, "message": "build it"}
    )
    assert resp.status_code == 200, resp.text
    return sid, resp.json()


def _schema(rig) -> str:
    return json.dumps(rig.llm.build_requests()[-1].response_format)


class TestWithACatalog:
    def test_the_agent_holds_the_names_of_the_attached_catalog(self, rig):
        get_manager().attach_roles(_catalog())

        rig.start()

        facts = rig.agents[-1]._roles
        assert facts is not None and facts.connections == ("fast", "strong")
        assert facts.tools == {} and facts.approvals == {}

    def test_the_build_offers_roles_and_writes_them(self, rig):
        get_manager().attach_roles(_catalog())

        _, data = _build(rig)

        schema = json.loads(_schema(rig))
        enum = schema["json_schema"]["schema"]["properties"]["roles"]["items"][
            "properties"
        ]["model"]["enum"]
        assert enum == ["fast", "strong"]
        doc = data["artifact"]
        assert doc["roles"] == {"clerk": {"persona": "Calm.", "model": "fast"}}
        assert doc["states"]["ask"]["role"] == "clerk"

    def test_a_catalog_with_no_connection_offers_roles_without_a_model(self, rig):
        get_manager().attach_roles(RoleCatalog({}))

        rig.start()

        assert rig.agents[-1]._roles is not None
        assert rig.agents[-1]._roles.connections == ()


class TestTheDesignSession:
    """The session the page keeps (plan 32019baf, step 31) gets the same facts as its agent."""

    def test_the_session_holds_the_facts_of_the_attached_catalog(self, rig):
        get_manager().attach_roles(_catalog())

        sid, _ = _build(rig)

        session = routes_builder._builder_sessions[sid][0]
        assert session._roles is not None
        assert session._roles.connections == ("fast", "strong")
        assert session._roles == rig.agents[-1]._roles

    def test_the_session_is_roles_off_with_no_catalog_and_a_request_field_changes_nothing(
        self, rig
    ):
        sid, _ = _build(rig, roles=["clerk"], allow_roles=True)

        assert routes_builder._builder_sessions[sid][0]._roles is None


class TestWithoutACatalog:
    def test_the_agent_is_roles_off_and_the_prompt_has_no_role_text(self, rig):
        _, data = _build(rig)

        assert rig.agents[-1]._roles is None
        assert '"roles"' not in _schema(rig)
        assert "roles" not in data["artifact"]
        assert "role" not in data["artifact"]["states"]["ask"]

    @pytest.mark.parametrize(
        "extra",
        [
            {"roles": ["clerk"]},
            {"allow_roles": True},
            {"roles": {"connections": ["fast"]}, "allow_roles": True},
            {"role_catalog": "/etc/passwd"},
        ],
    )
    def test_a_request_field_never_turns_roles_on(self, rig, extra):
        _, data = _build(rig, **extra)

        assert rig.agents[-1]._roles is None
        assert '"roles"' not in _schema(rig)
        assert "roles" not in data["artifact"]

    def test_the_request_model_has_no_such_field_and_ignores_the_extra(self):
        assert {"roles", "allow_roles", "role_catalog"}.isdisjoint(
            BuilderStartRequest.model_fields
        )
        req = BuilderStartRequest.model_validate({"roles": ["a"], "allow_roles": True})

        assert "roles" not in req.model_dump()

    def test_a_request_field_does_not_widen_an_attached_catalog_either(self, rig):
        get_manager().attach_roles(_catalog())

        rig.start(roles=["other"], allow_roles=False)

        assert rig.agents[-1]._roles.connections == ("fast", "strong")
