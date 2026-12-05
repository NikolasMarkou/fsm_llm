"""Plan 32019baf steps 23 and 24: the monitor serves a role catalog (``--roles FILE``, ``attach_roles``).

Step 23: the flag (a bad file is one stderr line and exit 1, before the server starts), the attach and
its read-only property, the restart copy of the lifespan (D-055), the ``roles`` key of
``/api/capabilities`` (names only, present only when a catalog is attached, so the capabilities of a
monitor with no catalog are byte for byte what they were) and the new fields of the snapshot models.
Step 24 (the launch) is the second half of this file. No model, no network: the catalog's
connections are ``ScriptedLLM`` doubles and the file's interfaces are never built.
"""

from __future__ import annotations

import json
import sys
from unittest import mock

import pytest
from fastapi.testclient import TestClient

from fsm_llm import RoleCatalog
from fsm_llm.monitor import __main__ as monitor_main
from fsm_llm.monitor.definitions import (
    ConversationSnapshot,
    FSMSnapshot,
    RoleInfo,
    StateInfo,
)
from fsm_llm.monitor.server import app, configure, get_manager
from fsm_llm.testing import ScriptedLLM
from tests.test_fsm_llm_monitor.support import _manager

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
