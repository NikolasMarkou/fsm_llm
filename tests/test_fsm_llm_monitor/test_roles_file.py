"""Plan 32019baf step 23: ``build_role_catalog`` turns a data-only role file into the monitor's catalog.

What is pinned: the connections are LAZY (building the catalog constructs no interface and reads no
environment variable; the key is read, by the NAME the file gives, at the first use of its connection),
a missing variable is a clear failure that names the NAME and never a value, the key value is in no
``repr``, no ``facts()`` and no body the monitor serves, the tools are inert stubs that carry the
declared flags, and an approval the monitor cannot serve (it has no approver) is refused when the file
is read. The format itself (inline credentials, unknown fields, duplicate keys) is
``core.verify.role_file``'s own and tested in ``tests/test_fsm_llm/test_role_facts.py``; here only that
the monitor does not loosen it. No network: ``LiteLLMInterface`` is constructed but never called.
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import ClassVar

import pytest
from fastapi.testclient import TestClient
from loguru import logger

from fsm_llm import LiteLLMInterface, RoleCatalog
from fsm_llm.core.definitions import FSMError
from fsm_llm.monitor.instance_manager import roles as roles_mod
from fsm_llm.monitor.instance_manager.roles import (
    STUB_TOOL_REFUSAL,
    RoleConnectionError,
    build_role_catalog,
    first_catalog_need,
)
from fsm_llm.monitor.server import app, configure
from fsm_llm.tools import ToolCall
from tests.test_fsm_llm_monitor.support import _manager

pytestmark = pytest.mark.usefixtures("reset_app")

SENTINEL = "sk-SENTINEL-must-never-leak-0123456789abcdef"
KEY_ENV = "ROLE_TEST_PROVIDER_KEY"

_DOC = {
    "connections": {
        "fast": {
            "model": "ollama_chat/qwen3.5:4b",
            "temperature": 0.2,
            "max_tokens": 800,
            "api_base": "http://localhost:11434",
            "api_key_env": KEY_ENV,
        },
        "strong": {"model": "anthropic/claude-sonnet-4-20250514"},
    },
    "tools": {
        "search": {"requires_approval": False, "read_only": True, "open_world": True},
        "send": {"requires_approval": True, "read_only": False},
    },
    "approvals": {"nobody": "none"},
}


def _write(tmp_path, doc=None, name="roles.json"):
    path = tmp_path / name
    path.write_text(json.dumps(_DOC if doc is None else doc), encoding="utf-8")
    return path


class _Recorder(dict):
    """An environment that records the names read from it."""

    def __init__(self, data=None):
        super().__init__(data or {})
        self.reads: list[str] = []

    def get(self, key, default=None):
        self.reads.append(key)
        return super().get(key, default)


class _FakeInterface(LiteLLMInterface):
    """What the factory built: keeps its arguments, makes no provider call."""

    built: ClassVar[list[dict]] = []

    def __init__(self, **kwargs):
        type(self).built.append(kwargs)
        super().__init__(
            **{k: v for k, v in kwargs.items() if k in {"model", "api_key"}}
        )


@pytest.fixture
def fake_env(monkeypatch):
    """The module's ``os`` and ``LiteLLMInterface`` replaced by recorders; a test sets the variable."""
    env = _Recorder()
    _FakeInterface.built = []
    monkeypatch.setattr(roles_mod, "os", SimpleNamespace(environ=env))
    monkeypatch.setattr(roles_mod, "LiteLLMInterface", _FakeInterface)
    return env


class TestTheCatalogIsBuiltFromTheFile:
    def test_the_connections_tools_and_approvals_are_the_files(self, tmp_path):
        catalog = build_role_catalog(_write(tmp_path))
        assert isinstance(catalog, RoleCatalog)
        assert catalog.facts() == {
            "connections": ["fast", "strong"],
            "tools": {
                "search": {
                    "requires_approval": False,
                    "read_only": True,
                    "open_world": True,
                },
                "send": {
                    "requires_approval": True,
                    "read_only": False,
                    "open_world": None,
                },
            },
            "approvals": {"nobody": "none"},
        }

    def test_a_file_with_no_tool_has_no_registry(self, tmp_path):
        catalog = build_role_catalog(
            _write(tmp_path, {"connections": _DOC["connections"]})
        )
        assert catalog.tools is None and dict(catalog.approvals) == {}

    def test_the_options_of_the_record_reach_the_interface(self, tmp_path, fake_env):
        fake_env[KEY_ENV] = "a-key"
        catalog = build_role_catalog(_write(tmp_path))
        catalog.interface("fast")
        catalog.interface("strong")
        fast, strong = _FakeInterface.built
        assert fast == {
            "model": "ollama_chat/qwen3.5:4b",
            "api_key": "a-key",
            "temperature": 0.2,
            "max_tokens": 800,
            "api_base": "http://localhost:11434",
        }
        assert strong == {
            "model": "anthropic/claude-sonnet-4-20250514",
            "api_key": None,
        }

    def test_a_refused_file_is_a_value_error_naming_neither_content_nor_path(
        self, tmp_path
    ):
        bad = {"connections": {"fast": {"model": "m", "api_key": SENTINEL}}}
        path = _write(tmp_path, bad)
        with pytest.raises(ValueError) as caught:
            build_role_catalog(path)
        text = str(caught.value)
        assert text.startswith("role file:")
        assert SENTINEL not in text and str(tmp_path) not in text

    def test_an_integer_over_the_digit_limit_is_the_one_line_refusal_here_too(
        self, tmp_path
    ):
        """A-05 / C-08, through the monitor's own reader of the file."""
        path = tmp_path / "roles.json"
        digits = "9" * 5000
        path.write_text(
            '{"connections": {"fast": {"model": "m", "max_tokens": ' + digits + "}}}",
            encoding="utf-8",
        )
        with pytest.raises(ValueError) as caught:
            build_role_catalog(path)
        assert str(caught.value) == (
            "role file: the document holds a number too long to read"
        )


class TestTheKeyIsReadLazily:
    def test_building_the_catalog_builds_no_interface_and_reads_no_variable(
        self, tmp_path, fake_env
    ):
        fake_env[KEY_ENV] = SENTINEL
        build_role_catalog(_write(tmp_path))
        assert _FakeInterface.built == [] and fake_env.reads == []

    def test_the_variable_is_read_by_its_name_at_the_first_use_and_only_then(
        self, tmp_path, fake_env
    ):
        catalog = build_role_catalog(_write(tmp_path))
        fake_env[KEY_ENV] = SENTINEL  # set AFTER the catalog was built
        first = catalog.interface("fast")
        assert fake_env.reads == [KEY_ENV]
        assert _FakeInterface.built[0]["api_key"] == SENTINEL
        assert catalog.interface("fast") is first  # cached: not read again
        assert fake_env.reads == [KEY_ENV]

    def test_a_connection_with_no_api_key_env_reads_nothing(self, tmp_path, fake_env):
        catalog = build_role_catalog(_write(tmp_path))
        catalog.interface("strong")
        assert fake_env.reads == []

    @pytest.mark.parametrize("value", [None, "", "   "])
    def test_an_unset_or_blank_variable_fails_naming_the_variable_and_no_value(
        self, tmp_path, fake_env, value
    ):
        if value is not None:
            fake_env[KEY_ENV] = value
        catalog = build_role_catalog(_write(tmp_path))
        lines: list[str] = []
        logger.enable("fsm_llm")
        sink = logger.add(lines.append, level="WARNING", format="{message}")
        try:
            with pytest.raises(FSMError) as caught:
                catalog.interface("fast")
        finally:
            logger.remove(sink)
            logger.disable("fsm_llm")
        # the catalog names the connection and the exception CLASS; the operator's line has the NAME
        assert "'fast'" in str(caught.value)
        assert "RoleConnectionError" in str(caught.value)
        (line,) = [ln for ln in lines if KEY_ENV in ln]
        assert "'fast'" in line and "not set" in line
        assert _FakeInterface.built == []

    def test_the_factory_itself_raises_a_value_error_that_names_the_variable(
        self, tmp_path, fake_env
    ):
        loaded = roles_mod.read_role_file(_write(tmp_path))
        factory = roles_mod._connection_factory("fast", loaded.connections["fast"])
        with pytest.raises(RoleConnectionError, match=KEY_ENV) as caught:
            factory()
        assert isinstance(caught.value, ValueError)

    def test_a_failed_first_use_is_retried_once_the_variable_is_set(
        self, tmp_path, fake_env
    ):
        catalog = build_role_catalog(_write(tmp_path))
        with pytest.raises(FSMError):
            catalog.interface("fast")
        fake_env[KEY_ENV] = SENTINEL
        assert catalog.interface("fast") is not None


class TestTheKeyNeverLeaves:
    def test_it_is_in_no_repr_no_facts_and_no_body_the_monitor_serves(
        self, tmp_path, monkeypatch
    ):
        monkeypatch.setenv(KEY_ENV, SENTINEL)
        catalog = build_role_catalog(_write(tmp_path))
        interface = catalog.interface("fast")  # the real interface, holding the key
        assert isinstance(interface, LiteLLMInterface)
        manager = _manager()
        manager.attach_roles(catalog)
        configure(manager=manager)
        client = TestClient(app)
        bodies = [
            repr(catalog),
            str(catalog),
            json.dumps(catalog.facts()),
            json.dumps(manager.get_capabilities()),
            json.dumps(manager.get_metrics().model_dump(mode="json")),
        ]
        for path in (
            "/api/capabilities",
            "/api/info",
            "/api/metrics",
            "/api/events",
            "/api/logs",
            "/api/instances",
            "/api/conversations",
            "/api/activity",
            "/api/config",
        ):
            resp = client.get(path)
            assert resp.status_code in (200, 401), path
            bodies.append(resp.text)
        assert all(SENTINEL not in body for body in bodies)

    def test_the_stub_tool_text_and_the_file_carry_no_key(self, tmp_path, monkeypatch):
        monkeypatch.setenv(KEY_ENV, SENTINEL)
        text = _write(tmp_path).read_text(encoding="utf-8")
        assert (
            SENTINEL not in text and KEY_ENV in text
        )  # the NAME is in the file, never the value


class TestTheToolsAreInertStubs:
    def test_they_carry_the_declared_flags(self, tmp_path):
        catalog = build_role_catalog(_write(tmp_path))
        assert catalog.tools is not None
        search, send = catalog.tools.get("search"), catalog.tools.get("send")
        assert (search.requires_approval, search.annotations.read_only) == (False, True)
        assert search.annotations.open_world is True
        assert (send.requires_approval, send.annotations.read_only) == (True, False)
        assert send.annotations.open_world is None

    def test_every_call_answers_the_one_fixed_refusal_text(self, tmp_path):
        catalog = build_role_catalog(_write(tmp_path))
        assert catalog.tools is not None
        for name in ("search", "send"):
            result = catalog.tools.execute(
                ToolCall(tool_name=name, parameters={"anything": "else"})
            )
            assert result.success is True and result.result == STUB_TOOL_REFUSAL


class TestOnlyAnApprovalThatAsksNobodyIsServed:
    @pytest.mark.parametrize("mode", ["flagged", "policy"])
    def test_an_approval_that_needs_an_approver_is_refused_at_the_file(
        self, tmp_path, mode
    ):
        path = _write(tmp_path, {"approvals": {"asks": mode}})
        with pytest.raises(ValueError) as caught:
            build_role_catalog(path)
        text = str(caught.value)
        assert "'asks'" in text and mode in text and "no approver" in text

    def test_mode_none_is_served_as_an_object_that_approves_nothing(self, tmp_path):
        catalog = build_role_catalog(
            _write(tmp_path, {"approvals": {"nobody": "none"}})
        )
        approval = catalog.approvals["nobody"]
        assert not approval.has_approval_callback and not approval.has_approval_policy
        assert catalog.facts()["approvals"] == {"nobody": "none"}


class TestFirstCatalogNeed:
    @pytest.mark.parametrize(
        ("roles", "expected"),
        [
            (None, None),
            ({}, None),
            ({"a": {"persona": "p", "instructions": "i", "max_seconds": 3}}, None),
            ({"a": {"tools": []}}, None),
            ({"a": {"model": "fast"}}, ("a", "connection", "fast")),
            ({"a": {"approval": "x"}}, ("a", "approval", "x")),
            ({"a": {"tools": ["t", "u"]}}, ("a", "tool", "t")),
            (
                {"a": {"persona": "p"}, "b": {"model": "m", "approval": "x"}},
                ("b", "connection", "m"),
            ),
            ({"a": "not a mapping"}, None),
        ],
    )
    def test_the_order_is_connection_approval_tool_and_a_persona_needs_nothing(
        self, roles, expected
    ):
        assert first_catalog_need(roles) == expected
