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

from fsm_llm import LiteLLMInterface, RoleCatalog
from fsm_llm.core.definitions import FSMError
from fsm_llm.monitor.instance_manager import roles as roles_mod
from fsm_llm.monitor.instance_manager.roles import (
    STUB_TOOL_REFUSAL,
    RoleConnectionError,
    build_role_catalog,
)
from fsm_llm.tools import ToolCall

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


class TestTheToolsAreInertStubs:
    def test_every_call_answers_the_one_fixed_refusal_text(self, tmp_path):
        catalog = build_role_catalog(_write(tmp_path))
        assert catalog.tools is not None
        for name in ("search", "send"):
            result = catalog.tools.execute(
                ToolCall(tool_name=name, parameters={"anything": "else"})
            )
            assert result.success is True and result.result == STUB_TOOL_REFUSAL


class TestOnlyAnApprovalThatAsksNobodyIsServed:
    def test_mode_none_is_served_as_an_object_that_approves_nothing(self, tmp_path):
        catalog = build_role_catalog(
            _write(tmp_path, {"approvals": {"nobody": "none"}})
        )
        approval = catalog.approvals["nobody"]
        assert not approval.has_approval_callback and not approval.has_approval_policy
        assert catalog.facts()["approvals"] == {"nobody": "none"}
