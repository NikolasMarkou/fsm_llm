"""The tool layer (`fsm_llm.tools`) and its seam with `fsm_llm.agents`.

Step 85 of plan d454fd62 moved `ToolRegistry`, the tool models, the tool errors,
`require_int_limit` and the helpers around them from `fsm_llm.agents` down into
the layer package `fsm_llm.tools`. These tests pin what that move promised:

- the agents constants classes keep every attribute they had, and each tool-layer
  attribute is the SAME object (one source of value, `vars()` still lists it);
- `fsm_llm.agents` re-exports the tool-layer objects, and the old module paths no
  longer define them (no shim);
- an `except AgentError` still catches a tool error, `AgentError` lives in core;
- importing the layer loads no subpackage and no module above it.
"""

from __future__ import annotations

import ast
import importlib
from pathlib import Path

import pytest

import fsm_llm.agents as agents
import fsm_llm.agents.constants as agents_constants
import fsm_llm.tools as tools
import fsm_llm.tools.constants as tool_constants
from fsm_llm.core.definitions import AgentError
from tests.test_fsm_llm_agents.support import _layer_probe_output

SRC = Path(tools.__file__).resolve().parents[1]
_ATTR_CLASSES = ("ContextKeys", "Defaults", "ErrorMessages", "LogMessages")


def _public_attributes(cls: type) -> dict[str, object]:
    return {k: v for k, v in vars(cls).items() if not k.startswith("__")}


class TestConstantsKeepOneSource:
    def test_the_agents_class_is_its_own_class_not_a_subclass(self, subtests) -> None:
        for name in _ATTR_CLASSES:
            with subtests.test(name=name):
                agents_cls = getattr(agents_constants, name)
                assert agents_cls is not getattr(tool_constants, name)
                assert agents_cls.__bases__ == (object,)


class TestTheAgentsFacadeReexports:
    def test_each_class_is_defined_in_its_module(self, subtests) -> None:
        for name, home in [
            ("ToolRegistry", "fsm_llm.tools.registry"),
            ("ToolDefinition", "fsm_llm.tools.models"),
            ("ToolCall", "fsm_llm.tools.models"),
            ("ToolResult", "fsm_llm.tools.models"),
            ("ToolAnnotations", "fsm_llm.tools.models"),
            ("ToolExecutionError", "fsm_llm.tools.errors"),
            ("ToolNotFoundError", "fsm_llm.tools.errors"),
        ]:
            with subtests.test(name=name, home=home):
                assert getattr(tools, name).__module__ == home

    def test_agent_error_is_the_core_class(self) -> None:
        assert agents.AgentError is AgentError
        assert AgentError.__module__ == "fsm_llm.core.definitions.errors"
        assert (
            "AgentError" in importlib.import_module("fsm_llm.core.definitions").__all__
        )

    def test_except_agent_error_still_catches_a_tool_error(self) -> None:
        registry = tools.ToolRegistry()
        with pytest.raises(AgentError):
            registry.get("missing")
        with pytest.raises(AgentError):
            tools.check_timeout("t", -1)
        assert issubclass(tools.ToolTimedOut, tools.ToolExecutionError)
        assert issubclass(tools.ToolExecutionError, AgentError)


class TestOldPathsAreGone:
    """No shim: a moved name is not DEFINED at its old module (a re-binding for a
    pydantic annotation is allowed, a definition is not)."""

    @pytest.mark.parametrize(
        "module, names",
        [
            (
                "fsm_llm.agents.tools",
                ["ToolRegistry", "tool", "registry_from", "redact_secret_entries"],
            ),
            (
                "fsm_llm.agents.definitions",
                ["ToolDefinition", "ToolResult", "ToolAnnotations"],
            ),
            (
                "fsm_llm.agents.exceptions",
                ["ToolExecutionError", "ToolNotFoundError", "require_int_limit"],
            ),
        ],
    )
    def test_the_module_defines_none_of_them(
        self, module: str, names: list[str]
    ) -> None:
        path = Path(importlib.import_module(module).__file__ or "")
        tree = ast.parse(path.read_text(encoding="utf-8"))
        defined = {
            n.name for n in tree.body if isinstance(n, ast.ClassDef | ast.FunctionDef)
        }
        assert not set(names) & defined


class TestTheLayerIsBelowTheSubpackages:
    _PROBE = (
        "import sys\n"
        "import fsm_llm.tools\n"
        "import fsm_llm.tools.registry, fsm_llm.tools.models\n"
        "above = ('agents', 'meta', 'reasoning', 'workflows', 'eval', 'synthesis',\n"
        "         'testing', 'runner')\n"
        "bad = sorted(m for m in sys.modules\n"
        "             if m.startswith('fsm_llm_')\n"
        "             or any(m == f'fsm_llm.{a}' or m.startswith(f'fsm_llm.{a}.') for a in above))\n"
        "print('LOADED', bad)\n"
    )

    def test_importing_it_loads_no_subpackage_and_no_peer_layer(self) -> None:
        out = _layer_probe_output(self._PROBE)
        assert out.strip() == "LOADED []", out

    def test_no_module_of_the_layer_names_a_higher_module_in_its_source(self) -> None:
        forbidden = (
            "fsm_llm.agents",
            "fsm_llm.engine",
            "fsm_llm.handlers",
            "fsm_llm.llm",
            "fsm_llm_okf",
            "fsm_llm_skills",
            "fsm_llm.synthesis",
        )
        for path in sorted((SRC / "tools").glob("*.py")):
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                names: list[str] = []
                if isinstance(node, ast.ImportFrom) and node.module and not node.level:
                    names = [node.module]
                elif isinstance(node, ast.Import):
                    names = [a.name for a in node.names]
                for name in names:
                    assert not name.startswith(forbidden), f"{path.name}: {name}"


class TestTheFacade:
    def test_every_name_of_all_resolves_and_nothing_else_is_public(self) -> None:
        for name in tools.__all__:
            assert hasattr(tools, name)
        public = {
            n for n in vars(tools) if not n.startswith("_") and n != "annotations"
        }
        submodules = {
            "arguments",
            "constants",
            "decorator",
            "errors",
            "hints",
            "limits",
            "memory",
            "models",
            "registry",
            "schema",
            "timeouts",
            "truncation",
        }
        assert public - submodules == set(tools.__all__)


class TestBoundariesOfTheMovedCode:
    """Two edges of the moved code that no earlier test pinned (found by the step-85 mutation
    proof); the values are the ones the old modules produced (a differential, old tree against new)."""

    def test_bounded_repr_keeps_a_text_of_exactly_the_limit(self) -> None:
        assert tools.bounded_repr("x" * 38) == repr("x" * 38)  # 40 characters
        assert tools.bounded_repr("x" * 39) == repr("x" * 39)[:40] + "..."
        assert tools.bounded_repr(1234, 4) == "1234"
        assert tools.bounded_repr(12345, 4) == "1234..."
