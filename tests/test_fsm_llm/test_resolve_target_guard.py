"""The frame guard of ``ExecutableRegistry.resolve_target``.

A frame is a plain child conversation of a ``call`` state: the engine runs no code of the child. So an
executable of kind ``pattern`` is never pushed as a frame: ``resolve_target`` answers ``None`` and the call
ends ``failed/push_failed``. A document that requires handlers does not load at all (V3 refuses it).
``non_frame_kind`` names the pattern or workflow a ``call`` is refused for.
"""

from __future__ import annotations

from dataclasses import dataclass

import pytest

from fsm_llm.core.codes import Status
from fsm_llm.core.definitions import FSMDefinition
from fsm_llm.core.definitions.executable import Contract, Requires
from fsm_llm.core.results import RunResult
from fsm_llm.engine.executables import (
    ExecutableError,
    ExecutableNotFoundError,
    ExecutableRegistry,
)
from fsm_llm.engine.executables.code_backed import (
    CodeBackedExecutable,
)
from tests.test_fsm_llm import kind_corpus as kc
from tests.test_fsm_llm.test_executable_adapters import _doc

_TARGET = "reasoning.analytical"


def _registry(*executables) -> ExecutableRegistry:
    registry = ExecutableRegistry()
    for executable in executables:
        registry.register(executable)
    return registry


@dataclass
class _BodyInstance:
    """What a future pattern file instantiates to: it carries a definition (a body to push)."""

    definition: FSMDefinition
    instance_identity: str = "instance:probe"


class _BodyBacked(CodeBackedExecutable):
    """A code-backed executable whose instance carries an FSM body, of a chosen kind."""

    def __init__(self, kind: str, *, handlers: tuple[str, ...] = ()) -> None:
        super().__init__(
            id=_TARGET,
            kind=kind,
            impl="tests.probe.BodyBacked",
            contract=Contract(inputs=["topic"]),
            requires=Requires(handlers=list(handlers)),
        )

    def instantiate(self, options=None, variables=None):  # type: ignore[override]
        return _BodyInstance(FSMDefinition(**kc._fsm("Probe", "c1", kc._state("c1"))))

    async def execute(self, inputs, objects, context, identity) -> RunResult:
        return RunResult(status=Status.OK, answer="done", identity=identity)


class TestFrameModeRefuses:
    @pytest.mark.parametrize("kind", ["fsm", "strategy"])
    def test_a_document_that_requires_handlers_does_not_load(self, kind) -> None:
        """Kills: a document that still loads with a handler name (no frame guard reads it now)."""
        registry = ExecutableRegistry()
        with pytest.raises(ExecutableError, match=r"requires\.handlers"):
            registry.add_document(_doc(kind, _TARGET, requires={"handlers": ["h1"]}))
        with pytest.raises(ExecutableNotFoundError):
            registry.get(_TARGET)

    def test_a_pattern_that_carries_a_body_is_no_frame_target(self) -> None:
        """A pattern file will instantiate to a definition; it still must not be a frame.
        Kills (D3): a guard that reads only `requires.handlers`."""
        registry = _registry(_BodyBacked("pattern"))
        assert registry.resolve_target(_TARGET) is None

    def test_a_pattern_with_handlers_is_no_frame_target(self) -> None:
        registry = _registry(_BodyBacked("pattern", handlers=("gate",)))
        assert registry.resolve_target(_TARGET) is None

    def test_a_handler_free_body_still_resolves(self) -> None:
        """The control: the guard refuses the two shapes and nothing else."""
        registry = ExecutableRegistry()
        registry.add_document(_doc("fsm", _TARGET))
        target = registry.resolve_target(_TARGET)
        assert target is not None and target.mode == "frame"
        registry = _registry(_BodyBacked("fsm"))
        assert registry.resolve_target(_TARGET) is not None


class TestTheBuiltInStrategiesAreFrames:
    """Every built-in strategy is a frame."""

    def test_every_built_in_strategy_resolves_in_frame_mode(self) -> None:
        from fsm_llm.reasoning.executables import strategy_registry
        from fsm_llm.reasoning.strategy_files import STRATEGY_ORDER

        registry = strategy_registry()
        for name in STRATEGY_ORDER:
            assert registry.get(f"reasoning.{name}").requires.handlers == [], name
            target = registry.resolve_target(f"reasoning.{name}")
            assert target is not None and target.mode == "frame", name


class TestNonFrameKindNamesWhatACallIsRefusedFor:
    def test_a_code_backed_pattern_is_named(self) -> None:
        registry = _registry(_BodyBacked("pattern"))
        assert registry.non_frame_kind(_TARGET) == "pattern"
        assert registry.resolve_target(_TARGET) is None

    def test_a_builtin_pattern_is_named(self) -> None:
        import fsm_llm.agents  # noqa: F401  (registers the lazy source)

        registry = ExecutableRegistry()
        registry.load_sources()
        assert registry.get("debate").kind == "pattern"
        assert registry.resolve_target("debate") is None
        assert registry.non_frame_kind("debate") == "pattern"

    def test_a_body_kind_and_an_unknown_id_are_not_named(self) -> None:
        registry = ExecutableRegistry()
        registry.add_document(_doc("fsm", _TARGET))
        assert registry.non_frame_kind(_TARGET) is None
        assert registry.non_frame_kind("nothing.here") is None
