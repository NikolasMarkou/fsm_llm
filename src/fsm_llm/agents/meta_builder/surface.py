"""The declarations the mixins of ``MetaBuilderAgent`` share (mypy only; plan d454fd62 step 90; the old ``agents/meta_builder.py``, same dotted path).

What a mixin of the old ``fsm_llm.agents.meta_builder.MetaBuilderAgent`` may rely on: the attributes
the constructor of the shell sets and the methods the other mixins define, declared for mypy only (a
runtime no-op, like ``agents/base/surface.py``). A mixin that defines one of these is checked against
the declaration here; one that calls a method of another mixin is checked against it too.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from fsm_llm import API
    from fsm_llm.agents.definitions import (
        ArtifactType,
        MetaBuilderConfig,
        MetaBuilderResult,
    )
    from fsm_llm.agents.exceptions import BuilderError
    from fsm_llm.agents.meta_builders import (
        AgentArtifactBuilder,
        ArtifactBuilder,
        FSMArtifactBuilder,
        WorkflowArtifactBuilder,
    )
    from fsm_llm.agents.meta_builders.executables import Target
    from fsm_llm.core.verify.roles import RoleFacts
    from fsm_llm.engine.executables import ExecutableRegistry


class _MetaBuilderSurface:
    """What every mixin of ``MetaBuilderAgent`` may rely on: the attributes of the shell and the
    methods of the other mixins, declared for mypy only (a runtime no-op).
    """

    if TYPE_CHECKING:
        meta_config: MetaBuilderConfig
        _api_kwargs: dict[str, Any]
        _api: API | None
        _conversation_id: str | None
        _result: MetaBuilderResult | None
        _turn_count: int
        _registry: ExecutableRegistry | None
        _only: tuple[str, ...]
        # the operator's names-only role facts (plan 32019baf step 29): None keeps roles off
        _roles: RoleFacts | None
        # an observer of the build loop (plan 030aea07, step 21): ``stage_hook(round, rounds)`` is
        # called before each build call, ``round`` 0 for the first and k for repair round k of
        # ``rounds``; it decides nothing and is ``None`` unless a design session sets it
        stage_hook: Callable[[int, int], None] | None

        # HintsMixin (hints.py)
        @staticmethod
        def _detect_type_fallback(text: str) -> ArtifactType: ...

        def _turn_hints(
            self, message: str, requirements: list[str], *, build_requested: bool | None
        ) -> dict[str, Any]: ...

        # HandlersMixin (handlers.py)
        def _create_api(self) -> API: ...

        def _targets_for(self, artifact_type: ArtifactType) -> tuple[Target, ...]: ...

        def _lookup(self) -> Callable[[str], Any]: ...

        # AssemblyMixin (assembly.py)
        @classmethod
        def _assemble_reply(
            cls,
            builder: ArtifactBuilder,
            artifact_type: ArtifactType,
            text: str,
            roles: RoleFacts | None = None,
        ) -> tuple[str, list[str]]: ...

        @staticmethod
        def _create_builder(
            artifact_type: ArtifactType,
            targets: Iterable[Target] = (),
            lookup: Callable[[str], Any] | None = None,
        ) -> FSMArtifactBuilder | WorkflowArtifactBuilder | AgentArtifactBuilder: ...

        # RunMixin (runs.py)
        @staticmethod
        def _advance_build(api: API, conversation_id: str) -> None: ...

        def _build_loop(self, api: API, conversation_id: str) -> None: ...

        # SessionMixin (session.py)
        def start(self, initial_message: str = "") -> str: ...

        def send(self, message: str) -> str: ...

        def refine(self, message: str) -> str: ...

        def _session_data(self) -> dict[str, Any]: ...

        @staticmethod
        def _record_failed_build(
            api: API, conversation_id: str, error: BuilderError
        ) -> None: ...

        # ResultsMixin (results.py)
        def is_complete(self) -> bool: ...

        def _result_from(self, data: dict[str, Any]) -> MetaBuilderResult: ...
