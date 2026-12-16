"""The declarations the mixins of ``API`` share (mypy only).

What a mixin may rely on: the attributes the constructor of the shell sets and the methods the
other mixins define, declared for mypy only (a runtime no-op, like ``engine/turn/surface.py``).
A mixin that defines one of these is checked against the declaration here; a module-level helper
that reads the API takes this class (a mixin passes ``self``, which is not typed as an ``API``).
"""

from __future__ import annotations

import threading
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import os
    from collections import Counter, deque
    from collections.abc import AsyncGenerator, Callable, Iterator, Mapping

    from fsm_llm.core.definitions import AdvanceResult, FSMDefinition
    from fsm_llm.engine.fsm.manager import FSMManager
    from fsm_llm.engine.kinds import StateExecutor
    from fsm_llm.engine.kinds.primitives import ToolSource
    from fsm_llm.engine.kinds.targets import TargetResolver
    from fsm_llm.engine.roles import RoleCatalog
    from fsm_llm.engine.session import SessionState, SessionStore
    from fsm_llm.handlers import HandlerSystem
    from fsm_llm.llm import LLMInterface
    from fsm_llm.runtime import EventLog

    from .calls import CallMarks
    from .stack import FSMStackFrame


class _ApiSurface:
    """What every mixin of ``API`` may rely on: the attributes of the shell and the methods of the
    other mixins, declared for mypy only (a runtime no-op).
    """

    if TYPE_CHECKING:
        llm_interface: LLMInterface
        fsm_definition: FSMDefinition
        fsm_id: str
        handler_system: HandlerSystem
        fsm_manager: FSMManager
        _executors: Mapping[str, StateExecutor]
        _targets: TargetResolver | None
        _roles: RoleCatalog | None
        _tools: ToolSource | None
        _approver: Any
        _context: Any
        _temp_fsm_definitions: dict[str, FSMDefinition]
        _pending_push_ids: Counter[str]
        _call_marks: CallMarks
        _stack_lock: threading.Lock
        conversation_stacks: dict[str, list[FSMStackFrame]]
        _last_accessed: dict[str, float]
        _ended_conversations: dict[str, dict[str, Any]]
        _MAX_ENDED_CACHE: int
        _inbox: dict[str, deque[dict[str, Any]]]
        _inbox_lock: threading.Lock
        _session_store: SessionStore | None
        _event_log: EventLog | None
        _owns_event_log: bool
        _turn_budget: tuple[int | None, float | None]

        def _get_current_fsm_conversation_id(self, conversation_id: str) -> str: ...

        def _release_unreferenced_temp_definitions(self) -> None: ...

        def _abandon_half_restored(self, conv_id: str) -> None: ...

        def _rollback_push(
            self,
            pending_id: str | None,
            new_conversation_id: str | None,
            *,
            run_end_handlers: bool = True,
        ) -> None: ...

        def _restore_conversation(
            self,
            state: SessionState,
            record: Callable[[str], None],
            *,
            conversation_id: str | None = None,
        ) -> str: ...

        @staticmethod
        def _restored_working_memory(wm: dict[str, Any] | None) -> Any: ...

        def _ended_cache_entry(self, conversation_id: str) -> dict[str, Any] | None: ...

        def _conversation_gone(self, conversation_id: str) -> bool: ...

        def has_conversation_ended(self, conversation_id: str) -> bool: ...

        def get_current_state(self, conversation_id: str) -> str: ...

        def get_data(self, conversation_id: str) -> dict[str, Any]: ...

        def get_conversation_history(
            self, conversation_id: str
        ) -> list[dict[str, str]]: ...

        async def _apush(
            self,
            conversation_id: str,
            new_fsm_definition: FSMDefinition,
            context_to_pass: dict[str, Any] | None = None,
            *,
            preserve_history: bool = False,
            inherit_context: bool = True,
            max_steps: int | None = None,
            max_seconds: float | None = None,
            child_id: str | None = None,
        ) -> str: ...

        def end_conversation(self, conversation_id: str) -> None: ...

        def list_active_conversations(self) -> list[str]: ...

        def get_stack_depth(self, conversation_id: str) -> int: ...

        def save_session(self, conversation_id: str) -> None: ...

        def start_conversation(
            self,
            initial_context: dict[str, Any] | None = None,
            *,
            max_steps: int | None = None,
            max_seconds: float | None = None,
            _suppress_start: bool = False,
            _conversation_id: str | None = None,
        ) -> tuple[str, str]: ...

        async def apush_fsm(
            self,
            conversation_id: str,
            new_fsm_definition: FSMDefinition | dict[str, Any] | str | os.PathLike[str],
            context_to_pass: dict[str, Any] | None = None,
            return_context: dict[str, Any] | None = None,
            shared_context_keys: list[str] | None = None,
            preserve_history: bool = False,
            inherit_context: bool = True,
            *,
            max_steps: int | None = None,
            max_seconds: float | None = None,
        ) -> str: ...

        def pop_fsm(
            self,
            conversation_id: str,
            context_to_return: dict[str, Any] | None = None,
            merge_strategy: Any = ...,
        ) -> str: ...

        def update_context(
            self, conversation_id: str, context_update: dict[str, Any]
        ) -> None: ...

        def advance(self, conversation_id: str) -> AdvanceResult: ...

        async def aadvance(self, conversation_id: str) -> AdvanceResult: ...

        def advance_stream(self, conversation_id: str) -> Iterator[str]: ...

        def aadvance_stream(
            self, conversation_id: str
        ) -> AsyncGenerator[str, None]: ...

        @classmethod
        def process_fsm_definition(
            cls,
            fsm_definition: FSMDefinition | dict[str, Any] | str | os.PathLike[str],
        ) -> tuple[FSMDefinition, str]: ...
