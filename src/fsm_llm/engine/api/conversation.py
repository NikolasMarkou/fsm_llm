"""``API``: the public conversation interface over ``FSMManager``.

An ``API`` runs one FSM definition: it starts conversations, takes 2-pass turns (extraction and
transition, then the reply), stacks sub-FSMs, saves, restores and forks sessions and registers
handlers. This module is the shell (the constructor, the factories, ``close``); the other
methods live in the mixins of the modules beside it.

.. code-block:: python

    from fsm_llm import API

    api = API.from_file("conversation_fsm.json", model="provider/model-name")
    conversation_id, greeting = api.start_conversation()
    reply = api.converse("Hello there!", conversation_id)
"""

from __future__ import annotations

import os
import threading
from collections import Counter, deque
from pathlib import Path
from typing import Any

from fsm_llm.constants import (
    DEFAULT_MAX_FSM_CACHE_SIZE,
    DEFAULT_MAX_HISTORY_SIZE,
    DEFAULT_MAX_MESSAGE_LENGTH,
    DEFAULT_TEMPERATURE,
)
from fsm_llm.core.definitions import ConversationBusyError, FSMDefinition, fsm_id_of
from fsm_llm.core.loaders import (
    expand_if_template,
    load_fsm_definition,
    load_fsm_from_file,
)
from fsm_llm.core.transition_evaluator import (
    TransitionEvaluator,
    TransitionEvaluatorConfig,
)
from fsm_llm.engine.fsm.budget import check_turn_limits
from fsm_llm.engine.fsm.manager import FSMManager
from fsm_llm.engine.kinds.primitives import (
    ToolSource,
    check_approver,
    check_tools,
    targets_with_tools,
    tools_for,
)
from fsm_llm.engine.kinds.targets import TargetResolver, check_targets
from fsm_llm.engine.roles import RoleCatalog, check_roles
from fsm_llm.handlers import (
    FSMHandler,
    HandlerErrorMode,
    HandlerSystem,
)
from fsm_llm.llm import (
    DEFAULT_MAX_TOKENS,
    LiteLLMInterface,
    LLMInterface,
    interface_model,
    resolve_model,
)
from fsm_llm.logging import logger
from fsm_llm.runtime import EventLog

from .calls import CallMarks
from .events import (
    close_event_log,
    open_event_log,
)
from .forks import ForkMixin
from .helpers import (
    _require_classifier_interface,
    _require_roles,
    _require_target_resolver,
    adopt_context_tools,
    adopt_run_context,
)
from .lifecycle import MAX_ENDED_CONVERSATIONS_CACHE, LifecycleMixin
from .notices import NoticesMixin
from .registration import HandlerRegistrationMixin
from .run import RunMixin
from .sessions import SessionsMixin
from .stack import FSMStackFrame, StackMixin
from .turn_entries import TurnEntriesMixin

# --------------------------------------------------------------
# Main API Class
# --------------------------------------------------------------


class API(
    TurnEntriesMixin,
    RunMixin,
    NoticesMixin,
    StackMixin,
    LifecycleMixin,
    SessionsMixin,
    HandlerRegistrationMixin,
    ForkMixin,
):
    """The public entry point: runs one FSM definition as conversations.

    Each turn is two passes: extraction and transition evaluation, then the reply from the
    state the turn ended in. One turn per conversation at a time.
    """

    def __init__(
        self,
        fsm_definition: FSMDefinition | dict[str, Any] | str | os.PathLike[str],
        llm_interface: LLMInterface | None = None,
        model: str | None = None,
        api_key: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        max_history_size: int = DEFAULT_MAX_HISTORY_SIZE,
        max_message_length: int = DEFAULT_MAX_MESSAGE_LENGTH,
        handlers: list[FSMHandler] | None = None,
        handler_error_mode: HandlerErrorMode | str = HandlerErrorMode.CONTINUE,
        transition_config: TransitionEvaluatorConfig | None = None,
        handler_timeout: float | None = None,
        max_fsm_cache_size: int = DEFAULT_MAX_FSM_CACHE_SIZE,
        *,
        targets: TargetResolver | None = None,
        roles: RoleCatalog | None = None,
        tools: ToolSource | None = None,
        approver: Any = None,
        event_log: EventLog | str | os.PathLike[str] | None = None,
        max_steps: int | None = None,
        max_seconds: float | None = None,
        context: Any = None,
        **llm_kwargs,
    ):
        """Build an ``API`` for one FSM definition.

        Args:
            fsm_definition: FSM definition (object, dict, or file path).
            llm_interface: Custom LLM interface. No other LLM setting may be given
                beside it (``ValueError``): the interface owns its settings.
            model, api_key, temperature, max_tokens: Settings of the default
                interface, built when no ``llm_interface`` is given.
            max_history_size: Exchanges stored per conversation; the prompt shows the
                last ``max_history_size`` messages.
            handler_error_mode: What a failing handler does: ``HandlerErrorMode``
                or its string (``"continue"``, the default, or ``"raise"``).
            handler_timeout: Seconds a handler may run (``None``: no timeout). A
                timed-out handler's thread keeps running.
            targets: ``TargetResolver`` (an object with
                ``resolve_target(target_id, *, conversation_id=None)``, for example an
                ``ExecutableRegistry``): how a ``call`` state resolves its target id.
            roles: ``RoleCatalog``: the host's connections, tools and approvals
                behind the names the roles of a definition use. A role that sets only
                persona, instructions, scope or ``max_seconds`` needs none.
            tools: ``ToolRegistry``: a ``call`` state may name a tool and applies it
                in place. Left unset it defaults to the tools of ``roles=``; a
                different registry beside ``roles=`` is a ``ValueError``.
            approver: ``fsm_llm.policy.HumanInTheLoop`` (or an object shaped like
                one): who decides a tool a ``call`` state applies in place. A flagged
                tool (``requires_approval``) runs only when the approver granted that
                exact call; with no approver it ends ``failed/approval_required``.
                Host authority only: no document, role, option or context value can
                supply it or a grant.
            event_log: Where the event log of this API lives. ``None``: in memory,
                owned by the API, with no history (the latest finished turn of a
                conversation can be forked, an earlier one cannot) and nothing of a
                conversation that ended. A directory path: files, owned and closed by
                the API. An ``EventLog``: shared and left open by ``close``.
            max_steps: Default lifetime turn budget of the root conversation and of
                every frame pushed on it (an int of at least 1; ``None``: no limit).
                A fork and a resume start a fresh budget from it.
            max_seconds: Default lifetime wall-clock budget, as ``max_steps``.
            context: ``RunContext`` (read by attribute): its interface, log and
                registry fill what the caller left unset (a clash is a
                ``ValueError``); each run loop takes its step hook, and its limits
                narrow the call, not the lifetime.
            **llm_kwargs: More settings of the default interface.

        Raises:
            TypeError: ``executors`` or ``session_store`` given; ``targets``, ``roles``,
                ``tools`` or ``approver`` of the wrong shape.
            MissingExecutorError: the definition holds a state of a kind that has no
                executor, a ``call`` state with no resolver, or a role the catalog
                cannot serve. The same check runs at ``push_fsm``, ``fork`` and
                ``resume``.
        """
        # `**llm_kwargs` would hand a removed keyword to the provider: refuse it by name.
        if "executors" in llm_kwargs:
            raise TypeError(
                "API() takes no 'executors' argument: the state kinds are a closed set"
            )
        if "session_store" in llm_kwargs:
            raise TypeError(
                "API() takes no 'session_store' argument: pass event_log=<directory> "
                "and continue a conversation with resume(conversation_id)"
            )
        self._context = context
        llm_interface, event_log, targets = adopt_run_context(
            context, llm_interface=llm_interface, event_log=event_log, targets=targets
        )
        # Handle LLM interface initialization
        if llm_interface is not None:
            if not isinstance(llm_interface, LLMInterface):
                raise ValueError("llm_interface must be an instance of LLMInterface")
            # Refuse every LLM setting beside an injected interface; never accept and ignore one (a dropped seed or temperature looks applied).
            given = sorted(llm_kwargs)
            given += [
                name
                for name, value in (
                    ("api_key", api_key),
                    ("temperature", temperature),
                    ("max_tokens", max_tokens),
                )
                if value is not None
            ]
            if model is not None and model != interface_model(llm_interface):
                given.append("model")
            if given:
                raise ValueError(
                    f"API(llm_interface=...) takes no LLM settings {given}: "
                    "the injected interface owns its model and settings"
                )
            self.llm_interface = llm_interface
            logger.info(
                f"API initialized with custom LLM interface: {type(llm_interface).__name__}"
            )
        else:
            # Create default interface
            model = resolve_model(model)
            temperature = (
                temperature if temperature is not None else DEFAULT_TEMPERATURE
            )
            max_tokens = max_tokens if max_tokens is not None else DEFAULT_MAX_TOKENS

            self.llm_interface = LiteLLMInterface(
                model=model,
                api_key=api_key,
                temperature=temperature,
                max_tokens=max_tokens,
                **llm_kwargs,
            )
            logger.info(
                f"API initialized with default LiteLLM interface, model={model}"
            )

        # Process FSM definition
        self.fsm_definition, self.fsm_id = self.process_fsm_definition(fsm_definition)
        _require_classifier_interface(self.fsm_definition, self.llm_interface)
        explicit_tools = check_tools(adopt_context_tools(context, tools))
        self._targets = targets_with_tools(check_targets(targets), explicit_tools)
        _require_target_resolver(self.fsm_definition, self._targets)
        self._roles = check_roles(roles)
        # the one tool source: `tools=`, else the catalog's registry (two different ones refuse)
        self._tools = tools_for(explicit_tools, self._roles)
        self._approver = check_approver(approver)
        _require_roles(self.fsm_definition, self._roles, self._targets)

        # Build no prompt builders here: FSMManager builds them once with max_history_size; config-less ones pin the window to 5 messages.

        # Create transition evaluator
        evaluator_config = transition_config or TransitionEvaluatorConfig()
        transition_evaluator = TransitionEvaluator(evaluator_config)

        # FSM stacking support (initialized before FSMManager so closure can access it)
        self._temp_fsm_definitions: dict[str, FSMDefinition] = {}
        # Ids of pushes in flight (definition registered, frame not yet appended) count as referenced so a concurrent cleanup cannot evict them; a count per id, not a set.
        self._pending_push_ids: Counter[str] = Counter()
        # What `settle` keeps in memory (the one-driver mark per root, refused child ends).
        self._call_marks = CallMarks()

        # Create custom FSM loader
        def custom_fsm_loader(fsm_id: str) -> FSMDefinition:
            if fsm_id == self.fsm_id:
                return self.fsm_definition
            elif fsm_id in self._temp_fsm_definitions:
                return self._temp_fsm_definitions[fsm_id]
            else:
                return load_fsm_definition(fsm_id)

        # Initialize handler system (single instance shared with FSMManager)
        self.handler_system = HandlerSystem(
            handler_error_mode=handler_error_mode, handler_timeout=handler_timeout
        )

        # Initialize enhanced FSM manager with the 2-pass architecture
        self.fsm_manager = FSMManager(
            fsm_loader=custom_fsm_loader,
            llm_interface=self.llm_interface,
            transition_evaluator=transition_evaluator,
            max_history_size=max_history_size,
            max_message_length=max_message_length,
            handler_system=self.handler_system,
            max_fsm_cache_size=max_fsm_cache_size,
            targets=self._targets,
            roles=self._roles,
            tools=explicit_tools,
        )

        # Register provided handlers
        if handlers:
            for handler in handlers:
                self.register_handler(handler)

        # FSM stacking support
        self._stack_lock = threading.Lock()
        self.conversation_stacks: dict[str, list[FSMStackFrame]] = {}
        self._last_accessed: dict[str, float] = {}
        self._ended_conversations: dict[str, dict[str, Any]] = {}
        self._MAX_ENDED_CACHE: int = MAX_ENDED_CONVERSATIONS_CACHE
        # The notice inbox (`notices.py`): one deque per root, under a LEAF lock.
        self._inbox: dict[str, deque[dict[str, Any]]] = {}
        self._inbox_lock = threading.Lock()

        # Default lifetime turn budget (``engine/api/budget.py``)
        check_turn_limits(max_steps, max_seconds)
        self._turn_budget = (max_steps, max_seconds)

        # Session persistence
        self._event_log, self._owns_event_log = open_event_log(event_log)

        logger.info("Enhanced API fully initialized with the 2-pass architecture")

    @classmethod
    def process_fsm_definition(
        cls, fsm_definition: FSMDefinition | dict[str, Any] | str | os.PathLike[str]
    ) -> tuple[FSMDefinition, str]:
        """Return ``(definition, fsm_id)`` for an object, a dict or a file path.

        ``fsm_id`` identifies WHAT the FSM is, never HOW it was constructed
        or loaded.
        """
        if isinstance(fsm_definition, FSMDefinition):
            fsm_def = fsm_definition

        elif isinstance(fsm_definition, dict):
            try:
                fsm_def = FSMDefinition(**expand_if_template(fsm_definition))
            except Exception as e:
                raise ValueError(f"Invalid FSM definition dictionary: {e!s}") from e

        elif isinstance(fsm_definition, (str, os.PathLike)):
            try:
                fsm_def = load_fsm_from_file(os.fspath(fsm_definition))
            except Exception as e:
                raise ValueError(
                    f"Failed to load FSM from file '{fsm_definition}': {e!s}"
                ) from e

        else:
            raise ValueError(
                f"Invalid FSM definition type: {type(fsm_definition)}. "
                f"Must be FSMDefinition, dict, str or a path"
            )

        # One content hash of the parsed model for every input shape; never a per-branch or path-derived id (an edited file kept its old id).
        fsm_id = fsm_id_of(fsm_def)

        return fsm_def, fsm_id

    @classmethod
    def from_file(cls, path: Path | str, **kwargs: Any) -> API:
        """Create API instance from FSM definition file."""
        if not os.path.exists(path):
            raise FileNotFoundError(f"FSM definition file not found: {path}")
        return cls(fsm_definition=path, **kwargs)

    @classmethod
    def from_definition(
        cls,
        fsm_definition: FSMDefinition | dict[str, Any] | None = None,
        *,
        definition: FSMDefinition | dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> API:
        """Create API instance from FSM definition object or dictionary.

        ``definition`` is the same argument under another keyword: give exactly one of
        the two (``TypeError`` for both or neither). ``kwargs`` go to the constructor.
        """
        chosen = fsm_definition if fsm_definition is not None else definition
        if chosen is None or (fsm_definition is not None and definition is not None):
            raise TypeError(
                "from_definition() takes exactly one of 'fsm_definition' and "
                "'definition'"
            )
        return cls(fsm_definition=chosen, **kwargs)

    def get_llm_interface(self) -> LLMInterface:
        """Get current LLM interface."""
        return self.llm_interface

    def close(self) -> None:
        """Clean up all active conversations and release resources.

        A conversation whose turn is still running refuses its end
        (``ConversationBusyError``, a WARNING here): then an owned event log stays OPEN, so the
        turn can write its end; call ``close()`` again after the turn.
        """
        busy = False
        for conversation_id in self.list_active_conversations():
            try:
                self.end_conversation(conversation_id)
            except Exception as e:
                busy = busy or isinstance(e, ConversationBusyError)
                logger.warning(
                    f"Error ending conversation {conversation_id} during cleanup: {e!s}"
                )
        if busy:
            logger.warning(
                "Event log left open: a turn is still running; close() again"
            )
        else:
            close_event_log(self)

    def __enter__(self):
        """Context manager entry."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit with cleanup."""
        self.close()
