"""``FSMManager``: the conversation lifecycle of the 2-pass engine.

It owns the conversation instances, their per-conversation locks and the FSM definition cache,
and delegates message processing to ``MessagePipeline``. Thread-safe per conversation (see
docs/architecture.md).

This module is the shell: the constructor, the definition cache, end and context update. The
start path is ``StartsMixin`` (``starts.py``), the turn path ``TurnsMixin`` (``turns.py``), the
reads, snapshots and restore seed ``SnapshotsMixin`` (``snapshots.py``).
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import contextmanager
from typing import Any

from pydantic import ValidationError

from fsm_llm.constants import (
    DEFAULT_MAX_FSM_CACHE_SIZE,
    DEFAULT_MAX_HISTORY_SIZE,
    DEFAULT_MAX_MESSAGE_LENGTH,
    PROVENANCE_METADATA_KEY,
    RESERVED_CONTEXT_KEYS,
)
from fsm_llm.context import commit_with_key_rollback
from fsm_llm.context.layout import (
    DataExtractionPromptBuilder,
    DataExtractionPromptConfig,
    FieldExtractionPromptBuilder,
    FieldExtractionPromptConfig,
    ResponseGenerationPromptBuilder,
    ResponsePromptConfig,
)
from fsm_llm.core.definitions import (
    Conversation,
    FSMContext,
    FSMDefinition,
    FSMError,
    FSMInstance,
    State,
)
from fsm_llm.core.loaders import load_fsm_definition
from fsm_llm.core.transition_evaluator import TransitionEvaluator
from fsm_llm.engine.kinds import ExecutorsArg
from fsm_llm.engine.kinds.frames import OpenFrame
from fsm_llm.engine.kinds.primitives import ToolSource
from fsm_llm.engine.kinds.targets import EvalScope, TargetResolver
from fsm_llm.engine.roles import AmbientRole, RoleCatalog
from fsm_llm.engine.turn import MessagePipeline
from fsm_llm.handlers import HandlerErrorMode, HandlerSystem, HandlerTiming
from fsm_llm.llm import LLMInterface
from fsm_llm.logging import logger

from .budget import TurnBudget
from .gate import TurnGate
from .helpers import (
    _conversation_entry,
    _require_registered,
    with_conversation_context,
)
from .snapshots import SnapshotsMixin
from .starts import StartsMixin
from .turns import TurnsMixin


class FSMManager(StartsMixin, TurnsMixin, SnapshotsMixin):
    """Conversation lifecycle orchestrator.

    Manages instances, thread-safe locking, and FSM definition caching.
    Delegates 2-pass message processing to :class:`MessagePipeline`.
    """

    def __init__(
        self,
        fsm_loader: Callable[[str], FSMDefinition] = load_fsm_definition,
        llm_interface: LLMInterface | None = None,
        data_extraction_prompt_builder: DataExtractionPromptBuilder | None = None,
        response_generation_prompt_builder: ResponseGenerationPromptBuilder
        | None = None,
        field_extraction_prompt_builder: FieldExtractionPromptBuilder | None = None,
        transition_evaluator: TransitionEvaluator | None = None,
        max_history_size: int = DEFAULT_MAX_HISTORY_SIZE,
        max_message_length: int = DEFAULT_MAX_MESSAGE_LENGTH,
        handler_system: HandlerSystem | None = None,
        handler_error_mode: HandlerErrorMode | str | None = None,
        max_fsm_cache_size: int = DEFAULT_MAX_FSM_CACHE_SIZE,
        *,
        executors: ExecutorsArg | None = None,
        targets: TargetResolver | None = None,
        roles: RoleCatalog | None = None,
        tools: ToolSource | None = None,
    ):
        """Create the manager.

        ``executors`` is a ``{kind_name: StateExecutor}`` map (or a list of executors, each naming
        its ``kind``) for THIS manager's pipeline only; it overrides the module table of
        ``engine/kinds/registry.py`` (``engine.kinds.check_executors``: ``TypeError`` for a bad
        value, ``ValueError`` for an unknown kind name). ``targets`` is the ``TargetResolver`` of
        the ``call`` kind (``engine.kinds.targets.check_targets``: ``TypeError`` for a value with no
        callable ``resolve_target``). ``roles`` is the ``RoleCatalog`` behind the names of the roles
        of a definition (``engine.roles.check_roles``: ``TypeError`` for any other value); a bare
        manager does not check a definition against it (``API`` does, at its entries). ``tools`` is a
        ``ToolRegistry`` (``engine.kinds.primitives.check_tools``: ``TypeError`` for anything else)
        whose tools are targets of a ``call`` state by name; with no ``targets`` the pipeline gets a
        one-purpose ``ToolTargets``, and a different registry beside ``roles=`` (whose catalog tools
        are the default source) is a ``ValueError``. All four are keyword-only and handed to the
        pipeline.

        ``handler_error_mode`` (default ``None``: ``continue``) configures the manager's own
        ``HandlerSystem``; a ``ValueError`` when given beside ``handler_system``, whose own mode
        applies.
        """
        if llm_interface is None:
            raise ValueError("llm_interface is required and cannot be None")
        # DECISION plan-2026-09-22T080837-8b258a25/D-041
        # Do NOT relax this to `>= 0` to mean "caching disabled": the eviction
        # branch in `_load_fsm_definition` runs `self.fsm_cache.popitem()` once
        # the size bound is reached, so a bound of 0 (or negative) pops an empty
        # OrderedDict and every start_conversation dies with a cryptic
        # "dictionary is empty" KeyError. Disabling the cache needs the eviction
        # branch fixed first. See D-041.
        if max_fsm_cache_size < 1:
            raise ValueError(
                f"max_fsm_cache_size must be >= 1, got {max_fsm_cache_size}"
            )

        # The history and length limits have one definition, the ``Conversation``
        # fields; validating through them here fails at construction, naming the
        # argument, instead of at every ``start_conversation``.
        try:
            limits = Conversation(
                max_history_size=max_history_size,
                max_message_length=max_message_length,
            )
        except ValidationError as e:
            raise ValueError(
                "; ".join(
                    f"{err['loc'][0]}: {err['msg']}, got {err['input']!r}"
                    for err in e.errors()
                )
            ) from None

        self.fsm_loader = fsm_loader
        self.llm_interface = llm_interface

        # Lock for thread-safe access to shared class-level dicts
        self._lock = threading.Lock()
        # Per-conversation locks to prevent concurrent mutations on the same instance
        self._conversation_locks: dict[str, TurnGate] = {}
        # Conversation ids with a turn in flight (D-018 re-entrancy guard). Added
        # under ``_lock`` after ``conv_lock`` is acquired; discarded WITHOUT any
        # lock in the ``finally`` (a lone ``set.discard`` is atomic under the GIL).
        self._active_turns: set[str] = set()
        # Conversation ids whose update_context or END handlers are being dispatched OUT of
        # a turn (no ``_active_turns`` entry, which ``peek_turn`` reports as "turn in flight").
        # ``_enter_turn`` refuses a turn on such an id, so a handler cannot start a nested turn
        # of the same frame (a turn that first pushes a call child runs on the child's id and
        # is not refused, D-016). Set and discarded by the dispatching call, taking no lock.
        self._out_of_turn_handlers: set[str] = set()
        # Lifetime turn budgets (plan 5a6a1f80 D-010, ``budget.py``): one record per manager
        # conversation id that was given a limit. Written under ``_lock`` with the instance,
        # charged in ``_enter_turn``, dropped with the instance; a conversation with no limit
        # has no entry.
        self._turn_budgets: dict[str, TurnBudget] = {}

        # Cache and instance management
        self.fsm_cache: OrderedDict[str, FSMDefinition] = OrderedDict()
        self._max_fsm_cache_size = max_fsm_cache_size
        # Leaf lock for ``fsm_cache`` only (see the anchor in get_fsm_definition).
        self._fsm_cache_lock = threading.Lock()
        self.instances: dict[str, FSMInstance] = {}

        # Configuration (the validated, coerced values: 2.0 and "5" mean 2 and 5)
        max_history_size = limits.max_history_size
        self.max_history_size = max_history_size
        self.max_message_length = max_message_length

        # Handler system
        if handler_system is not None and handler_error_mode is not None:
            raise ValueError(
                "handler_error_mode is ignored beside handler_system: "
                "set the mode on the HandlerSystem"
            )
        self.handler_system = handler_system or HandlerSystem(
            handler_error_mode=(
                HandlerErrorMode.CONTINUE
                if handler_error_mode is None
                else handler_error_mode
            )
        )

        # Prompt builders (stored for attribute access by tests/API)
        # DECISION plan-2026-11-06T093029-0068b055/D-004
        # The default builders show `max_history_size` messages: the number is
        # passed UNCHANGED as `max_history_messages` (the unit of the default 5,
        # so default prompts stay byte-identical). Do NOT pass `2 * max_history_size`
        # (the honest exchange unit): it grows every default prompt from 5 to 10
        # messages and moves the eval baselines (carried, needs a live run), and
        # D-038 / test_bugs.py pin the unmultiplied number. Do NOT leave the
        # defaults config-less either: then the knob only sizes storage and the
        # model never sees a larger window. Pass the VALIDATED value (the one
        # `Conversation` coerced above), never the raw argument: 2.0 or "5" would
        # reach the slice or comparison in the prompt builder as a float or str.
        # engine/api builds no builders of its own so this stays the one site.
        self.data_extraction_prompt_builder = (
            data_extraction_prompt_builder
            or DataExtractionPromptBuilder(
                DataExtractionPromptConfig(max_history_messages=max_history_size)
            )
        )
        self.response_generation_prompt_builder = (
            response_generation_prompt_builder
            or ResponseGenerationPromptBuilder(
                ResponsePromptConfig(max_history_messages=max_history_size)
            )
        )
        self.field_extraction_prompt_builder = (
            field_extraction_prompt_builder
            or FieldExtractionPromptBuilder(
                FieldExtractionPromptConfig(max_history_messages=max_history_size)
            )
        )

        # Transition evaluator
        self.transition_evaluator = transition_evaluator or TransitionEvaluator()

        # Message processing pipeline
        self._pipeline = MessagePipeline(
            llm_interface=self.llm_interface,
            data_extraction_prompt_builder=self.data_extraction_prompt_builder,
            response_generation_prompt_builder=self.response_generation_prompt_builder,
            transition_evaluator=self.transition_evaluator,
            handler_system=self.handler_system,
            fsm_resolver=self.get_fsm_definition,
            field_extraction_prompt_builder=self.field_extraction_prompt_builder,
            executors=executors,
            targets=targets,
            roles=roles,
            tools=tools,
        )

        logger.info(
            f"Enhanced FSM Manager initialized with the 2-pass architecture - "
            f"history_size={max_history_size}, message_length={max_message_length}"
        )

    # ----------------------------------------------------------
    # Handler registration
    # ----------------------------------------------------------

    def register_handler(self, handler):
        """Register a handler with the system."""
        self.handler_system.register_handler(handler)

    # ----------------------------------------------------------
    # FSM definition cache
    # ----------------------------------------------------------

    def get_fsm_definition(self, fsm_id: str) -> FSMDefinition:
        """Get FSM definition with caching and LRU eviction.

        Takes only ``_fsm_cache_lock`` (never ``_lock``); the loader runs
        outside it. When two threads miss at once, both load and the first
        inserted definition wins; the second load is discarded.
        """
        # DECISION plan-2026-09-22T080837-8b258a25/D-036
        # _fsm_cache_lock is a LEAF lock: while holding it do NOT take `_lock`,
        # a conv_lock, log, or call fsm_loader (a custom loader may do anything).
        # Do NOT go back to `_lock` here: every turn resolves its def through this
        # method, so that serialised all conversations on one lock. See D-036.
        with self._fsm_cache_lock:
            if fsm_id in self.fsm_cache:
                self.fsm_cache.move_to_end(fsm_id)
                return self.fsm_cache[fsm_id]

        logger.info(f"Loading FSM definition: {fsm_id}")
        loaded = self.fsm_loader(fsm_id)

        evicted_key = None
        with self._fsm_cache_lock:
            if fsm_id in self.fsm_cache:
                self.fsm_cache.move_to_end(fsm_id)
                return self.fsm_cache[fsm_id]
            if len(self.fsm_cache) >= self._max_fsm_cache_size:
                evicted_key, _ = self.fsm_cache.popitem(last=False)
            self.fsm_cache[fsm_id] = loaded
        if evicted_key is not None:
            logger.debug(f"Evicted FSM definition from cache: {evicted_key}")
        return loaded

    # ----------------------------------------------------------
    # Instance lifecycle
    # ----------------------------------------------------------

    def _create_instance(self, fsm_id: str) -> FSMInstance:
        """Create new FSM instance."""
        fsm_def = self.get_fsm_definition(fsm_id)
        logger.info(
            f"Creating FSM instance for {fsm_id}, initial state: {fsm_def.initial_state}"
        )

        context = FSMContext(
            max_history_size=self.max_history_size,
            max_message_length=self.max_message_length,
        )

        return FSMInstance(
            fsm_id=fsm_id,
            current_state=fsm_def.initial_state,
            persona=fsm_def.persona,
            context=context,
        )

    # DECISION plan-2026-09-12T135914-45a654de/D-019
    # Do NOT rename this back to (or add a sibling method named)
    # `get_current_state` on FSMManager. `API.get_current_state(conversation_id)
    # -> str` already owns that name as a public, string-returning contract;
    # this method returns the full `State` object. The two previously shared
    # the same name with incompatible return types (finding 16) -- reusing
    # `get_current_state` here would silently reintroduce that collision. See
    # decisions.md D-019.
    def resolve_state_definition(
        self, instance: FSMInstance, conversation_id: str | None = None
    ) -> State:
        """The full ``State`` of the instance's current state.

        ``API.get_current_state(conversation_id)`` returns only the state id; the two have
        different names because their return types differ. A cache miss runs ``fsm_loader``, so
        never call it under ``conv_lock`` for a read.
        """
        return self._pipeline.get_state(instance, conversation_id)

    @contextmanager
    def _upkeep_hold(self, conversation_id: str, drop: Iterable[str]) -> Iterator[None]:
        """Hold a conversation between two turns for the upkeep of a program frame, after
        deleting the keys of *drop* and their provenance digests (reserved keys stay).

        Contract: taken without waiting, as a turn takes it, so a conversation another thread
        holds is refused (``FSMError``) before anything is touched; what runs inside may read
        and update it again.
        """
        with self._lock:
            instance, conv_lock = _conversation_entry(
                self, conversation_id, missing_lock="raise"
            )
            if not conv_lock.acquire(blocking=False):
                raise FSMError(
                    f"Conversation {conversation_id} is already being processed "
                    "by another thread"
                )
        try:
            provenance = instance.context.metadata.get(PROVENANCE_METADATA_KEY) or {}
            for key in drop:
                if key not in RESERVED_CONTEXT_KEYS:
                    instance.context.data.pop(key, None)
                    provenance.pop(key, None)
            yield
        finally:
            conv_lock.release()

    @with_conversation_context
    def update_conversation_context(
        self, conversation_id: str, context_update: dict[str, Any], log: Any = None
    ) -> None:
        """Update conversation context data."""
        if not isinstance(context_update, dict):
            raise FSMError("context_update must be a dictionary")

        with self._lock:
            # L11: an instance present with no per-conversation lock is a broken
            # create-together / remove-together invariant. Fail loud instead of
            # silently proceeding with an UNLOCKED write (which would race the
            # 2-pass write path): missing_lock="raise", as in _read_under_lock.
            instance, conv_lock = _conversation_entry(
                self, conversation_id, missing_lock="raise"
            )

            # Acquire per-conversation lock while still holding _lock to prevent
            # the conversation from being cleaned up between lookup and acquire.
            if not conv_lock.acquire(blocking=False):
                raise FSMError(
                    f"Conversation {conversation_id} is already being processed "
                    "by another thread"
                )
        try:
            if context_update:
                log.info(f"Updating context with keys: {list(context_update.keys())}")

                # DECISION plan-2026-07-20T040150-876e7164/D-009 [STALE]
                # Scoped rollback - shape (c) of the turn pipeline's (`engine/turn/`) three different
                # partial-commit contracts (D-005 of
                # plan-2026-07-19T191147-4b664252). Snapshot EXACTLY the keys this
                # call is about to write, commit, and restore only those keys if
                # the CONTEXT_UPDATE pass raises. Without it a caller that catches
                # the handler failure and reports "update rejected" was simply
                # wrong: the update had already landed permanently.
                # Do NOT "align" this with a full `context.data` deepcopy: that
                # would also discard the deltas of CONTEXT_UPDATE handlers that
                # already SUCCEEDED, which D-006 guarantees survive at this timing
                # point. Precedence note: if a handler delta touched one of
                # `context_update`'s own keys, the rollback wins.
                # The snapshot is SHALLOW on purpose: see
                # `commit_with_key_rollback` (context/commit.py), which holds the
                # BOUNDARY note and does the commit.
                def dispatch_context_update() -> None:
                    # no turn is in flight here: the marker is what refuses a
                    # converse() from these handlers (see `_enter_turn`)
                    with self._handlers_out_of_turn(conversation_id):
                        self._execute_handlers(
                            HandlerTiming.CONTEXT_UPDATE,
                            conversation_id,
                            updated_keys=set(context_update.keys()),
                        )

                commit_with_key_rollback(
                    instance.context,
                    context_update,
                    dispatch_context_update,
                    lambda handler_err: log.error(
                        f"CONTEXT_UPDATE handler failed "
                        f"({type(handler_err).__name__}: {handler_err}), rolling "
                        f"back keys {sorted(context_update)}"
                    ),
                )
        finally:
            # The gate is ticket-owned: a cleanup never frees it, so this release cannot meet
            # a released lock. A mismatched release is a defect and surfaces, as at the
            # other release sites (no swallow).
            conv_lock.release()

    # ----------------------------------------------------------
    # Conversation lifecycle (end / cleanup)
    # ----------------------------------------------------------

    def _cleanup_conversation_resources(self, conversation_id: str) -> None:
        """Drop the manager's records of one conversation, running no handler.

        Contract: under ``_lock`` it pops the instance, the per-conversation gate and the turn
        budget of *conversation_id*; an unknown id is a no-op and nothing raises. It runs no END
        handler, writes no log line and knows nothing of a call mark (those belong to the API stack,
        see ``API.end_conversation``). Callers: the failed-start arms of ``starts.py``,
        ``end_conversation`` after its handlers, and, on purpose, the API's interrupt teardown of a
        half-restored conversation (``_abandon_half_restored`` and
        ``_rollback_push(run_end_handlers=False)``), which must run no handler. Thread-safe.
        """
        with self._lock:
            self.instances.pop(conversation_id, None)
            self._conversation_locks.pop(conversation_id, None)
            self._turn_budgets.pop(conversation_id, None)
            self._frames.pop(conversation_id, None)
            self._ambient.pop(conversation_id, None)
            self._eval_scopes.pop(conversation_id, None)

    def detach_conversations(self, conversation_ids: Sequence[str]) -> None:
        """Drop the records of the frames of one stack at once, running no handler.

        Contract (caller: ``API.detach``): under ONE ``_lock`` hold it refuses with ``FSMError``,
        dropping nothing, when any of *conversation_ids* has a turn or an ``update_context`` or END
        handler in flight or its gate is held by another owner. Every gate is taken WITHOUT waiting
        while ``_lock`` is held (the turn's own order, ``_lock -> conv_lock``), so no turn can start
        between the check and the drop and nothing ever waits. Then the instance, gate and turn
        budget of every id are popped (an unknown id is skipped) and the gates it took are released
        after ``_lock``. Writes no log line and knows nothing of a stack or a call mark.
        """
        taken: list[TurnGate] = []
        try:
            with self._lock:
                for conversation_id in conversation_ids:
                    gate = self._conversation_locks.get(conversation_id)
                    if (
                        conversation_id in self._active_turns
                        or conversation_id in self._out_of_turn_handlers
                        or (gate is not None and not gate.acquire(blocking=False))
                    ):
                        raise FSMError(
                            f"Conversation {conversation_id} is being processed: it cannot "
                            "be detached now (retry after the turn)"
                        )
                    if gate is not None:
                        taken.append(gate)
                for conversation_id in conversation_ids:
                    self.instances.pop(conversation_id, None)
                    self._conversation_locks.pop(conversation_id, None)
                    self._turn_budgets.pop(conversation_id, None)
                    self._frames.pop(conversation_id, None)
                    self._ambient.pop(conversation_id, None)
                    self._eval_scopes.pop(conversation_id, None)
        finally:
            for gate in taken:
                gate.release()

    def turn_budget_spent(self, conversation_id: str) -> str | None:
        """Name the lifetime budget that forbids the next turn of ``conversation_id``.

        Contract: ``"seconds"`` or ``"steps"`` (seconds first when both are spent), or ``None``
        for a conversation with no limit, an unknown or ended id, or a budget with room left.
        Reads one record and takes no lock; the answer is a fact of the record, not of the
        text of any ``RunBudgetExceededError``, so a driver can tell its own frame's budget from
        another one's.
        """
        budget = self._turn_budgets.get(conversation_id)
        if budget is None:
            return None
        instance = self.instances.get(conversation_id)
        return budget.spent(None if instance is None else instance.current_state)

    @property
    def _frames(self) -> dict[str, OpenFrame]:
        """The program frames by conversation id (the pipeline's one table)."""
        return self._pipeline.frames

    @property
    def _ambient(self) -> dict[str, AmbientRole]:
        """The ambient roles of the frames a role-wearing ``call`` pushed (the pipeline's table)."""
        return self._pipeline.ambient

    @property
    def _eval_scopes(self) -> dict[str, EvalScope]:
        """The bounds of the frames that run under an evaluated graph (the pipeline's table)."""
        return self._pipeline.eval_scopes

    def _scope_for(self, conversation_id: str) -> tuple[Any, ToolSource | None]:
        return self._pipeline.scope_for(conversation_id)

    def _exempt_turn_seconds(
        self, conversation_id: str, states: frozenset[str]
    ) -> None:
        """In the states *states* a spent clock does not forbid a turn of *conversation_id*."""
        budget = self._turn_budgets.get(conversation_id)
        if budget is not None:
            budget.exempt = states

    def turn_budget_steps(self, conversation_id: str) -> int | None:
        """Count the turns charged to ``conversation_id`` so far (its lifetime count).

        Contract: the number of turns the budget has counted (a rolled-back turn included,
        the greeting never), or ``None`` for a conversation with no limit, an unknown or
        ended id. Reads one record and takes no lock; the same fact ``turn_budget_spent``
        judges, so a driver that traces or reports steps reads it here and keeps no count.
        """
        budget = self._turn_budgets.get(conversation_id)
        return None if budget is None else budget.steps_taken

    def peek_turn(self, conversation_id: str) -> tuple[str, bool] | None:
        """The current state and whether a turn is in flight for ``conversation_id``.

        Contract: ``(current_state, turn_in_flight)``, or ``None`` for an unknown or ended id.
        Taken under ``_lock`` only and NEVER under or toward a conversation lock, so it neither
        waits for a turn (a thread) nor raises for one (a sibling task): this is the one read
        ``settle`` makes of a frame it must not disturb. The pair is a point-in-time fact of
        two attributes, not one consistent snapshot of a running turn: a caller that acts on
        ``turn_in_flight == False`` accepts that a turn may start right after (the next settle
        heals what that leaves).
        """
        with self._lock:
            instance = self.instances.get(conversation_id)
            if instance is None:
                return None
            return instance.current_state, conversation_id in self._active_turns

    @with_conversation_context
    def end_conversation(self, conversation_id: str, log: Any = None) -> None:
        """End conversation and clean up resources."""
        with self._lock:
            instance, conv_lock = _conversation_entry(
                self, conversation_id, missing_lock="unlocked"
            )

        # Acquire per-conversation lock to ensure no concurrent process_message.
        # Use timeout to prevent indefinite blocking if a thread is stuck.
        # DECISION plan-2026-09-21T203800-8a03483a/D-036
        # On timeout, REFUSE: log and raise FSMError, leaving the instance and
        # its lock untouched. Do NOT go back to "proceeding with cleanup": a
        # turn still holds the lock, so END handlers and the instance teardown
        # ran under a live turn (C12), and the `finally` then released a lock
        # this thread never acquired. The caller may retry once the turn ends.
        if conv_lock is not None:
            self._acquire_or_refuse(conv_lock, conversation_id)
            # DECISION plan-2026-12-01T194323-0bcc06f1/D-011
            # The wait for the gate is where another end_conversation of this id may
            # have ended it (or ended it and started the id again): re-check,
            # lock-free, that `instances` still holds the very instance looked up
            # above, like the readers (`_require_registered`). Do NOT skip it: a
            # second end then ran the END handlers again and tore down a NEW
            # conversation under a reused id. Do NOT take `_lock` here, under
            # `conv_lock`: it inverts the `_lock -> conv_lock` order (D-005 of plan
            # 9925aa3a, pinned by test_fsm_lock_order.py). Keep the identity read
            # lock-free, as `_require_registered` does for the readers.
            try:
                _require_registered(self, conversation_id, instance)
            except FSMError:
                conv_lock.release()
                raise
        try:
            with self._handlers_out_of_turn(conversation_id):
                self._execute_handlers(HandlerTiming.END_CONVERSATION, conversation_id)
        finally:
            # Clean up while holding conv_lock to prevent race with process_message.
            # Lock ordering is safe: process_message uses non-blocking conv_lock
            # acquisition, so _lock→conv_lock never creates circular wait.
            self._cleanup_conversation_resources(conversation_id)
            if conv_lock is not None:
                conv_lock.release()
        log.info(f"Conversation {conversation_id} ended")

    def prune_orphaned_locks(self) -> list[str]:
        """Remove locks for conversations that no longer have active instances.

        Pure lock bookkeeping: no handler runs and no conversation ends. Not
        to be confused with ``API.cleanup_stale_conversations``, the idle-time
        reaper that ends conversations. Returns the pruned conversation ids.
        """
        with self._lock:
            stale_ids = [
                cid for cid in self._conversation_locks if cid not in self.instances
            ]
            for cid in stale_ids:
                self._conversation_locks.pop(cid, None)
        if stale_ids:
            logger.info(f"Cleaned up {len(stale_ids)} stale conversation locks")
        return stale_ids

    # ----------------------------------------------------------
    # Pipeline delegation
    # ----------------------------------------------------------

    def _execute_handlers(
        self,
        timing: HandlerTiming,
        conversation_id: str,
        current_state: str | None = None,
        target_state: str | None = None,
        updated_keys: set[str] | None = None,
        error_context: dict[str, Any] | None = None,
    ) -> None:
        """Execute handlers at specified timing point."""
        if conversation_id not in self.instances:
            return
        self._pipeline.execute_handlers(
            self.instances[conversation_id],
            timing,
            current_state=current_state,
            target_state=target_state,
            updated_keys=updated_keys,
            error_context=error_context,
        )
