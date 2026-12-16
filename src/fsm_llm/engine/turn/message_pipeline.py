"""``MessagePipeline``: the 2-pass message processing engine.

- Pass 1: data extraction, transition evaluation, state transition.
- Pass 2: response generation from the final state.
- The handler bridge (handlers get a deep copy of the context; their deltas are merged back).

``FSMManager`` delegates all message processing here; the pipeline owns no instance and no
lock. This module holds the shell (constructor, ``get_state``, ``role_for``, ``llm_for``,
``execute_handlers``); the rest are the mixins of this package. The conversation kind's Pass-1
methods belong to its executor, which reads this class through ``_PipelineServices``.
"""

from __future__ import annotations

import copy
import threading
from collections.abc import Callable
from typing import Any

from fsm_llm.constants import (
    PROVENANCE_METADATA_KEY,
    RESERVED_CONTEXT_KEYS,
    has_internal_prefix,
)
from fsm_llm.context.layout import (
    DataExtractionPromptBuilder,
    FieldExtractionPromptBuilder,
    ResponseGenerationPromptBuilder,
)
from fsm_llm.core.definitions import (
    FSMDefinition,
    FSMError,
    FSMInstance,
    Role,
    State,
    StateNotFoundError,
)
from fsm_llm.core.state_kinds import StateKindName, kind_of
from fsm_llm.core.transition_evaluator import TransitionEvaluator
from fsm_llm.engine.classification import Classifier
from fsm_llm.engine.kinds import ExecutorsArg, check_executors
from fsm_llm.engine.kinds.frames import OpenFrame, admitted
from fsm_llm.engine.kinds.primitives import (
    ToolSource,
    check_tools,
    frame_targets,
    narrow_scope,
    targets_with_tools,
    tools_for,
)
from fsm_llm.engine.kinds.targets import EvalScope, TargetResolver, check_targets
from fsm_llm.engine.roles import AmbientRole, RoleCatalog, check_roles
from fsm_llm.handlers import HandlerSystem, HandlerTiming
from fsm_llm.llm import LLMInterface
from fsm_llm.logging import logger

from .arrival import ArrivalMixin
from .driver import DriverMixin
from .pass1 import Pass1Mixin
from .pass2 import Pass2Mixin
from .transitions import TransitionsMixin


class MessagePipeline(
    ArrivalMixin,
    DriverMixin,
    Pass1Mixin,
    TransitionsMixin,
    Pass2Mixin,
):
    """2-pass message processing pipeline.

    Handles data extraction, transition evaluation, state transitions,
    response generation, and handler execution. Stateless with respect
    to conversation instances — all state is passed as parameters.
    """

    def __init__(
        self,
        llm_interface: LLMInterface,
        data_extraction_prompt_builder: DataExtractionPromptBuilder,
        response_generation_prompt_builder: ResponseGenerationPromptBuilder,
        transition_evaluator: TransitionEvaluator,
        handler_system: HandlerSystem,
        fsm_resolver: Callable[[str], FSMDefinition],
        field_extraction_prompt_builder: FieldExtractionPromptBuilder | None = None,
        *,
        executors: ExecutorsArg | None = None,
        targets: TargetResolver | None = None,
        roles: RoleCatalog | None = None,
        tools: ToolSource | None = None,
    ):
        self.llm_interface = llm_interface
        self.data_extraction_prompt_builder = data_extraction_prompt_builder
        self.response_generation_prompt_builder = response_generation_prompt_builder
        self.transition_evaluator = transition_evaluator
        self.handler_system = handler_system
        self.fsm_resolver = fsm_resolver
        self.field_extraction_prompt_builder = (
            field_extraction_prompt_builder or FieldExtractionPromptBuilder()
        )
        # Content-keyed, bounded; see `_get_classifier`. The lock guards
        # check/construct/evict/insert as one unit (review W2, step 2).
        self._classifier_cache: dict[str, Classifier] = {}
        self._classifier_cache_lock = threading.Lock()
        # Per-pipeline executors by kind name (read-only after this line, so any
        # thread may read it); they override the module table of `engine/kinds/registry.py`
        # for this pipeline only. See `executors.check_executors`.
        self._executors = check_executors(executors)
        # The resolver of the `call` kind (None: no state of the pipeline resolves a target);
        # the call executor reads it through `_PipelineServices.target_resolver` (D-021).
        # An explicit `tools=` with no resolver gives a one-purpose `ToolTargets` (plan 31d45e86 step 6).
        explicit_tools = check_tools(tools)
        self.target_resolver = targets_with_tools(
            check_targets(targets), explicit_tools
        )
        # The host catalog behind the names of a role (None: no catalog); read-only after this
        # line. `llm_for` is the one reader (plan 32019baf, step 10).
        self.role_catalog = check_roles(roles)
        # The one tool source (primitives, D-003): `tools=`, else the catalog's own registry; two
        # different registries are refused (`ValueError`). Read by the call kind from step 7 on.
        self.tools = tools_for(explicit_tools, self.role_catalog)
        # The program frames by conversation id (plan 2026-12-14-2a69a4ad): the ONE table of
        # what a frame carries. `FSMManager` drops an entry with its conversation.
        self.frames: dict[str, OpenFrame] = {}
        # The ambient role of a frame pushed by a `call` state that wears a role, by conversation
        # id (the one table, like `frames`; `FSMManager` drops an entry with its conversation).
        # Empty for every definition with no role on a call: the hot paths test it first.
        self.ambient: dict[str, AmbientRole] = {}
        # The bound of a frame that runs an evaluated graph value or was pushed from inside one,
        # by conversation id (the one table, dropped with its conversation like `ambient`).
        self.eval_scopes: dict[str, EvalScope] = {}

    def scope_for(self, conversation_id: str) -> tuple[Any, ToolSource | None]:
        """The resolver and the tool source of the states of *conversation_id*: a program
        frame's own tools and no other target, else the pipeline's; narrowed to the tool names of
        the ambient role of the frame when it names some, and to the allow-list (tools AND
        executables) of the evaluated graph the frame runs under (never widened). Both bound the
        HOST tools: a program's own step stays when every host tool it runs is allowed."""
        frame = self.frames.get(conversation_id)
        if frame is None:
            scope = self.target_resolver, self.tools
        else:
            scope = frame_targets(frame.tools), frame.tools
        ambient = self.ambient.get(conversation_id) if self.ambient else None
        if ambient is not None and ambient.tools is not None:
            scope = narrow_scope(*scope, admitted(frame, ambient.tools))
        bound = self.eval_scopes.get(conversation_id) if self.eval_scopes else None
        if bound is not None:
            scope = narrow_scope(*scope, admitted(frame, bound.allow), frames=True)
        return scope

    def ambient_of(self, instance: FSMInstance) -> AmbientRole | None:
        """The ambient role of the frame *instance* runs in, or ``None`` (a root, a frame of a
        call that wears no role, every definition with no role: one empty-dict test)."""
        if not self.ambient:
            return None
        frame_id = instance.context.data.get("_conversation_id")
        return self.ambient.get(frame_id) if isinstance(frame_id, str) else None

    def role_label(self, instance: FSMInstance, state: State) -> str | None:
        """The role NAME that labels the model calls of *state*: its own role, else the name of
        the ambient role of its frame (a label and a record, never an input of a decision)."""
        if state.role is not None:
            return state.role
        ambient = self.ambient_of(instance)
        if ambient is None or kind_of(state).name not in (
            StateKindName.CONVERSATION.value,
            StateKindName.LLM.value,
        ):
            return None
        return ambient.name

    def get_state(
        self, instance: FSMInstance, conversation_id: str | None = None
    ) -> State:
        """Resolve current State from FSM definition."""
        log = (
            logger.bind(conversation_id=conversation_id) if conversation_id else logger
        )

        fsm_def = self.fsm_resolver(instance.fsm_id)
        if instance.current_state not in fsm_def.states:
            error_msg = (
                f"State '{instance.current_state}' not found in FSM '{instance.fsm_id}'"
            )
            log.error(error_msg)
            raise StateNotFoundError(error_msg)

        return fsm_def.states[instance.current_state]

    # ----------------------------------------------------------
    # Roles: the seams of the conversation-state overlay (plan 32019baf, step 10)
    # ----------------------------------------------------------

    def role_for(self, instance: FSMInstance, state: State) -> Role | None:
        """The ``Role`` *state* wears in the definition of *instance*, or ``None``.

        Interface contract: ``state`` is the current state of ``instance``. The table read is the
        instance's OWN definition (``fsm_resolver(instance.fsm_id)``): a pushed child answers from
        ITS roles table, never its parent's. A state with no role returns ``None`` after one
        attribute test (no resolver call), the hot path of every definition without roles. A state
        of a kind other than ``conversation`` returns ``None`` too, wearing a role or not: the
        overlay (persona, instructions, model, read scope) is the conversation kind's, and a
        ``call`` state's role has no consumer. A role name the table lacks cannot occur after load;
        if it does, ``FSMError`` names the state and the role and nothing falls back silently.
        """
        name = state.role
        ambient = self.ambient_of(instance)
        if name is None and ambient is None:
            return None
        # DECISION plan-2026-12-04T145454-32019baf/D-030
        # only a `conversation` state wears a role in the pipeline (finding B-02).
        # A `call` state's role is the ambient role of the frame it pushes (below), never the
        # reply the call state speaks itself: applying its persona or model to that reply would
        # put the role on the parent's own reply as well. Do NOT widen this test to `call`.
        if kind_of(state).name != StateKindName.CONVERSATION.value:
            # a `call` state's role is never the reply it speaks itself: that reply stays on the conversation's interface, with no role text
            return None
        own: Role | None = None
        if name is not None:
            own = self.fsm_resolver(instance.fsm_id).roles.get(name)
            if own is None:
                raise FSMError(
                    f"state '{state.id}' names role '{name}', which the roles table of FSM "
                    f"'{instance.fsm_id}' does not hold",
                    {"state_id": state.id, "role": name},
                )
        # DECISION plan-2026-12-16T004830-b437dce8/D-028
        # A frame pushed by a `call` state that wears a role carries that role as its AMBIENT role:
        # a conversation state with no role of its own speaks with it, one with a role of its own
        # keeps its own persona, instructions and connection (field by field, own first) and takes
        # only what it leaves unset. The table read for `own` stays the frame's OWN definition: a
        # child never reads its parent's roles table. Do NOT return the ambient role for a state
        # of another kind and do NOT build it here from a record: it was derived from the
        # parent's call state when the frame was pushed or restored (`engine/api/role_frames.py`).
        if ambient is None:
            return own
        return ambient.overlay(own)

    def llm_for(self, instance: FSMInstance, state: State) -> LLMInterface:
        """The interface that serves the EXTRACTION and REPLY calls of *state* (field and bulk
        extraction, the Ollama memo gate, the reply, the stream and the greeting).

        Interface contract: returns ``self.llm_interface`` ITSELF (the same object, never a wrapper)
        when ``role_for`` is ``None`` or the role names no model; else
        ``role_catalog.interface(role.model)``. A role that names a model while the pipeline has no
        catalog cannot occur after ``API`` construction (``_require_roles`` refuses it); if it does,
        ``FSMError`` names the role, never a silent fallback. Failures of the catalog
        (``MissingExecutorError`` for an unknown name, ``FSMError`` for a failed factory) propagate
        unchanged.

        Only the conversation executor and Pass 2 call this. The classifier and the tie-break keep
        the conversation's own interface.
        """
        # DECISION plan-2026-12-04T145454-32019baf/D-014
        # the role's interface serves the EXTRACTION and REPLY calls only. The
        # classifier and the tie-break keep the conversation's own interface (and its credentials)
        # unless a classification entry names its own model. Do NOT route `Classifier` through
        # `llm_for`, and do NOT wrap `self.llm_interface` here: a role-free state gets the same object.
        role = self.role_for(instance, state)
        model = None if role is None else role.model
        if role is None and kind_of(state).name == StateKindName.LLM.value:
            # an llm state wears no role; the ambient role of its frame gives the connection
            ambient = self.ambient_of(instance)
            model = None if ambient is None else ambient.model
        if model is None:
            return self.frame_interface(instance)
        catalog = self._catalog_for(instance, state, model)
        if catalog is None:
            raise FSMError(
                f"state '{state.id}' wears role '{self.role_label(instance, state)}', which "
                f"names the connection '{model}', and this pipeline has no role catalog",
                {
                    "state_id": state.id,
                    "role": self.role_label(instance, state),
                    "connection": model,
                },
            )
        return catalog.interface(model)

    def _catalog_for(
        self, instance: FSMInstance, state: State, model: str
    ) -> RoleCatalog | None:
        """The catalog that serves the connection *model* for *state*: the pipeline's own, except
        for a connection that came from an ambient role that brings its catalog (a spawned run
        wears a role of its spawner). A connection the state's own role names stays the pipeline's."""
        ambient = self.ambient_of(instance)
        if ambient is None or ambient.catalog is None or ambient.model != model:
            return self.role_catalog
        name = state.role
        if name is not None:
            own = self.fsm_resolver(instance.fsm_id).roles.get(name)
            if own is not None and own.model is not None:
                return self.role_catalog
        catalog: RoleCatalog = ambient.catalog
        return catalog

    def frame_interface(self, instance: FSMInstance) -> LLMInterface:
        """The interface of the program frame *instance* runs in when its program brings one
        (``OpenFrame.llm_interface``), else ``self.llm_interface`` itself."""
        frames = getattr(
            self, "frames", None
        )  # a pipeline a test built with no __init__
        if not frames:
            return self.llm_interface
        frame = frames.get(instance.context.data.get("_conversation_id") or "")
        own: LLMInterface | None = getattr(frame, "llm_interface", None)
        return self.llm_interface if own is None else own

    # ----------------------------------------------------------
    # Handler execution bridge
    # ----------------------------------------------------------

    def execute_handlers(
        self,
        instance: FSMInstance,
        timing: HandlerTiming,
        *,
        current_state: str | None = None,
        target_state: str | None = None,
        updated_keys: set[str] | None = None,
        error_context: dict[str, Any] | None = None,
    ) -> None:
        """Run the handlers of one timing point.

        Handlers get a deep copy of the context; the delta they return is merged back into the
        instance, a ``None`` value deleting its key (an ERROR delta is not merged). Everything after
        ``timing`` is keyword-only, so a positional argument cannot silently bind to
        ``current_state``.
        """
        # DECISION plan-2026-09-19T175721-21cd7f8e/D-022
        # Zero handlers at this timing: nothing can read or return a delta, so
        # skip the deep copy (14 -> ~4 copies on a zero-handler advance turn, and
        # a non-copyable context value no longer crashes a handler timing). Do NOT
        # extend this to the D-012 pre-turn snapshots below: rollback needs them.
        # A Mock(spec=HandlerSystem) returns a truthy Mock here and keeps the path.
        #
        # DECISION plan-2026-09-19T175721-21cd7f8e/D-029
        # `handlers_at` is an OPTIONAL fast-path hook, not part of the public
        # `handler_system=` seam: a duck-typed system with only
        # `execute_handlers` must keep working. Do NOT call it unguarded (RB-11).
        handlers_at = getattr(self.handler_system, "handlers_at", None)
        if callable(handlers_at) and not handlers_at(timing):
            return
        context = copy.deepcopy(instance.context.data)

        if error_context:
            context.update(error_context)

        def merge_delta(delta: dict[str, Any]) -> None:
            """Apply a handler delta dict to the instance context (None = delete)."""
            # DECISION plan-2026-09-19T175721-21cd7f8e/D-018
            # An ERROR handler runs after the turn was rolled back; merging its
            # returned dict would write into that rolled-back state (RA-07).
            # update_context is the supported write path. Do NOT re-enable.
            if timing is HandlerTiming.ERROR:
                if delta:
                    logger.debug(
                        f"ERROR handler delta not merged (turn rolled back): "
                        f"{sorted(delta)}"
                    )
                return
            # DECISION plan-2026-09-20T114608-a8e47b88/D-018
            # This is the ONE place a handler-returned `None` deletes a
            # context key -- `ContextCompactor.compact`/`prune` included.
            # Those two only ever see `instance.context.data` (a plain dict,
            # via this method's own `context` variable above); they cannot
            # reach `.metadata` themselves and never delete anything
            # directly, so the fix cannot live inside them without changing
            # their public `context: dict[str, Any]` signature. Every
            # None-delta deletion, from ANY handler, passes through here --
            # do NOT special-case `ContextCompactor` with a second deletion
            # site; that would leave the exact same stale-digest gap for
            # every other handler using this same convention. A deleted
            # key's provenance digest must go with it or a pruned
            # low-entropy value's digest can outlive its plaintext in a
            # persisted session file (findings/residual-findings-verify.md
            # #8). See decisions.md D-018.
            for key, value in delta.items():
                # DECISION plan-2026-09-21T203800-8a03483a/D-020
                # Framework-seeded keys (constants.RESERVED_CONTEXT_KEYS) are
                # never set or deleted by a handler delta. Do NOT widen this to
                # every `has_internal_prefix` key: agents handlers own internal
                # keys (`_replan_count`, `_max_iterations`) that must merge.
                # An unchanged echo (a handler returning its whole context) is
                # skipped silently; only a real overwrite/delete warns (D-035).
                if has_internal_prefix(key) and key in RESERVED_CONTEXT_KEYS:
                    stored = instance.context.data.get(key)
                    if value is None or value != stored:
                        logger.warning(
                            f"Handler delta at {timing.name} tried to "
                            f"{'delete' if value is None else 'overwrite'} "
                            f"reserved context key '{key}'; ignored"
                        )
                    continue
                if value is None:
                    instance.context.data.pop(key, None)
                    prov = instance.context.metadata.get(PROVENANCE_METADATA_KEY)
                    if prov is not None:
                        prov.pop(key, None)
                else:
                    instance.context.data[key] = value

        try:
            updated_context = self.handler_system.execute_handlers(
                timing=timing,
                current_state=current_state or instance.current_state,
                target_state=target_state,
                context=context,
                updated_keys=updated_keys,
            )

            if updated_context:
                merge_delta(updated_context)

        except Exception as e:
            # DECISION plan-2026-07-18T051819-80b0bd4d/D-006 [STALE]: re-raise UNCONDITIONALLY.
            # HandlerSystem.execute_handlers raises only when handler_error_mode == "raise" OR
            # the failing handler is critical=True, so anything escaping it already
            # means "must propagate". Do NOT reintroduce an `if handler_error_mode == "raise"`
            # re-gate here: it swallowed every critical failure under "continue".
            #
            # SCOPE OF THE partial-context MERGE BELOW: it preserves what earlier
            # handlers at this timing point already produced, and that survives for
            # CONTEXT_UPDATE. It does NOT survive at POST_TRANSITION:
            # _execute_state_transition intentionally restores the pre-transition
            # snapshot (see the rollback below) taken BEFORE these handlers ran, so
            # the rollback overwrites this merge. That override is deliberate and
            # correct — a half-applied transition is worse than a lost partial
            # delta. Pinned by tests/test_fsm_llm/test_pipeline_handler_contract.py::
            # TestPostTransitionHandlerFailure.  It also does not survive for a key
            # that the pre-transition CONTEXT_UPDATE rollback owns (D-005 shape (c));
            # every other key at that timing point is preserved as stated.
            #
            # UPDATE (D-002, plan-2026-09-12T065608-089d0ec7): for PRE_PROCESSING
            # and POST_PROCESSING specifically, this merge no longer survives a
            # raise that escapes to MessagePipeline.process()/process_stream():
            # those two call sites are now each individually wrapped in a
            # restore-on-exception block that reverts the whole pre-turn snapshot
            # (turn-atomicity), which runs immediately after this merge and undoes
            # it. The merge below still happens (so a caller catching the
            # exception at THIS layer, below process(), still sees the partial
            # delta applied to `instance.context.data` for one statement), but
            # process()/process_stream() wipe it before the exception reaches
            # their caller. See D-002 in decisions.md and
            # test_pipeline_handler_contract.py::TestPartialHandlerResultsPreserved
            # (updated by the same step) for the narrowed contract.
            merge_delta(getattr(e, "partial_context", None) or {})
            logger.error(f"Handler execution error at {timing.name}: {e!s}")
            raise
