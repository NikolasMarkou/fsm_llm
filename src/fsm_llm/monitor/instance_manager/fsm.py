"""FSM instances of ``InstanceManager``: launch, conversations, messages.

``FsmMixin``: ``launch_fsm`` (a preset or raw JSON to a managed ``API``),
``start_conversation``, ``send_message``, ``end_conversation``, the helpers that end a
conversation and complete the instance, ``get_fsm_conversations`` and
``_resolve_fsm_data``.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from fsm_llm import API, RoleCatalog
from fsm_llm.core.codes import MessageSource, message_source
from fsm_llm.core.definitions import MissingExecutorError
from fsm_llm.core.fsm_library import load_fsm
from fsm_llm.engine.api.chat_calls import finish_calls
from fsm_llm.handlers import HandlerExecutionError
from fsm_llm.llm import resolve_model
from fsm_llm.logging import logger

from ..constants import (
    DEFAULT_FSM_TEMPERATURE,
    SYNTHESIS_MAX_SECONDS,
)
from ..definitions import (
    ConversationSnapshot,
)
from ..exceptions import (
    ConversationEndingError,
    LibraryNotConfiguredError,
    MonitorCapacityError,
)
from ..pipeline import unresolved_targets
from .examples import load_preset_json
from .handlers import register_monitor_handlers
from .managed import ManagedFSM, PipelineRun, _new_instance_id
from .roles import role_error_text
from .surface import _InstanceSurface


def _states_with(fsm_data: Any, field: str) -> list[str]:
    """The ids of the raw states of *fsm_data* that declare *field*."""
    states = fsm_data.get("states") if isinstance(fsm_data, dict) else None
    if not isinstance(states, dict):
        return []
    return [
        sid
        for sid, state in states.items()
        if isinstance(state, dict) and state.get(field) is not None
    ]


def _refusal(e: MissingExecutorError, fsm_data: dict[str, Any] | None = None) -> str:
    """The 400 text for a state kind the monitor cannot run, in dashboard words.

    A refusal that names a role (``details["role"]``, a role that needs a catalog the monitor has
    not got or lacks a name of, plan 32019baf step 24) says so in ``roles.role_error_text``'s words.
    A ``call`` state on a monitor with no executable registry keeps the D-034 text below byte
    for byte (with ``--library`` or ``--executables`` it launches, ``_build_api``); when that state wears a role
    (read from ``fsm_data``) one clause names the role and says it is shown, not run.

    # DECISION plan-2026-12-04T145454-32019baf/D-021
    # a refusal that names a role says so in `roles.role_error_text` words; the
    # D-034 text of a `call` state stays byte-identical and only gains one clause when the state
    # wears a role. Do NOT reword that text and do NOT refuse a persona-only role:
    # it needs no catalog.
    # DECISION plan-2026-11-28T175224-276ef57a/D-022
    # Core's message tells a Python caller to pass `executors=`/`targets=`, which a dashboard user
    # cannot do: do NOT pass it through. A `synthesize` state runs only under `--library` (D-035,
    # the registry built in `_build_api`).

    # DECISION plan-2026-11-28T175224-276ef57a/D-034
    # With no executable registry a `call` state stays refused, and the text says why. A frame
    # left to `converse` alone takes the chat over (12 to 22 s per message on a 9b while the
    # parent never answers), so do NOT wire `targets=` into a chat that does not call
    # `finish_calls` after each turn, and do NOT drop the reason or the remedy (`fsm-llm-run`).
    """
    if (text := role_error_text(e)) is not None:
        return text
    where = f" ('{e.state_id}')" if e.state_id else ""
    synthesize = _states_with(fsm_data, "synthesize")
    if synthesize and not _states_with(fsm_data, "call"):
        # a synthesize state is loaded as call states: name the state the author wrote
        return (
            f"this FSM has a 'synthesize' state ('{synthesize[0]}'), which the monitor cannot "
            "run (it has no executor or target resolver for it); run it from Python instead"
        )
    if e.kind == "call":
        own, state_id = _states_with(fsm_data, "call"), e.state_id
        if (
            own and state_id not in own
        ):  # the first one found may be a synthesize state's
            state_id = own[0]
            where = f" ('{state_id}')"
        states = (fsm_data or {}).get("states")
        state = states.get(state_id) if isinstance(states, dict) else None
        role = state.get("role") if isinstance(state, dict) else None
        wears = f" (the state wears role '{role}', which is shown and checked, not run)"
        return (
            f"this FSM has a 'call' state{where}, which the monitor cannot run: a call hands the "
            "chat to the child and the next messages drive it, and a strategy is built for a run "
            "loop, not a chat; run the target with fsm-llm-run"
            + (wears if isinstance(role, str) else "")
        )
    what = f"a '{e.kind}' state" if e.kind else "a state of a kind it cannot run"
    return (
        f"this FSM has {what}{where}, which the monitor cannot run (it has no executor or "
        "target resolver for it); run it from Python instead"
    )


def _synthesis_of(
    library: Path | None,
    fsm_data: dict[str, Any],
    model: str,
    registry: Callable[[], Any] | None,
) -> Any:
    """The ``SynthesisRegistry`` a launch gets, or ``None``: only with ``--library`` and only for
    a definition that holds a synthesize state. A ``call`` state of its own is resolved by the
    operator's *registry*."""
    # DECISION plan-2026-11-28T175224-276ef57a/D-035
    # The narrow supersession of D-022 for `synthesize`: with `--library DIR` the monitor builds
    # ONE `SynthesisRegistry` here: the launch model, an `FSMLibrary` at `DIR/synthesis`, the
    # default policy with `max_synthesis_seconds` under the 120 s route cap, no reviewer (a
    # compile that needs approval fails closed), no simulator. Do NOT take a reviewer, a policy, a
    # registry, a path or a model for the compile from a request, do NOT give it an approver, and
    # do NOT build it without `--library`: the refusal stays then.
    if library is None or not _states_with(fsm_data, "synthesize"):
        return None
    # lazy: the monitor loads the synthesis package when it first needs it
    from fsm_llm.synthesis import FSMLibrary, SynthesisPolicy, SynthesisRegistry

    own = _states_with(fsm_data, "call") and registry is not None
    return SynthesisRegistry(
        model=model,
        policy=SynthesisPolicy(max_synthesis_seconds=SYNTHESIS_MAX_SECONDS),
        library=FSMLibrary(library / "synthesis"),
        targets=registry() if own and registry is not None else None,
    )


def _unresolved_refusal(fsm_data: dict[str, Any], registry: Any) -> str | None:
    """The 400 text for the ``call`` targets *registry* answers with no frame, or ``None``.

    Without it the launch succeeds and the first step ends ``failed/unknown_target`` with an empty
    reply (plan 6790f902 D-005). A tool preset of a Steps pipeline is such a target: it resolves to
    no frame outside a Run, so the text sends the user to the Steps mode.
    """
    found = unresolved_targets(fsm_data, registry)
    if not found:
        return None
    return "; ".join(
        f"the call state '{state_id}' targets '{target}', which "
        + (
            "needs operator tools: run it from the Builder's Steps mode"
            if registry.non_frame_kind(target) is not None
            else "does not resolve to an executable this monitor can run"
        )
        for state_id, target in found
    )


def _build_api(
    fsm_data: dict[str, Any],
    model: str,
    temperature: float,
    roles: RoleCatalog | None = None,
    registry: Callable[[], Any] | None = None,
    synthesis: Any = None,
) -> API:
    """The ``API`` of a definition: the targets and tools of *synthesis* when there is one, a
    target resolver only for a ``call`` state and only when *registry* is given.

    Contract: raises ``ValueError`` (a 400) for a state kind the monitor cannot run and for a role
    that needs a catalog the monitor has not got (*roles* is the manager's catalog or ``None``; a
    persona-only role needs none). *registry* returns the operator's executable registry (``None``
    when the monitor was given neither ``--library`` nor ``--executables``; called at most once,
    from a worker thread); nothing of it or of *synthesis* comes from a request.
    """
    options = {} if synthesis is None else synthesis.api_options()
    while True:
        try:
            return API.from_definition(
                fsm_data, model=model, temperature=temperature, roles=roles, **options
            )
        except MissingExecutorError as e:
            if "targets" not in options and e.kind == "call" and registry is not None:
                options["targets"] = registry()
                # DECISION plan-2026-12-17T131134-6790f902/D-005
                # An unresolved `call` target is refused HERE, by name, not left to end the first
                # step `failed/unknown_target` with an empty reply. Only the operator-registry
                # path is judged: a synthesis registry (a `synthesize` host) resolves its own
                # targets, so do NOT judge it and do NOT move this check ahead of the attach.
                refusal = _unresolved_refusal(fsm_data, options["targets"])
                if refusal is not None:
                    raise ValueError(refusal) from e
                continue
            raise ValueError(_refusal(e, fsm_data)) from e


def _step_on(inst: ManagedFSM, conversation_id: str, response: str) -> str:
    """*response* followed by the replies of the steps a synthesize state takes on its own.

    The compile, the push of the procedure and the steps after it are turns of the conversation,
    so one user message is followed by ``SynthesisRegistry.drive``. A host with no synthesize
    state gets *response* back untouched.
    """
    if inst.synthesis is None:
        return response
    replies = inst.synthesis.drive(inst.api, conversation_id)
    return "\n".join(r for r in (response, *replies) if r)


class FsmMixin(_InstanceSurface):
    """Launching FSM instances and driving their conversations."""

    def launch_fsm(
        self,
        preset_id: str | None = None,
        fsm_json: dict[str, Any] | None = None,
        model: str | None = None,
        temperature: float = DEFAULT_FSM_TEMPERATURE,
        label: str = "",
        library_name: str | None = None,
    ) -> ManagedFSM:
        """Launch a new FSM instance from a preset, raw JSON or a library name.

        ``library_name`` (an FSM saved with ``core.fsm_library``) is the one source of
        its launch: beside a preset id or raw JSON it is a ``ValueError``; with no
        library attached it is ``LibraryNotConfiguredError``; a bad or unknown name is
        the library's own ``LibraryError``.
        """
        if library_name is not None and (preset_id is not None or fsm_json is not None):
            raise ValueError(
                "Give one of preset_id, fsm_json or library_name, not several"
            )
        fsm_data = self._resolve_fsm_data(preset_id, fsm_json, library_name)
        if fsm_data is None:
            raise ValueError("Must provide either preset_id, fsm_json or library_name")
        instance_id = _new_instance_id()
        catalog = (
            self.roles
        )  # read once: the one the API is built with and the usage reads
        given = self._library is not None or self._executables_attached
        registry = self.executable_registry if given else None
        resolved = resolve_model(model)
        synthesis = _synthesis_of(self._library, fsm_data, resolved, registry)
        api = _build_api(fsm_data, resolved, temperature, catalog, registry, synthesis)

        source = preset_id or (f"library:{library_name}" if library_name else "custom")
        return self._register_fsm(
            api, fsm_data, instance_id, label, source, catalog, synthesis
        )

    def _register_fsm(
        self,
        api: API,
        fsm_data: dict[str, Any],
        instance_id: str,
        label: str,
        source: str,
        catalog: Any,
        synthesis: Any,
        run: PipelineRun | None = None,
    ) -> ManagedFSM:
        """Wire the monitor handlers to *api*, wrap it in a ``ManagedFSM`` and register it.

        The tail of ``launch_fsm`` and of ``run_pipeline`` (*run* is the pipeline's, set before
        the capacity check reads it): raises ``MonitorCapacityError`` (the *api* closed, nothing
        registered) when there is no room.
        """
        # state id -> the NAME of the role it wears; the handlers below read this same dict, so
        # the events of a role state carry its role
        state_roles = {
            sid: state["role"]
            for sid, state in fsm_data["states"].items()
            if isinstance(state.get("role"), str)
        }

        # Per-instance collector, wired next to the global one
        collector = self._new_collector()
        register_monitor_handlers(api, collector, state_roles)
        register_monitor_handlers(api, self._global_collector, state_roles)

        managed = ManagedFSM(
            instance_id=instance_id,
            api=api,
            label=label or fsm_data.get("name", f"FSM-{instance_id[:6]}"),
            source=source,
        )
        managed.synthesis = synthesis
        managed.state_roles = state_roles
        managed.roles = catalog
        managed.run = run
        try:
            self._register_instance(managed, collector, "FSM")
        except MonitorCapacityError:
            api.close()  # refused: nothing was registered, the API holds nothing else
            raise
        return managed

    def start_conversation(
        self,
        instance_id: str,
        initial_context: dict[str, Any] | None = None,
    ) -> tuple[str, str]:
        """Start a conversation on a managed FSM instance."""
        with self._lock:
            inst = self._get_fsm(instance_id)
        # Run LLM call outside the lock to avoid blocking other operations
        conv_id, response = inst.api.start_conversation(initial_context or {})
        if inst.synthesis is None:  # a synthesize host is driven by its registry
            response = finish_calls(inst.api, conv_id, response)
        with self._lock:
            inst.conversation_ids.append(conv_id)
            if inst.status == "completed":
                inst.status = "running"
        return conv_id, response

    def send_message(
        self,
        instance_id: str,
        conversation_id: str,
        message: str,
    ) -> dict[str, Any]:
        """Send a message to a conversation and return response + state info."""
        with self._lock:
            inst = self._get_fsm(instance_id)
        with message_source(MessageSource.REMOTE_CLIENT):
            response = inst.api.converse(message, conversation_id)
            response = _step_on(inst, conversation_id, response)
        if inst.synthesis is None:
            response = finish_calls(inst.api, conversation_id, response)
        current_state = inst.api.get_current_state(conversation_id)
        is_terminal = inst.api.has_conversation_ended(conversation_id)

        if is_terminal:
            # The reply is already produced: a refusal to end is logged, the
            # conversation stays open and a later end_conversation retries.
            try:
                self._finish_conversation(inst, conversation_id)
            except Exception as e:
                logger.debug(
                    f"Failed to end terminal conversation {conversation_id}: {e}"
                )

        return {
            "response": response,
            "current_state": current_state,
            "is_terminal": is_terminal,
        }

    def end_conversation(self, instance_id: str, conversation_id: str) -> None:
        """End a conversation on a managed FSM instance."""
        with self._lock:
            inst = self._get_fsm(instance_id)
            if conversation_id not in inst.conversation_ids:
                raise KeyError(f"Conversation not found: {conversation_id}")
        self._finish_conversation(inst, conversation_id)

    def _finish_conversation(self, inst: ManagedFSM, conversation_id: str) -> None:
        """Cache the snapshot, end the conversation in the core (it fires
        END_CONVERSATION, closing the monitor/OTEL span, and frees it), and only
        then record it as ended: a refusal (``ConversationBusyError``)
        propagates and leaves it unmarked. The id stays in ``conversation_ids``
        so the conversation remains visible in the UI. An id already ended is a
        no-op; one being ended by another caller is refused (409).

        # DECISION plan-2026-11-27T201735-9283c1fd/D-005
        # The check (ended? being ended?) and the claim are ONE ``_lock`` scope: in two
        # scopes both callers pass the check and the loser fails inside the core with
        # a plain ``FSMError`` (a 500). The end itself runs OUTSIDE ``_lock`` (it fires
        # END handlers) and the claim is dropped in a ``finally`` (a refused end must
        # stay retryable). Do NOT hold ``_lock`` across ``api.end_conversation``, go
        # back to check-then-act, or answer the loser with a silent success.
        """
        with self._lock:
            if conversation_id in inst.ended_conversation_ids:
                return
            if conversation_id in inst.ending_conversation_ids:
                raise ConversationEndingError(
                    "conversation is already being ended",
                    conversation_id=conversation_id,
                )
            inst.ending_conversation_ids.add(conversation_id)
        try:
            self._cache_ended_conversation(inst.api, conversation_id, inst.instance_id)
            try:
                inst.api.end_conversation(conversation_id)
            except HandlerExecutionError:
                # An END handler failed AFTER the teardown: the conversation is gone, so it
                # is recorded as ended and the error still reaches the caller.
                if conversation_id not in inst.api.list_active_conversations():
                    self._mark_conversation_ended(inst, conversation_id)
                raise
            self._mark_conversation_ended(inst, conversation_id)
        finally:
            with self._lock:
                inst.ending_conversation_ids.discard(conversation_id)

    def _mark_conversation_ended(self, inst: ManagedFSM, conversation_id: str) -> None:
        """Record an ended conversation; complete the instance when every
        conversation it started has ended."""
        with self._lock:
            inst.ended_conversation_ids.add(conversation_id)
            if (
                inst.status == "running"
                and inst.conversation_ids
                and inst.ended_conversation_ids.issuperset(inst.conversation_ids)
            ):
                inst.status = "completed"

    def get_fsm_conversations(self, instance_id: str) -> list[ConversationSnapshot]:
        """Get all conversation snapshots for a managed FSM instance (active + ended)."""
        with self._lock:
            inst = self._get_fsm(instance_id)
            all_ids = list(inst.conversation_ids)
        snapshots = []
        for conv_id in all_ids:
            snap = self._snapshot_from_api(inst.api, conv_id)
            if snap is not None:
                snap.instance_id = instance_id
            else:
                snap = self._ended_snapshot(conv_id)  # ended: try the cache
            if snap is not None:
                snapshots.append(snap)
        return snapshots

    def _resolve_fsm_data(
        self,
        preset_id: str | None,
        fsm_json: dict[str, Any] | None,
        library_name: str | None = None,
    ) -> dict[str, Any] | None:
        """Resolve FSM definition from a library name, raw JSON or a preset ID."""
        if library_name is not None:
            root = self._library
            if root is None:
                raise LibraryNotConfiguredError("library not configured")
            return load_fsm(root, library_name)
        if fsm_json is not None:
            return fsm_json
        return None if preset_id is None else load_preset_json(preset_id)
