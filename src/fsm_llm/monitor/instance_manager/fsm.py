"""FSM instances of ``InstanceManager``: launch, conversations, messages (plan d454fd62 step 93; the old ``monitor/instance_manager.py``, same dotted path).

``FsmMixin``: ``launch_fsm`` (a preset or raw JSON to a managed ``API``), ``start_conversation``,
``send_message``, ``end_conversation`` and the two helpers that end a conversation and complete the instance,
``get_fsm_conversations`` and ``_resolve_fsm_data``. The method bodies are the old ones, moved.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fsm_llm import API, RoleCatalog
from fsm_llm.core.codes import MessageSource, Status, message_source
from fsm_llm.core.definitions import DEFAULT_SYNTHESIS_RESULT_KEY, MissingExecutorError
from fsm_llm.core.fsm_library import load_fsm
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
from .examples import load_preset_json
from .handlers import register_monitor_handlers
from .managed import ManagedFSM, _new_instance_id
from .roles import role_error_text
from .surface import _InstanceSurface

# the three final `synthesis_result` statuses (the wire strings of `core.codes.Status`; the
# synthesis package is imported only when a synthesize state is launched, `_build_api`)
_FINAL = (Status.OK.value, Status.FAILED.value, Status.ABORTED.value)
_MAX_STEP_ON = 3  # a router state after a failure, then the reply state


def _refusal(e: MissingExecutorError, fsm_data: dict[str, Any] | None = None) -> str:
    """The 400 text for a state kind the monitor cannot run, in dashboard words.

    A refusal that names a role (``details["role"]``, a role that needs a catalog the monitor has
    not got or lacks a name of, plan 32019baf step 24) says so in ``roles.role_error_text``'s words.
    A ``call`` state keeps the D-034 text below byte for byte; when that state wears a role
    (read from ``fsm_data``) one clause names the role and says it is shown, not run.

    # DECISION plan-2026-12-04T145454-32019baf/D-021
    # a refusal that names a role says so in `roles.role_error_text` words; the
    # D-034 text of a `call` state stays byte-identical and only gains one clause when the state
    # wears a role. Do NOT reword that text, do NOT wire `targets=` to run a role on a call state
    # (Tier B runs from Python, `fsm-llm-run` or a workflow) and do NOT refuse a persona-only role:
    # it needs no catalog.
    # DECISION plan-2026-11-28T175224-276ef57a/D-022
    # Core's message tells a Python caller to pass `executors=`/`targets=`, which a dashboard user
    # cannot do: do NOT pass it through. A `synthesize` state runs only under `--library` (D-035,
    # the executor built in `_build_api`); do NOT register an ExecutableTargets here.

    # DECISION plan-2026-11-28T175224-276ef57a/D-034
    # A `call` state stays refused, and the text says why: a frame call hands the conversation to
    # the child, so the user's next messages drive a strategy built for a run loop (12 to 22 s per
    # message on a 9b while the parent never answers), and a delegated call spends a parent step per
    # poll. Do NOT wire `targets=` into the chat and do NOT drop the reason or the remedy
    # (`fsm-llm-run`, or a workflow step).
    """
    if (text := role_error_text(e)) is not None:
        return text
    where = f" ('{e.state_id}')" if e.state_id else ""
    if e.kind == "call":
        states = (fsm_data or {}).get("states")
        state = states.get(e.state_id) if isinstance(states, dict) else None
        role = state.get("role") if isinstance(state, dict) else None
        wears = f" (the state wears role '{role}', which is shown and checked, not run)"
        return (
            f"this FSM has a 'call' state{where}, which the monitor cannot run: a call hands the "
            "chat to the child and the next messages drive it, and a strategy is built for a run "
            "loop, not a chat; run the target with fsm-llm-run or as a workflow step"
            + (wears if isinstance(role, str) else "")
        )
    what = f"a '{e.kind}' state" if e.kind else "a state of a kind it cannot run"
    return (
        f"this FSM has {what}{where}, which the monitor cannot run (it has no executor or "
        "target resolver for it); run it from Python instead"
    )


def _build_api(
    library: Path | None,
    fsm_data: dict[str, Any],
    model: str,
    temperature: float,
    roles: RoleCatalog | None = None,
) -> API:
    """The ``API`` of a definition, with a ``SynthesizeExecutor`` only when a library is attached.

    Contract: raises ``ValueError`` (a 400) for a state kind the monitor cannot run and for a role
    that needs a catalog the monitor has not got (*roles* is the manager's catalog or ``None``; a
    persona-only role needs none). The executor is built here, in server code, from the launch
    model and the library; nothing of it comes from a request.
    """
    executors = None
    while True:
        try:
            return API.from_definition(
                fsm_data,
                model=model,
                temperature=temperature,
                executors=executors,
                roles=roles,
            )
        except MissingExecutorError as e:
            # DECISION plan-2026-11-28T175224-276ef57a/D-035
            # The narrow supersession of D-022 for `synthesize`: with `--library DIR` the
            # monitor registers ONE `SynthesizeExecutor` built here: the launch model, an
            # `FSMLibrary` at `DIR/synthesis`, the default policy with `max_synthesis_seconds`
            # under the 120 s route cap, no reviewer (a compile that needs approval fails
            # closed), no simulator. Do NOT take a reviewer, a policy, an executor, a path or a
            # model for the synthesizer from a request, do NOT give it an approver, and do NOT
            # register it without `--library`: the refusal below stays then.
            if executors is None and e.kind == "synthesize" and library is not None:
                # lazy: the monitor loads the synthesis package when it first needs it
                from fsm_llm.synthesis import (
                    FSMLibrary,
                    FSMSynthesizer,
                    SynthesisPolicy,
                    SynthesizeExecutor,
                )

                synthesizer = FSMSynthesizer(
                    model=model,
                    policy=SynthesisPolicy(max_synthesis_seconds=SYNTHESIS_MAX_SECONDS),
                    library=FSMLibrary(library / "synthesis"),
                )
                executors = [SynthesizeExecutor(synthesizer)]
                continue
            raise ValueError(_refusal(e, fsm_data)) from e


def _step_on(inst: ManagedFSM, conversation_id: str, response: str) -> str:
    """*response* followed by the replies of the host steps a settled synthesize state still owes.

    The engine runs no parent turn after a child's pop (``docs/synthesis.md``), so a host whose
    top frame sits on a synthesize state with a final result is advanced here, as the rig of
    ``tests/test_fsm_llm_synthesis`` does, and one message goes on to the host's wrap-up. A host
    with no synthesize state gets *response* back untouched.
    """
    api, replies = inst.api, [response]
    for _ in range(_MAX_STEP_ON):
        if (
            not inst.synthesize_keys
            or api.has_conversation_ended(conversation_id)
            or api.get_stack_depth(conversation_id) != 1
        ):
            break
        key = inst.synthesize_keys.get(api.get_current_state(conversation_id))
        record = api.get_data(conversation_id).get(key) if key else None
        if not isinstance(record, dict) or record.get("status") not in _FINAL:
            break
        replies.append(api.advance(conversation_id).response or "")
    return "\n".join(r for r in replies if r) if len(replies) > 1 else response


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
        api = _build_api(
            self._library, fsm_data, resolve_model(model), temperature, catalog
        )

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
            source=preset_id
            or (f"library:{library_name}" if library_name else "custom"),
        )
        managed.synthesize_keys = {
            sid: state["synthesize"].get("result_key", DEFAULT_SYNTHESIS_RESULT_KEY)
            for sid, state in fsm_data["states"].items()
            if state.get("synthesize")
        }
        managed.state_roles = state_roles
        managed.roles = catalog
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
