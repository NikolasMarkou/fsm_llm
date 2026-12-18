"""Steps pipelines of ``InstanceManager``: save, open for editing and run in the background.

``PipelineMixin``: ``save_pipeline`` and ``open_pipeline``; ``run_pipeline``, ``pipeline_status``
and ``cancel_pipeline``. The compile, the read-back and the tool rules are ``monitor.pipeline``'s;
this mixin reads and writes the library with them and hosts the run.

Interface contract (both need a library, else ``LibraryNotConfiguredError``; both read the
registry, so call them from a worker thread):

- ``save_pipeline(name, description, cards) -> {name, presets, warnings}``: compiles the cards,
  refuses a tool the operator source cannot serve, checks every tool preset (V7 against the
  operator's own allow-list) and the FSM (``check_fsm`` with the input ``request``, no error),
  then writes the presets, the FSM and reloads the registry. A name that exists is replaced only
  when it is itself a Steps pipeline (``read_pipeline`` accepts it) and each preset file that
  exists is exactly a tool preset of that step; anything else is ``LibraryError`` ``exists``
  (409), naming why. ``ValueError`` (400) for a card the compiler or a check refuses.
- ``open_pipeline(name) -> {name, description, cards}``: ``read_pipeline`` of the stored FSM,
  or ``ValueError("not a Steps pipeline: ...")``; ``LibraryError`` for a name that is not there.
- ``run_pipeline(library_name, request, *, model, seconds, max_tokens) -> ManagedFSM``: returns at
  once, before the first model call. The stored FSM must be accepted by ``read_pipeline`` (the
  gate: a hand-edited file never runs) and every target and tool must resolve
  (``pipeline_targets``): ``ValueError`` (400) otherwise, ``ModelNotConfiguredError`` without a
  model, ``MonitorCapacityError`` (429) when ``max_running_agents`` runs are going or no instance
  can be evicted. The instance (source ``pipeline:<name>``) holds a ``PipelineRun``; a daemon
  thread starts the conversation with ``{"request": request}`` and drives it to the end with
  ``run_until_terminal(max_steps=PIPELINE_MAX_STEPS, max_seconds=seconds * steps + slack,
  dwell_steps=None)``. Bounds: *seconds* per step (the agents' clock), *max_tokens* of the one
  interface.
- ``pipeline_status(instance_id) -> dict``: ``{instance_id, name, status, steps: [{id, status,
  reason, answer}], answer, error, budget}`` copied from memory under ``_lock``; it never waits
  on a turn. ``KeyError`` for an unknown id, ``TypeError`` for an instance that hosts no run.
- ``cancel_pipeline(instance_id) -> bool``: sets the flag (False when the run is over). The run
  stops BEFORE its next step as ``cancelled``; a model call, tool call or orchestrator round in
  flight is not interrupted, and the steps not reached stay ``pending``.
"""

from __future__ import annotations

import threading
from collections.abc import Sequence
from typing import Any

from fsm_llm import API, LiteLLMInterface
from fsm_llm.core.definitions import RunBudgetExceededError
from fsm_llm.core.executable_library import load_executable_doc, save_executable
from fsm_llm.core.fsm_library import LibraryError, load_fsm, save_fsm
from fsm_llm.core.verify.check import check_fsm
from fsm_llm.llm import resolve_model
from fsm_llm.logging import logger
from fsm_llm.meta.builders.executables import answer_key

from ..collector import redact_context
from ..constants import (
    DEFAULT_AGENT_MAX_ITERATIONS,
    DEFAULT_FSM_TEMPERATURE,
    PIPELINE_ANSWER_CHARS,
    PIPELINE_ERROR_CHARS,
    PIPELINE_MAX_STEPS,
    PIPELINE_SLACK_SECONDS,
)
from ..exceptions import LibraryNotConfiguredError
from ..pipeline import (
    check_preset,
    check_tool_steps,
    compile_pipeline,
    is_tool_preset,
    pipeline_targets,
    preset_policy,
    read_pipeline,
)
from .managed import ManagedFSM, PipelineRun, _new_instance_id
from .surface import _InstanceSurface

_REQUEST_INPUTS = ("request",)
_FINAL_STEP = frozenset(
    {"ok", "failed", "aborted"}
)  # the statuses of a call record that end it
# the instance status of each run status: a spent budget is a failed instance (it can be evicted)
_INSTANCE_STATUS = {
    "completed": "completed",
    "failed": "failed",
    "stopped": "failed",
    "cancelled": "cancelled",
}
# One lock for the check and the write of a save: two saves of one name must not both pass the
# "may I replace it" test and then write over each other's presets.
_SAVE_LOCK = threading.Lock()


class _Cancelled(Exception):
    """Raised by the step hook once the cancel flag of the run is set; never leaves this module."""


def _shown(key: str, value: Any) -> str | None:
    """*value* as the status shows it: the context redaction (a secret-looking entry is dropped),
    text capped at ``PIPELINE_ANSWER_CHARS``; ``None`` for no value."""
    if value is None:
        return None
    kept = redact_context({key: value}).get(key)
    return None if kept is None else str(kept)[:PIPELINE_ANSWER_CHARS]


def _stored(root: Any, load: Any, name: str) -> Any:
    """What ``load(root, name)`` reads, or ``None`` when nothing is stored under *name*."""
    try:
        return load(root, name)
    except LibraryError as e:
        if e.code == "not_found":
            return None
        raise


class PipelineMixin(_InstanceSurface):
    """Saving and opening Steps pipelines in the attached library."""

    def _library_root(self) -> Any:
        root = self._library
        if root is None:
            raise LibraryNotConfiguredError("library not configured")
        return root

    def open_pipeline(self, name: str) -> dict[str, Any]:
        """The cards of the saved pipeline *name* (see the module contract)."""
        root = self._library_root()
        fsm_data = load_fsm(root, name)
        return read_pipeline(
            name,
            fsm_data,
            lambda preset_id: load_executable_doc(root, preset_id),
            self.executable_registry(),
        )

    def save_pipeline(
        self, name: str, description: str, cards: Sequence[dict[str, Any]]
    ) -> dict[str, Any]:
        """Compile and save a pipeline (see the module contract)."""
        root = self._library_root()
        registry, tools = self.executable_registry(), self.tools
        fsm, presets = compile_pipeline(name, description, cards, registry)
        name = fsm["name"]
        check_tool_steps(cards, tools)
        for preset_id, doc in presets.items():
            report = check_preset(doc, registry, tools)
            if report.errors:
                raise ValueError(f"{preset_id}: {report.errors[0]}")
        report = check_fsm(fsm, inputs=_REQUEST_INPUTS)
        if report.errors:
            raise ValueError(f"the pipeline does not load: {report.errors[0]}")
        warnings = list(report.warnings)
        with _SAVE_LOCK:
            stored = _stored(root, load_fsm, name)
            if stored is not None:
                try:
                    read_pipeline(
                        name,
                        stored,
                        lambda preset_id: load_executable_doc(root, preset_id),
                        registry,
                    )
                except ValueError as e:
                    raise LibraryError(
                        f"an FSM named {name} exists and cannot be replaced from Steps: {e}",
                        code="exists",
                    ) from e
            replaced = {}
            for preset_id in presets:
                found = _stored(root, load_executable_doc, preset_id)
                step = preset_id[len(name) + 1 :]
                if found is not None and not is_tool_preset(found, name, step):
                    raise LibraryError(
                        f"an executable named {preset_id} exists and is not a tool preset "
                        "of this step",
                        code="exists",
                    )
                replaced[preset_id] = found is not None
            reserved = self.library_reserved_ids()
            for preset_id, doc in presets.items():
                save_executable(
                    root,
                    preset_id,
                    doc,
                    **preset_policy(registry, tools),
                    reserved=reserved,
                    overwrite=replaced[preset_id],
                )
            result = save_fsm(
                root, name, fsm, overwrite=stored is not None, inputs=_REQUEST_INPUTS
            )
            warnings += result.warnings
        self.reload_executables()  # a saved preset is in the registry, as a non-frame
        return {"name": name, "presets": list(presets), "warnings": warnings}

    def run_pipeline(
        self,
        library_name: str,
        request: str,
        *,
        model: str | None,
        seconds: float,
        max_tokens: int,
    ) -> ManagedFSM:
        """Start the saved pipeline *library_name* in the background (see the module contract)."""
        root = self._library_root()
        if not isinstance(request, str) or not request.strip():
            raise ValueError("a run needs a request text")
        registry, tools = self.executable_registry(), self.tools
        fsm_data = load_fsm(root, library_name)
        cards = read_pipeline(
            library_name,
            fsm_data,
            lambda preset_id: load_executable_doc(root, preset_id),
            registry,
        )["cards"]
        resolved = resolve_model(model)
        self._check_agent_capacity()  # refused before anything is built
        interface = LiteLLMInterface(
            model=resolved, temperature=DEFAULT_FSM_TEMPERATURE, max_tokens=max_tokens
        )
        targets = pipeline_targets(
            fsm_data,
            registry,
            tools,
            interface,
            seconds=seconds,
            max_iterations=DEFAULT_AGENT_MAX_ITERATIONS,
        )
        api = API.from_definition(fsm_data, llm_interface=interface, targets=targets)
        steps = [
            {"id": c["id"], "status": "pending", "reason": None, "answer": None}
            for c in cards
        ]
        steps[0]["status"] = "running"
        run = PipelineRun(name=library_name, steps=steps)
        managed = self._register_fsm(
            api,
            fsm_data,
            _new_instance_id(),
            "",
            f"pipeline:{library_name}",
            None,
            None,
            run,
        )
        thread = threading.Thread(
            target=self._run_pipeline,
            args=(managed, request, seconds * len(cards) + PIPELINE_SLACK_SECONDS),
            name=f"pipeline-{managed.instance_id}",
            daemon=True,
        )
        # The thread starts BEFORE it is published as `run.thread`: the rule of the agent launch
        # (anchor D-007 of plan bae35b90, `AgentsMixin.launch_agent`). A start that raises ends the
        # instance registered above and re-raises, so no ghost "running" pipeline stays. Do NOT
        # assign the thread first.
        try:
            thread.start()
        except BaseException:
            self.end_instance(managed.instance_id)
            raise
        with self._lock:
            run.thread = thread
        return managed

    def _run_pipeline(
        self, managed: ManagedFSM, request: str, max_seconds: float
    ) -> None:
        """Body of the run thread: start, drive to the end, record how it ended, end the conversation.

        The hook runs between steps on this thread (so it never meets a turn gate): it stops the
        run when the flag is set, else copies the progress. The run ends ``completed`` or
        ``failed`` by the state it reached, ``cancelled`` by the flag, ``stopped`` (the budget
        named) by a spent ``RunBudgetExceededError``, ``failed`` for any other error.
        """
        run, api = managed.run, managed.api
        assert run is not None
        conversation_id: str | None = None
        status, error = "failed", None

        def hook(step: int) -> None:
            if run.cancel.is_set():
                raise _Cancelled
            self._copy_progress(managed, conversation_id)

        try:
            conversation_id, _ = api.start_conversation({"request": request})
            with self._lock:
                managed.conversation_ids.append(conversation_id)
            api.run_until_terminal(
                conversation_id,
                max_steps=PIPELINE_MAX_STEPS,
                max_seconds=max_seconds,
                dwell_steps=None,
                before_step=hook,
            )
            state = api.get_current_state(conversation_id)
            status = "completed" if state == "done" else "failed"
            if status == "failed":
                error = f"the run ended in the state {state!r}"
        except _Cancelled:
            status = "cancelled"
        except RunBudgetExceededError as e:
            status, error = "stopped", f"the {e.budget} budget ({e.limit:g}) was spent"
            with self._lock:
                run.budget = e.budget
        except Exception as e:
            error = f"{type(e).__name__}: {e}"[:PIPELINE_ERROR_CHARS]
        try:
            self._copy_progress(managed, conversation_id)
        except Exception as e:  # the status stays what the last hook copied
            logger.debug(
                f"pipeline {managed.instance_id}: last progress read failed: {e}"
            )
        with self._lock:
            for step in run.steps:
                if step["status"] == "running":  # the step in flight did not finish
                    step["status"], step["reason"] = "aborted", status
            run.status, run.error = status, error
        if conversation_id is not None:
            try:
                self._finish_conversation(managed, conversation_id)
            except (
                Exception
            ) as e:  # the run's own end is recorded; an end that failed can retry
                logger.debug(f"pipeline {managed.instance_id}: end failed: {e}")
        with self._lock:
            managed.status = _INSTANCE_STATUS[status]

    def _copy_progress(self, managed: ManagedFSM, conversation_id: str | None) -> None:
        """Copy the finished steps of the root conversation into the run's status.

        Only a root with no frame above it is read (``get_data`` answers for the top frame: a
        frame's data holds no record of the steps); with a frame on top nothing changed that the
        status shows, and the status keeps what it had. A step turns ``ok``, ``failed`` or
        ``aborted`` with its record's reason and its answer; the first step with no final record
        is ``running`` while the run runs.
        """
        run, api = managed.run, managed.api
        assert run is not None
        if conversation_id is None or api.get_stack_depth(conversation_id) != 1:
            return
        data = api.get_data(conversation_id)
        with self._lock:
            for position, step in enumerate(run.steps):
                record = data.get(f"step_{position}_result")
                if isinstance(record, dict) and record.get("status") in _FINAL_STEP:
                    key = answer_key(step["id"])
                    step["status"] = record["status"]
                    step["reason"] = (
                        None if record.get("reason") is None else str(record["reason"])
                    )
                    step["answer"] = _shown(key, data.get(key))
            if run.status == "running":
                waiting = next(
                    (s for s in run.steps if s["status"] not in _FINAL_STEP), None
                )
                if waiting is not None:
                    waiting["status"] = "running"

    def pipeline_status(self, instance_id: str) -> dict[str, Any]:
        """The status of a run, copied from memory (see the module contract)."""
        with self._lock:
            run = self._run_of(instance_id)
            steps = [dict(s) for s in run.steps]
            last = (
                steps[-1]["answer"] if steps and steps[-1]["status"] == "ok" else None
            )
            return {
                "instance_id": instance_id,
                "name": run.name,
                "status": run.status,
                "steps": steps,
                "answer": last,
                "error": run.error,
                "budget": run.budget,
            }

    def cancel_pipeline(self, instance_id: str) -> bool:
        """Set the cancel flag of a running pipeline (see the module contract)."""
        with self._lock:
            run = self._run_of(instance_id)
            if run.status != "running" or run.cancel.is_set():
                return False
            run.cancel.set()
        return True

    def _run_of(self, instance_id: str) -> PipelineRun:
        """The run an instance hosts (``KeyError`` unknown, ``TypeError`` no run); under ``_lock``."""
        inst = self._get_fsm(instance_id)
        if inst.run is None:
            raise TypeError(f"Instance {instance_id} hosts no pipeline run")
        return inst.run
