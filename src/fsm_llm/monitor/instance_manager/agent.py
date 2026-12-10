"""Agent instances of ``InstanceManager``: launch, background run, status.

``AgentsMixin``: ``launch_agent`` (a daemon thread per agent), the capacity check, the body
of the thread, the events read from the finished run, ``cancel_agent``,
``get_agent_status`` and ``get_agent_result``; with the rows of the executable registry
(``agent_types``, the launchable rule), the stub tool registry and the readers of an
``RunResult`` (the agent's result: ``detail`` holds its trace, ``outputs`` its public context). An agent is launched by executable id through ``create_agent``.
"""

from __future__ import annotations

import copy
import os
import threading
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Annotated, Any

from pydantic import TypeAdapter

from fsm_llm import RoleCatalog
from fsm_llm.agents import ToolDefinition, ToolRegistry, create_agent
from fsm_llm.core.definitions.executable import Capability, scan_placeholders
from fsm_llm.core.definitions.executable_instance import render_inputs
from fsm_llm.core.executable_library import executable_path, executables_path
from fsm_llm.core.fsm_library import LibraryError
from fsm_llm.core.results import RunResult
from fsm_llm.engine.executables import ExecutableNotFoundError, ExecutableRegistry
from fsm_llm.llm import resolve_model
from fsm_llm.logging import logger
from fsm_llm.text import capped_line

from ..collector import redact_context
from ..constants import (
    ACTIVE_AGENT_STATUSES,
    DEFAULT_AGENT_MAX_ITERATIONS,
    DEFAULT_AGENT_TIMEOUT_SECONDS,
    EVENT_AGENT_CANCELLED,
    EVENT_AGENT_COMPLETED,
    EVENT_AGENT_FAILED,
    EVENT_AGENT_ITERATION,
    EVENT_AGENT_STARTED,
    EVENT_AGENT_TOOL_CALL,
    EVENT_INSTANCE_DESTROYED,
    TERMINAL_STATUSES,
)
from ..definitions import (
    LaunchAgentRequest,
    StubToolConfig,
)
from ..exceptions import (
    LibraryNotConfiguredError,
    MonitorCapacityError,
)
from .handlers import _build_context_capture_handlers, _build_monitor_handlers
from .managed import ManagedAgent, _new_instance_id
from .registry import build_executable_registry
from .roles import first_catalog_need, missing_catalog_text
from .surface import _InstanceSurface

# DECISION plan-2026-11-19T025425-51fde95b/D-058
# The `orchestrator` pattern is NOT launchable: without a `worker_factory` (a Python
# callable) every subtask is a placeholder with success False, so a dashboard run
# always ends `failed`. Do NOT re-add it without a monitor worker factory that
# runs a real sub-agent and a scripted end-to-end row that asserts `success`.
# The set names the BUILT-IN id only: a user copy of orchestrator under another id is operator
# input and launches or fails by its own contract (review of plan 659c07c3, concern 6).
# DECISION plan-2026-11-25T145435-659c07c3/D-006
# The launchable agents are rows of the executable registry chosen by ONE rule (kind `pattern`,
# inputs `["task"]`, callables a subset of {tools}, not CONVERSATIONAL, not in the deny set; D-058
# above). Do NOT use `registry.list(launchable=True)` (it drops every tools pattern), add a table of
# classes or ids, or put text of a user directory (a description) in a row: flags and names only.
_NOT_LAUNCHABLE = frozenset({"orchestrator"})


def _launchable(executable: Any) -> bool:
    """Whether the monitor may launch *executable* from a form: a task and, maybe, stub tools."""
    return (
        executable.kind == "pattern"
        and list(executable.contract.inputs) == ["task"]
        and set(executable.requires.callables) <= {"tools"}
        and Capability.CONVERSATIONAL not in executable.capabilities
        and executable.id not in _NOT_LAUNCHABLE
    )


def _preview(executable: Any) -> dict[str, Any] | None:
    """The FSM to draw, or ``None`` (no ``preview_definition``, swarm, a file that needs options)."""
    try:
        return getattr(executable, "preview_definition", lambda: None)()
    except Exception as error:
        logger.debug(f"preview of {executable.id!r} failed: {type(error).__name__}")
        return None


def _library_prefix(root: Path | None) -> str | None:
    """The label prefix of the files of the library's ``executables`` directory, else ``None``."""
    if root is None:
        return None
    try:
        return str(executables_path(root)) + os.sep
    except LibraryError:  # a symlinked directory: the registry skips it too
        return None


def _served_from(registry: ExecutableRegistry, ident: str, prefix: str | None) -> bool:
    """Whether the registry serves *ident* from a file under *prefix* (the library directory)."""
    source = registry.source_of(ident)
    return prefix is not None and source is not None and source.startswith(prefix)


def _role_need(preview: dict[str, Any] | None) -> tuple[str, str, str] | None:
    """``(role, needs, name)`` of the first role of the drawn FSM that needs a catalog, else ``None``."""
    return first_catalog_need((preview or {}).get("roles"))


def _tool_name_ok(name: str) -> bool:
    """Whether ``ToolDefinition`` (the one tool-name rule) takes *name*; a row naming others cannot launch."""
    try:
        ToolDefinition(name=name, description=name)
    except ValueError:
        return False
    return True


# DECISION plan-2026-11-28T175224-276ef57a/D-058
# A document served from the library's `executables` directory is launchable only when it needs no
# tool, and its row never `takes_tools` (the form's tools are ignored, as for any row that takes none):
# a stub tool answers every call with a canned text, so a model-written agent over a tool-using base
# would "succeed" on invented tool results. Do NOT give a library row the stub registry, do NOT
# decide it from the id or the name (a hand-placed file may carry any id: the registry's source
# file is the one fact), and do NOT widen it to `--executables` files (operator pattern files keep
# their stubs, plan 659c07c3).
def _agent_row(executable: Any, library: bool = False) -> dict[str, Any]:
    """One row of ``agent_types``: flags and tool names, never a text of the document.

    ``library`` marks a document served from the library's ``executables`` directory: it is
    launchable only when it needs no tool and never takes one (no stub tool is ever given
    to a library agent).

    ``needs_roles`` is true when the FSM the row draws holds a role that names a connection,
    an approval or a tool, which only a role catalog can serve. Such an agent is still listed
    as launchable, and a launch with no catalog is refused with the role-aware text. A
    document with no preview cannot be read for roles and reports false.
    """
    preview = _preview(executable)
    needs = "tools" in executable.requires.callables
    tools = executable.requires.tools
    names = list(tools) if isinstance(tools, list) else []
    takes = needs or "tools" in getattr(executable, "optional_callables", ())
    return {
        "id": executable.id,
        "name": executable.id,
        "library": library,
        "launchable": _launchable(executable)
        and all(map(_tool_name_ok, names))
        and not (library and (needs or names)),
        "needs_tools": needs,
        "takes_tools": takes and not library,
        "tool_names": names,
        "drawable": preview is not None,
        "needs_roles": _role_need(preview) is not None,
    }


# DECISION plan-2026-11-28T175224-276ef57a/D-058
# The form's text goes through `contract.input_templates` (the one rendering rule, `render_inputs`)
# when the `task` template has exactly one placeholder: it is DATA inside the template and never
# a placeholder, an instruction or a variable of its own. Do NOT render a template of several
# placeholders from one text (the other values would be made up), do NOT fill a placeholder the
# template lacks, and do NOT replace `ManagedAgent.task` (the status shows what the user typed).
def _rendered_task(executable: Any, task: str) -> str:
    """*task* put into the one placeholder of the ``task`` input template of *executable*, else *task*.

    The form has one text, so only a template with exactly one placeholder (a library agent's
    ``{{request}}``) is rendered; the text is data inside the template, never a placeholder of its own.
    """
    template = executable.contract.input_templates.get("task")
    names = scan_placeholders(template)[0] if template else set()
    if len(names) != 1:
        return task
    return str(render_inputs(executable.contract, {next(iter(names)): task})["task"])


_LIMIT_CHECKS: dict[str, TypeAdapter[Any]] = {
    name: TypeAdapter(Annotated[kind, LaunchAgentRequest.model_fields[name]])  # type: ignore[arg-type]
    for name, kind in (("max_iterations", int), ("timeout_seconds", float))
}


def _check_limits(max_iterations: Any, timeout_seconds: Any) -> None:
    """``ValueError`` (a pydantic ``ValidationError``) when a limit is outside the range of
    ``LaunchAgentRequest``: one rule for the HTTP route and a direct call."""
    _LIMIT_CHECKS["max_iterations"].validate_python(max_iterations)
    _LIMIT_CHECKS["timeout_seconds"].validate_python(timeout_seconds)


def _tools_used(tool_calls: Any) -> list[dict[str, Any]]:
    """Tool name and redacted parameters for each traced tool call (the dumped ``ToolCall``
    mappings of ``RunResult.detail["trace"]``)."""
    return [
        {
            "tool_name": tc.get("tool_name", ""),
            "parameters": redact_context(tc.get("parameters") or {}),
        }
        for tc in tool_calls or []
        if isinstance(tc, Mapping)
    ]


# DECISION plan-2026-12-09T152531-f2de25c6/D-031
# The result of an agent is a core `RunResult`: its facts are `answer`, `success`, `outputs` (the public
# context) and `detail` (`trace` with the tool calls, `iterations_used`). Do NOT read them through
# `getattr(result, "final_context" / "trace", ...)` with a default: a `RunResult` has neither, so the
# default would hide the loss (an empty context, no tool events, no iteration count) with no error.
def _agent_result_fields(result: RunResult) -> dict[str, Any]:
    """Answer and success of a ``RunResult``, why it ended (``reason`` and the ``stop_reason`` of its
    ``detail``: a budget, timeout or cancel stop is a value, not an error text) and, when its ``detail``
    carries a trace, its iteration count and redacted tool calls."""
    fields: dict[str, Any] = {
        "answer": result.answer or "",
        "success": result.success,
        "reason": result.reason.value if result.reason else None,
        "stop_reason": result.detail.get("stop_reason"),
    }
    trace = result.detail.get("trace")
    if trace:
        fields["total_iterations"] = result.detail.get("iterations_used", 0)
        fields["tools_used"] = _tools_used(trace.get("tool_calls"))
    return fields


def _last_tool_name(log: Sequence[dict[str, Any]]) -> str:
    """The ``tool_name`` of the newest log entry that has one, else ``""`` (read from the end by
    index, so a live log is neither copied nor iterated)."""
    for i in range(len(log) - 1, -1, -1):
        tool = (log[i].get("data") or {}).get("tool_name")
        if tool:
            return str(tool)
    return ""


def _live_progress(collector: Any, last_tool: str) -> dict[str, Any]:
    """The progress fields of a running agent, from the transition events of its collector."""
    events = collector.get_events(limit=0)
    transitions = [e for e in events if e.event_type == "state_transition"]
    transition_count = len(transitions)
    # get_events is newest first.
    current_state = next((e.target_state for e in transitions if e.target_state), "")
    # Count iterations by counting entries into the "think" state, which is universal across
    # agent patterns. Fall back to the heuristic (transition_count+1)//2 for non-standard patterns.
    think_count = sum(1 for e in transitions if e.target_state == "think")
    return {
        "current_state": current_state,
        "iteration_count": think_count
        if think_count > 0
        else (transition_count + 1) // 2,
        "last_tool_call": last_tool,
        "transition_count": transition_count,
    }


def _stub_fn(response: str) -> Any:
    def stub_fn(**kwargs: Any) -> str:
        return response

    return stub_fn


def _stub_registry(tools_config: list[StubToolConfig]) -> ToolRegistry:
    """A registry of tools that return their configured ``stub_response``."""
    registry = ToolRegistry()
    for tool_cfg in tools_config:
        registry.register_function(
            _stub_fn(tool_cfg.stub_response),
            name=tool_cfg.name,
            description=tool_cfg.description,
        )
    return registry


class AgentsMixin(_InstanceSurface):
    """Launching agents in background threads and reading their runs."""

    # DECISION plan-2026-11-25T145435-659c07c3/D-007
    # The registry loads ONCE, lazily, off the loop (callers run this in a worker thread), under the
    # leaf `_catalog_lock` that is never held with `_lock`; a load that raises assigns nothing, so
    # the next call retries. Do NOT load in `__init__`, on the loop thread or under `_lock`.
    # The rows and the registry they came from are returned from ONE scope, so a caller that needs
    # both (a preview, a launch) never pairs the rows of one registry with another.
    def _agent_catalog(self) -> tuple[list[dict[str, Any]], ExecutableRegistry]:
        """The rows (a copy) and the registry they were built from, read in one scope."""
        with self._catalog_lock:
            registry = self._executables
            if self._agent_rows is None or registry is None:
                if registry is None:
                    # DECISION plan-2026-12-01T144430-bae35b90/D-008
                    # No attached registry: build the one `__main__` builds (the shared
                    # `build_executable_registry`), WITH the library's `executables` directory
                    # when a library is set, so `attach_library` alone serves a saved workflow
                    # or agent. It is self-built (`_executables_attached` False): a later
                    # `attach_library` drops it. Do NOT build a bare `ExecutableRegistry()` here.
                    try:
                        registry = build_executable_registry(library=self._library)
                    except (
                        LibraryError
                    ):  # a symlinked `executables` directory: no library rows
                        registry = build_executable_registry()
                prefix = _library_prefix(self._library)
                latest = {e.id: e for e in registry.list(kind="pattern")}
                # one id per casefold (`create_agent` lowercases a built-in id): the id that is
                # its own casefold, a built-in, wins, else the first sorted
                order = sorted(latest, key=lambda i: (i != i.casefold(), i))
                picked = {i.casefold(): i for i in reversed(order)}
                self._agent_rows = [
                    _agent_row(latest[i], _served_from(registry, i, prefix))
                    for i in sorted(picked.values())
                ]
                self._executables = registry
            return copy.deepcopy(self._agent_rows), registry

    def executable_registry(self) -> ExecutableRegistry:
        """The registry the agent rows and the library routes read: the attached one, else the
        default. The first call loads it, so call from a worker thread, never from the loop.
        """
        return self._agent_catalog()[1]

    def reload_executables(self) -> None:
        """Re-read the path sources of the registry after a library save and rebuild the agent rows
        on the next read (a stale list would hide the saved agent). The reload swaps one snapshot
        (a run in flight keeps its template); it runs under the leaf ``_catalog_lock``, never with ``_lock``."""
        with self._catalog_lock:
            if self._executables is not None:
                self._executables.reload()
            self._agent_rows = None

    def library_executable(self, name: str) -> tuple[Any, ExecutableRegistry]:
        """The executable the library file *name* serves, and the registry it comes from.

        ``LibraryNotConfiguredError`` without a library, ``LibraryError`` ``bad_name`` or ``unsafe_path``
        for a name that is not a plain library name and ``not_found`` for one the registry does not
        serve from the library's own ``executables`` directory (a built-in or an ``--executables`` id
        is not a library name). Reads the registry: a worker thread.
        """
        root = self._library
        if root is None:
            raise LibraryNotConfiguredError("library not configured")
        stem = executable_path(root, name).stem
        registry = self.executable_registry()
        if not _served_from(registry, stem, _library_prefix(root)):
            raise LibraryError(f"no library executable named {stem}", code="not_found")
        try:
            return registry.get(stem), registry
        except ExecutableNotFoundError as exc:
            raise LibraryError(
                f"no library executable named {stem}", code="not_found"
            ) from exc

    def library_reserved_ids(self) -> list[str]:
        """The ids a library file may not take: everything the registry serves from outside the
        library's own ``executables`` directory (a built-in or an ``--executables`` file wins
        its id, so a library file of that name would load as a refused collision)."""
        registry, prefix = self.executable_registry(), _library_prefix(self._library)
        return [
            e.id for e in registry.list() if not _served_from(registry, e.id, prefix)
        ]

    def agent_types(self) -> list[dict[str, Any]]:
        """One row per ``pattern`` executable of the registry, sorted by id (a copy)."""
        return self._agent_catalog()[0]

    def agent_preview(self, agent_type: str) -> dict[str, Any] | None:
        """A fresh FSM dict to draw for a listed id, ``None`` when it has no preview; ``KeyError`` when not listed."""
        rows, registry = self._agent_catalog()
        if all(row["id"] != agent_type for row in rows):
            raise KeyError(agent_type)
        return _preview(registry.get(agent_type))

    # DECISION plan-2026-11-25T145435-659c07c3/D-009
    # The id is matched EXACTLY against the launchable rows (`create_agent` strips and lowercases, so a
    # raw id is never forwarded) and `create_agent` gets only the three settings, handlers, registry and, when due,
    # tools: no hitl, no initial_context, no llm_interface (no approver, no flagged stub, no grant).
    # Do NOT keep a class table or an alias for a class name, or echo the id outside `capped_line`.
    def launch_agent(
        self,
        agent_type: str = "react",
        task: str = "",
        tools_config: list[StubToolConfig] | None = None,
        model: str | None = None,
        max_iterations: int = DEFAULT_AGENT_MAX_ITERATIONS,
        timeout_seconds: float = DEFAULT_AGENT_TIMEOUT_SECONDS,
        label: str = "",
    ) -> ManagedAgent:
        """Launch an agent in a background thread."""
        # the two limits are checked by the one rule of the launch request, before anything is
        # registered or evicted (an `Agent` would refuse them only inside the thread)
        _check_limits(max_iterations, timeout_seconds)
        all_rows, executables = self._agent_catalog()
        rows = [r for r in all_rows if r["launchable"]]
        row = next((r for r in rows if r["id"] == agent_type), None)
        if row is None:
            raise ValueError(
                f"Unknown agent type: {capped_line(agent_type, 64)!r}. "
                f"Available: {', '.join(r['id'] for r in rows)}"
            )

        # the stub of each tool the file names, then the form tools (one of the same name wins)
        by_name = {n: StubToolConfig(name=n, description=n) for n in row["tool_names"]}
        by_name.update({t.name: t for t in tools_config or []})
        tools = list(by_name.values())
        if row["needs_tools"] and not tools:
            raise ValueError(
                f"{agent_type} requires at least one tool to be configured"
            )
        # a role that names a connection, an approval or a tool needs the monitor's catalog (the one
        # `--roles FILE` or `attach_roles` gave; a request never names one): refused here, in words
        roles: RoleCatalog | None = None
        if row["needs_roles"]:
            roles = self.roles
            need = _role_need(_preview(executables.get(agent_type)))
            if roles is None and need is not None:
                raise ValueError(missing_catalog_text("agent", *need))
        self._check_agent_capacity()
        run_task = _rendered_task(executables.get(agent_type), task)

        instance_id = _new_instance_id()
        registry = _stub_registry(tools) if row["takes_tools"] and tools else None
        collector = self._new_collector()
        settings: dict[str, Any] = {
            "model": resolve_model(model),
            "max_iterations": max_iterations,
            "timeout_seconds": timeout_seconds,
        }
        managed = ManagedAgent(
            instance_id=instance_id,
            agent_type=agent_type,
            task=task,
            label=label or f"{agent_type}-{instance_id[:6]}",
            max_iterations=max_iterations,
        )
        # Handlers injected into the agent's internal API: the instance's and
        # the global collector's events, and the conversation capture.
        handlers = (
            _build_monitor_handlers(collector)
            + _build_monitor_handlers(self._global_collector)
            + _build_context_capture_handlers(collector, managed)
        )

        self._register_instance(managed, collector, "Agent", agent_type=agent_type)
        self._emit_event(
            EVENT_AGENT_STARTED,
            message=f"Agent started: {task[:100]}",
            data={"instance_id": instance_id, "task": task},
        )

        thread = threading.Thread(
            target=self._run_agent,
            args=(managed, settings, registry, handlers, executables, run_task, roles),
            name=f"agent-{instance_id}",
            daemon=True,
        )
        # DECISION plan-2026-12-01T144430-bae35b90/D-007
        # Start the thread BEFORE publishing it as `managed.thread`: `get_agent_status` and
        # `cancel_agent` read a published thread that is not alive as a dead one and mark a
        # launching agent failed. A start that raises (no thread left) removes the instance
        # registered above and re-raises, so no ghost "running" agent stays. Do NOT assign the
        # thread first, and do NOT make `_run_agent` read `managed.thread`.
        try:
            thread.start()
        except BaseException:
            with self._lock:
                self._instances.pop(instance_id, None)
                self._collectors.pop(instance_id, None)
            self._emit_event(
                EVENT_INSTANCE_DESTROYED,
                message=f"Instance destroyed: {managed.label}",
                data={"instance_type": "agent", "instance_id": instance_id},
            )
            raise
        with self._lock:
            managed.thread = thread
        return managed

    def _check_agent_capacity(self) -> None:
        with self._lock:
            running = sum(
                1
                for inst in self._instances.values()
                if isinstance(inst, ManagedAgent)
                and inst.status in ACTIVE_AGENT_STATUSES
            )
        if running >= self._config.max_running_agents:
            raise MonitorCapacityError(
                f"{running} agents are already running "
                f"(max_running_agents={self._config.max_running_agents})"
            )

    def _run_agent(
        self,
        managed: ManagedAgent,
        settings: dict[str, Any],
        tools: ToolRegistry | None,
        handlers: list[Any],
        executables: ExecutableRegistry,
        run_task: str,
        roles: RoleCatalog | None = None,
    ) -> None:
        """Body of the agent's background thread; ``executables`` is the registry the launch
        read its rows from (never re-read: an ``attach_executables`` in between must not change it)
        and ``run_task`` the task text after ``contract.input_templates`` (``managed.task`` is the
        caller's own); ``roles`` is the monitor's catalog, passed to ``create_agent`` only for an agent
        whose FSM holds a role that needs one."""
        try:
            if managed.cancel_event.is_set():
                with self._lock:
                    managed.status = "cancelled"
                return

            kwargs: dict[str, Any] = {
                **settings,
                "handlers": handlers,
                "registry": executables,
            }
            if tools is not None:
                kwargs["tools"] = tools
            if roles is not None:
                kwargs["roles"] = roles
            agent = create_agent(managed.agent_type, **kwargs)
            result = agent.run(run_task)

            with self._lock:
                # agent.run() cannot be interrupted: keep its result even
                # when a cancel arrived while it ran.
                managed.result = result
                if managed.cancel_event.is_set():
                    managed.status = "cancelled"
                    return
                managed.status = "completed" if result.success else "failed"
            self._emit_agent_run_events(managed, result)
        except Exception as e:
            with self._lock:
                cancelled = managed.cancel_event.is_set()
                if cancelled:
                    managed.status = "cancelled"
                else:
                    managed.status = "failed"
                    managed.error = str(e)[:1000]
            # cancel_agent already emitted agent_cancelled; do not count
            # the cancellation twice.
            if not cancelled:
                self._emit_event(
                    EVENT_AGENT_FAILED,
                    message=f"Agent failed: {managed.label} ({type(e).__name__})",
                    data={"instance_id": managed.instance_id, "error": str(e)[:500]},
                    level="ERROR",
                )

    def _emit_agent_run_events(self, managed: ManagedAgent, result: Any) -> None:
        """Iteration, tool-call and completed/failed events of a finished run,
        read from ``result.detail["trace"]`` (for metrics)."""
        fields = _agent_result_fields(result)
        instance_id, label = managed.instance_id, managed.label
        for i in range(fields.get("total_iterations", 0)):
            self._emit_event(
                EVENT_AGENT_ITERATION,
                message=f"Agent iteration {i + 1}: {label}",
                data={"instance_id": instance_id, "iteration": i + 1},
            )
        for tool in fields.get("tools_used", []):
            self._emit_event(
                EVENT_AGENT_TOOL_CALL,
                message=f"Tool call: {tool['tool_name']}",
                data={"instance_id": instance_id, "tool_name": tool["tool_name"]},
            )
        success = result.success
        self._emit_event(
            EVENT_AGENT_COMPLETED if success else EVENT_AGENT_FAILED,
            message=f"Agent {'completed' if success else 'failed'}: {label}",
            data={
                "instance_id": instance_id,
                "success": success,
                "answer": fields["answer"][:200] if fields["answer"] else "",
            },
        )

    def cancel_agent(self, instance_id: str) -> bool:
        """Signal an agent to cancel.

        Returns False (and changes nothing) when the agent has already
        finished: a completed or failed agent keeps its status and result.
        """
        inst = self._get_agent(instance_id)
        with self._lock:
            finished = inst.status in TERMINAL_STATUSES or (
                inst.thread is not None and not inst.thread.is_alive()
            )
            if finished or inst.status == "cancelling":
                return False
            inst.cancel_event.set()
            inst.status = "cancelling"
        self._emit_event(
            EVENT_AGENT_CANCELLED,
            message=f"Agent cancelled: {inst.label}",
            data={"instance_id": instance_id},
        )
        return True

    def _reconcile_agent(self, inst: ManagedAgent) -> tuple[str, Any, str | None]:
        """``(status, result, error)`` of an agent, read under one lock so they agree.

        A thread that died while "running" or "cancelling" is resolved here so it never stays
        stuck (DECISION plan_2026-05-29_0c00a594/D-003 [STALE]). The one rule of
        ``get_agent_status`` and ``agent_progress``.
        """
        with self._lock:
            if (
                inst.thread
                and not inst.thread.is_alive()
                and inst.status in ACTIVE_AGENT_STATUSES
            ):
                if inst.cancel_event.is_set():
                    inst.status = "cancelled"
                else:
                    inst.status = "completed" if inst.result is not None else "failed"
            return inst.status, inst.result, inst.error

    def get_agent_status(self, instance_id: str) -> dict[str, Any]:
        """Get agent status including real-time progress and partial results."""
        inst = self._get_agent(instance_id)
        status, inst_result, inst_error = self._reconcile_agent(inst)

        result: dict[str, Any] = {
            "instance_id": instance_id,
            "agent_type": inst.agent_type,
            "task": inst.task,
            "status": status,
            "created_at": str(inst.created_at),
            "max_iterations": inst.max_iterations,
        }

        with inst._conv_lock:
            conversation_log = list(inst.conversation_log)

        collector = self._collectors.get(instance_id)
        if collector and status == "running":
            result.update(_live_progress(collector, _last_tool_name(conversation_log)))

        if inst_result is not None:
            result.update(_agent_result_fields(inst_result))

        if inst_error:
            result["error"] = inst_error

        # Live conversation log (captured and redacted by the capture handlers)
        result["conversation_log"] = conversation_log

        return result

    def agent_progress(self, instance_id: str) -> dict[str, Any]:
        """What the ``/ws`` tick ships of a running agent: its ``status``, the live progress
        fields of ``get_agent_status`` (only while it runs) and ``log_entries``, the size of its
        conversation log, which is not copied (a change signal: the page refetches the status).

        Raises ``KeyError`` for an unknown id (an instance destroyed mid-poll).
        """
        inst = self._get_agent(instance_id)
        status, _result, _error = self._reconcile_agent(inst)
        collector = self._collectors.get(instance_id)
        with inst._conv_lock:
            log = inst.conversation_log
            log_entries = len(log)
            live = collector is not None and status == "running"
            last_tool = _last_tool_name(log) if live else ""
        progress: dict[str, Any] = {"status": status}
        if live:
            progress.update(_live_progress(collector, last_tool))
        progress["log_entries"] = log_entries
        return progress

    def get_agent_result(self, instance_id: str) -> dict[str, Any]:
        """Get the final agent result (if complete)."""
        inst = self._get_agent(instance_id)
        # Snapshot under one lock so status/result/error agree, and distinguish
        # "not finished yet" from "finished with no result / failed"
        # (DECISION plan_2026-05-29_0c00a594/D-003 [STALE]).
        with self._lock:
            inst_result = inst.result
            inst_status = inst.status
            inst_error = inst.error
        if inst_result is None:
            return {
                "status": inst_status,
                "error": inst_error or "Agent has not completed yet",
            }

        result: dict[str, Any] = {
            "status": inst_status,
            **_agent_result_fields(inst_result),
            "final_context": redact_context(inst_result.outputs),
        }
        return result
