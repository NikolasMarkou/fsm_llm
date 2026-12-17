"""``Spawns`` of a ``Runner``: how a run is spawned, and the spawned runs that are read from a
place in their spawner. The rest of the life of a child (its host, ``call_done``, closing) is in
``runner_children.py``, whose docstring states the rules of ``aspawn``.

Most spawned runs need nothing but a registry id. Three do not: a branch of a ``parallel`` state
that holds an inline ``graph``, a run that wears a ``role`` of its spawner (a spawning ``call``
state or a parallel branch), and a run spawned by a run that itself wears one. Such a run is
spawned with a SITE, ``{"state": <state id>, "branch": <index or null>}``, which its ``run/start``
also logs; what the site means is read from the spawner's own definition every time: at the spawn
and again after a restart. Nothing of the graph or the role is stored.

Interface contract:

- ``Spawns(driver, table, log, context, registry, ends, children, tree)``: the part of one
  ``Runner`` behind its ``aspawn``, ``aspawn_all`` and ``drop_runs``.
- ``_from_site(parent_handle, site, target) -> (GraphExecutable, AmbientRole | None)`` (a worker
  call): the executable of the run (*target* from the registry, or with ``None`` the inline graph
  of the branch, under the spawner executable's own tools, approver and roles) and the ambient
  role it wears: the role of the state or branch, resolved in the spawner executable's catalog and
  composed with the role the spawner itself wears (tools intersect, approvers add up, the time
  limit only gets smaller), or ``None``. Raises for a spawner that cannot be read or does not
  rebuild to its logged body, for a site its definition does not have and for a role its catalog
  cannot serve: the run is then not started, or not resumed.
- ``_worn(context, site, ambient) -> RunContext``: *context* for such a run: it carries the site
  (written on the run's ``run/start``) and the role (installed on the run's ``API`` by
  ``run_outcome.wear``), and the role's ``max_seconds`` narrows the ``max_seconds`` of its legs.
- ``aspawn_all(parent_handle, requests, *, context=None) -> list[Reason | None]``: ``aspawn`` for
  several runs at once: each request is ``{"target", "inputs", "handle", "site"}``, every run is
  launched before any is waited for (a child's start is a model call), and the answers come back
  in request order.
- ``drop_runs(handles)``: the runs a decided join no longer waits for: their cancel tokens are
  set (each stops between its steps and stays open in its log), nothing is owed for them and an
  idle one leaves the index. The durable half is the ``spawn_dropped`` decision in the spawner's
  log, which ``load`` reads. Never raises.
- ``_queue_missing(handle, executable, parent_handle, inbox) -> Reason | None``: the inbox of a
  child an earlier ask already started. A death between the child's ``run/start`` and the last
  ``notice/send`` of its inbox leaves entries unsent; the retry sends each entry the child's log
  holds no send of user source for (matched by name and logged payload, one send per entry), and
  gives a run that woke one hosted leg. ``None`` once nothing is missing; ``push_failed`` when the
  run stayed held for ``MAX_SPAWN_START_SECONDS``.
- ``drop_let_go(parent)`` (a worker call): ``drop_runs`` of the hosted and idle runs of *parent*
  that its log names as dropped. A join decided in a take-back (the delivery of the last
  ``call_done``) has no Runner to tell, so the Runner asks the log. Never raises.
"""

from __future__ import annotations

import dataclasses
import time
from collections.abc import Mapping, Sequence
from typing import Any

from fsm_llm.aio import aoffload
from fsm_llm.constants import DEFAULT_MAX_STACK_DEPTH
from fsm_llm.core.codes import MessageSource, Reason
from fsm_llm.core.definitions import FSMDefinition, RunBudgetExceededError
from fsm_llm.core.definitions.executable import ExecutableEnvelope, ExecutableError
from fsm_llm.core.definitions.executable_instance import canonical_digest
from fsm_llm.core.results import RunResult
from fsm_llm.engine.api import API
from fsm_llm.engine.api.notices import awaited
from fsm_llm.engine.api.parallel_spawn import was_dropped
from fsm_llm.engine.context import CancelToken, RunContext
from fsm_llm.engine.kinds.targets import tighter
from fsm_llm.engine.roles import AmbientRole, ambient_role
from fsm_llm.logging import logger
from fsm_llm.memory import BUFFER_METADATA, MISSING
from fsm_llm.runtime import EventLog, EventType, filter_context, to_jsonable
from fsm_llm.runtime.checkpoint import run_marks
from fsm_llm.runtime.stores.jsonl import check_conversation_id

from .adapters import GraphExecutable
from .protocol import ExecutableEvictedError, ExecutableNotFoundError
from .registry import ExecutableRegistry
from .run_outcome import RunHeldError
from .runner_children import ChildHost, _Started, _Waiting
from .runner_ends import RunEnds
from .runner_table import Driver, Host, Run, RunTable
from .runner_trees import TreePolicy

__all__ = ["MAX_SPAWN_START_SECONDS", "Spawns"]

#: How long ``aspawn`` waits for a child's ``run/start`` (its greeting is a model call).
MAX_SPAWN_START_SECONDS = 600.0
#: How often a retry looks again whether the child it owes an inbox entry is free.
_HELD_POLL_SECONDS = 0.05

Site = Mapping[str, Any]


def _inline_executable(owner: GraphExecutable, branch: Any) -> GraphExecutable:
    """The executable of the inline graph of *branch*, an entry of *owner*'s own definition. Its id
    is derived from its content, so the same branch is the same executable after a restart."""
    document: dict[str, Any] = {
        "schema": "fsm-llm/executable",
        "schema_version": "2.0",
        "contract": {
            "inputs": list(branch.input_names),
            "outputs": list(branch.graph.outputs),
        },
        "body": {"fsm": branch.graph.fsm},
    }
    document["id"] = f"graph.{canonical_digest(document)[:32]}"
    return GraphExecutable(
        ExecutableEnvelope.model_validate(document),
        tools=owner.tools,
        approver=owner.approver,
        roles=owner.roles,
    )


def _application(definition: FSMDefinition, site: Site) -> tuple[Any, str | None]:
    """``(branch or None, role name or None)`` of *site* in *definition*; ``ExecutableError`` for
    a place the definition does not have."""
    state = definition.states.get(str(site.get("state")))
    if state is None:
        raise ExecutableError("the spawning state is not in the spawner's definition")
    config = state.parallel
    if config is None:
        return None, state.role
    if config.map is not None:
        return config.map, config.map.role
    index, branches = site.get("branch"), config.branches or ()
    if type(index) is not int or not 0 <= index < len(branches):
        raise ExecutableError("the spawning branch is not in the spawner's definition")
    return branches[index], branches[index].role


def _spawner(
    registry: ExecutableRegistry, log: EventLog, handle: str, level: int
) -> tuple[GraphExecutable, FSMDefinition, Any, Any]:
    """``(executable, definition, site, parent)`` of the run *handle*, read from its ``run/start``:
    the executable it runs as (itself read from ITS spawner when it is an inline graph), the root
    definition it rebuilds to, and where it was spawned from."""
    if level > DEFAULT_MAX_STACK_DEPTH:
        raise ExecutableError("spawned runs are nested too deep")
    start, _ = run_marks(log.read(handle))
    if start is None:
        raise ExecutableError(f"no run {handle!r} in the event log")
    target, site, parent = (
        str(start.get("target")),
        start.get("site"),
        start.get("parent"),
    )
    executable: Any = None
    if (
        isinstance(site, Mapping)
        and isinstance(parent, str)
        and target.startswith("graph.")
    ):
        owner, above, _, _ = _spawner(registry, log, parent, level + 1)
        branch, _role = _application(above, site)
        if getattr(branch, "graph", None) is not None:
            executable = _inline_executable(owner, branch)
    if executable is None or executable.id != target:
        try:
            executable = registry.get_by_template(str(start.get("template_identity")))
        except ExecutableEvictedError:
            executable = registry.get(target)
    if not isinstance(executable, GraphExecutable):
        raise ExecutableError(f"run {handle!r} is not a run of a graph")
    ref = start.get("record_ref")
    if not isinstance(ref, str):
        raise ExecutableError(f"run {handle!r} was logged at privacy level shape")
    instance = executable.rebuild(
        log.get_json(ref), str(start.get("instance_identity"))
    )
    return executable, instance.definition, site, parent


def _ambient_at(
    registry: ExecutableRegistry, log: EventLog, handle: str, site: Site, level: int
) -> AmbientRole | None:
    """The role a run spawned from *site* of the run *handle* wears (see the module docstring)."""
    owner, definition, above, parent = _spawner(registry, log, handle, level)
    outer = None
    if isinstance(above, Mapping) and isinstance(parent, str):
        outer = _ambient_at(registry, log, parent, above, level + 1)
    _branch, name = _application(definition, site)
    if name is None:
        return outer
    role = definition.roles[name]
    ambient = ambient_role(name, role, owner.roles, outer)
    return dataclasses.replace(
        ambient,
        catalog=owner.roles if role.model is not None else ambient.catalog,
        max_seconds=tighter(
            ambient.max_seconds, None if outer is None else outer.max_seconds
        ),
    )


class Spawns:
    """The spawn of a child run, and the runs read off their spawner (see the module docstring
    and that of ``runner_children``)."""

    def __init__(
        self,
        driver: Driver,
        table: RunTable,
        log: EventLog,
        context: RunContext,
        registry: ExecutableRegistry,
        ends: RunEnds,
        children: ChildHost,
        tree: TreePolicy,
    ) -> None:
        self._driver = driver
        self._table = table
        self._log = log
        self._context = context
        self._registry = registry
        self._ends = ends
        self._children = children
        self._tree = tree

    def _child_state(self, handle: str, parent: str, target: str) -> bool | None:
        """``None``: the log holds nothing of *handle* (a fresh start). ``True``: it holds the
        ``run/start`` of this parent and target. ``False``: events but no start, or another
        parent's or target's run (worker)."""
        events = list(self._log.read(handle))
        if not events:
            return None
        start, _ = run_marks(events)
        if start is None:
            logger.warning(
                f"Runner: the log of {handle} holds no run/start: not reused"
            )
            return False
        return start.get("parent") == parent and start.get("target") == target

    def _reserve_member(
        self, member: str | None, handle: str, parent: str
    ) -> Reason | None:
        """Write the roster entry ``{member: handle}`` into the hidden ``metadata`` buffer of the
        tree's memory (a name is used once per tree); ``push_failed`` when it is taken by another
        child. With no memory, or no member, nothing is written."""
        memory = self._tree.memory_of(parent)
        if member is None or memory is None:
            return None
        key = self._tree.member_key(parent, member)
        if memory.set_if(BUFFER_METADATA, key, MISSING, handle):
            self._tree.memory_changed(parent)
            return None
        if memory.get(BUFFER_METADATA, key) == handle:  # this very child, asked again
            return None
        logger.warning(
            f"Runner: the member name {member!r} is already taken in this tree"
        )
        return Reason.PUSH_FAILED

    def _unspawn(
        self,
        parent: str,
        member: str | None,
        handle: str,
        reason: Reason,
        reserved: bool = False,
    ) -> Reason:
        """Undo a spawn that did not happen: the roster entry (only if it is still this child's)
        and the start reservation; returns *reason*."""
        if member is not None:
            memory = self._tree.memory_of(parent)
            key = None if memory is None else self._tree.member_key(parent, member)
            if memory is not None and memory.get(BUFFER_METADATA, key) == handle:
                memory.delete(BUFFER_METADATA, key)
                self._tree.memory_changed(parent)
        if reserved:
            self._table.unreserve()
            self._driver._close_if_idle()
        return reason

    # DECISION plan-2026-12-16T004830-b437dce8/D-001
    # The Runner, a HOST object, owns the child's task or worker thread; the engine owns none, and
    # no lock is held across a child's start, a log write or a model call (the lock of the
    # `RunTable` is a leaf: the table and the counters only). Do NOT start the child as a pushed
    # frame, do NOT hold that lock across `aspawn`'s awaits, do NOT start the child in the caller's Context (a turn scope of the
    # PARENT would write the child's calls into the parent's log: start it in a fresh Context), do
    # NOT charge the ledger before the cheap refusals or give a charge back, do NOT deliver
    # `call_done` to a parent that waits for its approver or user (D-016) or hold the flush across
    # a re-entrant delivery (`_flushing`: recursion is bounded by the flag, not by the stack), and do
    # NOT make a child's own `run/start` parent-less (a root run names who asked). Children are root
    # runs, so D-042 of plan 9ee64bbc stays as it is. See decisions.md D-001.
    async def aspawn(
        self,
        parent_handle: str,
        executable_id: str,
        inputs: Mapping[str, Any],
        *,
        handle: str,
        inbox: Sequence[Mapping[str, Any]] = (),
        member: str | None = None,
        context: Any = None,
        site: Mapping[str, Any] | None = None,
    ) -> Reason | None:
        """Start *executable_id* as a run of its own for the run *parent_handle* (see the module
        docstring)."""
        asked = await self._prepare_child(
            parent_handle,
            executable_id,
            inputs,
            handle=handle,
            inbox=inbox,
            member=member,
            context=context,
            site=site,
        )
        if isinstance(asked, _Waiting):
            return await self._await_child(asked)
        return asked

    async def _prepare_child(
        self,
        parent_handle: str,
        executable_id: str | None,
        inputs: Mapping[str, Any],
        *,
        handle: str,
        inbox: Sequence[Mapping[str, Any]] = (),
        member: str | None = None,
        context: Any = None,
        site: Mapping[str, Any] | None = None,
    ) -> _Waiting | Reason | None:
        """Check and LAUNCH one child without waiting for it: a refusal, ``None`` for a child that
        is already in, or the ``_Waiting`` that ``_await_child`` resolves."""
        with self._table.lock:
            self._table.check_open()
        try:
            check_conversation_id(handle)
        except Exception:
            return Reason.PUSH_FAILED
        if not await aoffload(self._driver._open_run, parent_handle):
            logger.warning(
                f"Runner: run {parent_handle} spawns {executable_id or 'a graph'!r} but is not an "
                "open run of this Runner's log: nothing starts"
            )
            return Reason.PUSH_FAILED
        depth = getattr(context, "depth", self._context.depth)
        if not isinstance(depth, int) or depth >= DEFAULT_MAX_STACK_DEPTH:
            return Reason.DEPTH_REFUSED
        ambient: Any = None
        try:
            if site is None:
                executable = self._registry.get(executable_id or "")
            else:
                executable, ambient = await aoffload(
                    self._from_site, parent_handle, site, executable_id
                )
        except ExecutableNotFoundError:
            return Reason.UNKNOWN_TARGET
        except Exception as error:
            logger.warning(
                f"Runner: the run {parent_handle} spawns cannot be served ({type(error).__name__})"
            )
            return Reason.PUSH_FAILED
        if not isinstance(executable, GraphExecutable):
            logger.warning(
                f"Runner: {executable_id!r} is a {executable.kind}, which a spawn cannot "
                "host (only a graph is a resumable run)"
            )
            return Reason.PUSH_FAILED
        known = await aoffload(self._child_state, handle, parent_handle, executable.id)
        if known is not None:
            if not known:
                return Reason.RUN_LOST
            return await self._queue_missing(handle, executable, parent_handle, inbox)
        taken = await aoffload(self._reserve_member, member, handle, parent_handle)
        if taken is not None:
            return taken
        reserved = False
        try:
            reserved = self._table.reserve()
            if (
                not reserved
            ):  # no lock is held: giving the name back reads the tree's roots
                logger.warning(f"Runner: at max_live, {executable.id!r} is not spawned")
                return self._unspawn(parent_handle, member, handle, Reason.PUSH_FAILED)
            budget = self._context.budget
            if budget is not None:
                try:
                    budget.charge_run()
                except RunBudgetExceededError:
                    return self._unspawn(
                        parent_handle, member, handle, Reason.BUDGET_SPENT, reserved
                    )
            token = CancelToken(parent=getattr(context, "cancel", self._context.cancel))
            child_context = dataclasses.replace(
                self._context, cancel=token, depth=depth + 1, parent=parent_handle
            )
            child_context = await aoffload(
                self._tree.context_for, child_context, handle, parent_handle
            )
            if site is not None:
                child_context = self._worn(child_context, site, ambient)
            signal = _Started()
            host = Host(handle, token, parent_handle)
            inbox_copy = list(inbox)
            self._children.launch(
                host,
                lambda: self._children.run_child(
                    executable,
                    inputs,
                    child_context,
                    handle,
                    parent_handle,
                    inbox_copy,
                    signal,
                ),
            )
            reserved = False  # the child's `_begin` owns the reservation now
        except BaseException:
            self._unspawn(parent_handle, member, handle, Reason.PUSH_FAILED, reserved)
            raise
        return _Waiting(handle, parent_handle, member, token, signal)

    def _missing_inbox(
        self, handle: str, inbox: Sequence[Mapping[str, Any]]
    ) -> list[Mapping[str, Any]]:
        """The entries of *inbox* the log of the open run *handle* holds no send for (worker); none
        for a run that has ended. A send is compared as the log holds it, through its filters."""
        events = list(self._log.read(handle))
        if run_marks(events)[1] is not None:
            return []
        sent: list[tuple[Any, Any]] = []
        for event in events:
            ref = event.get("payload_ref")
            if (
                event.get("type") == EventType.NOTICE_SEND.value
                and event.get("source") == MessageSource.USER.value
                and isinstance(ref, str)
            ):
                body = self._log.get_json(ref)
                if body.get("correlation") is None:
                    sent.append((event.get("notice"), body.get("payload")))
        missing = []
        for item in inbox:
            logged = filter_context({"payload": to_jsonable(item.get("payload"))})
            entry = (item["notice"], logged.get("payload"))
            if entry in sent:
                sent.remove(entry)
            else:
                missing.append(item)
        return missing

    async def _queue_missing(
        self,
        handle: str,
        executable: GraphExecutable,
        parent_handle: str,
        inbox: Sequence[Mapping[str, Any]],
    ) -> Reason | None:
        """Send the started child *handle* what its log lacks of *inbox* (see the module
        docstring). One caller holds a run at a time, so a child whose leg runs is waited for."""
        deadline = time.monotonic() + MAX_SPAWN_START_SECONDS
        woke = False

        async def give(api: API) -> None:
            nonlocal woke
            for item in await aoffload(self._missing_inbox, handle, inbox):
                found = awaited(api, handle)
                await api.anotify(
                    handle,
                    item["notice"],
                    item.get("payload"),
                    source=MessageSource.USER,
                )
                woke = woke or (
                    found is not None and api.get_suspension(handle) is None
                )

        while inbox and await aoffload(self._missing_inbox, handle, inbox):
            with self._table.lock:
                self._table.check_open()
                if handle in self._table.ending:
                    return Reason.CANCELLED
                run = self._table.runs.get(handle)
                free = handle not in self._table.hosts and (run is None or not run.busy)
                if free and run is not None:
                    run.busy = True
            if not free:
                if time.monotonic() >= deadline:
                    logger.warning(
                        f"Runner: child {handle} stayed held: its inbox is not complete"
                    )
                    return Reason.PUSH_FAILED
                await aoffload(time.sleep, _HELD_POLL_SECONDS)
                continue
            taking = run or Run(
                executable.id,
                parent=parent_handle,
                context=self._children.child_context(parent_handle, 1),
                executable=executable,
            )
            try:
                outcome = await self._driver._taken_api(handle, taking, give)
            except RunHeldError:  # another process: look again
                await aoffload(time.sleep, _HELD_POLL_SECONDS)
                continue
            finally:
                if run is not None:
                    with self._table.lock:
                        run.busy = False
                    await aoffload(self._ends.close_ending, handle)
            if isinstance(outcome, RunResult):
                return Reason.RUN_LOST
            if woke and run is not None:
                run.reason, run.wait, run.deadline = None, None, None
                self._driver._resume_open_child(handle, run)
            break
        return None

    async def _await_child(self, child: _Waiting) -> Reason | None:
        """Wait until the launched *child* is accepted (``None``) or has failed (its reason)."""
        signal, handle = child.signal, child.handle
        started = await aoffload(signal.event.wait, MAX_SPAWN_START_SECONDS)
        if not started and signal.abandon():
            child.token.cancel()
            logger.warning(f"Runner: child {handle} did not start in time: cancelled")
            return self._unspawn(
                child.parent, child.member, handle, Reason.PUSH_FAILED, False
            )
        if signal.reason is not None:
            return self._unspawn(
                child.parent, child.member, handle, signal.reason, False
            )
        return None

    def _from_site(
        self, parent_handle: str, site: Site, target: str | None
    ) -> tuple[Any, AmbientRole | None]:
        ambient = _ambient_at(self._registry, self._log, parent_handle, site, 0)
        if target is not None:
            return self._registry.get(target), ambient
        owner, definition, _, _ = _spawner(self._registry, self._log, parent_handle, 0)
        branch, _role = _application(definition, site)
        if getattr(branch, "graph", None) is None:
            raise ExecutableError("the spawning branch holds no graph")
        return _inline_executable(owner, branch), ambient

    @staticmethod
    def _worn(
        context: RunContext, site: Site, ambient: AmbientRole | None
    ) -> RunContext:
        limit = None if ambient is None else ambient.max_seconds
        worn = dataclasses.replace(
            context, max_seconds=tighter(context.max_seconds, limit)
        )
        # private to this run's context: read by name by `run_outcome`, never a public field
        object.__setattr__(worn, "spawn_site", dict(site))
        object.__setattr__(worn, "ambient", ambient)
        return worn

    async def reload_site(self, handle: str, run: Run, site: Site) -> None:
        """Give the run *handle* a restart indexed its worn context and, for an inline graph, its
        executable, both read from its spawner (``aload``)."""
        parent = run.parent
        if parent is None or run.context is None:
            raise ExecutableError(f"run {handle!r} names a site and no spawner")
        inline = run.target.startswith("graph.")
        executable, ambient = await aoffload(
            self._from_site, parent, site, None if inline else run.target
        )
        if inline:
            if executable.id != run.target:
                raise ExecutableError(f"the graph of run {handle!r} has changed")
            run.executable = executable
        run.context = self._worn(run.context, site, ambient)

    async def aspawn_all(
        self,
        parent_handle: str,
        requests: Sequence[Mapping[str, Any]],
        *,
        context: Any = None,
    ) -> list[Reason | None]:
        """Start several runs for the run *parent_handle* at once (see the module docstring)."""
        asked = [
            await self._prepare_child(
                parent_handle,
                request.get("target"),
                request["inputs"],
                handle=request["handle"],
                context=context,
                site=request.get("site"),
            )
            for request in requests
        ]
        return [
            await self._await_child(one) if isinstance(one, _Waiting) else one
            for one in asked
        ]

    def drop_runs(self, handles: Sequence[str]) -> None:
        """Let go of runs a decided join no longer waits for (see the module docstring)."""
        with self._table.lock:
            tokens = []
            for handle in handles:
                self._table.owed.pop(handle, None)
                host = self._table.hosts.get(handle)
                if host is not None:
                    tokens.append(host.token)
                run = self._table.runs.get(handle)
                if run is not None and not run.busy:
                    del self._table.runs[handle]
        for token in tokens:
            token.cancel()
        logger.debug(f"Runner: {len(handles)} runs dropped by their spawner's join")

    def drop_let_go(self, parent: str) -> None:
        """Drop the runs of *parent* that its log says its join let go (see the module
        docstring)."""
        with self._table.lock:
            runs = [h for h, host in self._table.hosts.items() if host.parent == parent]
            runs += [
                h
                for h, run in self._table.runs.items()
                if run.parent == parent and not run.busy
            ]
        if not runs:
            return
        try:
            events = list(self._log.read(parent))
        except Exception as error:
            logger.warning(
                f"Runner: the log of run {parent} is unreadable ({type(error).__name__})"
            )
            return
        dropped = [h for h in dict.fromkeys(runs) if was_dropped(events, h)]
        if dropped:
            self.drop_runs(dropped)
