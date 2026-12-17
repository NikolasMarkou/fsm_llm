"""The team primitives: the tools, the roster and the shared memory of one tree of runs.

A TREE is a run a host started on a ``Runner`` and every run spawned from it, to any depth
(``call.spawn`` and the runs of a ``parallel`` state). ``Runner(..., team=True)`` gives each run of
a tree the tools below beside the tools of its context, and one ``WorkingMemory`` the whole tree
shares. Without the option no run sees any of it.

The tools (a ``call`` state applies them like any other tool; a role's ``tools`` narrows them):

- ``team_notify(to, notice, payload=None)``: a notice to one run of the tree. *to* is a member
  name (the ``as`` of the call that spawned it) or ``parent``; never a handle. It is delivered as a
  notice of source ``run`` (labelled when a wait takes it, and refused while the receiver waits for
  its approver or its user), and a run it wakes gets one hosted leg. Answers ``{"sent", "reason"}``
  with a reason of ``unknown_member``, ``refused``, ``busy`` (retry), ``ended`` or ``invalid``.
- ``team_publish(notice, payload=None, correlation=None)``: the same notice to every other run of
  THIS tree that waits for it now. Answers ``{"delivered": n}``.
- ``team_remember``, ``team_recall``, ``team_forget``, ``team_list_memories``: the four memory
  tools (``fsm_llm.tools.memory``) over the tree's memory. What recall and list read back is text
  other runs wrote: it is control-stripped and starts with ``RUN_UNTRUSTED_LABEL``, and both tools
  are annotated ``open_world``. A parameter that names a memory entry is ``entry`` and not ``key``:
  ``key`` is a secret-looking name, so a log would show the entry as ``<redacted>`` and a
  model-written graph could not pass it.
- ``team_claim(entry)``: take *entry* for the calling run, once per tree. Answers
  ``{"claimed", "by"}`` (``by`` is a member name, ``root``, or ``member`` for an owner the roster
  does not name). The claims are a hidden buffer of the memory: no memory tool lists, reads,
  writes or forgets them.
- ``team_update_if(entry, value, expected=None)``: set *entry* of the team memory to *value* only while
  it holds *expected* (``None``: only while it is absent). Answers ``{"updated"}``.
- ``team_status(member)``: how a member's run stands: ``{"status", "reason"}``.
- ``team_cancel(member)``: end the run of a member THIS run spawned ``aborted/cancelled`` (a running
  one stops between its steps first), with every run below it; the calling run gets its
  ``call_done``. Any other name (``parent``, the root, a sibling) is ``unknown_member``. Answers
  ``{"cancelled", "reason"}``.

The roster ``{member: handle}`` is the hidden ``metadata`` buffer of the tree's memory: no tool
lists, reads or returns it, so no model ever sees a handle. The memory, roster included, is kept
in the Runner's event log (``engine/api/team_memory.py``) and read back after a restart, so a
member name stays taken.

Interface contract:

- ``team_tools(context, handle) -> ToolRegistry``: the tools of the run *handle*, bound to
  ``context.memory`` (its tree's memory) and ``context.runner`` (a ``Runner`` with ``team=True``);
  ``ExecutableError`` for a context with neither.
- ``TeamTree``: the ``TreePolicy`` of a ``Runner(team=True)`` (the memory and the tools of a tree).
- ``TeamBoard(driver, table, log, ends, tree)``: the part of a ``Runner`` behind the tools (the
  roster, the deliveries, the cancel).
"""

from __future__ import annotations

import dataclasses
import uuid
import weakref
from typing import TYPE_CHECKING, Annotated, Any

from fsm_llm.aio import SYNC, run_sync
from fsm_llm.constants import RUN_UNTRUSTED_LABEL
from fsm_llm.core.codes import MessageSource, Reason, Status
from fsm_llm.core.definitions import FSMError
from fsm_llm.core.definitions.executable import ExecutableError
from fsm_llm.engine.api import API
from fsm_llm.engine.api.notices import awaited, matches, notice_entry
from fsm_llm.engine.api.team_memory import (
    CLAIMS_BUFFER,
    load_team_memory,
    save_team_memory,
)
from fsm_llm.engine.context import RunContext
from fsm_llm.engine.kinds.primitives import with_private_tools
from fsm_llm.logging import logger
from fsm_llm.memory import BUFFER_CORE, BUFFER_METADATA, MISSING, WorkingMemory
from fsm_llm.runtime import EventLog
from fsm_llm.runtime.checkpoint import run_marks

from .adapters import GraphExecutable
from .run_outcome import RunHeldError
from .runner_ends import RunEnds, _apart
from .runner_table import NOT_FOR_RUNS, Driver, Run, RunTable
from .runner_trees import TreePolicy

if TYPE_CHECKING:
    from fsm_llm.tools import ToolRegistry

__all__ = ["TeamBoard", "TeamTree", "team_tools"]

#: The most characters of team memory text one recall or listing gives back.
_MAX_RECALL_CHARS = 8_000


def _labelled(text: str) -> str:
    """Text other runs of the tree wrote, as a tool gives it back: data under the label."""
    from fsm_llm.text import safe_text  # here: `import fsm_llm` loads no `text` module

    return f"{RUN_UNTRUSTED_LABEL} {safe_text(text, _MAX_RECALL_CHARS)}"


# DECISION plan-2026-12-16T004830-b437dce8/D-012
# A model names a run of its tree by the roster name the document declared (or `parent`) and
# nothing else. Do NOT accept a handle as `to` or `member` (a handle from any text would become a
# notice target, across trees too), do NOT return a handle or a buffer listing that holds one (the
# roster is the hidden `metadata` buffer), do NOT resolve a name in another tree's memory, and do
# NOT send under any source but `run` (a team notice is never a user's and never answers an
# approval, D-016). See decisions.md D-012.
def team_tools(context: RunContext, handle: str) -> ToolRegistry:
    """The team tools of the run *handle* (see the module docstring)."""
    from fsm_llm.tools import ToolAnnotations, ToolRegistry, tool  # lazy layer
    from fsm_llm.tools.memory import memory_tool_definitions

    memory: WorkingMemory | None = context.memory
    board = getattr(context.runner, "_board", None)
    if memory is None or not isinstance(board, TeamBoard):
        raise ExecutableError(
            "team tools need the memory of a tree and a Runner built with team=True"
        )
    registry = ToolRegistry()
    reads = ToolAnnotations(
        read_only=True, destructive=False, idempotent=True, open_world=True
    )
    remember, recall, forget, list_memories = memory_tool_definitions(
        memory,
        prefix="team_",
        present=_labelled,
        recall_annotations=reads,
        changed=lambda: board.memory_changed(handle),
    )
    registry.register(recall)
    registry.register(list_memories)
    store, drop = remember.execute_fn, forget.execute_fn
    assert store is not None and drop is not None

    @tool(description=remember.description)
    def team_remember(
        entry: Annotated[str, "The name to store the value under"],
        value: Annotated[str, "The value to remember"],
        buffer: Annotated[
            str,
            "Which memory buffer to store in (core, scratch, environment, reasoning)",
        ] = BUFFER_CORE,
    ) -> str:
        return str(store(key=entry, value=value, buffer=buffer))

    @tool(description=forget.description)
    def team_forget(
        entry: Annotated[str, "The name of the entry to remove from memory"],
    ) -> str:
        return str(drop(key=entry))

    @tool
    def team_notify(
        to: Annotated[str, "The member to notify: a member name, or 'parent'"],
        notice: Annotated[str, "The name of the notice"],
        payload: Annotated[dict | None, "The data of the notice"] = None,
    ) -> dict:
        """Send a notice to another member of the team, or to the run that started this one."""
        reason = board.notify(handle, to, notice, payload)
        return {"sent": reason is None, "reason": reason}

    @tool
    def team_publish(
        notice: Annotated[str, "The name of the notice"],
        payload: Annotated[dict | None, "The data of the notice"] = None,
        correlation: Annotated[str | None, "The correlation value, if any"] = None,
    ) -> dict:
        """Send a notice to every member of the team that is waiting for it now."""
        return {"delivered": board.publish(handle, notice, payload, correlation)}

    @tool
    def team_claim(entry: Annotated[str, "The name of the work to take"]) -> dict:
        """Take a piece of work for this member. Only one member of the team gets each entry."""
        owner = board.name_of(handle)
        claimed = memory.set_if(CLAIMS_BUFFER, entry, MISSING, owner)
        if claimed:
            board.memory_changed(handle)
        by = memory.get(CLAIMS_BUFFER, entry)
        # a name of the roster or nothing of what is stored: never text of another run
        if by != "root" and by not in board.roster(handle):
            by = "member"
        return {"claimed": claimed, "by": by}

    @tool
    def team_update_if(
        entry: Annotated[str, "The entry of the team memory to set"],
        value: Annotated[str, "The new value"],
        expected: Annotated[
            str | None,
            "The value the entry must hold now; omit for an entry that must be absent",
        ] = None,
    ) -> dict:
        """Set an entry of the team memory only while it still holds the expected value."""
        updated = memory.set_if(
            BUFFER_CORE, entry, MISSING if expected is None else expected, value
        )
        if updated:
            board.memory_changed(handle)
        return {"updated": updated}

    @tool(annotations=reads)
    def team_status(member: Annotated[str, "The member name"]) -> dict:
        """How the run of a team member stands."""
        status, reason = board.status(handle, member)
        return {"status": status, "reason": reason}

    @tool
    def team_cancel(member: Annotated[str, "The member name"]) -> dict:
        """Stop the run of a team member that this member started."""
        reason = board.cancel(handle, member)
        return {"cancelled": reason is None, "reason": reason}

    for function in (
        team_remember,
        team_forget,
        team_notify,
        team_publish,
        team_claim,
        team_update_if,
        team_status,
        team_cancel,
    ):
        registry.register(function._tool_definition)
    return registry


class TeamTree(TreePolicy):
    """The trees of a ``Runner(team=True)``: each has a memory of its own, kept in the log, and
    its runs get the team tools."""

    def __init__(self, log: EventLog, context: RunContext) -> None:
        super().__init__(log, context)
        # weak: the contexts of a tree's runs hold its memory, so it lives as long as a run that
        # is served here and is read back from the log after that
        self._trees: weakref.WeakValueDictionary[str, WorkingMemory] = (
            weakref.WeakValueDictionary()
        )

    def _tree_memory(self, root: str) -> WorkingMemory:
        with self._tree_lock:
            memory = self._trees.get(root)
            if memory is None:
                memory = self._trees[root] = load_team_memory(self._log, root)
            return memory

    def new_root_handle(self, executable: Any) -> str | None:
        # the run's tools are bound to its id, so it is minted before the run starts
        if isinstance(executable, GraphExecutable):
            return str(uuid.uuid4())
        return None

    def memory_of(self, run: str) -> Any:
        return self._tree_memory(self.root_of(run))

    def member_key(self, run: str, member: str) -> str:
        # a team tree has a memory of its own, so its roster is keyed by the name alone
        return member

    def memory_changed(self, run: str) -> None:
        root = self.root_of(run)
        memory = self._tree_memory(root)
        with self._tree_lock:  # snapshots of one tree are appended in order
            save_team_memory(self._log, root, memory)

    def context_for(
        self, context: RunContext, handle: str, parent: str | None
    ) -> RunContext:
        memory = self._tree_memory(self.root_of(handle, parent))
        bound = dataclasses.replace(context, memory=memory)
        tools = with_private_tools(
            team_tools(bound, handle), context.registry, self._context.tools
        )
        return dataclasses.replace(bound, tools=tools)


class TeamBoard:
    """What the team tools of the runs of one ``Runner`` do (see the module docstring)."""

    def __init__(
        self,
        driver: Driver,
        table: RunTable,
        log: EventLog,
        ends: RunEnds,
        tree: TreePolicy,
    ) -> None:
        self._driver = driver
        self._table = table
        self._log = log
        self._ends = ends
        self._tree = tree

    def memory_changed(self, handle: str) -> None:
        self._tree.memory_changed(handle)

    def roster(self, handle: str) -> dict[str, str]:
        memory = self._tree.memory_of(handle)
        if not memory.has_buffer(BUFFER_METADATA):  # no run of the tree has a name yet
            return {}
        roster = memory.get_buffer(BUFFER_METADATA)
        return {k: v for k, v in roster.items() if isinstance(v, str)}

    def name_of(self, handle: str) -> str:
        """The roster name of the run *handle*, ``root`` for the root run, else ``member``."""
        for name, member in self.roster(handle).items():
            if member == handle:
                return name
        return "root" if self._tree.root_of(handle) == handle else "member"

    def _resolve(self, handle: str, name: str) -> str | None:
        """The run of the tree of *handle* that *name* names, or ``None``."""
        if name == "parent":
            start, _ = run_marks(self._log.read(handle))
            parent = start.get("parent") if start is not None else None
            return parent if isinstance(parent, str) else None
        found = self.roster(handle).get(name)
        if found is None or self._tree.root_of(found) != self._tree.root_of(handle):
            return None
        return found

    # ---- notices ------------------------------------------------------------------------------

    def _send(self, target: str, entry: dict[str, Any], waiting: bool) -> str | None:
        """Give the run *target* the checked notice *entry* without driving it on this thread;
        a run it wakes gets one hosted leg. ``None`` when it was delivered, else why not. With
        *waiting* only a run that waits for it now takes it."""
        with self._table.lock:
            self._table.check_open()
            run = self._table.runs.get(target)
            if run is None or target in self._table.ending:
                return "ended" if target not in self._table.hosts else "busy"
            if run.busy:
                return "busy"
            if run.reason in NOT_FOR_RUNS:
                if not waiting:
                    logger.warning(
                        f"Runner: a team notice is refused: run {target} waits for its "
                        f"{'approver' if run.reason is Reason.AWAITING_APPROVAL else 'user'}"
                    )
                return "refused"
            run.busy = True
        woke = False

        async def give(api: API) -> str | None:
            nonlocal woke
            found = awaited(api, target)
            if waiting and (found is None or not matches(entry, *found)):
                return "not_waiting"
            await api.anotify(target, **entry)
            woke = found is not None and api.get_suspension(target) is None
            return None

        try:
            outcome = _apart(
                lambda: run_sync(self._driver._taken_api(target, run, give))
            )
        except RunHeldError:
            return "busy"
        except FSMError as error:
            logger.warning(
                f"Runner: a team notice for run {target} is refused: {error}"
            )
            return "refused"
        finally:
            with self._table.lock:
                run.busy = False
            _apart(
                lambda: self._ends.close_ending(target)
            )  # cancelled while it was held
        if outcome is not None and not isinstance(outcome, str):
            return "ended"  # its body no longer rebuilds: left open, not served
        if woke:
            _apart(lambda: self._host_leg(target, run))
        return outcome

    def _host_leg(self, handle: str, run: Run) -> None:
        """One leg of the run a notice woke, on a thread of its own (the caller is a tool)."""
        SYNC.set(True)
        run.reason, run.wait, run.deadline = None, None, None
        self._driver._resume_open_child(handle, run)

    def notify(self, handle: str, to: str, notice: str, payload: Any) -> str | None:
        target = self._resolve(handle, to)
        if target is None or target == handle:
            logger.warning(
                f"Runner: run {handle} names no member {to[:64]!r} to notify"
            )
            return "unknown_member"
        try:
            entry = notice_entry(notice, payload, None, MessageSource.RUN)
        except ValueError:
            return "invalid"
        return self._send(target, entry, False)

    def publish(
        self, handle: str, notice: str, payload: Any, correlation: str | None
    ) -> int:
        try:
            entry = notice_entry(notice, payload, correlation, MessageSource.RUN)
        except ValueError:
            return 0
        root = self._tree.root_of(handle)
        with self._table.lock:
            idle = [
                h for h, run in self._table.runs.items() if not run.busy and h != handle
            ]
        tree = [h for h in idle if self._tree.root_of(h) == root]
        return sum(self._send(h, dict(entry), True) is None for h in tree)

    # ---- status and cancel --------------------------------------------------------------------

    def status(self, handle: str, member: str) -> tuple[str, str | None]:
        target = self._resolve(handle, member)
        if target is None:
            return "unknown_member", None
        _, end = run_marks(self._log.read(target))
        if end is not None:
            return str(end.get("status")), end.get("reason")
        with self._table.lock:
            run = self._table.runs.get(target)
            reason = None if run is None or run.reason is None else run.reason.value
        return Status.RUNNING.value, reason

    # DECISION plan-2026-12-16T004830-b437dce8/D-012
    # A run ends only runs it spawned itself. Do NOT resolve the name through `_resolve` (it maps
    # `parent`, and any model in the tree could then end the root) and do NOT accept a sibling: the
    # spawner on the target's own `run/start` decides. See decisions.md D-012.
    def cancel(self, handle: str, member: str) -> str | None:
        target = self.roster(handle).get(member)
        if target is None:
            logger.warning(
                f"Runner: run {handle} names no member {member[:64]!r} to cancel"
            )
            return "unknown_member"
        start, end = run_marks(self._log.read(target))
        if start is None:
            return "ended"
        if start.get("parent") != handle:
            logger.warning(
                f"Runner: run {handle} may not cancel a run it did not spawn"
            )
            return "unknown_member"
        if end is not None:
            return "ended"
        with self._table.lock:
            run = self._table.runs.get(target)
            held = target in self._table.hosts or (run is not None and run.busy)
        if _apart(lambda: self._ends.stop_run(target)) or held:
            return None  # closed now, or by the holder of its leg when that stops
        with self._table.lock:  # another process holds its log: nothing is pending
            self._table.ending.discard(target)
        return "busy"
