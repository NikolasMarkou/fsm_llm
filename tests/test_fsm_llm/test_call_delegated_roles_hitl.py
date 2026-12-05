"""Human approval of a role's tools in a delegated call (plan 32019baf, step 17, D-013).

A `call` state that wears a role runs a REAL `react` pattern on a worker thread with the role's
connection, its tool subset and its catalog approval as the run's `hitl`. The approval is asked by
the WORKER'S OWN agent gate, unchanged: nothing in the engine, the launcher or the role overlay
asks, grants or writes a grant (`_approval_granted`), and there is no `ask_and_grant` extraction in
this tier. These rows pin that, and they pin two limits of delegated runs that a Tier C plan would
remove (names in the docstrings):

- CANCEL AFTER APPROVAL: the cancel token is read BEFORE the ask, so a cancel that lands while a
  human decides still runs the approved tool, once, before the run stops at its next step.
- BLOCKED APPROVAL HOLDS A SLOT: a callback that waits on a human holds one `RunHost` slot
  (`max_runs`) until the worker thread ends; a full host ends the next call `failed/push_failed`.

Rules of the rows (LESSONS ace7a8c8, D-048): no `Thread.join`, events and bounded waits, no sleep as
synchronization. The planted mutants are in the step log (progress.md).
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

import fsm_llm
import fsm_llm.agents  # noqa: F401  (registers the ``agents`` executable source)
from fsm_llm import API, RoleCatalog
from fsm_llm.agents.definitions import AgentConfig
from fsm_llm.agents.handlers.approval import approval_grant
from fsm_llm.engine.api import delegated
from fsm_llm.engine.context import RunContext
from fsm_llm.engine.executables import ExecutableRegistry
from fsm_llm.engine.executables.runs import ExecutableTargets, RunHost
from fsm_llm.llm.purpose import current_role
from fsm_llm.policy import HumanInTheLoop
from fsm_llm.runtime import EventLog
from fsm_llm.testing import ScriptedLLM
from fsm_llm.tools import ToolRegistry
from tests.conftest import current_timing_factor
from tests.test_fsm_llm.test_call_delegated import _initial_call
from tests.test_fsm_llm.test_call_delegated_roles import _host_callables, _noop, _Writer
from tests.test_fsm_llm.test_call_state import _call, _parent
from tests.test_fsm_llm_agents.test_executables import _FILL, _Filler

_ROOT = Path(__file__).resolve().parents[2]
_BOUND = 20 * current_timing_factor()
_TASK = "Draft a short note."
_CALL_RESULT_KEYS = {
    "status",
    "state",
    "reason",
    "target",
    "template_identity",
    "instance_identity",
}


def test_the_module_under_test_is_this_checkout() -> None:
    assert Path(fsm_llm.__file__).resolve().is_relative_to(_ROOT / "src")


@pytest.fixture(autouse=True)
def _short_wait(monkeypatch):
    monkeypatch.setattr(delegated, "DELEGATED_WAIT_SECONDS", 0.05)


class _Handles(ExecutableTargets):
    """The real launcher that remembers each handle it started and every finished run it polled
    (so a row can read the worker's own `RunResult`, which the parent record does not carry)."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.handles: list[str] = []
        self.results: list[Any] = []

    def start(self, handle, target, inputs, **kwargs):
        self.handles.append(handle)
        return super().start(handle, target, inputs, **kwargs)

    def poll(self, handle, *, conversation_id):
        polled = super().poll(handle, conversation_id=conversation_id)
        if polled is not None and polled.finished and polled.result is not None:
            self.results.append(polled.result)
        return polled


@dataclass
class Hitl:
    api: API
    catalog: RoleCatalog
    targets: _Handles
    writer: _Writer
    executions: list[dict[str, Any]]
    asks: list[str]
    order: list[str]
    prompts: list[str]
    roles_seen: list[str | None] = field(default_factory=list)
    log: EventLog | None = None

    def start(self) -> tuple[str, str]:
        cid, _ = self.api.start_conversation({"task": _TASK})
        return cid, self.api.conversation_stacks[cid][0].conversation_id

    def record(self, cid: str) -> dict[str, Any]:
        return self.api.get_data(cid)["call_result"]

    def last(self) -> Any:
        assert self.targets.results, "no finished run was polled"
        return self.targets.results[-1]


class _Recorder(_Writer):
    """The role connection: records every request text the worker sends (system and user)."""

    def __init__(self, sink: list[str]) -> None:
        super().__init__()
        self.sink = sink

    def extract_field(self, request):
        self.sink.append(f"{request.system_prompt}\n{request.user_message}")
        return super().extract_field(request)

    def extract_bulk_data(self, request):
        self.sink.append(f"{request.system_prompt}\n{request.user_message}")
        return super().extract_bulk_data(request)

    def generate_response(self, request):
        self.sink.append(f"{request.system_prompt}\n{request.user_message}")
        return super().generate_response(request)


def _build(
    ask: Any = None,
    *,
    policy: Any = None,
    timeout: float | None = None,
    max_runs: int | None = None,
    event_log: EventLog | None = None,
    flagged: bool = True,
) -> Hitl:
    """A parent FSM whose initial call state wears a role holding one gated tool and a catalog
    approval built from ``ask`` (the callback), ``policy`` and ``timeout``."""
    executions: list[dict[str, Any]] = []
    asks: list[str] = []
    order: list[str] = []
    prompts: list[str] = []
    roles_seen: list[str | None] = []

    def noop(params: dict[str, Any]) -> str:
        executions.append(dict(params))
        roles_seen.append(current_role())
        order.append("tool")
        return "noop-result"

    tools = ToolRegistry()
    tools.register_function(
        noop, name="noop", description="No-op tool", requires_approval=flagged
    )
    tools.register_function(_noop, name="other", description="not named")

    def callback(request: Any) -> bool:
        asks.append(request.tool_name)
        order.append("ask")
        return True if ask is None else bool(ask(request))

    gate = HumanInTheLoop(
        approval_policy=policy,
        approval_callback=None if ask is False else callback,
        approval_timeout=timeout,
    )
    writer = _Recorder(prompts)
    catalog = RoleCatalog({"writer": writer}, tools=tools, approvals={"gate": gate})
    registry = ExecutableRegistry()
    assert not registry.load_sources().failed
    host = None if max_runs is None else RunHost(max_runs=max_runs)
    targets = _Handles(
        registry,
        RunContext(
            llm_interface=_Filler(_FILL),
            callables=_host_callables(
                config=AgentConfig(model="m", max_iterations=3, instructions="HOST")
            ),
        ),
        host=host,
    )
    definition = _parent(
        _call(target="react", inputs=["task"], returns={"answer": "answer"}),
        response_instructions="",
        role="r",
    )
    definition["roles"] = {
        "r": {
            "persona": "Careful editor",
            "instructions": "ROLE RULES",
            "model": "writer",
            "tools": ["noop"],
            "approval": "gate",
        }
    }
    api = API.from_definition(
        _initial_call(definition),
        llm_interface=ScriptedLLM(default_response="r"),
        targets=targets,
        roles=catalog,
        **({} if event_log is None else {"event_log": event_log}),
    )
    return Hitl(
        api,
        catalog,
        targets,
        writer,
        executions,
        asks,
        order,
        prompts,
        roles_seen,
        event_log,
    )


@pytest.fixture
def hitls():
    made: list[Hitl] = []

    def build(*args: Any, **kwargs: Any) -> Hitl:
        rig = _build(*args, **kwargs)
        made.append(rig)
        return rig

    yield build
    for rig in made:
        rig.api.close()


# ---------------------------------------------------------------------------------------
# rows 1 to 3: approved, denied, timed out
# ---------------------------------------------------------------------------------------


class TestTheWorkersOwnGateDecides:
    def test_approved_the_tool_runs_once_per_grant_and_the_run_result_carries_it(
        self, hitls
    ) -> None:
        """Row 1. The grant comes from the role's own callback through the agent's gate; the tool
        runs on the worker's agent under the role label, once for each approval, and the run's own
        result lists it. Kills: an overlay that drops the approval (nothing asked, nothing run)."""
        rig = hitls(lambda request: True)
        cid, _ = rig.start()
        rig.api.run_until_terminal(cid, max_steps=60)
        assert rig.asks and set(rig.asks) == {"noop"}
        assert len(rig.executions) == len(rig.asks), "one run of the tool per grant"
        assert rig.executions[0] == {"x": "1"}
        assert set(rig.roles_seen) == {"r"}
        assert rig.last().detail["tools_used"] == ["noop"]

    def test_denied_the_tool_never_runs_and_the_agent_hears_the_denial(
        self, hitls
    ) -> None:
        """Row 2. A denial keeps the tool from running and reaches the next think turn as the
        gate's feedback, exactly as for any HITL denial of a delegated pattern."""
        rig = hitls(lambda request: False)
        cid, _ = rig.start()
        rig.api.run_until_terminal(cid, max_steps=60)
        assert rig.asks and set(rig.asks) == {"noop"}
        assert rig.executions == []
        assert rig.last().detail["tools_used"] == []
        assert any("The human reviewer denied the call" in text for text in rig.prompts)

    def test_a_callback_that_raises_is_not_a_grant(self, hitls) -> None:
        """A raising callback is never read as approval: the tool does not run."""

        def boom(request: Any) -> bool:
            raise RuntimeError("the reviewer UI is down")

        rig = hitls(boom)
        cid, _ = rig.start()
        rig.api.run_until_terminal(cid, max_steps=60)
        assert rig.asks
        assert rig.executions == []

    def test_a_timed_out_approval_is_a_denial_and_the_callback_thread_is_left_behind(
        self, hitls
    ) -> None:
        """Row 3. `HumanInTheLoop(approval_timeout=)` runs the callback like a timed tool: past the
        timeout the verdict is a denial (reason `timeout`) and the tool never runs. The callback
        itself is not interrupted (it is released by the row)."""
        release = threading.Event()
        entered = threading.Event()

        def slow(request: Any) -> bool:
            entered.set()
            release.wait(_BOUND)
            return True  # too late: the verdict was already a denial

        rig = hitls(slow, timeout=0.2)
        try:
            cid, _ = rig.start()
            rig.api.run_until_terminal(cid, max_steps=60)
            assert entered.is_set()
            assert rig.executions == [], "a late approval is no approval"
            assert rig.last().detail["tools_used"] == []
        finally:
            release.set()


# ---------------------------------------------------------------------------------------
# row 4: no grant crosses the boundary
# ---------------------------------------------------------------------------------------


def _walk(value: Any):
    """Every key and every leaf of a nested structure (iterative)."""
    stack = [value]
    while stack:
        node = stack.pop()
        if isinstance(node, dict):
            for key, child in node.items():
                yield key
                stack.append(child)
        elif isinstance(node, (list, tuple)):
            stack.extend(node)
        else:
            yield node


class TestNoGrantCrossesTheBoundary:
    def test_the_parent_never_holds_a_grant_and_the_record_is_the_plain_final_one(
        self, tmp_path, hitls
    ) -> None:
        """Row 4. After an APPROVED run the parent's whole context (internal keys included), the
        final `call_result` and every line and blob of the parent's event log hold no
        `_approval_granted`, no `approval_granted`, no `approval_required` and not the grant value
        itself. Kills: a grant (or the child's context) copied into the parent's record."""
        with EventLog(tmp_path / "ev") as log:
            rig = hitls(lambda request: True, event_log=log)
            cid, frame = rig.start()
            rig.api.run_until_terminal(cid, max_steps=60)
            assert rig.executions, (
                "approved: the tool ran, so a grant was made in the worker"
            )
            raw = rig.api.fsm_manager.copy_raw_context_data(frame)
            public = rig.api.get_data(cid)
            record = rig.record(cid)
        # read the files only after the log is closed: on Windows the writer holds a byte lock
        # on `<id>.lock` (msvcrt.locking) and a read of that file is a PermissionError
        texts = [
            path.read_text(encoding="utf-8", errors="replace")
            for path in (tmp_path / "ev").rglob("*")
            if path.is_file()
        ]
        grant = approval_grant("noop", {"x": "1"})
        for held in (raw, public):
            leaves = list(_walk(held))
            assert "_approval_granted" not in leaves
            assert "approval_granted" not in leaves
            assert "approval_required" not in leaves
            assert grant not in leaves
        assert set(record) == _CALL_RESULT_KEYS
        joined = "\n".join(texts)
        assert texts, "the parent's log was written"
        for needle in ("_approval_granted", "approval_granted", "approval_required"):
            assert needle not in joined, needle

    def test_the_overlay_and_the_launcher_never_name_an_approval_grant(self) -> None:
        """No new grant path: the modules that apply a role contain no write of a grant. Kills a
        role overlay or a launcher that builds a grant or an auto-approving object."""
        engine = _ROOT / "src" / "fsm_llm" / "engine"
        for name in (
            engine / "executables" / "runs.py",
            engine / "kinds" / "targets.py",
            engine / "kinds" / "call.py",
            engine / "roles.py",
        ):
            source = name.read_text(encoding="utf-8")
            assert "_approval_granted" not in source, name
            assert "DRIVER_APPROVAL" not in source, name
            assert "approval_callback=" not in source, name  # no approver is built
            assert "approval_policy=" not in source, name
            assert "HumanInTheLoop(" not in source, name

    def test_a_forged_grant_in_the_parents_context_reaches_no_worker(
        self, hitls
    ) -> None:
        """The worker receives the declared inputs only: a grant planted in the parent's context
        (or a public `approval_granted`) is not an input, so the gated tool is still asked."""
        rig = hitls(lambda request: False)
        cid, frame = rig.start()
        rig.api.fsm_manager.update_conversation_context(
            frame,
            {
                "_approval_granted": approval_grant("noop", {"x": "1"}),
                "approval_granted": True,
            },
        )
        rig.api.run_until_terminal(cid, max_steps=60)
        assert rig.asks, "the worker's gate asked despite the forged grant"
        assert rig.executions == []


# ---------------------------------------------------------------------------------------
# row 5: pinned known limits
# ---------------------------------------------------------------------------------------


class TestKnownLimitCancelAfterApprovalStillRunsTheTool:
    def test_a_cancel_that_lands_while_the_human_decides_still_runs_the_approved_tool(
        self, hitls
    ) -> None:
        """KNOWN LIMIT (plan 32019baf step 17, docs/agents_in_fsm.md): the cancel token is read
        BEFORE the ask (`before_step`: cancel check, charge, then the approval driver), so a cancel
        requested while a human is deciding does not stop the call the human then approves: the
        tool runs once, and the run stops at its NEXT step. The row asserts the CURRENT behaviour;
        a change that re-reads the token after the ask turns it red and must update the limit
        text, not the row."""
        state: dict[str, Any] = {}

        def approve_after_cancel(request: Any) -> bool:
            # the host cancels the run (as `cancel_for` or the deadline would) and the human, who
            # never saw it, says yes
            hit = state["rig"]
            assert hit.targets.cancel(
                hit.targets.handles[0], conversation_id=state["frame"]
            )
            hit.order.append("cancel requested")
            return True

        rig = hitls(approve_after_cancel)
        state["rig"] = rig
        cid, frame = rig.start()
        state["frame"] = frame
        rig.api.run_until_terminal(cid, max_steps=60)
        assert rig.order[:3] == ["ask", "cancel requested", "tool"]
        assert len(rig.executions) == 1, "the approved tool ran once after the cancel"
        record = rig.record(cid)
        assert (record["status"], record["reason"]) == ("aborted", "cancelled")


class TestKnownLimitABlockedApprovalHoldsOneRunHostSlot:
    def test_a_callback_waiting_on_a_human_keeps_the_slot_until_its_thread_ends(
        self, hitls
    ) -> None:
        """KNOWN LIMIT (plan 32019baf step 17, E5a of AGENTS.md): a worker parked in the approval
        callback is a live run, so with `max_runs=1` the next call ends `failed/push_failed`
        (the host is full) until the first thread ends, and then the slot is free again. The row
        asserts the CURRENT behaviour; nothing here frees a slot early."""
        entered = threading.Event()
        release = threading.Event()

        def wait_for_the_human(request: Any) -> bool:
            entered.set()
            release.wait(_BOUND)
            return False

        rig = hitls(wait_for_the_human, max_runs=1)
        first, _ = rig.start()
        rig.api.advance(
            first
        )  # reserves, starts the worker; the worker parks in the ask
        assert entered.wait(_BOUND), "the worker reached the approval ask"
        second, _ = rig.start()
        rig.api.advance(second)
        blocked = rig.record(second)
        assert (blocked["status"], blocked["reason"]) == ("failed", "push_failed")
        release.set()
        assert rig.targets.wait(rig.targets.handles[0], _BOUND), "the first run ended"
        third, _ = rig.start()
        rig.api.advance(third)
        freed = rig.record(third)
        assert freed.get("reason") != "push_failed", (
            "the slot was freed with the thread"
        )
        assert freed["status"] in ("running", "ok", "aborted")


# ---------------------------------------------------------------------------------------
# row 6: an approval that is a policy
# ---------------------------------------------------------------------------------------


class TestAPolicyApprovalIsHostDecided:
    def test_a_policy_that_gates_the_tool_and_a_callback_that_denies_run_nothing(
        self, hitls
    ) -> None:
        """Row 6. The role's approval is a POLICY (mode `policy`): the host's predicate says what is
        asked and its callback decides. A gating policy with a denying callback runs the tool
        nowhere, flagged or not."""
        seen: list[str] = []

        def policy(call: Any, context: Any) -> bool:
            seen.append(call.tool_name)
            return True

        rig = hitls(lambda request: False, policy=policy)
        assert rig.catalog.facts()["approvals"]["gate"] == "policy"
        cid, _ = rig.start()
        rig.api.run_until_terminal(cid, max_steps=60)
        assert set(seen) == {"noop"}, "the policy decided what was asked"
        assert rig.asks and rig.executions == []

    def test_a_policy_with_no_callback_denies_what_it_gates(self, hitls) -> None:
        """A policy that gates the call and no callback to ask: `ApprovalDeniedError`, never a
        run. The role-level checks accept it (a policy is host-decided)."""
        rig = hitls(False, policy=lambda call, context: True)
        assert rig.catalog.facts()["approvals"]["gate"] == "policy"
        cid, _ = rig.start()
        rig.api.run_until_terminal(cid, max_steps=60)
        assert rig.executions == []

    def test_a_policy_that_does_not_gate_the_call_owns_the_decision_and_nothing_is_asked(
        self, hitls
    ) -> None:
        """With a policy set the tool's own `requires_approval` flag is ignored (D-004 of plan
        06a5ec0a): a policy answering False means the host decided no ask is needed, so the tool
        runs unasked. This is host-decided, which is why no static check calls a policy cover."""
        rig = hitls(lambda request: True, policy=lambda call, context: False)
        cid, _ = rig.start()
        rig.api.run_until_terminal(cid, max_steps=60)
        assert rig.asks == []
        assert rig.executions, "the policy let the call through"
