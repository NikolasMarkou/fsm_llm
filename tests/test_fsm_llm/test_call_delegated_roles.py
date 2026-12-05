"""A ``call`` state that wears a role runs its delegated pattern AS that role (plan 32019baf,
step 15, D-013; design record ``docs/agents_in_fsm.md``, Tier B).

The role of the state is re-read from the PARENT's own definition at every site that asks the
launcher (the Pass-1 decision, the poll, ``settle``) and handed to it as ``role=`` and ``roles=``
only when set. ``ExecutableTargets`` then judges the target against the host context overlaid by
the role and, on start, runs the pattern with the connection's interface (``llm_factory``), the
named subset of the catalog tools, the named catalog approval as ``hitl``, the narrowest of the
role's, the call's and the host's ``max_seconds``, and the role text as ``RunContext.instructions``,
under ``role_scope``. A launcher without the ``serves_roles`` marker, a frame or a non-pattern
target, and a launcher that cannot judge the role end the call ``failed/push_failed`` in the same
turn: a role is never dropped silently. Nothing here writes an approval grant: the pattern's own
agent gate is the only place one is made.

Rows 1 to 4 run the real ``react`` pattern through the host and ``settle``; the others run a
code-backed spy that records what the worker was given. Rules of the rows (LESSONS ace7a8c8, D-048):
no ``Thread.join``, events and bounded waits, no sleep as synchronization. Each guard row names its
planted mutant in the step log (progress.md).
"""

from __future__ import annotations

import hashlib
import json
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

import fsm_llm
import fsm_llm.agents  # noqa: F401  (registers the ``agents`` executable source)
from fsm_llm import API, RoleCatalog
from fsm_llm.agents.definitions import AgentConfig
from fsm_llm.aio import aoffload
from fsm_llm.core.codes import Reason, Status
from fsm_llm.core.definitions import FSMInstance, LLMUsage, MissingExecutorError, Role
from fsm_llm.core.definitions.executable import Contract
from fsm_llm.core.definitions.role import role_digest
from fsm_llm.core.names import NameRegistry
from fsm_llm.core.results import Identity, RunResult
from fsm_llm.engine.api import delegated
from fsm_llm.engine.context import RunContext
from fsm_llm.engine.executables import ExecutableRegistry
from fsm_llm.engine.executables.code_backed import CodeBackedExecutable
from fsm_llm.engine.executables.runs import ExecutableTargets
from fsm_llm.engine.kinds.targets import (
    ResolvedTarget,
    RoleBinding,
    RunPoll,
    role_kwargs,
    role_refusal,
    role_seconds,
    serves_roles,
)
from fsm_llm.llm.purpose import current_role
from fsm_llm.policy import HumanInTheLoop
from fsm_llm.runtime import EventLog, EventType
from fsm_llm.runtime.constants import ENVELOPE_KEYS, LEVEL_KEY
from fsm_llm.runtime.privacy import SHAPE_FIELDS
from fsm_llm.testing import ScriptedLLM
from fsm_llm.tools import ToolNotFoundError, ToolRegistry
from tests.conftest import current_timing_factor
from tests.test_fsm_llm.test_call_delegated import _child, _initial_call
from tests.test_fsm_llm.test_call_state import _call, _parent
from tests.test_fsm_llm_agents.test_executables import _FILL, _Filler

_ROOT = Path(__file__).resolve().parents[2]
_BOUND = 20 * current_timing_factor()
_TARGET = "probe.run"
_TASK = "Draft a short note."
_ENVELOPE = {*ENVELOPE_KEYS, LEVEL_KEY}


def test_the_module_under_test_is_this_checkout() -> None:
    assert Path(fsm_llm.__file__).resolve().is_relative_to(_ROOT / "src")


@pytest.fixture(autouse=True)
def _short_wait(monkeypatch):
    monkeypatch.setattr(delegated, "DELEGATED_WAIT_SECONDS", 0.05)


# ---------------------------------------------------------------------------------------
# what the worker received
# ---------------------------------------------------------------------------------------


class _Spy(CodeBackedExecutable):
    """A code-backed pattern: records what the worker was given, optionally parks, then returns."""

    #: a launcher serves a role only for an executable that says so (a missing marker is no)
    serves_roles = True

    def __init__(
        self, id: str = _TARGET, *, kind: str = "pattern", hold: bool = False
    ) -> None:
        super().__init__(
            id=id,
            kind=kind,
            impl="tests.roles.Spy",
            contract=Contract(inputs=["topic"], outputs=["findings"]),
            optional_callables=("tools", "hitl", "config"),
        )
        self.hold = hold
        self.runs: list[dict[str, Any]] = []
        self.entered = threading.Event()
        self.release = threading.Event()

    async def execute(self, inputs, objects, context, identity: Identity) -> RunResult:
        self.runs.append(
            {
                "inputs": dict(inputs),
                "objects": dict(objects),
                "context": context,
                "role": current_role(),
                "llm": context.resolve_llm(),
            }
        )
        self.entered.set()
        if self.hold:
            await aoffload(self.release.wait, _BOUND)
        return RunResult(
            status=Status.OK,
            outputs={"findings": ["f1"]},
            answer="the answer",
            identity=identity,
        )


def _noop(**_: Any) -> str:
    return "ok"


def _catalog_tools() -> ToolRegistry:
    registry = ToolRegistry()
    registry.register_function(_noop, name="search", description="finds")
    registry.register_function(_noop, name="mailer", description="sends")
    return registry


def _host_callables(**named: Any) -> NameRegistry[Any]:
    registry: NameRegistry[Any] = NameRegistry("callables")
    for name, value in named.items():
        registry.register(name, value)
    return registry


class _Recording(ExecutableTargets):
    """The real launcher, with every call to it recorded in order (the sites of row 11); its
    ``poll`` hides the identities the host started the run with, so the poll turn asks
    ``resolve_run`` again for them (the fallback of ``_poll``)."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.log: list[tuple[str, Any, Any]] = []

    def resolve_run(self, target_id, **kwargs):
        self.log.append(("resolve_run", kwargs.get("role"), kwargs.get("roles")))
        return super().resolve_run(target_id, **kwargs)

    def claim(self, handle, *, conversation_id):
        self.log.append(("claim", None, None))
        return super().claim(handle, conversation_id=conversation_id)

    def start(self, handle, target, inputs, **kwargs):
        self.log.append(("start", kwargs.get("role"), kwargs.get("roles")))
        return super().start(handle, target, inputs, **kwargs)

    def poll(self, handle, *, conversation_id):
        polled = super().poll(handle, conversation_id=conversation_id)
        if polled is None:
            return None
        return RunPoll(polled.finished, polled.result)

    def kinds(self) -> list[str]:
        return [kind for kind, _, _ in self.log]


class _Legacy:
    """A launcher written BEFORE roles: the six methods with the old signatures and no
    ``serves_roles`` marker. It would raise ``TypeError`` for a ``role=`` keyword."""

    def __init__(self, inner: ExecutableTargets) -> None:
        self.inner = inner
        self.started: list[str] = []

    def resolve_target(self, target_id, *, conversation_id=None):
        return self.inner.resolve_target(target_id, conversation_id=conversation_id)

    def resolve_run(
        self, target_id, *, input_keys=(), max_steps=None, conversation_id=None
    ):
        return self.inner.resolve_run(
            target_id,
            input_keys=input_keys,
            max_steps=max_steps,
            conversation_id=conversation_id,
        )

    def claim(self, handle, *, conversation_id):
        return self.inner.claim(handle, conversation_id=conversation_id)

    def start(
        self,
        handle,
        target,
        inputs,
        *,
        conversation_id,
        max_seconds=None,
        max_steps=None,
        announce=None,
    ):
        self.started.append(handle)
        return self.inner.start(
            handle,
            target,
            inputs,
            conversation_id=conversation_id,
            max_seconds=max_seconds,
            max_steps=max_steps,
            announce=announce,
        )

    def poll(self, handle, *, conversation_id):
        return self.inner.poll(handle, conversation_id=conversation_id)

    def cancel(self, handle, *, conversation_id=None):
        return self.inner.cancel(handle, conversation_id=conversation_id)

    def cancel_for(self, conversation_id):
        return self.inner.cancel_for(conversation_id)

    def wait(
        self, handle, timeout_seconds
    ):  # optional: paces a run loop, as the host's does
        return self.inner.wait(handle, timeout_seconds)

    def forget(self, handle, *, conversation_id):
        return self.inner.forget(handle, conversation_id=conversation_id)


class _Tolerant(_Legacy):
    """A launcher with no ``serves_roles`` marker whose methods swallow ANY keyword: it would
    accept a ``role=`` without a ``TypeError``, so only the marker check keeps the role from
    reaching it. It records every keyword it was handed."""

    def __init__(self, inner: ExecutableTargets) -> None:
        super().__init__(inner)
        self.kwargs: list[dict[str, Any]] = []

    def resolve_run(self, target_id, **kwargs):
        self.kwargs.append(dict(kwargs))
        keep = {k: v for k, v in kwargs.items() if k not in ("role", "roles")}
        return self.inner.resolve_run(target_id, **keep)

    def start(self, handle, target, inputs, **kwargs):
        self.kwargs.append(dict(kwargs))
        self.started.append(handle)
        keep = {k: v for k, v in kwargs.items() if k not in ("role", "roles")}
        return self.inner.start(handle, target, inputs, **keep)


# ---------------------------------------------------------------------------------------
# the rig
# ---------------------------------------------------------------------------------------


@dataclass
class Rig:
    api: API
    cid: str
    frame: str
    targets: Any
    spy: _Spy
    catalog: RoleCatalog | None
    writer: Any
    host_llm: Any
    host_tools: ToolRegistry
    seen: list[Any] = field(default_factory=list)

    def record(self) -> dict[str, Any]:
        return self.api.get_data(self.cid)["call_result"]

    def state(self) -> str:
        return self.api.fsm_manager.get_conversation_state(self.frame)

    def run(self, steps: int = 40) -> dict[str, Any]:
        self.api.run_until_terminal(self.cid, max_steps=steps)
        return self.record()


def _catalog(writer: Any = None, **approvals: HumanInTheLoop) -> RoleCatalog:
    return RoleCatalog(
        {"writer": writer or ScriptedLLM([], default_response="w")},
        tools=_catalog_tools(),
        approvals=approvals or {"gate": HumanInTheLoop()},
    )


_FULL_ROLE: dict[str, Any] = {
    "persona": "Careful editor",
    "instructions": "ROLE RULES",
    "model": "writer",
    "tools": ["search"],
    "approval": "gate",
    "max_seconds": 30,
}


def _rig(
    tmp_path: Path,
    role: dict[str, Any] | None = _FULL_ROLE,
    *,
    extra_roles: dict[str, Any] | None = None,
    call: dict[str, Any] | None = None,
    host: dict[str, Any] | None = None,
    catalog: RoleCatalog | None | bool = True,
    launcher: type = _Recording,
    legacy: bool = False,
    spy: _Spy | None = None,
    target: str = _TARGET,
    registry: ExecutableRegistry | None = None,
    start: bool = True,
    event_log: Any = None,
) -> Rig:
    spy = _Spy() if spy is None else spy
    if registry is None:
        registry = ExecutableRegistry()
        registry.register(spy)
    host_llm = ScriptedLLM(default_response="h")
    host_tools = ToolRegistry()
    host_tools.register_function(_noop, name="host_only", description="host tool")
    host = {} if host is None else host
    host_context = RunContext(
        llm_interface=host.get("llm_interface", host_llm),
        max_seconds=host.get("max_seconds"),
        callables=_host_callables(tools=host_tools, **host.get("extra", {})),
    )
    targets: Any = launcher(registry, host_context)
    if legacy:
        targets = _Legacy(targets)
    writer = ScriptedLLM([], default_response="w")
    cat = (
        _catalog(writer)
        if catalog is True
        else (catalog if isinstance(catalog, RoleCatalog) else None)
    )
    state_over: dict[str, Any] = {"response_instructions": ""}
    config = _call(
        target=target,
        inputs=["topic"],
        returns={"answer": "answer"},
        **(call or {}),
    )
    if role is not None:
        state_over["role"] = "r"
    definition = _parent(config, **state_over)
    if role is not None:
        definition["roles"] = {"r": dict(role), **(extra_roles or {})}
    api = API.from_definition(
        _initial_call(definition),
        llm_interface=ScriptedLLM(default_response="r"),
        targets=targets,
        **({} if cat is None else {"roles": cat}),
        **({} if event_log is None else {"event_log": event_log}),
    )
    cid, _ = api.start_conversation({"topic": "why"}) if start else ("", None)
    frame = api.conversation_stacks[cid][0].conversation_id if start else ""
    return Rig(api, cid, frame, targets, spy, cat, writer, host_llm, host_tools)


@pytest.fixture
def rigs(tmp_path):
    made: list[Rig] = []

    def build(*args: Any, **kwargs: Any) -> Rig:
        rig = _rig(tmp_path, *args, **kwargs)
        made.append(rig)
        return rig

    yield build
    for rig in made:
        rig.spy.release.set()
        rig.api.close()


# ---------------------------------------------------------------------------------------
# rows 1 to 4: the real react pattern as the role
# ---------------------------------------------------------------------------------------


class _Writer(_Filler):
    """The role's connection: a field filler that picks the gated tool on every think turn,
    records the system text of every request, and meters its calls."""

    def __init__(self) -> None:
        super().__init__({**_FILL, "should_terminate": False, "tool_input": {"x": "1"}})
        self.system: list[str] = []

    def extract_field(self, request):
        self.system.append(request.system_prompt)
        return super().extract_field(request)

    def extract_bulk_data(self, request):
        self.system.append(request.system_prompt)
        return super().extract_bulk_data(request)

    def generate_response(self, request):
        self.system.append(request.system_prompt)
        return super().generate_response(request)

    def usage(self) -> LLMUsage:
        return LLMUsage(calls=len(self.calls))


@dataclass
class ReactRig:
    api: API
    cid: str
    catalog: RoleCatalog
    writer: _Writer
    host_llm: _Filler
    executions: list[str]
    roles_seen: list[str | None]
    asks: list[str]


def _react(
    approve: bool, *, role: dict[str, Any] | None = None
) -> tuple[ReactRig, ExecutableTargets]:
    executions: list[str] = []
    roles_seen: list[str | None] = []
    asks: list[str] = []

    def noop(params: dict[str, Any]) -> str:
        executions.append("noop")
        roles_seen.append(current_role())
        return "noop-result"

    catalog_tools = ToolRegistry()
    catalog_tools.register_function(
        noop, name="noop", description="No-op tool", requires_approval=True
    )
    catalog_tools.register_function(_noop, name="other", description="not named")

    def ask(request: Any) -> bool:
        asks.append(request.tool_name)
        return approve

    gate = HumanInTheLoop(approval_callback=ask)
    writer = _Writer()
    catalog = RoleCatalog(
        {"writer": writer}, tools=catalog_tools, approvals={"gate": gate}
    )
    host_llm = _Filler(_FILL)
    registry = ExecutableRegistry()
    report = registry.load_sources()
    assert not report.failed, report.failed
    targets = ExecutableTargets(
        registry,
        RunContext(
            llm_interface=host_llm,
            callables=_host_callables(
                config=AgentConfig(
                    model="m", max_iterations=3, instructions="HOST RULES"
                )
            ),
        ),
    )
    definition = _parent(
        _call(target="react", inputs=["task"], returns={"answer": "answer"}),
        response_instructions="",
        role="r",
    )
    definition["roles"] = {
        "r": role
        or {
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
    )
    cid, _ = api.start_conversation({"task": _TASK})
    rig = ReactRig(api, cid, catalog, writer, host_llm, executions, roles_seen, asks)
    return rig, targets


class TestARealPatternRunsAsTheRole:
    def test_the_worker_asks_the_role_connection_and_never_the_host_interface(
        self,
    ) -> None:
        """Row 1. Kills: a start that keeps the host's ``llm_interface``."""
        rig, _ = _react(approve=False)
        try:
            rig.api.run_until_terminal(rig.cid, max_steps=60)
            assert rig.writer.calls, "the role connection served the worker"
            assert rig.host_llm.calls == [], "the host interface was never touched"
            assert rig.catalog.usage().calls == len(rig.writer.calls) > 0
        finally:
            rig.api.close()

    def test_a_denying_role_approval_keeps_the_flagged_tool_from_running(self) -> None:
        """Row 3. The host context binds no ``hitl``: the only approver is the role's. Kills: an
        overlay that drops the approval (the agent would refuse at construction, nothing asked)."""
        rig, _ = _react(approve=False)
        try:
            rig.api.run_until_terminal(rig.cid, max_steps=60)
            assert rig.asks, "the role's approval callback was asked"
            assert set(rig.asks) == {"noop"}
            assert rig.executions == []
        finally:
            rig.api.close()

    def test_an_approving_role_approval_runs_the_tool_under_the_role_label(
        self,
    ) -> None:
        """Rows 3 and 7. The grant comes from the role's own callback through the agent's gate;
        the tool runs on the worker's agent under ``role_scope('r')``."""
        rig, _ = _react(approve=True)
        try:
            rig.api.run_until_terminal(rig.cid, max_steps=60)
            assert rig.executions, "approved: the gated tool ran"
            assert set(rig.roles_seen) == {"r"}
            assert (
                current_role() is None
            )  # the label never leaks to the caller's thread
        finally:
            rig.api.close()

    def test_the_role_text_leads_the_host_instructions_in_the_first_request(
        self,
    ) -> None:
        """Row 4. Kills: the role text replacing the host's instructions, or following them."""
        rig, _ = _react(approve=False)
        try:
            rig.api.run_until_terminal(rig.cid, max_steps=60)
            # the prompt builder folds whitespace: the ORDER is what is pinned
            first = " ".join(rig.writer.system[0].split())
            block = "Agent instructions: Persona: Careful editor ROLE RULES HOST RULES"
            assert block in first
        finally:
            rig.api.close()

    def test_role_text_too_long_for_the_agent_config_fails_before_any_model_call(
        self,
    ) -> None:
        """The agent caps ``instructions`` at 2000 characters, host text included: a longer role
        ends ``failed/unexpected_error`` naming the exception type only, and nothing is asked."""
        rig, _ = _react(
            approve=False,
            role={
                "instructions": "x" * 2100,
                "model": "writer",
                "tools": ["noop"],
                "approval": "gate",
            },
        )
        try:
            record = (
                rig.api.run_until_terminal(rig.cid, max_steps=60)
                and (rig.api.get_data(rig.cid)["call_result"])
            )
            assert (record["status"], record["reason"]) == (
                "failed",
                "unexpected_error",
            )
            assert rig.writer.calls == [] and rig.host_llm.calls == []
        finally:
            rig.api.close()


# ---------------------------------------------------------------------------------------
# rows 5 to 8, 10: what the worker received (the spy)
# ---------------------------------------------------------------------------------------


class TestTheOverlay:
    def test_the_worker_gets_the_connection_the_subset_and_the_approval(
        self, rigs
    ) -> None:
        rig = rigs()
        record = rig.run()
        assert record["status"] == "ok"
        seen = rig.spy.runs[0]
        assert seen["llm"] is rig.writer, (
            "the worker's interface is the catalog connection"
        )
        tools = seen["objects"]["tools"]
        assert tools.tool_names == ["search"]
        assert tools is not rig.catalog.tools and tools is not rig.host_tools
        assert "host_only" not in tools and "mailer" not in tools
        assert seen["objects"]["hitl"] is rig.catalog.approvals["gate"]
        assert seen["context"].llm_interface is None  # a factory, never both

    def test_a_tool_outside_the_subset_is_not_found(self, rigs) -> None:
        """Row 2. Kills: a worker that runs the host's (or the catalog's) whole registry."""
        rig = rigs()
        rig.run()
        tools = rig.spy.runs[0]["objects"]["tools"]
        with pytest.raises(ToolNotFoundError):
            tools.get("mailer")
        with pytest.raises(ToolNotFoundError):
            tools.get("host_only")

    def test_the_shared_connection_is_counted_once_in_the_catalog(self, rigs) -> None:
        rig = rigs()
        rig.run()
        assert rig.spy.runs[0]["llm"] is rig.catalog.interface("writer")
        assert rig.catalog.built_interfaces() == (rig.writer,)

    def test_the_role_label_is_set_in_the_worker_and_not_outside(self, rigs) -> None:
        """Row 7."""
        rig = rigs()
        rig.run()
        assert rig.spy.runs[0]["role"] == "r"
        assert current_role() is None

    @pytest.mark.parametrize(
        ("role_seconds_", "call_seconds", "host_seconds", "expected"),
        [
            (30, 20, 10, 10),  # the host is the narrowest
            (5, 20, 10, 5),  # the role is
            (30, 4, 10, 4),  # the call is
            (100, None, 50, 50),  # the role never widens the host
            (100, None, None, 100),  # a role under the 600 second default
            (None, 20, 10, 10),  # no role budget: as before
        ],
    )
    def test_max_seconds_is_the_narrowest_of_role_call_and_host(
        self, rigs, role_seconds_, call_seconds, host_seconds, expected
    ) -> None:
        """Row 5. Kills: a start that takes the role's value even when it is larger."""
        role = {k: v for k, v in _FULL_ROLE.items() if k != "max_seconds"}
        if role_seconds_ is not None:
            role["max_seconds"] = role_seconds_
        rig = rigs(
            role,
            call={} if call_seconds is None else {"max_seconds": call_seconds},
            host={"max_seconds": host_seconds},
        )
        rig.run()
        assert rig.spy.runs[0]["context"].max_seconds == expected

    def test_the_deadline_of_the_request_is_narrowed_by_the_role_too(
        self, rigs
    ) -> None:
        spy = _Spy(hold=True)
        rig = rigs({**_FULL_ROLE, "max_seconds": 7}, call={"max_seconds": 20}, spy=spy)
        rig.api.advance(rig.cid)
        assert spy.entered.wait(_BOUND)
        assert rig.record()["request"]["max_seconds"] == 7

    @pytest.mark.parametrize(
        ("role_seconds_", "call_seconds", "expected"),
        [
            (1800, None, 600.0),  # the default first, then the role: it only narrows
            (5000, None, 600.0),  # above the cap too
            (1800, 100, 100.0),
            (30, None, 30.0),
            (5000, 3000, 3000.0),
            (None, None, 600.0),  # no role limit: the default
        ],
    )
    def test_the_deadline_and_the_run_budget_compose_in_one_order(
        self, rigs, role_seconds_, call_seconds, expected
    ) -> None:
        """B-01: the deadline Pass 1 writes and the budget ``settle`` starts the run with are
        the default (then the cap) first and the narrower of that and the role's second, so a
        role never widens a call that declared nothing. Kills: Pass 1 applying the role BEFORE
        the default (a role of 1800 gave a 1800 second deadline over a 600 second run)."""
        role = {k: v for k, v in _FULL_ROLE.items() if k != "max_seconds"}
        if role_seconds_ is not None:
            role["max_seconds"] = role_seconds_
        spy = _Spy(hold=True)
        rig = rigs(
            role,
            call={} if call_seconds is None else {"max_seconds": call_seconds},
            spy=spy,
        )
        started = time.time()
        rig.api.advance(rig.cid)
        assert spy.entered.wait(_BOUND)
        record = rig.record()
        assert abs((record["deadline"] - started) - expected) < _BOUND
        assert spy.runs[0]["context"].max_seconds == expected
        if role_seconds_ is not None and call_seconds is None:
            assert record["request"]["max_seconds"] == expected

    def test_a_role_with_no_tools_field_keeps_the_host_binding(self, rigs) -> None:
        """Row 6. Kills: an overlay that rebinds tools for a role that names none."""
        role = {k: v for k, v in _FULL_ROLE.items() if k not in ("tools", "approval")}
        rig = rigs(role)
        rig.run()
        assert rig.spy.runs[0]["objects"]["tools"] is rig.host_tools

    def test_an_empty_tool_list_gives_the_run_no_tool(self, rigs) -> None:
        """Row 6."""
        rig = rigs({**_FULL_ROLE, "tools": []})
        rig.run()
        assert rig.spy.runs[0]["objects"]["tools"].list_tools() == []

    def test_a_role_with_no_approval_keeps_the_host_hitl(self, rigs) -> None:
        role = {k: v for k, v in _FULL_ROLE.items() if k != "approval"}
        hitl = HumanInTheLoop()
        rig = rigs(
            role,
            host={"extra": {"hitl": hitl}},
        )
        rig.run()
        assert rig.spy.runs[0]["objects"]["hitl"] is hitl

    def test_the_host_context_is_never_changed(self, rigs) -> None:
        rig = rigs()
        context = rig.targets.context
        before = (context.llm_interface, context.callables, context.max_seconds)
        rig.run()
        assert (context.llm_interface, context.callables, context.max_seconds) == before
        assert context.instructions is None

    def test_a_persona_only_role_runs_on_the_host_bindings_with_the_text_prefix(
        self, rigs
    ) -> None:
        """Row 10. No catalog at all: the host interface, tools and hitl stay, the text leads."""
        hitl = HumanInTheLoop()
        rig = rigs(
            {"persona": "Careful editor", "instructions": "ROLE RULES"},
            catalog=False,
            host={"extra": {"hitl": hitl}},
        )
        record = rig.run()
        assert record["status"] == "ok"
        seen = rig.spy.runs[0]
        assert seen["llm"] is rig.host_llm
        assert seen["objects"]["tools"] is rig.host_tools
        assert seen["objects"]["hitl"] is hitl
        assert seen["context"].instructions == "Persona: Careful editor\nROLE RULES"
        assert seen["role"] == "r"

    def test_the_instructions_have_no_persona_line_without_a_persona(
        self, rigs
    ) -> None:
        rig = rigs({"instructions": "ROLE RULES"}, catalog=False)
        rig.run()
        assert rig.spy.runs[0]["context"].instructions == "ROLE RULES"


# ---------------------------------------------------------------------------------------
# row 8: a forged record names nothing
# ---------------------------------------------------------------------------------------


class TestAForgedRecordSelectsNothing:
    def test_the_role_is_the_parents_whatever_the_record_names(self, rigs) -> None:
        """Row 8. The record is public data. A reservation of the right handle is made, then a
        record naming ANOTHER role (and a model, a tool and a limit of its own) is written: the
        run is the parent's role ``r``. Kills: a role read from the record instead of the
        parent's own definition."""
        other = {"model": "writer", "tools": ["mailer"], "max_seconds": 1}
        rig = rigs(extra_roles={"other": other}, start=False)
        cid, _ = rig.api.start_conversation({"topic": "why"})
        frame = rig.api.conversation_stacks[cid][0].conversation_id
        handle = "run-" + "0" * 32
        assert rig.targets.claim(handle, conversation_id=frame)
        forged = {
            "status": "running",
            "state": "work",
            "target": _TARGET,
            "template_identity": "forged",
            "instance_identity": None,
            "mode": "delegated",
            "handle": handle,
            "role": "other",
            "model": "evil",
            "tools": ["mailer"],
            "deadline": 4_102_444_800.0,
            "request": {
                "target": _TARGET,
                "inputs": {"topic": "why"},
                "max_steps": None,
                "max_seconds": 1,
                "role": "other",
            },
        }
        rig.api.fsm_manager.update_conversation_context(frame, {"call_result": forged})
        rig.api.run_until_terminal(cid, max_steps=40)
        seen = rig.spy.runs[0]
        assert seen["role"] == "r"
        assert seen["objects"]["tools"].tool_names == ["search"]
        assert seen["context"].max_seconds == 30

    def test_a_forged_frame_request_on_a_role_state_is_never_pushed(self, rigs) -> None:
        """A ``mode: frame`` request on a state that wears a role would push a frame with the role
        dropped: ``settle`` ends it ``failed/push_failed`` and pushes nothing."""
        rig = rigs(start=False)
        cid, _ = rig.api.start_conversation({"topic": "why"})
        frame = rig.api.conversation_stacks[cid][0].conversation_id
        forged = {
            "status": "running",
            "state": "work",
            "target": _TARGET,
            "template_identity": "forged",
            "instance_identity": "forged",
            "mode": "frame",
            "request": {"target": _TARGET, "inputs": {"topic": "why"}},
        }
        rig.api.fsm_manager.update_conversation_context(frame, {"call_result": forged})
        rig.api.advance(cid)
        record = rig.api.get_data(cid)["call_result"]
        assert (record["status"], record["reason"]) == ("failed", "push_failed")
        assert len(rig.api.conversation_stacks[cid]) == 1
        assert rig.spy.runs == []


# ---------------------------------------------------------------------------------------
# row 9: a launcher that cannot serve a role
# ---------------------------------------------------------------------------------------


class TestALauncherThatCannotServeARole:
    def test_a_launcher_without_the_marker_ends_the_call_push_failed(
        self, rigs
    ) -> None:
        """Row 9. The same turn takes ``on_failure``; the worker never starts and the launcher is
        never called with a keyword it does not know. Kills: a role call that runs on a legacy
        launcher with the role silently dropped."""
        rig = rigs(legacy=True)
        assert not serves_roles(rig.targets)
        rig.api.advance(rig.cid)
        record = rig.record()
        assert (record["status"], record["reason"]) == ("failed", "push_failed")
        assert record["target"] == _TARGET
        assert rig.state() == "apology", "the failure edge was taken in the same turn"
        assert rig.spy.runs == [] and rig.targets.started == []

    def test_pass_1_never_hands_the_role_to_a_launcher_without_the_marker(
        self, rigs
    ) -> None:
        """Even a launcher that would swallow a ``role=`` keyword is never given one: the marker
        is checked before ``resolve_run``. Kills: a Pass 1 that skips the marker check."""
        rig = rigs(
            launcher=lambda registry, context: _Tolerant(
                ExecutableTargets(registry, context)
            )
        )
        rig.api.advance(rig.cid)
        record = rig.record()
        assert (record["status"], record["reason"]) == ("failed", "push_failed")
        assert all("role" not in kw and "roles" not in kw for kw in rig.targets.kwargs)
        assert rig.targets.started == [] and rig.spy.runs == []

    def test_settle_never_starts_a_role_call_on_a_launcher_without_the_marker(
        self, rigs
    ) -> None:
        """A reserved handle and a ``running`` record reach ``settle`` on such a launcher (what a
        restored or forged record looks like): ``settle`` ends the call ``push_failed`` and never
        calls ``start``. Kills: a settle that skips the marker check."""
        rig = rigs(
            launcher=lambda registry, context: _Tolerant(
                ExecutableTargets(registry, context)
            ),
            start=False,
        )
        cid, _ = rig.api.start_conversation({"topic": "why"})
        frame = rig.api.conversation_stacks[cid][0].conversation_id
        handle = "run-" + "1" * 32
        assert rig.targets.claim(handle, conversation_id=frame)
        record = {
            "status": "running",
            "state": "work",
            "target": _TARGET,
            "template_identity": "t",
            "instance_identity": None,
            "mode": "delegated",
            "handle": handle,
            "deadline": 4_102_444_800.0,
            "request": {"target": _TARGET, "inputs": {"topic": "why"}},
        }
        rig.api.fsm_manager.update_conversation_context(frame, {"call_result": record})
        rig.api.advance(cid)
        final = rig.api.get_data(cid)["call_result"]
        assert (final["status"], final["reason"]) == ("failed", "push_failed")
        assert rig.targets.started == [] and rig.spy.runs == []
        assert all("role" not in kw for kw in rig.targets.kwargs)

    def test_the_marker_is_read_off_the_class(self) -> None:
        assert serves_roles(ExecutableTargets(ExecutableRegistry()))
        assert not serves_roles(object())
        assert not serves_roles(_Legacy(ExecutableTargets(ExecutableRegistry())))

        class Marked(_Legacy):
            serves_roles = True

        assert serves_roles(Marked(ExecutableTargets(ExecutableRegistry())))

        class Unmarked(ExecutableTargets):
            serves_roles = False

        assert not serves_roles(Unmarked(ExecutableRegistry()))

    def test_a_launcher_that_cannot_judge_the_role_ends_push_failed(self, rigs) -> None:
        class Raising(_Recording):
            def resolve_run(self, target_id, **kwargs):
                if kwargs.get("role") is not None:
                    raise MissingExecutorError("no such connection")
                return super().resolve_run(target_id, **kwargs)

        rig = rigs(launcher=Raising, start=False)
        # construction judged the static target with no role: it resolved; now start
        cid, _ = rig.api.start_conversation({"topic": "why"})
        rig.api.advance(cid)
        record = rig.api.get_data(cid)["call_result"]
        assert (record["status"], record["reason"]) == ("failed", "push_failed")
        assert rig.spy.runs == []

    def test_a_launcher_that_fails_at_settle_ends_push_failed_and_starts_nothing(
        self, rigs
    ) -> None:
        class RaisingAtSettle(_Recording):
            calls = 0

            def resolve_run(self, target_id, **kwargs):
                if kwargs.get("role") is not None:
                    type(self).calls += 1
                    if type(self).calls > 1:  # Pass 1 judged it; settle cannot
                        raise MissingExecutorError("the catalog changed")
                return super().resolve_run(target_id, **kwargs)

        rig = rigs(launcher=RaisingAtSettle, start=False)
        cid, _ = rig.api.start_conversation({"topic": "why"})
        rig.api.advance(cid)
        record = rig.api.get_data(cid)["call_result"]
        assert (record["status"], record["reason"]) == ("failed", "push_failed")
        assert rig.spy.runs == []

    def test_a_workflow_target_under_a_role_ends_push_failed_at_run_time(
        self, rigs, tmp_path
    ) -> None:
        """A static workflow target is refused at construction; one that appears later (a
        registry that changed) is refused when it runs: Tier B serves patterns only."""
        registry = ExecutableRegistry()
        rig = rigs(registry=registry)  # the id resolves to nothing at construction
        registry.register(_Spy(kind="workflow"))
        rig.api.advance(rig.cid)
        record = rig.record()
        assert (record["status"], record["reason"]) == ("failed", "push_failed")
        assert rig.spy.runs == []

    def test_a_swarm_is_not_served_by_a_role(self) -> None:
        """A swarm owns its members' models and tools: a role there would do nothing, so the
        launcher answers ``None`` for it (``unknown_target``), never a silent claim."""
        registry = ExecutableRegistry()
        report = registry.load_sources()
        assert not report.failed
        swarm = registry.get("swarm")
        assert swarm.serves_roles is False
        assert registry.get("react").serves_roles is True
        targets = ExecutableTargets(
            registry,
            RunContext(
                callables=_host_callables(agents={}, entry_agent="a"),
            ),
        )
        binding = RoleBinding("r", fsm_llm.core.definitions.Role(persona="p"))
        assert targets.resolve_run("swarm") is not None  # no role: as before
        assert targets.resolve_run("swarm", role=binding, roles=None) is None

    def test_a_pattern_with_no_marker_is_not_served_by_a_role(self) -> None:
        """A-01: the launcher's read of ``serves_roles`` fails CLOSED. A host-registered pattern
        that never heard of roles ignores the overlay, so serving it would be a claim.
        Kills: the default flipped back to True."""

        class Bare(CodeBackedExecutable):  # no `serves_roles` at all
            async def execute(self, inputs, objects, context, identity):
                raise AssertionError("never run by a resolution")

        bare = Bare(
            id=_TARGET,
            kind="pattern",
            impl="tests.roles.Bare",
            contract=Contract(inputs=["topic"], outputs=["findings"]),
        )
        assert not hasattr(bare, "serves_roles")
        binding = RoleBinding("r", Role(persona="p"))
        for executable, served in ((bare, False), (_Spy(), True)):
            registry = ExecutableRegistry()
            registry.register(executable)
            targets = ExecutableTargets(registry, RunContext())
            assert targets.resolve_run(_TARGET) is not None  # no role: as before
            found = targets.resolve_run(_TARGET, role=binding, roles=None)
            assert (found is not None) is served, type(executable).__name__

    def test_the_orchestrator_with_a_host_worker_factory_is_not_served_a_narrowing_role(
        self,
    ) -> None:
        """A-01: the host's ``worker_factory`` builds workers over the tools and the model the
        host closed over, which a role's overlay cannot rebind: a role that narrows tools or
        model there would narrow nothing. Same refusal as the swarm (``None``).
        Kills: a launcher that serves it (the worker would see the host's full registry)."""
        registry = ExecutableRegistry()
        assert not registry.load_sources().failed
        orchestrator = registry.get("orchestrator")
        assert orchestrator.role_blocked_by == ("worker_factory",)
        assert registry.get("react").role_blocked_by == ()
        host_tools = ToolRegistry()
        host_tools.register_function(_noop, name="search", description="finds")
        catalog = RoleCatalog(
            {"writer": ScriptedLLM([])}, tools=_catalog_tools(), approvals={}
        )

        def served(role: Role, **host: Any) -> bool:
            targets = ExecutableTargets(
                registry,
                RunContext(callables=_host_callables(tools=host_tools, **host)),
            )
            return (
                targets.resolve_run(
                    "orchestrator", role=RoleBinding("r", role), roles=catalog
                )
                is not None
            )

        def factory(subtask: str) -> Any:
            raise AssertionError("never run by a resolution")

        assert served(Role(tools=["search"]), worker_factory=factory) is False
        assert served(Role(model="writer"), worker_factory=factory) is False
        assert served(Role(tools=[]), worker_factory=factory) is False
        # nothing narrowed, or no host worker: the role reaches the orchestrator's own agent
        assert served(Role(persona="p", instructions="i"), worker_factory=factory)
        assert served(
            Role(tools=["search"])
        )  # no worker_factory: the model does the work
        assert served(Role(model="writer"))

    def test_a_role_that_names_only_an_approval_is_refused_by_the_launcher(
        self,
    ) -> None:
        """A-02, run layer: the approval would replace the host's gate on the host's whole tool
        set. Kills: ``_role_overlay`` binding ``hitl`` with no tool subset."""
        strict = HumanInTheLoop(approval_callback=lambda call, context: False)
        lenient = HumanInTheLoop(approval_policy=lambda call, context: False)
        registry = ExecutableRegistry()
        assert not registry.load_sources().failed
        targets = ExecutableTargets(
            registry,
            RunContext(callables=_host_callables(tools=_catalog_tools(), hitl=strict)),
        )
        catalog = RoleCatalog({}, approvals={"lenient": lenient})
        with pytest.raises(MissingExecutorError) as raised:
            targets.resolve_run(
                "react",
                role=RoleBinding("r", Role(approval="lenient")),
                roles=catalog,
            )
        assert raised.value.details["missing"] == "tools_for_approval"
        assert raised.value.details["role"] == "r"
        # with a tool list the approval gates exactly those tools
        found = targets.resolve_run(
            "react",
            role=RoleBinding("r", Role(approval="lenient", tools=["search"])),
            roles=RoleCatalog(
                {}, tools=_catalog_tools(), approvals={"lenient": lenient}
            ),
        )
        assert found is not None


# ---------------------------------------------------------------------------------------
# B-02: the reply a call state speaks itself is not the role's
# ---------------------------------------------------------------------------------------


class TestASpeakingCallStateKeepsItsOwnReply:
    def test_the_reply_goes_to_the_conversations_interface_with_no_role_text(
        self, tmp_path
    ) -> None:
        """A call state's role (persona, instructions, model) belongs to the delegated run only:
        the Pass 2 reply of a call state that has ``response_instructions`` is served by the
        conversation's own interface and its prompt holds no role section. Kills: ``role_for``
        returning the role for a ``call`` state (the reply went to the role connection with the
        run's instructions spoken to the user)."""
        spy = _Spy(hold=True)
        registry = ExecutableRegistry()
        registry.register(spy)
        targets = ExecutableTargets(
            registry, RunContext(llm_interface=ScriptedLLM(default_response="h"))
        )
        writer = ScriptedLLM([], default_response="w")
        catalog = RoleCatalog({"writer": writer})
        definition = _parent(
            _call(target=_TARGET, inputs=["topic"], returns={"answer": "answer"}),
            response_instructions="Tell the user the research is running",
            role="r",
        )
        definition["roles"] = {
            "r": {
                "persona": "Careful editor",
                "instructions": "ROLE RULES",
                "model": "writer",
            }
        }
        own = ScriptedLLM(default_response="own reply")
        api = API.from_definition(
            _initial_call(definition), llm_interface=own, targets=targets, roles=catalog
        )
        try:
            cid, _ = api.start_conversation({"topic": "why"})
            reply = api.converse("go", cid)
            assert api.get_current_state(cid) == "work"
            assert reply == "own reply"
            assert writer.call_history == []  # the role connection served nothing here
            prompts = [
                request.system_prompt
                for method, request in own.call_history
                if method == "generate_response"
            ]
            assert prompts, "the reply was made on the conversation's own interface"
            assert not any(
                "ROLE RULES" in p or "Careful editor" in p or "<role" in p
                for p in prompts
            )
            pipeline = api.fsm_manager._pipeline
            instance = FSMInstance(fsm_id=api.fsm_id, current_state="work")
            state = pipeline.fsm_resolver(api.fsm_id).states["work"]
            assert state.role == "r"  # it does wear the role: the kind decides
            assert pipeline.role_for(instance, state) is None
            assert pipeline.llm_for(instance, state) is own
        finally:
            spy.release.set()
            api.close()


# ---------------------------------------------------------------------------------------
# row 11: the three sites
# ---------------------------------------------------------------------------------------


class TestEverySiteThatAsksTheLauncherCarriesTheRole:
    def test_pass_1_the_settle_start_and_the_poll_each_pass_the_role(
        self, rigs
    ) -> None:
        """Row 11. The order of the calls to the launcher: the Pass-1 decision (resolve, claim),
        the settle start (resolve, start) and the poll that finishes the run (resolve again, for
        the identities). Every resolve and the start carry the parent's role and the catalog.
        Kills: a role omitted at ONE site (the settle site is the planted mutant)."""
        rig = rigs()
        rig.run()
        log = rig.targets.log
        # the first resolve is `API` construction judging the static target (no role there)
        assert (log[0][0], log[0][1], log[0][2]) == ("resolve_run", None, None)
        kinds = [kind for kind, _, _ in log[1:]]
        assert kinds[:4] == ["resolve_run", "claim", "resolve_run", "start"]
        assert kinds[-1] == "resolve_run", "the poll site asked again"
        for kind, binding, roles in log[1:]:
            if kind == "claim":
                continue
            assert isinstance(binding, RoleBinding), kind
            assert binding.name == "r" and binding.role.model == "writer", kind
            assert roles is rig.catalog, kind
        assert rig.record()["template_identity"], (
            "the poll's answer fed the final record"
        )

    def test_a_call_with_no_role_reaches_the_launcher_with_the_old_arguments(
        self, rigs
    ) -> None:
        """Row 12. No ``role`` or ``roles`` keyword anywhere, and a pre-roles launcher serves the
        call as it always did."""
        rig = rigs(None)
        record = rig.run()
        assert record["status"] == "ok"
        assert rig.targets.kinds()[-1] == "resolve_run"  # the poll site asked again
        assert all(b is None and r is None for _, b, r in rig.targets.log)
        assert rig.spy.runs[0]["context"].instructions is None
        assert rig.spy.runs[0]["role"] is None
        legacy = rigs(None, legacy=True)
        assert legacy.run()["status"] == "ok"
        assert legacy.targets.started and legacy.spy.runs[0]["role"] is None

    def test_the_helpers_of_a_call_with_no_role_add_nothing(self) -> None:
        assert role_kwargs(None, object()) == {}
        assert role_seconds(None, None) is None
        assert role_seconds(5.0, None) == 5.0


# ---------------------------------------------------------------------------------------
# unit rows on the launcher
# ---------------------------------------------------------------------------------------


class TestTheLauncherDirectly:
    def _targets(self, **callables: Any) -> tuple[ExecutableTargets, _Spy]:
        spy = _Spy()
        registry = ExecutableRegistry()
        registry.register(spy)
        return (
            ExecutableTargets(
                registry,
                RunContext(
                    callables=_host_callables(**callables) if callables else None
                ),
            ),
            spy,
        )

    def test_a_role_that_needs_a_catalog_raises_missing_executor_without_one(
        self,
    ) -> None:
        targets, _ = self._targets()
        for role in (
            fsm_llm.core.definitions.Role(model="writer"),
            fsm_llm.core.definitions.Role(tools=["search"]),
            fsm_llm.core.definitions.Role(approval="gate"),
        ):
            with pytest.raises(MissingExecutorError) as caught:
                targets.resolve_run(_TARGET, role=RoleBinding("r", role), roles=None)
            assert caught.value.details["role"] == "r"

    def test_a_name_the_catalog_lacks_raises_missing_executor(self) -> None:
        targets, _ = self._targets()
        catalog = RoleCatalog({"writer": ScriptedLLM([])}, tools=_catalog_tools())
        for role, missing in (
            (fsm_llm.core.definitions.Role(model="nope"), "connection"),
            (fsm_llm.core.definitions.Role(tools=["nope"]), None),
            (fsm_llm.core.definitions.Role(approval="gate"), "approval"),
        ):
            with pytest.raises((MissingExecutorError, ToolNotFoundError)) as caught:
                targets.resolve_run(_TARGET, role=RoleBinding("r", role), roles=catalog)
            if missing:
                assert caught.value.details["missing"] == missing

    def test_a_pattern_that_needs_tools_resolves_when_the_role_supplies_them(
        self,
    ) -> None:
        """The target is judged against the OVERLAID context: a host that binds no ``tools`` still
        serves a ``react`` call whose role names some."""
        registry = ExecutableRegistry()
        assert not registry.load_sources().failed
        targets = ExecutableTargets(registry, RunContext())
        assert targets.resolve_run("react") is None  # the host binds no tools
        catalog = RoleCatalog({"writer": ScriptedLLM([])}, tools=_catalog_tools())
        role = RoleBinding("r", fsm_llm.core.definitions.Role(tools=["search"]))
        found = targets.resolve_run("react", role=role, roles=catalog)
        assert found is not None and found.kind == "pattern"

    def test_a_name_lost_after_resolution_ends_the_run_unexpected_error_in_the_worker(
        self,
    ) -> None:
        """``start`` never raises in ``settle``: the overlay is built in the worker, so a catalog
        that lost the connection since ``resolve_run`` judged it fails the RUN, type only."""
        targets, spy = self._targets()
        found = targets.resolve_run(_TARGET)
        assert found is not None
        catalog = RoleCatalog({"writer": ScriptedLLM([])})
        binding = RoleBinding("r", fsm_llm.core.definitions.Role(model="gone"))
        assert targets.claim("run-lost-name", conversation_id="c1")
        assert targets.start(
            "run-lost-name",
            found,
            {"topic": "why"},
            conversation_id="c1",
            max_seconds=5.0,
            role=binding,
            roles=catalog,
        )
        assert targets.wait("run-lost-name", _BOUND)
        polled = targets.poll("run-lost-name", conversation_id="c1")
        assert polled is not None and polled.finished and polled.result is not None
        assert polled.result.reason is not None
        assert polled.result.reason.value == "unexpected_error"
        assert polled.result.detail == {"error": "MissingExecutorError"}
        assert spy.runs == []

    def test_a_host_object_registered_twice_does_not_collide_in_the_overlay(
        self,
    ) -> None:
        """The approval object the role names may also sit in the host callables under another
        name: the overlay drops the duplicate instead of raising a name collision."""
        gate = HumanInTheLoop()
        targets, _spy = self._targets(approver=gate)
        catalog = RoleCatalog({}, approvals={"gate": gate})
        role = RoleBinding(
            "r", fsm_llm.core.definitions.Role(approval="gate", tools=[])
        )
        assert targets.resolve_run(_TARGET, role=role, roles=catalog) is not None


# ---------------------------------------------------------------------------------------
# step 16: refusals at run time, evidence, forged records
# ---------------------------------------------------------------------------------------


def _flag_search(catalog: RoleCatalog) -> None:
    """The host registers a flagged tool AFTER the API was built (a registry that changed)."""
    assert catalog.tools is not None
    catalog.tools.register_function(
        _noop, name="search", description="finds", requires_approval=True, replace=True
    )


def _role_without(field: str) -> dict[str, Any]:
    return {k: v for k, v in _FULL_ROLE.items() if k != field}


def _asked_with_role(rig: Rig) -> list[str]:
    """The launcher calls that carried a role (construction judges the static target with none)."""
    return [kind for kind, binding, _ in rig.targets.log if binding is not None]


class TestAFlaggedToolWithNoApprovalIsRefusedAtRunTime:
    def test_pass_1_ends_the_call_approval_required_before_the_launcher_is_asked(
        self, rigs
    ) -> None:
        """The catalog showed no flagged tool at construction; one registered since is read NOW.
        The same turn takes ``on_failure``, nothing is reserved and the worker never starts.
        Kills: a run-time check dropped from Pass 1 (the run would start the tool unasked), and a
        ``role_refusal`` that answers ``None``."""
        rig = rigs(start=False)  # role r: tools [search], approval gate (mode none)
        _flag_search(rig.catalog)
        cid, _ = rig.api.start_conversation({"topic": "why"})
        rig.api.advance(cid)
        record = rig.api.get_data(cid)["call_result"]
        assert (record["status"], record["reason"]) == ("failed", "approval_required")
        assert record["target"] == _TARGET
        assert (
            rig.api.fsm_manager.get_conversation_state(
                rig.api.conversation_stacks[cid][0].conversation_id
            )
            == "apology"
        ), "the failure edge was taken in the same turn"
        assert _asked_with_role(rig) == [], "refused before resolve_run"
        assert "claim" not in rig.targets.kinds()
        assert rig.spy.runs == []

    def test_a_role_with_no_approval_at_all_is_refused_the_same_way(self, rigs) -> None:
        rig = rigs(_role_without("approval"), start=False)
        _flag_search(rig.catalog)
        cid, _ = rig.api.start_conversation({"topic": "why"})
        rig.api.advance(cid)
        record = rig.api.get_data(cid)["call_result"]
        assert (record["status"], record["reason"]) == ("failed", "approval_required")
        assert _asked_with_role(rig) == [] and rig.spy.runs == []

    def test_settle_refuses_a_registry_that_changed_after_pass_1(self, rigs) -> None:
        """Pass 1 reserved the handle against an unflagged registry; the tool is flagged before
        ``settle`` starts the run. ``settle`` ends the call ``approval_required`` and starts
        nothing. Kills: a run-time check dropped from ``settle`` (Pass 1 alone would pass)."""
        catalog = _catalog(ScriptedLLM([], default_response="w"))

        class FlagAtClaim(_Recording):
            def claim(self, handle, *, conversation_id):
                _flag_search(catalog)  # between Pass 1 and settle
                return super().claim(handle, conversation_id=conversation_id)

        rig = rigs(catalog=catalog, launcher=FlagAtClaim, start=False)
        cid, _ = rig.api.start_conversation({"topic": "why"})
        rig.api.advance(cid)
        record = rig.api.get_data(cid)["call_result"]
        assert (record["status"], record["reason"]) == ("failed", "approval_required")
        assert "start" not in rig.targets.kinds()
        assert rig.spy.runs == []

    def test_an_approval_that_asks_for_flagged_tools_lets_the_run_start(
        self, rigs
    ) -> None:
        """Control: only a flagged tool with NO cover is refused. Kills: a check that refuses
        every flagged tool."""
        catalog = _catalog(
            ScriptedLLM([], default_response="w"),
            gate=HumanInTheLoop(approval_callback=lambda request: True),
        )
        rig = rigs(catalog=catalog, start=False)
        _flag_search(catalog)
        cid, _ = rig.api.start_conversation({"topic": "why"})
        record = (
            rig.api.run_until_terminal(cid, max_steps=40)
            and rig.api.get_data(cid)["call_result"]
        )
        assert record["status"] == "ok"
        assert len(rig.spy.runs) == 1

    def test_a_policy_approval_is_host_decided_and_the_run_starts(self, rigs) -> None:
        """A policy owns the decision (D-010): the check never claims it proves cover, and it does
        not refuse what the host's predicate may gate."""
        catalog = _catalog(
            ScriptedLLM([], default_response="w"),
            gate=HumanInTheLoop(approval_policy=lambda call, ctx: True),
        )
        rig = rigs(catalog=catalog, start=False)
        _flag_search(catalog)
        cid, _ = rig.api.start_conversation({"topic": "why"})
        rig.api.run_until_terminal(cid, max_steps=40)
        assert rig.api.get_data(cid)["call_result"]["status"] == "ok"

    def test_a_call_with_no_role_is_never_judged(self, rigs) -> None:
        rig = rigs(None)
        assert rig.run()["status"] == "ok"


class TestRoleRefusalUnit:
    def _binding(self, **fields: Any) -> RoleBinding:
        return RoleBinding("r", Role(**fields))

    def test_no_binding_and_no_catalog_judge_nothing(self) -> None:
        assert role_refusal(None, _catalog()) is None
        assert role_refusal(self._binding(tools=["search"]), None) is None

    def test_a_flagged_tool_with_no_cover_is_approval_required(self) -> None:
        catalog = _catalog()
        _flag_search(catalog)
        for fields in (
            {"tools": ["search"]},
            {"tools": ["search"], "approval": "gate"},  # mode none approves nothing
        ):
            assert role_refusal(self._binding(**fields), catalog) is (
                Reason.APPROVAL_REQUIRED
            ), fields

    def test_a_name_the_catalog_lost_is_push_failed(self) -> None:
        catalog = _catalog()
        for fields in (
            {"tools": ["ghost"]},
            {"model": "ghost"},
            {"approval": "ghost"},
        ):
            assert role_refusal(self._binding(**fields), catalog) is (
                Reason.PUSH_FAILED
            ), fields

    def test_a_covered_or_clean_role_is_not_refused(self) -> None:
        catalog = _catalog(
            ScriptedLLM([]), gate=HumanInTheLoop(approval_callback=lambda r: True)
        )
        _flag_search(catalog)
        assert (
            role_refusal(self._binding(tools=["search"], approval="gate"), catalog)
            is None
        )
        assert role_refusal(self._binding(persona="p"), catalog) is None
        assert role_refusal(self._binding(tools=[]), catalog) is None

    def test_facts_it_cannot_read_fail_closed_and_never_raise(self) -> None:
        class Broken:
            def facts(self) -> dict[str, Any]:
                return {"connections": 1}

        assert role_refusal(self._binding(tools=["a"]), Broken()) is Reason.PUSH_FAILED  # type: ignore[arg-type]


_CHOOSE = {
    "choose": {"key": "picked", "targets": [_TARGET, "later.run"], "fallback": _TARGET}
}


class TestAChosenTargetThatIsNotAPatternIsRefusedAtRunTime:
    """A static ``choose`` list is judged at construction (``_require_role_targets``): these rows
    cover the target that becomes a frame or a workflow AFTER construction."""

    def _rig(self, rigs, launcher: type = _Recording):
        return rigs(
            call=_CHOOSE,
            target=None,
            launcher=launcher,
            start=False,
        )

    def test_a_workflow_picked_by_choose_ends_push_failed(self, rigs) -> None:
        registry = ExecutableRegistry()
        spy = _Spy()
        registry.register(spy)
        rig = rigs(call=_CHOOSE, target=None, registry=registry, start=False)
        late = _Spy("later.run", kind="workflow")
        registry.register(late)  # resolves as a workflow only now
        cid, _ = rig.api.start_conversation({"topic": "why", "picked": "later.run"})
        rig.api.advance(cid)
        record = rig.api.get_data(cid)["call_result"]
        assert (record["status"], record["reason"]) == ("failed", "push_failed")
        assert record["target"] == "later.run"
        assert spy.runs == [] and late.runs == []
        assert "claim" not in rig.targets.kinds()

    def test_a_frame_picked_by_choose_ends_push_failed_and_is_never_pushed(
        self, rigs
    ) -> None:
        class FramesLater(_Recording):
            frames = False

            def resolve_target(self, target_id, *, conversation_id=None):
                if self.frames and target_id == "later.run":
                    return ResolvedTarget(
                        fsm_llm.core.definitions.FSMDefinition(**_child()), "t", "i"
                    )
                return super().resolve_target(
                    target_id, conversation_id=conversation_id
                )

        rig = self._rig(rigs, FramesLater)
        rig.targets.frames = True
        cid, _ = rig.api.start_conversation({"topic": "why", "picked": "later.run"})
        rig.api.advance(cid)
        record = rig.api.get_data(cid)["call_result"]
        assert (record["status"], record["reason"]) == ("failed", "push_failed")
        assert len(rig.api.conversation_stacks[cid]) == 1, "no frame was pushed"
        assert rig.spy.runs == []

    def test_the_pattern_of_the_same_list_still_runs(self, rigs) -> None:
        """Control: the fallback (a pattern) of the same call runs as the role."""
        rig = self._rig(rigs)
        cid, _ = rig.api.start_conversation({"topic": "why"})
        rig.api.run_until_terminal(cid, max_steps=40)
        assert rig.api.get_data(cid)["call_result"]["status"] == "ok"
        assert rig.spy.runs[0]["role"] == "r"


class TestForgedRecordsChangeNothing:
    """Row of step 16 beside ``TestAForgedRecordSelectsNothing``: a record that names a tool, a
    connection, an approval or a limit of its own is evidence at best, never a setting."""

    def test_a_forged_tool_model_approval_and_limit_select_nothing(self, rigs) -> None:
        catalog = _catalog(
            ScriptedLLM([], default_response="w"),
            gate=HumanInTheLoop(),
            open=HumanInTheLoop(approval_callback=lambda request: True),
        )
        rig = rigs(catalog=catalog, start=False)
        cid, _ = rig.api.start_conversation({"topic": "why"})
        frame = rig.api.conversation_stacks[cid][0].conversation_id
        handle = "run-" + "2" * 32
        assert rig.targets.claim(handle, conversation_id=frame)
        forged = {
            "status": "running",
            "state": "work",
            "target": _TARGET,
            "template_identity": "forged",
            "instance_identity": None,
            "mode": "delegated",
            "handle": handle,
            "tools": ["mailer"],
            "model": "evil",
            "approval": "open",
            "role_digest": "0" * 64,
            "max_seconds": 1,
            "deadline": 4_102_444_800.0,
            "request": {
                "target": _TARGET,
                "inputs": {"topic": "why"},
                "max_steps": None,
                "max_seconds": 1,
                "tools": ["mailer"],
                "approval": "open",
            },
        }
        rig.api.fsm_manager.update_conversation_context(frame, {"call_result": forged})
        rig.api.run_until_terminal(cid, max_steps=40)
        seen = rig.spy.runs[0]
        assert seen["role"] == "r"
        assert seen["objects"]["tools"].tool_names == ["search"]
        assert seen["objects"]["hitl"] is catalog.approvals["gate"]
        assert seen["objects"]["hitl"] is not catalog.approvals["open"]
        assert seen["llm"] is catalog.interface("writer")
        assert seen["context"].max_seconds == 30

    def test_a_forged_final_record_with_a_role_digest_is_not_trusted(
        self, rigs
    ) -> None:
        """The record's identities and role fields are data: the next turn polls the host and the
        final record is the host's. A forged ``running`` record for a handle the host never
        reserved starts nothing and ends ``run_lost``."""
        rig = rigs(start=False)
        cid, _ = rig.api.start_conversation({"topic": "why"})
        frame = rig.api.conversation_stacks[cid][0].conversation_id
        forged = {
            "status": "running",
            "state": "work",
            "target": _TARGET,
            "template_identity": "forged",
            "instance_identity": None,
            "mode": "delegated",
            "handle": "run-" + "3" * 32,  # never reserved
            "role": "r",
            "role_digest": "0" * 64,
            "deadline": 4_102_444_800.0,
            "request": {"target": _TARGET, "inputs": {"topic": "why"}},
        }
        rig.api.fsm_manager.update_conversation_context(frame, {"call_result": forged})
        rig.api.advance(cid)
        record = rig.api.get_data(cid)["call_result"]
        assert (record["status"], record["reason"]) == ("failed", "run_lost")
        assert rig.spy.runs == []


class TestTheResolveEventNamesTheRole:
    def _events(self, log: EventLog, cid: str) -> list[dict[str, Any]]:
        return [e for e in log.read(cid) if e["type"] == "executable/resolve"]

    def test_a_role_call_writes_the_name_and_the_digest_of_the_role(
        self, rigs, tmp_path
    ) -> None:
        with EventLog(tmp_path / "ev") as log:
            rig = rigs(event_log=log)
            assert rig.run()["status"] == "ok"
            (event,) = self._events(log, rig.cid)
            expected = role_digest("r", Role(**_FULL_ROLE))
        assert event["role"] == "r"
        assert event["role_digest"] == expected
        assert len(expected) == 64 and int(expected, 16) >= 0
        assert event["target"] == _TARGET and event["mode"] == "delegated"

    def test_no_role_text_reaches_the_log(self, rigs, tmp_path) -> None:
        """Only the one-way digest travels: neither the persona nor the instructions nor a
        connection or tool name of the role is in any log file."""
        with EventLog(tmp_path / "ev") as log:
            rig = rigs(event_log=log)
            rig.run()
        text = "\n".join(
            path.read_text(encoding="utf-8", errors="replace")
            for path in (tmp_path / "ev").rglob("*")
            if path.is_file()
        )
        assert "Careful editor" not in text and "ROLE RULES" not in text
        assert role_digest("r", Role(**_FULL_ROLE)) in text  # the digest IS there

    def test_a_call_with_no_role_writes_the_fields_it_always_did(
        self, rigs, tmp_path
    ) -> None:
        """The keys are ABSENT, not null: a no-role definition's log stays byte-identical.
        Kills: an event that always carries ``role: None``."""
        with EventLog(tmp_path / "ev") as log:
            rig = rigs(None, event_log=log)
            rig.run()
            (event,) = self._events(log, rig.cid)
        assert set(event) - _ENVELOPE == {
            "target",
            "mode",
            "template_identity",
            "instance_identity",
        }

    def test_a_refused_role_call_resolves_nothing_and_writes_no_event(
        self, rigs, tmp_path
    ) -> None:
        with EventLog(tmp_path / "ev") as log:
            rig = rigs(event_log=log, start=False)
            _flag_search(rig.catalog)
            cid, _ = rig.api.start_conversation({"topic": "why"})
            rig.api.advance(cid)
            assert self._events(log, cid) == []

    def test_the_shape_level_keeps_both_fields(self, rigs, tmp_path) -> None:
        """Kills: ``SHAPE_FIELDS`` without ``role`` and ``role_digest`` (a shape log would drop
        the only evidence of who ran)."""
        assert {"role", "role_digest"} <= SHAPE_FIELDS[EventType.EXECUTABLE_RESOLVE]
        with EventLog(tmp_path / "ev", privacy="shape") as log:
            rig = rigs(event_log=log)
            rig.run()
            (event,) = self._events(log, rig.cid)
        assert event["role"] == "r"
        assert event["role_digest"] == role_digest("r", Role(**_FULL_ROLE))
        assert event["lvl"] == "shape"


class TestTheRoleDigest:
    def test_it_is_the_canonical_digest_of_the_named_role_without_its_unset_fields(
        self,
    ) -> None:
        """The recipe is pinned, so a salted or value-bearing digest fails: sha256 of the
        sorted-key JSON of ``{name, role}`` with ``exclude_none``."""
        from fsm_llm.core.definitions.executable_instance import canonical_digest

        role = Role(**_FULL_ROLE)
        payload = {"name": "r", "role": role.model_dump(mode="json", exclude_none=True)}
        assert role_digest("r", role) == canonical_digest(payload)
        assert (
            role_digest("r", role)
            == hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
        )
        assert role_digest("r", role) == role_digest("r", Role(**_FULL_ROLE))

    def test_a_change_of_content_or_name_moves_it_and_an_unset_field_does_not(
        self,
    ) -> None:
        base = Role(**_FULL_ROLE)
        assert role_digest("r", base) != role_digest("s", base)
        assert role_digest("r", base) != role_digest(
            "r", Role(**{**_FULL_ROLE, "instructions": "OTHER"})
        )
        assert role_digest("r", Role(persona="p")) == role_digest(
            "r", Role(persona="p", model=None, tools=None)
        )
        assert role_digest("r", Role(tools=[])) != role_digest("r", Role(tools=None))
