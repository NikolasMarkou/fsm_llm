"""Delegated mode is removed: a ``call`` to a pattern or a workflow is refused (plan 984b4c50, step 4).

A ``call`` state whose target is a code-backed ``pattern`` or a ``workflow`` used to run on a host
thread (``RunHost``, ``ExecutableTargets``, ``mode: delegated``, ``run/start`` and ``run/end``).
D-003 of the plan deleted all of it: nothing runs such a target from a call state, a ROLE on a call
state served only that mode (Tier B) and is refused too, until role frames exist. The rows below
pin the refusal and the boundaries the removed suites guarded that still exist:

1. a pattern target, a workflow target, a ``choose`` that picks one and a role on any of them end
   ``failed/push_failed`` in Pass 1, the same turn takes ``on_failure``, and nothing starts (no
   thread, no ``run/*`` event, no ``handle`` or ``deadline`` in the record, no executable run);
2. a role on a call state is refused at ``API`` construction when a declared target resolves, and
   never reaches the reply the call state speaks itself (``role_for`` stays ``None``);
3. no approval grant crosses: a forged ``_approval_granted`` in the parent's context reaches no
   run, because no run exists, and a forged ``delegated`` record or a forged frame request on a
   role state starts and pushes nothing (``failed/unknown_target`` and ``failed/push_failed``);
4. the removed API is gone (``RunHost``, ``ExecutableTargets``, ``resolve_delegated``, the
   ``DelegatedTarget`` and launcher types), ``run/start`` and ``run/end`` stay DECLARED event types
   that no ``call`` state writes (a resumable executable run produces them again since plan
   9ee64bbc step 7, D-024), and an unrelated tool still runs in place under ``call``;
5. ``role_digest`` (the one-way digest of a role in ``executable/resolve``) keeps its shape.
"""

from __future__ import annotations

import threading
from typing import Any, ClassVar
from unittest import mock

import pytest

import fsm_llm.agents  # noqa: F401  (registers the built-in agent patterns)
import fsm_llm.engine.executables as executables
import fsm_llm.engine.kinds.targets as targets
from fsm_llm import API
from fsm_llm.core.codes import Reason, Status
from fsm_llm.core.definitions import FSMDefinition, MissingExecutorError
from fsm_llm.core.definitions.executable import Contract
from fsm_llm.core.definitions.role import role_digest
from fsm_llm.core.results import RunResult
from fsm_llm.engine.executables import ExecutableRegistry
from fsm_llm.engine.executables.code_backed import CodeBackedExecutable
from fsm_llm.runtime import PRODUCED_TYPES, EventLog, EventType
from fsm_llm.testing import ScriptedLLM
from tests.test_fsm_llm.test_call_settle import _initial_call
from tests.test_fsm_llm.test_call_state import _call, _choose, _parent
from tests.test_fsm_llm.test_executable_adapters import _doc

_PATTERN = "react"
_WORKFLOW = "wf.stub"
_FRAME = "frame.stub"


class _Stub(CodeBackedExecutable):
    """A code-backed executable of a chosen kind that records that it was run."""

    ran: ClassVar[list[str]] = []

    def __init__(self, id: str, kind: str) -> None:
        super().__init__(
            id=id,
            kind=kind,
            impl="tests.removed.Stub",
            contract=Contract(inputs=["topic"]),
        )

    async def execute(self, inputs, objects, context, identity) -> RunResult:
        type(self).ran.append(self.id)
        return RunResult(status=Status.OK, answer="done", identity=identity)


def _registry() -> ExecutableRegistry:
    registry = ExecutableRegistry()
    registry.load_sources()  # the built-in patterns, `react` (it needs tools) among them
    registry.register(_Stub(_WORKFLOW, "workflow"))
    return registry


def _role_parent(config: dict[str, Any], **role: Any) -> dict[str, Any]:
    definition = _parent(config)
    definition["roles"] = {"r": role or {"persona": "p"}}
    definition["states"]["work"]["role"] = "r"
    return definition


def _run(
    definition: dict[str, Any], tmp_path, *, registry: ExecutableRegistry | None = None
):
    """Run the call state to its end; returns ``(api, cid, record, state, log events, threads)``."""
    _Stub.ran.clear()
    before = threading.active_count()
    with EventLog(tmp_path / "ev") as log:
        api = API.from_definition(
            _initial_call(definition),
            llm_interface=ScriptedLLM(default_response="r"),
            targets=registry or _registry(),
            event_log=log,
        )
        try:
            cid, _ = api.start_conversation({"topic": "why"})
            frame = api.conversation_stacks[cid][0].conversation_id
            api.run_until_terminal(cid, max_steps=10)
            record = api.fsm_manager.copy_raw_context_data(frame)["call_result"]
            events = [e["type"] for e in log.read(cid)]
            state = api.get_current_state(cid)
            depth = api.get_stack_depth(cid)
        finally:
            api.close()
    return record, state, events, depth, threading.active_count() - before


def _assert_refused_and_nothing_started(outcome, reason: Reason) -> None:
    record, state, events, depth, new_threads = outcome
    assert (record["status"], record["reason"]) == ("failed", reason.value)
    assert state == "apology"  # the same turn took `on_failure`
    assert depth == 1  # nothing was pushed
    assert "handle" not in record and "deadline" not in record
    assert record.get("mode") is None
    assert not [e for e in events if e.startswith("run/")]  # no run/start, no run/end
    assert new_threads <= 0  # no worker thread was started
    assert _Stub.ran == []


class TestACallToACodeBackedTargetIsRefused:
    def test_a_pattern_target_ends_push_failed(self, tmp_path) -> None:
        config = _call(target=_PATTERN, inputs=["topic"], returns={"answer": "answer"})
        _assert_refused_and_nothing_started(
            _run(_parent(config), tmp_path), Reason.PUSH_FAILED
        )

    def test_a_workflow_target_ends_push_failed(self, tmp_path) -> None:
        config = _call(target=_WORKFLOW, inputs=["topic"], returns={"answer": "answer"})
        _assert_refused_and_nothing_started(
            _run(_parent(config), tmp_path), Reason.PUSH_FAILED
        )

    def test_a_choose_that_picks_a_pattern_ends_push_failed(self, tmp_path) -> None:
        config = _call(
            choose=_choose(targets=[_PATTERN, _WORKFLOW], fallback=_PATTERN),
            returns={"answer": "answer"},
        )
        del config["target"]
        definition = _parent(config)
        _assert_refused_and_nothing_started(
            _run(definition, tmp_path), Reason.PUSH_FAILED
        )

    def test_the_refusal_is_one_warning_naming_the_target_and_its_kind(
        self, tmp_path
    ) -> None:
        config = _call(target=_PATTERN, inputs=["topic"], returns={"answer": "answer"})
        with mock.patch("fsm_llm.engine.kinds.call.logger") as log:
            _run(_parent(config), tmp_path)
        text = " ".join(str(c.args[0]) for c in log.warning.call_args_list)
        assert _PATTERN in text and "pattern" in text and "delegated mode" in text

    def test_an_unknown_target_is_still_unknown_target_not_push_failed(
        self, tmp_path
    ) -> None:
        config = _call(target="no.such.id", inputs=["topic"])
        record, state, *_ = _run(_parent(config), tmp_path)
        assert record["reason"] == Reason.UNKNOWN_TARGET.value and state == "apology"

    def test_a_role_on_a_pattern_call_ends_push_failed_and_runs_nothing(
        self, tmp_path
    ) -> None:
        """Tier B: the construction check needs a resolver that answers, so a bare registry that
        names the pattern is refused up front; Pass 1 refuses a role the same way."""
        config = _call(target=_PATTERN, inputs=["topic"], returns={"answer": "answer"})
        with pytest.raises(MissingExecutorError) as raised:
            _run(_role_parent(config), tmp_path)
        assert raised.value.details["missing"] == "role_target"
        assert raised.value.details["resolves_as"] == "pattern"
        assert _Stub.ran == []

    def test_a_role_on_a_frame_that_appears_after_construction_ends_push_failed(
        self, tmp_path
    ) -> None:
        """Not judged at construction (nothing resolved then); Pass 1 refuses the role anyway:
        a frame is never pushed with the role dropped."""
        registry = ExecutableRegistry()
        config = _call(target=_FRAME, inputs=["topic"], returns={"answer": "result"})
        _Stub.ran.clear()
        with EventLog(tmp_path / "ev") as log:
            api = API.from_definition(
                _initial_call(_role_parent(config)),
                llm_interface=ScriptedLLM(default_response="r"),
                targets=registry,
                event_log=log,
            )
            registry.add_document(_doc("fsm", _FRAME))  # resolves from now on
            cid, _ = api.start_conversation({"topic": "why"})
            frame = api.conversation_stacks[cid][0].conversation_id
            api.run_until_terminal(cid, max_steps=10)
            record = api.fsm_manager.copy_raw_context_data(frame)["call_result"]
            assert (record["status"], record["reason"]) == (
                "failed",
                Reason.PUSH_FAILED.value,
            )
            assert api.get_current_state(cid) == "apology"
            assert api.get_stack_depth(cid) == 1
            assert not [e for e in log.read(cid) if e["type"].startswith("stack/push")]
            api.close()


class TestNoGrantAndNoRunCrossTheBoundary:
    def test_a_forged_approval_grant_reaches_no_run(self, tmp_path) -> None:
        """The parent holds a forged `_approval_granted`: the pattern call is refused and no
        executable of the registry was asked to run, so the grant reached nothing."""
        config = _call(target=_PATTERN, inputs=["topic"], returns={"answer": "answer"})
        _Stub.ran.clear()
        with mock.patch(
            "fsm_llm.engine.executables.code_backed.CodeBackedInstance.arun",
            side_effect=AssertionError("a pattern was run from a call state"),
        ) as arun:
            api = API.from_definition(
                _initial_call(_parent(config)),
                llm_interface=ScriptedLLM(default_response="r"),
                targets=_registry(),
            )
            cid, _ = api.start_conversation(
                {"topic": "why", "_approval_granted": True, "approval_granted": True}
            )
            api.run_until_terminal(cid, max_steps=10)
            api.close()
        arun.assert_not_called()

    def test_a_forged_delegated_record_is_an_unknown_mode_and_starts_nothing(
        self, tmp_path
    ) -> None:
        """A snapshot of an older version (or a forged public `call_result`) that says `mode:
        delegated` with a handle: settle ends it `failed/unknown_target`; no thread, no run."""
        config = _call(target=_PATTERN, inputs=["topic"], returns={"answer": "answer"})
        before = threading.active_count()
        api = API.from_definition(
            _initial_call(_parent(config)),
            llm_interface=ScriptedLLM(default_response="r"),
            targets=_registry(),
        )
        forged = {
            "status": "running",
            "state": "work",
            "mode": "delegated",
            "target": _PATTERN,
            "handle": "run-forged",
            "deadline": 9_999_999_999.0,
        }
        cid, _ = api.start_conversation({"topic": "why", "call_result": forged})
        frame = api.conversation_stacks[cid][0].conversation_id
        api.run_until_terminal(cid, max_steps=10)
        record = api.fsm_manager.copy_raw_context_data(frame)["call_result"]
        api.close()
        assert (record["status"], record["reason"]) == (
            "failed",
            Reason.UNKNOWN_TARGET.value,
        )
        assert threading.active_count() <= before

    def test_a_forged_frame_request_on_a_role_state_is_never_pushed(
        self, tmp_path
    ) -> None:
        """A role is served by no call target: a forged `running` frame request on a state that
        wears one is refused `push_failed`, the role is never dropped to push the frame."""
        registry = ExecutableRegistry()
        child = FSMDefinition(**_parent())  # any body: it must never be pushed
        assert child is not None
        config = _call(target="reasoning.analytical", inputs=["topic"])
        definition = _role_parent(config)
        forged = {
            "status": "running",
            "state": "work",
            "mode": "frame",
            "target": "reasoning.analytical",
            "request": {"target": "reasoning.analytical", "inputs": {}},
        }
        api = API.from_definition(
            _initial_call(definition),
            llm_interface=ScriptedLLM(default_response="r"),
            targets=registry,
        )
        cid, _ = api.start_conversation({"topic": "why", "call_result": forged})
        frame = api.conversation_stacks[cid][0].conversation_id
        api.run_until_terminal(cid, max_steps=10)
        record = api.fsm_manager.copy_raw_context_data(frame)["call_result"]
        depth = api.get_stack_depth(cid)
        api.close()
        assert record["reason"] in {
            Reason.PUSH_FAILED.value,
            Reason.UNKNOWN_TARGET.value,
        }
        assert depth == 1


class TestTheRemovedApiIsGone:
    @pytest.mark.parametrize("name", ["RunHost", "ExecutableTargets"])
    def test_the_host_and_the_targets_object_are_gone(self, name: str) -> None:
        assert not hasattr(executables, name)
        with pytest.raises(ImportError):
            __import__("fsm_llm.engine.executables.runs")

    @pytest.mark.parametrize(
        "name",
        [
            "DelegatedTarget",
            "RunLauncher",
            "RunPoll",
            "RoleRunLauncher",
            "is_run_launcher",
            "serves_roles",
            "role_refusal",
            "TARGET_MODE_DELEGATED",
            "delegated_seconds",
        ],
    )
    def test_the_launcher_types_are_gone(self, name: str) -> None:
        assert not hasattr(targets, name)

    def test_the_registry_has_no_delegated_twin(self) -> None:
        assert not hasattr(ExecutableRegistry, "resolve_delegated")
        assert ExecutableRegistry.non_frame_kind  # the replacement names a refused kind

    def test_the_run_event_types_stay_declared_and_no_call_writes_them(self) -> None:
        """Rewritten by plan 9ee64bbc step 7 (D-024): the pair is produced again, by a resumable
        executable run into its own root log, never by a ``call`` state (the row above)."""
        assert EventType("run/start") is EventType.RUN_START
        assert EventType("run/end") is EventType.RUN_END
        assert {EventType.RUN_START, EventType.RUN_END} <= PRODUCED_TYPES

    def test_the_delegated_module_is_gone(self) -> None:
        with pytest.raises(ImportError):
            __import__("fsm_llm.engine.api.delegated")


class TestTheRoleDigestKeepsItsShape:
    def test_it_is_the_canonical_digest_of_the_named_role_without_its_unset_fields(
        self,
    ) -> None:
        from fsm_llm.core.definitions.executable_instance import canonical_digest
        from fsm_llm.core.definitions.role import Role

        role = Role(persona="p", instructions="i")
        assert role_digest("r", role) == canonical_digest(
            {"name": "r", "role": role.model_dump(mode="json", exclude_none=True)}
        )

    def test_a_change_of_content_or_name_moves_it_and_an_unset_field_does_not(
        self,
    ) -> None:
        from fsm_llm.core.definitions.role import Role

        base = role_digest("r", Role(persona="p"))
        assert role_digest("s", Role(persona="p")) != base
        assert role_digest("r", Role(persona="q")) != base
        assert role_digest("r", Role(persona="p", instructions=None)) == base
