"""The tree objects of a run (plan b437dce8 step 5, roadmap 3B.1).

``WorkingMemory.set_if`` (compare-and-set), ``RunBudget.max_runs`` and ``charge_run``,
``RunContext.depth``, ``RunContext.memory``, ``RunContext.runner`` and ``CancelToken(parent=)``.
"""

from __future__ import annotations

import pytest

from fsm_llm.core.definitions import RunBudgetExceededError
from fsm_llm.engine.context import (
    CancelToken,
    RunBudget,
    RunCancelledError,
    RunContext,
)
from fsm_llm.memory import MISSING, WorkingMemory


class TestSetIf:
    def test_missing_means_set_if_absent(self) -> None:
        memory = WorkingMemory()
        assert memory.set_if("core", "k", MISSING, 1) is True
        assert memory.set_if("core", "k", MISSING, 2) is False
        assert memory.get("core", "k") == 1

    def test_a_none_value_is_not_absent(self) -> None:
        memory = WorkingMemory()
        memory.set("core", "k", None)
        assert memory.set_if("core", "k", MISSING, 1) is False
        assert memory.set_if("core", "k", None, 1) is True

    def test_the_reserved_buffer_name_is_refused(self) -> None:
        with pytest.raises(ValueError):
            WorkingMemory().set_if("_hidden_buffers", "k", MISSING, 1)

    def test_the_reserved_buffer_name_is_refused_when_the_compare_fails_too(
        self,
    ) -> None:
        """Kills: the name checked only on the write path (a failed compare answered False)."""
        with pytest.raises(ValueError):
            WorkingMemory().set_if("_hidden_buffers", "k", "nope", 1)

    def test_no_user_eq_runs_under_the_lock(self) -> None:
        memory = WorkingMemory()

        class Probe:
            def __eq__(self, other: object) -> bool:  # pragma: no cover - must not run
                memory.get("core", "k")  # would deadlock on the held lock
                return True

            __hash__ = None  # type: ignore[assignment]

        stored = Probe()
        memory.set("core", "k", stored)
        assert memory.set_if("core", "k", Probe(), 1) is False
        assert memory.set_if("core", "k", stored, 1) is True


class TestMaxRuns:
    def test_the_limit_is_validated(self) -> None:
        for bad in (0, -1, 1.5, True, "2"):
            with pytest.raises(ValueError, match="max_runs"):
                RunBudget(max_runs=bad)  # type: ignore[arg-type]
        assert RunBudget().max_runs is None

    def test_no_limit_counts_and_never_refuses(self) -> None:
        ledger = RunBudget()
        for _ in range(50):
            ledger.charge_run()
        assert ledger.runs_started == 50

    def test_the_run_after_the_limit_is_refused_and_not_counted(self) -> None:
        ledger = RunBudget(max_runs=2)
        ledger.charge_run()
        ledger.charge_run()
        with pytest.raises(RunBudgetExceededError) as caught:
            ledger.charge_run()
        assert caught.value.budget == "runs"
        assert caught.value.limit == 2
        assert ledger.runs_started == 2

    def test_a_refusal_carries_the_runs_detail_through_the_context(self) -> None:
        ledger = RunBudget(max_runs=1)
        context = RunContext(budget=ledger)
        ledger.charge_run()
        with pytest.raises(RunBudgetExceededError) as caught:
            ledger.charge_run()
        assert context.stopped_by_ledger(caught.value) is caught.value
        assert context.ledger_detail(caught.value) == {"shared_budget": "runs"}


class TestDepthMemoryRunner:
    def test_a_bad_depth_is_refused(self) -> None:
        for bad in (-1, 1.5, True, "1", None):
            with pytest.raises(ValueError, match="depth"):
                RunContext(depth=bad)  # type: ignore[arg-type]

    def test_a_non_memory_is_a_type_error(self) -> None:
        with pytest.raises(TypeError, match="memory must be a WorkingMemory"):
            RunContext(memory={"core": {}})  # type: ignore[arg-type]

    def test_the_new_fields_hold_no_callable_approver_or_grant(self) -> None:
        import dataclasses

        names = {f.name for f in dataclasses.fields(RunContext)}
        assert {"depth", "memory", "runner"} <= names
        assert not any("approv" in n or "grant" in n for n in names)


class TestLinkedCancelToken:
    def test_the_hook_of_a_linked_context_sees_the_parent_cancel(self) -> None:
        parent = CancelToken()
        context = RunContext(cancel=CancelToken(parent))
        hook = context.step_hook()
        hook(1)
        parent.cancel()
        with pytest.raises(RunCancelledError):
            hook(2)
