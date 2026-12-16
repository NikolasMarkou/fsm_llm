"""The tree objects of a run (plan b437dce8 step 5, roadmap 3B.1).

``WorkingMemory.set_if`` (compare-and-set), ``RunBudget.max_runs`` and ``charge_run``,
``RunContext.depth``, ``RunContext.memory``, ``RunContext.runner`` and ``CancelToken(parent=)``.
"""

from __future__ import annotations

import threading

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
    def test_it_writes_when_the_value_matches(self) -> None:
        memory = WorkingMemory()
        memory.set("core", "k", "a")
        assert memory.set_if("core", "k", "a", "b") is True
        assert memory.get("core", "k") == "b"

    def test_it_leaves_a_different_value_alone(self) -> None:
        memory = WorkingMemory()
        memory.set("core", "k", "a")
        assert memory.set_if("core", "k", "x", "b") is False
        assert memory.get("core", "k") == "a"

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

    def test_an_absent_key_does_not_match_a_value_and_creates_nothing(self) -> None:
        memory = WorkingMemory()
        assert memory.set_if("fresh", "k", "a", "b") is False
        assert not memory.has_buffer("fresh")

    def test_it_creates_the_buffer_like_set(self) -> None:
        memory = WorkingMemory()
        assert memory.set_if("fresh", "k", MISSING, "v") is True
        assert memory.get("fresh", "k") == "v"

    def test_the_reserved_buffer_name_is_refused(self) -> None:
        with pytest.raises(ValueError):
            WorkingMemory().set_if("_hidden_buffers", "k", MISSING, 1)

    def test_the_reserved_buffer_name_is_refused_when_the_compare_fails_too(
        self,
    ) -> None:
        """Kills: the name checked only on the write path (a failed compare answered False)."""
        with pytest.raises(ValueError):
            WorkingMemory().set_if("_hidden_buffers", "k", "nope", 1)

    def test_a_bool_is_not_an_int(self) -> None:
        memory = WorkingMemory()
        memory.set("core", "k", True)
        assert memory.set_if("core", "k", 1, 2) is False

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

    def test_exactly_one_of_many_threads_wins_the_claim(self) -> None:
        memory = WorkingMemory()
        wins: list[int] = []
        start = threading.Barrier(16)

        def claim(who: int) -> None:
            start.wait()
            if memory.set_if("core", "owner", MISSING, who):
                wins.append(who)

        threads = [threading.Thread(target=claim, args=(n,)) for n in range(16)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        assert len(wins) == 1
        assert memory.get("core", "owner") == wins[0]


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

    def test_runs_and_steps_are_separate_counts(self) -> None:
        ledger = RunBudget(max_steps=1, max_runs=5)
        ledger.charge_run()
        ledger.charge()
        assert ledger.spent() == "steps"  # a spent run count never names itself here
        ledger2 = RunBudget(max_steps=5, max_runs=1)
        ledger2.charge_run()
        assert ledger2.spent() is None
        ledger2.charge()
        assert ledger2.steps_taken == 1

    def test_a_derived_context_draws_on_the_same_run_count(self) -> None:
        ledger = RunBudget(max_runs=3)
        root = RunContext(budget=ledger)
        child = root.derive(parent="a")
        grandchild = child.derive(parent="b")
        assert grandchild.budget is ledger
        root.budget.charge_run()  # type: ignore[union-attr]
        child.budget.charge_run()  # type: ignore[union-attr]
        grandchild.budget.charge_run()  # type: ignore[union-attr]
        with pytest.raises(RunBudgetExceededError):
            root.budget.charge_run()  # type: ignore[union-attr]

    def test_the_count_is_exact_under_threads(self) -> None:
        ledger = RunBudget(max_runs=100)
        accepted: list[int] = []
        start = threading.Barrier(8)

        def worker() -> None:
            start.wait()
            for _ in range(40):
                try:
                    ledger.charge_run()
                except RunBudgetExceededError:
                    continue
                accepted.append(1)

        threads = [threading.Thread(target=worker) for _ in range(8)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        assert sum(accepted) == 100 == ledger.runs_started


class TestDepthMemoryRunner:
    def test_the_defaults(self) -> None:
        context = RunContext()
        assert (context.depth, context.memory, context.runner) == (0, None, None)

    def test_derive_adds_one_to_the_depth(self) -> None:
        root = RunContext()
        assert root.derive(parent="a").derive(parent="b").depth == 2
        assert root.depth == 0

    def test_a_bad_depth_is_refused(self) -> None:
        for bad in (-1, 1.5, True, "1", None):
            with pytest.raises(ValueError, match="depth"):
                RunContext(depth=bad)  # type: ignore[arg-type]

    def test_a_deep_start_is_carried_not_capped_here(self) -> None:
        assert RunContext(depth=500).derive(parent="a").depth == 501

    def test_the_memory_is_shared_by_reference(self) -> None:
        memory = WorkingMemory()
        root = RunContext(memory=memory)
        child = root.derive(parent="a")
        assert child.memory is memory
        child.memory.set("core", "k", 1)  # type: ignore[union-attr]
        assert root.memory.get("core", "k") == 1  # type: ignore[union-attr]

    def test_a_non_memory_is_a_type_error(self) -> None:
        with pytest.raises(TypeError, match="memory must be a WorkingMemory"):
            RunContext(memory={"core": {}})  # type: ignore[arg-type]

    def test_the_runner_is_shared_by_reference_and_unchecked(self) -> None:
        host = object()
        root = RunContext(runner=host)
        assert root.derive(parent="a").runner is host

    def test_the_new_fields_hold_no_callable_approver_or_grant(self) -> None:
        import dataclasses

        names = {f.name for f in dataclasses.fields(RunContext)}
        assert {"depth", "memory", "runner"} <= names
        assert not any("approv" in n or "grant" in n for n in names)


class TestLinkedCancelToken:
    def test_a_parent_set_reads_on_the_child(self) -> None:
        parent = CancelToken()
        child = CancelToken(parent)
        assert not child.cancelled
        parent.cancel()
        assert child.cancelled
        with pytest.raises(RunCancelledError):
            child.raise_if_cancelled()

    def test_a_child_set_never_reaches_the_parent(self) -> None:
        parent = CancelToken()
        child = CancelToken(parent)
        child.cancel()
        assert child.cancelled and not parent.cancelled
        parent.raise_if_cancelled()

    def test_a_far_ancestor_reaches_every_descendant(self) -> None:
        root = CancelToken()
        chain = [root]
        for _ in range(5):
            chain.append(CancelToken(chain[-1]))
        sibling = CancelToken(chain[1])
        root.cancel()
        assert all(token.cancelled for token in chain) and sibling.cancelled

    def test_a_middle_token_reaches_down_not_up(self) -> None:
        root = CancelToken()
        middle = CancelToken(root)
        leaf = CancelToken(middle)
        middle.cancel()
        assert leaf.cancelled and middle.cancelled and not root.cancelled

    def test_the_parent_must_be_a_token(self) -> None:
        for bad in ("t", object(), True):
            with pytest.raises(TypeError, match="parent"):
                CancelToken(bad)  # type: ignore[arg-type]

    def test_no_parent_is_the_old_token(self) -> None:
        token = CancelToken()
        assert not token.cancelled
        token.cancel()
        assert token.cancelled

    def test_the_hook_of_a_linked_context_sees_the_parent_cancel(self) -> None:
        parent = CancelToken()
        context = RunContext(cancel=CancelToken(parent))
        hook = context.step_hook()
        hook(1)
        parent.cancel()
        with pytest.raises(RunCancelledError):
            hook(2)

    def test_derive_with_a_linked_token_keeps_its_semantics(self) -> None:
        parent_token = CancelToken()
        root = RunContext(cancel=parent_token)
        own = CancelToken(parent_token)
        child = root.derive(parent="a", cancel=own)
        assert child.cancel is own
        own.cancel()
        assert not root.cancel.cancelled
        assert root.derive(parent="b").cancel is parent_token
