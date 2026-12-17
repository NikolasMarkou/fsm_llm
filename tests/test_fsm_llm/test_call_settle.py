"""``settle``: what applies a call record after the turn (plan baa37f40, step 12, D-023, roadmap E3.2).

The call executor (``test_call_executor.py``) writes a ``running`` request in Pass 1. ``settle``
(``engine/api/calls.py``) runs at the start and the end of ``aconverse`` and ``aadvance`` and at
the normal end of a stream, after the manager released the conversation: it pushes the child (the
declared inputs only, never the parent's context), and when the child ended or its own budget is
spent it pops it with ONE merge of the declared ``returns`` and the final record. It takes the
target, the inputs and the budgets from the parent's own definition and context, never from the
record. Each row names the mutant it kills (census D1, D3, D7). Offline: a scripted model, a
one-class resolver, events and bounded waits instead of sleeps.
"""

from __future__ import annotations

import asyncio
import copy
from contextlib import aclosing
from dataclasses import dataclass
from typing import Any, ClassVar
from unittest.mock import patch

import pytest

from fsm_llm import API, FileSessionStore, create_handler
from fsm_llm.constants import DEFAULT_MAX_STACK_DEPTH
from fsm_llm.core.definitions import (
    ConversationBusyError,
    FSMDefinition,
    FSMError,
    LLMResponseError,
    PromptTooLargeError,
)
from fsm_llm.engine.api.calls import Settled, settle
from fsm_llm.engine.kinds.targets import ResolvedTarget
from fsm_llm.handlers import HandlerTiming
from fsm_llm.runtime import EventLog, EventType
from fsm_llm.testing import ScriptedLLM
from tests.conftest import current_timing_factor, refuse_end_once
from tests.test_fsm_llm import kind_corpus as kc
from tests.test_fsm_llm.test_async_cancel import _gate_is_free
from tests.test_fsm_llm.test_call_state import (
    _call,
    _call_state,
    _choose,
    _edge,
    _failure_edge,
    _parent,
)

# seconds: a wait that would hang fails instead (scaled under a tracer)
_BOUND = 10 * current_timing_factor()
_TARGET = "reasoning.analytical"
_OTHER = "reasoning.deductive"


def _child_definition(
    steps: int = 1, greeting: str | None = None, speaks: str | None = None
) -> dict[str, Any]:
    """``c1 -> c2 -> ... -> c<steps+1>``, every state silent but ``c1`` when it greets and
    ``c2`` when it speaks (a step that reaches the model)."""
    ids = [f"c{n}" for n in range(1, steps + 2)]
    states = []
    for n, state_id in enumerate(ids):
        said = greeting if n == 0 else speaks if n == 1 else None
        fields: dict[str, Any] = {"response_instructions": said or ""}
        if n < len(ids) - 1:
            fields["transitions"] = [kc._go(ids[n + 1])]
        states.append(kc._state(state_id, **fields))
    return kc._fsm("Child", "c1", *states)


class _Resolver:
    """Answers a definition per id and records every question."""

    def __init__(
        self,
        known: dict[str, dict[str, Any]],
        maps: dict[str, dict[str, str]] | None = None,
    ) -> None:
        self.definitions = {k: FSMDefinition(**v) for k, v in known.items()}
        self.maps = (
            maps or {}
        )  # id -> the target's own output map (a strategy's `results`)
        self.asked: list[str] = []

    def resolve_target(self, target_id: str, *, conversation_id: str | None = None):
        self.asked.append(target_id)
        definition = self.definitions.get(target_id)
        if definition is None:
            return None
        return ResolvedTarget(
            definition,
            f"template:{target_id}",
            f"instance:{target_id}",
            returns=self.maps.get(target_id),
        )


class _Gate(ScriptedLLM):
    """After ``arm()`` the next ``agenerate_response`` sets ``entered`` and waits until
    ``release`` is set (or the task is cancelled); every other call answers as a ``ScriptedLLM``."""

    armed = False

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.entered = asyncio.Event()
        self.release = asyncio.Event()

    def arm(self) -> None:
        self.armed = True

    async def agenerate_response(self, request):
        if self.armed:
            self.armed = False
            self.entered.set()
            await self.release.wait()
        return await super().agenerate_response(request)


@dataclass
class Flow:
    api: API
    cid: str
    frame: str  # the id of the PARENT frame
    resolver: _Resolver
    llm: ScriptedLLM

    def record(self) -> Any:
        return self.api.fsm_manager.copy_raw_context_data(self.frame).get("call_result")

    def parent_state(self) -> str:
        return self.api.fsm_manager.get_conversation_state(self.frame)

    def depth(self) -> int:
        return self.api.get_stack_depth(self.cid)

    def child_frame(self) -> str:
        return self.api.conversation_stacks[self.cid][1].conversation_id


def _initial_call(definition: dict[str, Any]) -> dict[str, Any]:
    """The call state is where the conversation BEGINS (``start`` removed): its first step
    runs ``CallExecutor.aextract`` and no transition enters it, so the request is written by
    the step that follows the setup. The arrival path (``aafter_transition``) is the
    ``arrive=True`` form."""
    definition["initial_state"] = "work"
    del definition["states"]["start"]
    return definition


async def _flow(
    *,
    arrive: bool = False,
    config: dict[str, Any] | None = None,
    steps: int = 1,
    greeting: str | None = None,
    speaks: str | None = None,
    context: dict[str, Any] | None = None,
    llm: ScriptedLLM | None = None,
    known: dict[str, dict[str, Any]] | None = None,
    maps: dict[str, dict[str, str]] | None = None,
    handlers: bool = True,
    api_kwargs: dict[str, Any] | None = None,
    **state_overrides: Any,
) -> Flow:
    """A parent API whose conversation begins in the call state ``work``: the NEXT step runs
    the executor. With ``arrive`` it begins in ``start`` and the caller drives the transition
    into ``work`` (the request is then written on arrival). The child writes ``solution`` as
    it enters its last state."""
    resolver = _Resolver(
        known
        if known is not None
        else {_TARGET: _child_definition(steps, greeting, speaks)},
        maps,
    )
    llm = ScriptedLLM(default_response="r") if llm is None else llm
    state_overrides.setdefault(
        "response_instructions", ""
    )  # silent: None is not silent
    parts: list[Any] = []
    if handlers:
        parts.append(
            create_handler("answer")
            .on_state_entry(f"c{steps + 1}")
            .do(lambda ctx: {"solution": f"solved {ctx.get('topic')}"})
        )
    parent = _parent(config, **state_overrides)
    api = API.from_definition(
        parent if arrive else _initial_call(parent),
        llm_interface=llm,
        targets=resolver,
        handlers=parts,
        **(api_kwargs or {}),
    )
    cid, _ = await api.astart_conversation({"topic": "why", **(context or {})})
    frame = api.conversation_stacks[cid][0].conversation_id
    flow = Flow(api, cid, frame, resolver, llm)
    assert flow.parent_state() == ("start" if arrive else "work")
    assert flow.record() is None
    return flow


def _final(status: str, reason: str | None, target: str = _TARGET) -> dict[str, Any]:
    return {
        "status": status,
        "state": "work",
        "reason": reason,
        "target": target,
        "template_identity": f"template:{target}",
        "instance_identity": f"instance:{target}",
    }


class TestTheHappyPath:
    async def test_a_run_pushes_pops_once_and_fires_the_success_edge(self):
        """The whole flow through ``run_until_terminal``: the executor writes the request, settle
        pushes the child at the end of that step, the child runs, its last step pops it with the
        declared return and the final record in one merge, and the success edge fires on the next
        step. Kills: a settle that never pushes, never pops or pops twice."""
        flow = await _flow()
        api, cid = flow.api, flow.cid
        results = await api.arun_until_terminal(cid, max_steps=10)
        assert flow.parent_state() == "done" and flow.depth() == 1
        assert flow.record() == _final("ok", None)
        assert api.get_data(cid)["answer"] == "solved why"
        assert "solution" not in api.get_data(cid)  # only the declared return is merged
        assert [r.state_after for r in results] == ["work", "c2", "done"]
        assert list(api.fsm_manager.instances) == [flow.frame]  # no child left

    async def test_the_child_receives_only_the_declared_inputs(self):
        """Kills (D1): ``inherit_context=True`` or an input set built from the whole context (the
        child would hold ``_approval_granted``, the secret-looking entry and the extras)."""
        flow = await _flow(
            steps=2,
            context={
                "_approval_granted": {"call": "x"},
                "api_key": "sk-secret-value",
                "unrelated": "do not hand over",
            },
        )
        await flow.api.aadvance(
            flow.cid
        )  # the executor writes the request, settle pushes
        assert flow.depth() == 2
        raw = flow.api.fsm_manager.copy_raw_context_data(flow.child_frame())
        assert raw["topic"] == "why"
        public = {k for k in raw if not k.startswith("_")}
        assert public == {"topic"}
        assert "_approval_granted" not in raw
        assert "sk-secret-value" not in repr(raw) and "do not hand over" not in repr(
            raw
        )

    async def test_the_values_the_child_gets_are_copies(self):
        """A mutation of a handed-over list inside the child never reaches the parent."""
        flow = await _flow(steps=2, context={"topic": ["a"]})
        await flow.api.aadvance(flow.cid)
        child = flow.api.fsm_manager.instances[flow.child_frame()]
        child.context.data["topic"].append("changed")
        assert flow.api.fsm_manager.copy_raw_context_data(flow.frame)["topic"] == ["a"]

    async def test_the_result_key_is_one_handler_only_write_of_the_pop(self):
        """The pop writes ``answer`` and the final record in the SAME delta: a handler that
        watches either key runs once. Kills: a pop that merges the returns and then the record."""
        passes: list[set[str]] = []

        def seen(ctx: dict[str, Any]) -> dict[str, Any]:
            passes.append(set(ctx))
            return {}

        flow = await _flow()
        flow.api.register_handler(
            create_handler("watch")
            .at(HandlerTiming.CONTEXT_UPDATE)
            .when_keys_updated("answer", "call_result")
            .do(seen)
        )
        before = len(passes)
        await flow.api.arun_until_terminal(flow.cid, max_steps=10)
        # one pass for the executor's own record write and one for the single merge of the pop
        assert len(passes) - before == 2


class TestTheSyncNames:
    def test_the_sync_run_drives_the_same_flow_with_no_event_loop(self):
        """``run_until_terminal`` on the sync names pushes, pops and merges as the async run
        does (``settle`` is reached through ``run_sync``). Kills: a settle that needs a loop."""
        resolver = _Resolver({_TARGET: _child_definition()})
        api = API.from_definition(
            _parent(response_instructions=""),
            llm_interface=ScriptedLLM(default_response="r"),
            targets=resolver,
            handlers=[
                create_handler("answer")
                .on_state_entry("c2")
                .do(lambda ctx: {"solution": f"solved {ctx.get('topic')}"})
            ],
        )
        cid, _ = api.start_conversation({"topic": "why"})
        results = api.run_until_terminal(cid, max_steps=10)
        # start -> work (the arrival writes the request, settle pushes), the child, the edge
        assert [r.state_after for r in results] == ["work", "c2", "done"]
        assert api.get_data(cid)["answer"] == "solved why"
        assert api.get_stack_depth(cid) == 1


class TestTheTargetsOwnOutputMap:
    """D-030 (plan baa37f40, step 14): a call that declares no ``returns`` takes the output map
    its target carries (``ResolvedTarget.returns``, a strategy's ``results``): every non-None
    child value under its parent key, tolerant of a key the child never wrote. A declared
    ``returns`` is the whole rule as before."""

    _MAP: ClassVar[dict[str, str]] = {"answer": "solution", "extra": "never_written"}

    async def test_every_non_none_mapped_key_is_merged_and_a_missing_one_is_absent(
        self,
    ):
        """Kills: a rule that reads ``config.returns`` only (nothing would be merged) and one
        that requires every mapped key (``extra`` would fail the call)."""
        flow = await _flow(config=_call(returns={}), maps={_TARGET: self._MAP})
        await flow.api.arun_until_terminal(flow.cid, max_steps=10)
        data = flow.api.get_data(flow.cid)
        assert flow.record() == _final("ok", None)
        assert data["answer"] == "solved why"
        assert (
            "extra" not in data and "solution" not in data
        )  # only the mapped parent keys

    async def test_a_declared_returns_wins_and_stays_required(self):
        """The map of the target is used only when the call declares none."""
        flow = await _flow(
            config=_call(returns={"answer": "solution"}),
            maps={_TARGET: {"other": "solution"}},
        )
        await flow.api.arun_until_terminal(flow.cid, max_steps=10)
        data = flow.api.get_data(flow.cid)
        assert flow.record() == _final("ok", None)
        assert data["answer"] == "solved why" and "other" not in data
        missing = await _flow(
            config=_call(returns={"answer": "never_written"}),
            maps={_TARGET: {"other": "solution"}},
        )
        await missing.api.arun_until_terminal(missing.cid, max_steps=10)
        assert missing.record() == _final("failed", "return_keys_missing")
        assert "other" not in missing.api.get_data(missing.cid)

    async def test_with_no_map_and_no_returns_nothing_is_merged(self):
        flow = await _flow(config=_call(returns={}))
        await flow.api.arun_until_terminal(flow.cid, max_steps=10)
        assert flow.record() == _final("ok", None)
        assert "answer" not in flow.api.get_data(flow.cid)

    async def test_a_mapped_key_the_parent_lists_as_handler_only_is_dropped(self):
        """D-044 (1), review iter1 concern 3: the loader refuses a declared `returns` that names
        a handler-only key (rule 3 of `kind_call`); the target's own map is the same merge, so
        it follows the same rule. Kills (D3): `_mapped_returns` with no handler-only rule (the
        child's model value would land on the key a handler owns)."""
        flow = await _flow(
            config=_call(returns={}),
            maps={_TARGET: {"guarded": "solution", "answer": "solution"}},
            handler_only=("guarded",),
        )
        await flow.api.arun_until_terminal(flow.cid, max_steps=10)
        raw = flow.api.fsm_manager.copy_raw_context_data(flow.frame)
        assert raw["answer"] == "solved why"  # the rest of the map still merges
        assert "guarded" not in raw
        assert flow.record() == _final("ok", None)

    async def test_a_mapped_key_naming_another_states_result_key_is_dropped(self):
        """The result key of ANY call state of the parent is handler-owned (`handler_only_names`),
        not only the one of the state that runs. Kills: a rule on `config.result_key` alone."""
        status = {"var": "other_result.status"}
        other = _call_state(
            _call(result_key="other_result"),
            id="other",
            transitions=[
                _edge("done", 1, {"==": [status, "ok"]}, ("other_result",)),
                _edge(
                    "apology",
                    2,
                    {"in": [status, ["failed", "aborted"]]},
                    ("other_result",),
                ),
            ],
        )
        parent = _parent(_call(returns={}), extra_states={"other": other})
        parent["states"]["start"]["transitions"][0]["priority"] = (
            1  # no tie to classify
        )
        resolver = _Resolver(
            {_TARGET: _child_definition()},
            {_TARGET: {"other_result": "solution", "answer": "solution"}},
        )
        api = API.from_definition(
            parent,
            llm_interface=ScriptedLLM(default_response="r"),
            targets=resolver,
            handlers=[
                create_handler("answer")
                .on_state_entry("c2")
                .do(lambda ctx: {"solution": "solved"})
            ],
        )
        cid, _ = await api.astart_conversation({"topic": "why"})
        await api.arun_until_terminal(cid, max_steps=10)
        data = api.get_data(cid)
        assert data["answer"] == "solved" and "other_result" not in data

    async def test_a_handler_written_child_key_may_fill_a_handler_only_parent_key(self):
        """The built-in calculator's map (`calculation_result`, written by a handler of the
        strategy FSM on both sides) keeps working: the child lists the key handler-only too.
        Kills: a rule with no exception (every calculator solve would lose its answer)."""
        child = {**_child_definition(), "handler_only_keys": ["solution"]}
        flow = await _flow(
            config=_call(returns={}),
            known={_TARGET: child},
            maps={_TARGET: {"guarded": "solution"}},
            handler_only=("guarded",),
        )
        await flow.api.arun_until_terminal(flow.cid, max_steps=10)
        assert flow.api.get_data(flow.cid)["guarded"] == "solved why"

    def test_a_child_key_a_classification_can_write_is_not_handler_written(self):
        """A handler-only key stays classifiable (plan 52ce5464 D-002), so a model can still
        write it in the child: listing it is no provenance. Kills: an exception that trusts
        `handler_only_keys` of the child alone."""
        from fsm_llm.engine.api.pop_outcome import _handler_written

        child = _child_definition(steps=2)
        child["handler_only_keys"] = ["solution", "other"]
        assert _handler_written(FSMDefinition(**child)) == {"solution", "other"}
        child["states"]["c1"]["classification_extractions"] = [
            {
                "field_name": "solution",
                "intents": [
                    {"name": "a", "description": "one"},
                    {"name": "b", "description": "two"},
                ],
                "fallback_intent": "a",
            }
        ]
        assert _handler_written(FSMDefinition(**child)) == {"other"}

    async def test_a_mapped_key_that_is_internal_secret_or_the_record_is_dropped(self):
        """Kills (D2): a merge with no name filter (the child's text would become an engine key,
        a secret-looking entry or the result record itself)."""
        hostile = {
            "_approval_granted": "solution",
            "api_key": "solution",
            "call_result": "solution",
            "answer": "solution",
        }
        flow = await _flow(config=_call(returns={}), maps={_TARGET: hostile})
        await flow.api.arun_until_terminal(flow.cid, max_steps=10)
        raw = flow.api.fsm_manager.copy_raw_context_data(flow.frame)
        assert raw["answer"] == "solved why"
        assert "_approval_granted" not in raw and "api_key" not in raw
        assert flow.record() == _final("ok", None)  # the record wins, in the one delta

    async def test_a_target_that_cannot_be_proven_after_a_restart_merges_nothing(self):
        """The map belongs to the object settle pushed: when the mark is gone and the registry
        now answers another definition, the map is unknown and nothing is guessed."""
        flow = await _flow(config=_call(returns={}), steps=2, maps={_TARGET: self._MAP})
        await flow.api.aadvance(flow.cid)
        assert flow.depth() == 2
        flow.api._call_marks.pushed.clear()
        changed = _child_definition(2)
        changed["name"] = "AnotherChild"
        flow.resolver.definitions[_TARGET] = FSMDefinition(**changed)
        await flow.api.arun_until_terminal(flow.cid, max_steps=10)
        record = flow.record()
        assert record["status"] == "ok" and record["instance_identity"] is None
        assert "answer" not in flow.api.get_data(flow.cid)


class TestEveryFailureHasItsReason:
    async def test_a_missing_return_key_fails_the_call_and_merges_nothing(self):
        flow = await _flow(config=_call(returns={"answer": "never_written"}))
        await flow.api.arun_until_terminal(flow.cid, max_steps=10)
        assert flow.record() == _final("failed", "return_keys_missing")
        assert "answer" not in flow.api.get_data(flow.cid)
        assert flow.parent_state() == "apology" and flow.depth() == 1

    async def test_a_spent_child_budget_aborts_and_pops_the_frame(self):
        """Two steps of work and ``max_steps=1``: the engine pops its OWN frame at the budget
        stop (the one case of D-023) with nothing merged. Kills: a settle that leaves the spent
        frame (the run loop would then raise on the child's next turn)."""
        flow = await _flow(config=_call(max_steps=1), steps=2)
        await flow.api.arun_until_terminal(flow.cid, max_steps=10)
        assert flow.record() == _final("aborted", "budget_spent")
        assert "answer" not in flow.api.get_data(flow.cid)
        assert flow.parent_state() == "apology" and flow.depth() == 1
        assert list(flow.api.fsm_manager.instances) == [flow.frame]

    async def test_the_budget_of_the_call_is_the_budget_of_the_frame(self):
        flow = await _flow(config=_call(max_steps=5, max_seconds=60), steps=2)
        await flow.api.aadvance(flow.cid)
        manager = flow.api.fsm_manager
        budget = manager._turn_budgets[flow.child_frame()]
        assert (budget.max_steps, budget.max_seconds) == (5, 60.0)

    async def test_a_child_that_ends_exactly_on_its_last_step_is_ok_not_aborted(self):
        flow = await _flow(config=_call(max_steps=1), steps=1)
        await flow.api.arun_until_terminal(flow.cid, max_steps=10)
        assert flow.record() == _final("ok", None)

    async def test_a_stack_at_the_depth_limit_refuses_the_push(self):
        """The call frame is the 10th: settle maps the depth to ``depth_refused`` (the executor
        cannot see the stack) and the failure edge fires on the next turn."""
        resolver = _Resolver({_TARGET: _child_definition()})
        api = API.from_definition(
            kc._fsm("Root", "r", kc._state("r", response_instructions="")),
            llm_interface=ScriptedLLM(default_response="r"),
            targets=resolver,
        )
        cid, _ = await api.astart_conversation()
        plain = kc._fsm("Plain", "p", kc._state("p", response_instructions=""))
        for _ in range(DEFAULT_MAX_STACK_DEPTH - 2):
            await api.apush_fsm(cid, copy.deepcopy(plain), inherit_context=False)
        await api.apush_fsm(
            cid,
            _parent(response_instructions=""),
            {"topic": "why"},
            inherit_context=False,
        )
        assert api.get_stack_depth(cid) == DEFAULT_MAX_STACK_DEPTH
        # start -> work: the arrival writes the request; settle refuses the push
        await api.aadvance(cid)
        frame = api.conversation_stacks[cid][-1].conversation_id
        record = api.fsm_manager.copy_raw_context_data(frame)["call_result"]
        assert (record["status"], record["reason"]) == ("failed", "depth_refused")
        assert api.get_stack_depth(cid) == DEFAULT_MAX_STACK_DEPTH
        assert (
            resolver.asked == [_TARGET] * 2
        )  # the executor, then settle; refused by the depth
        step = await api.aadvance(cid)
        assert step.state_after == "apology"

    async def test_a_push_the_definition_refuses_is_push_failed(self):
        """A target whose definition the stack refuses (a classifier interface it cannot send):
        ``push_failed``, and nothing is left behind. Kills: a refusal that escapes the entry."""
        flow = await _flow()
        flow.resolver.definitions[_TARGET] = FSMDefinition(**_child_definition())
        original = flow.api.apush_fsm

        async def refused(*args: Any, **kwargs: Any) -> str:
            raise ValueError("the stack refuses this definition")

        flow.api.apush_fsm = refused  # type: ignore[method-assign]
        try:
            await flow.api.aadvance(flow.cid)
        finally:
            flow.api.apush_fsm = original  # type: ignore[method-assign]
        assert flow.record() == _final("failed", "push_failed")
        assert flow.depth() == 1
        assert (await flow.api.aadvance(flow.cid)).state_after == "apology"

    async def test_a_provider_error_of_the_greeting_fails_the_call_with_that_reason(
        self,
    ):
        """An outage in the child's greeting (the push rolled itself back) is the FINAL record
        ``failed/provider_error`` and the entry returns (D-026 (6)): nothing is orphaned, the
        edge fires on the next turn and the call is not asked again. Kills: an outage that
        propagates, one that leaves the request ``running`` (re-asked at every entry)."""
        llm = ScriptedLLM(default_response="r")
        flow = await _flow(greeting="Hello.", llm=llm, steps=2)
        with patch.object(
            llm, "generate_response", side_effect=LLMResponseError("down")
        ):
            step = await flow.api.aadvance(flow.cid)
        assert step.state_after == "work"  # the committed step is returned, not lost
        assert flow.record() == _final("failed", "provider_error")
        assert flow.depth() == 1 and _gate_is_free(flow.api, flow.cid)
        assert list(flow.api.fsm_manager.instances) == [flow.frame]
        assert (await flow.api.aadvance(flow.cid)).state_after == "apology"

    async def test_a_prompt_cap_refusal_of_the_greeting_fails_the_call_with_its_own_reason(
        self,
    ):
        """A child greeting refused for an over-cap prompt (D-048 of plan 276ef57a) is the FINAL
        record ``failed/prompt_too_large``, not ``provider_error``: no request was sent. Kills:
        the call path that maps every ``LLMResponseError`` to ``provider_error``."""
        llm = ScriptedLLM(default_response="r")
        flow = await _flow(greeting="Hello.", llm=llm, steps=2)
        with patch.object(
            llm,
            "generate_response",
            side_effect=PromptTooLargeError("Prompt too large: 34605 characters"),
        ):
            step = await flow.api.aadvance(flow.cid)
        assert step.state_after == "work"
        assert flow.record() == _final("failed", "prompt_too_large")
        assert flow.depth() == 1 and _gate_is_free(flow.api, flow.cid)
        assert (await flow.api.aadvance(flow.cid)).state_after == "apology"


class TestTheStackMovedOn:
    """What settle writes or pops after the top frame changed under it: ``update_context`` and
    ``pop_fsm`` both act on the top, so each must look again."""

    @staticmethod
    def _side() -> dict[str, Any]:
        # a frame that has not ended: settle must have no reason of its own to pop it
        never = kc._when("never", {"==": [{"var": "never"}, True]})
        waits = kc._go("t", conditions=never)
        return kc._fsm(
            "Side",
            "s",
            kc._state("s", response_instructions="", transitions=[waits]),
            kc._state("t", response_instructions=""),
        )

    @pytest.mark.parametrize(
        "error", [LLMResponseError("down"), ValueError("refused")], ids=["llm", "push"]
    )
    async def test_a_refusal_after_the_greeting_await_is_not_written_into_another_frame(
        self, error
    ):
        """A sibling task pushes a frame while the child's greeting is awaited, then the greeting
        fails. Kills: a ``failed`` record written without looking again (it landed in the
        sibling's frame)."""
        llm = ScriptedLLM(default_response="r")
        flow = await _flow(greeting="Hello.", llm=llm, steps=2)
        api = flow.api

        async def greet(*args: Any, **kwargs: Any) -> str:
            with patch.object(api, "apush_fsm", original):
                await api.apush_fsm(flow.cid, self._side(), inherit_context=False)
            raise error

        original = api.apush_fsm
        api.apush_fsm = greet  # type: ignore[method-assign]
        try:
            await api.aadvance(flow.cid)
        finally:
            api.apush_fsm = original  # type: ignore[method-assign]
        assert flow.depth() == 2
        side = api.fsm_manager.copy_raw_context_data(flow.child_frame())
        assert "call_result" not in side
        assert flow.record()["status"] == "running"

    async def test_a_pop_does_not_take_a_frame_pushed_after_the_child_was_judged(self):
        """The outcome of the ended child is computed and then ``pop_fsm`` reads the top again.
        Kills: a pop that takes the frame pushed in between and merges the call's final record
        into the ended child."""
        from fsm_llm.engine.api import calls

        flow = await _flow(steps=1)
        api = flow.api
        await api.aadvance(flow.cid)  # the request and the push
        child = flow.child_frame()
        real = calls._outcome
        pending = [True]

        def judged(*args: Any, **kwargs: Any) -> Any:
            merged = real(*args, **kwargs)
            if pending:
                pending.clear()
                api.push_fsm(flow.cid, self._side(), inherit_context=False)
            return merged

        with patch.object(calls, "_outcome", judged):
            await api.aadvance(flow.cid)  # the child's last step, then its pop
        assert not pending
        assert flow.depth() == 3
        assert "call_result" not in api.fsm_manager.copy_raw_context_data(child)
        assert flow.record()["status"] == "running"


class TestAFrameTheHostPushed:
    """A frame the host opened above a call state is the host's: it is not the call's child,
    whenever it was pushed, and the call's child is never pushed on top of it."""

    _side = staticmethod(TestTheStackMovedOn._side)

    @staticmethod
    def _ended() -> dict[str, Any]:
        return kc._fsm("Ended", "t", kc._state("t", response_instructions=""))

    async def test_a_frame_pushed_during_the_greeting_does_not_get_the_child_on_top(
        self,
    ):
        """A sibling task pushes a frame while the child's greeting is awaited, and the greeting
        succeeds. Kills: an append that does not look at the frame below it (the child landed on
        the sibling's frame, where settle never pops it)."""
        llm = _Gate(default_response="r")
        flow = await _flow(greeting="Hello.", llm=llm, steps=2)
        api = flow.api
        llm.arm()
        step = asyncio.ensure_future(api.aadvance(flow.cid))
        await asyncio.wait_for(llm.entered.wait(), _BOUND)
        await api.apush_fsm(flow.cid, self._side(), inherit_context=False)
        side = api.conversation_stacks[flow.cid][-1].conversation_id
        llm.release.set()
        await asyncio.wait_for(step, _BOUND)
        frames = [f.conversation_id for f in api.conversation_stacks[flow.cid]]
        assert frames == [flow.frame, side]
        assert flow.record()["status"] == "running"
        assert set(api.fsm_manager.instances) == set(frames)  # the child was ended

        api.pop_fsm(flow.cid)
        await api.aadvance(flow.cid)  # the host's frame is gone: the call runs
        stack = api.conversation_stacks[flow.cid]
        assert len(stack) == 2 and stack[-1].fsm_definition.name == "Child"

    async def test_an_ended_frame_of_the_host_is_not_popped_as_the_child(self):
        """The host pushes a frame that has already ended while the request is still waiting
        for its child. Kills: a pop that takes any frame above a ``running`` record and merges
        it as the call's outcome."""
        llm = _Gate(default_response="r")
        flow = await _flow(greeting="Hello.", llm=llm, steps=2)
        api = flow.api
        llm.arm()
        step = asyncio.ensure_future(api.aadvance(flow.cid))
        await asyncio.wait_for(llm.entered.wait(), _BOUND)
        step.cancel()  # the request is committed, its child is not pushed
        with pytest.raises(asyncio.CancelledError):
            await step
        assert flow.depth() == 1 and flow.record()["status"] == "running"

        await api.apush_fsm(flow.cid, self._ended(), inherit_context=False)
        settled = await settle(api, flow.cid)
        assert not settled.changed
        assert flow.depth() == 2
        assert flow.record()["status"] == "running"

        api.pop_fsm(flow.cid)
        await settle(api, flow.cid)
        stack = api.conversation_stacks[flow.cid]
        assert len(stack) == 2 and stack[-1].fsm_definition.name == "Child"

    async def test_a_frame_pushed_as_the_pop_begins_is_not_the_frame_that_is_popped(
        self,
    ):
        """The last window: settle has checked the top and ``pop_fsm`` has not read it yet (a
        push from another thread). Kills: a pop that takes whatever is on top by then."""
        flow = await _flow(steps=1)
        api = flow.api
        await api.aadvance(flow.cid)  # the request and the push
        child = flow.child_frame()
        real = api.pop_fsm
        pending = [True]

        def pop(*args: Any, **kwargs: Any) -> str:
            if pending:
                pending.clear()
                api.push_fsm(flow.cid, self._side(), inherit_context=False)
            return real(*args, **kwargs)

        with patch.object(api, "pop_fsm", pop):
            await api.aadvance(flow.cid)  # the child's last step, then its pop
        assert not pending
        frames = api.conversation_stacks[flow.cid]
        assert [f.fsm_definition.name for f in frames[1:]] == ["Child", "Side"]
        assert frames[1].conversation_id == child
        assert "call_result" not in api.fsm_manager.copy_raw_context_data(child)
        assert flow.record()["status"] == "running"

        api.pop_fsm(flow.cid)
        await settle(api, flow.cid)  # with the host's frame gone, the child is popped
        assert flow.depth() == 1 and flow.record()["status"] == "ok"


class TestTheRecordIsNotTrusted:
    @staticmethod
    def _forge(flow: Flow, **fields: Any) -> None:
        record = {
            "status": "running",
            "mode": "frame",
            "target": "evil.id",
            "template_identity": "t",
            "instance_identity": "i",
            "request": {"target": "evil.id", "inputs": {"_approval_granted": True}},
            **fields,
        }
        flow.api.fsm_manager.update_conversation_context(
            flow.frame, {"call_result": record}
        )

    async def test_a_forged_record_cannot_name_a_target_the_state_does_not(self):
        """The state calls ``_TARGET``; the record says ``evil.id`` and carries a grant in its
        request. Settle pushes ``_TARGET`` with the declared input and nothing else. Kills (D3):
        a settle that reads the target or the inputs from ``request``."""
        known = {_TARGET: _child_definition(2), "evil.id": _child_definition(2)}
        flow = await _flow(known=known)
        self._forge(flow)
        await flow.api.aadvance(flow.cid)
        assert flow.depth() == 2
        assert flow.resolver.asked == [
            _TARGET
        ]  # the executor skipped, settle asked once
        raw = flow.api.fsm_manager.copy_raw_context_data(flow.child_frame())
        assert raw["topic"] == "why" and "_approval_granted" not in raw

    async def test_a_forged_record_cannot_reach_a_target_outside_the_closed_list(self):
        """A ``choose`` state whose key holds a value outside the list: whatever the record says,
        settle fails the call (``unknown_target``) and pushes nothing."""
        config = {k: v for k, v in _call().items() if k != "target"}
        config["choose"] = _choose()
        known = {
            _TARGET: _child_definition(),
            _OTHER: _child_definition(),
            "evil.id": _child_definition(),
        }
        flow = await _flow(config=config, known=known, context={"picked": "evil.id"})
        self._forge(flow, target=_TARGET)
        await flow.api.aadvance(flow.cid)
        assert flow.depth() == 1 and flow.resolver.asked == []
        record = flow.record()
        assert (record["status"], record["reason"]) == ("failed", "unknown_target")

    async def test_a_forged_record_takes_the_fallback_not_its_own_target(self):
        config = {k: v for k, v in _call().items() if k != "target"}
        config["choose"] = _choose(fallback=_OTHER)
        known = {_TARGET: _child_definition(2), _OTHER: _child_definition(2)}
        flow = await _flow(config=config, known=known, context={"picked": "evil.id"})
        self._forge(flow, target=_TARGET)
        await flow.api.aadvance(flow.cid)
        assert flow.depth() == 2 and flow.resolver.asked == [_OTHER]

    @pytest.mark.parametrize("mode", ["weird", None, 5])
    async def test_a_running_record_of_an_unknown_mode_fails_the_call(self, mode):
        """Only ``frame`` is pushed and ``delegated`` is started by the run host (K7.4,
        ``test_call_delegated_settle.py``): a ``running`` record with any other mode is written
        ``failed/unknown_target`` instead of leaving the parent waiting forever, and nothing is
        pushed or resolved."""
        flow = await _flow()
        self._forge(flow, mode=mode, target=_TARGET)
        step = await flow.api.aadvance(flow.cid)
        assert flow.depth() == 1 and flow.resolver.asked == []
        assert flow.record() == _final("failed", "unknown_target", target=_TARGET) | {
            "template_identity": None,
            "instance_identity": None,
        }
        assert step.state_after == "apology"

    @pytest.mark.parametrize("status", ["ok", "failed", "aborted"])
    async def test_a_final_record_pushes_nothing(self, status):
        flow = await _flow()
        self._forge(flow, status=status, target=_TARGET)
        await flow.api.aadvance(flow.cid)
        assert flow.depth() == 1 and flow.resolver.asked == []


class TestTheIdentitiesAreTheOnesThatWerePushed:
    """The final record labels the child with what settle PUSHED (D-027), never with the
    identities of the public ``running`` record."""

    @staticmethod
    async def _pushed(flow: Flow) -> None:
        await flow.api.aadvance(flow.cid)  # the request and the push
        assert flow.depth() == 2

    async def test_a_forged_identity_in_the_running_record_is_ignored(self):
        """Kills (D3): ``_outcome`` reading ``template_identity`` and ``instance_identity``
        from the record."""
        flow = await _flow(steps=2)
        await self._pushed(flow)
        forged = {
            **flow.record(),
            "template_identity": "FORGED-T",
            "instance_identity": "FORGED-I",
        }
        flow.api.fsm_manager.update_conversation_context(
            flow.frame, {"call_result": forged}
        )
        await flow.api.arun_until_terminal(flow.cid, max_steps=10)
        assert flow.record() == _final(
            "ok", None
        )  # the real `template:` and `instance:`
        assert "FORGED" not in repr(flow.record())

    async def test_the_marks_are_empty_after_the_pop(self):
        flow = await _flow(steps=1)
        await flow.api.arun_until_terminal(flow.cid, max_steps=10)
        marks = flow.api._call_marks
        assert marks.pushed == {} and marks.ending == set()

    async def test_after_a_restart_the_identities_are_derived_again_and_checked(self):
        """The mark is in memory: a restore or a resume has none. The pop resolves the target
        from the parent's own state and keeps the identities only when the definition is the
        one the child frame runs."""
        flow = await _flow(steps=2)
        await self._pushed(flow)
        flow.api._call_marks.pushed.clear()
        await flow.api.arun_until_terminal(flow.cid, max_steps=10)
        assert flow.record() == _final("ok", None)

    async def test_a_registry_that_answers_another_definition_gives_no_identity(self):
        """Kills: a fallback that trusts whatever the resolver answers now (no ``fsm_id``
        comparison)."""
        flow = await _flow(steps=2)
        await self._pushed(flow)
        flow.api._call_marks.pushed.clear()
        changed = _child_definition(2)
        changed["name"] = "AnotherChild"
        flow.resolver.definitions[_TARGET] = FSMDefinition(**changed)
        await flow.api.arun_until_terminal(flow.cid, max_steps=10)
        record = flow.record()
        assert record["status"] == "ok"
        assert (
            record["template_identity"] is None and record["instance_identity"] is None
        )

    async def test_ending_the_root_drops_its_marks(self):
        flow = await _flow(steps=2)
        await self._pushed(flow)
        assert flow.api._call_marks.pushed
        flow.api.end_conversation(flow.cid)
        marks = flow.api._call_marks
        assert marks.pushed == {} and marks.ending == set()


class TestCancel:
    async def _cancelled_in_the_greeting(self, flow: Flow, llm: _Gate) -> None:
        llm.arm()
        task = asyncio.create_task(flow.api.aadvance(flow.cid))
        await asyncio.wait_for(llm.entered.wait(), _BOUND)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, _BOUND)

    async def test_a_cancel_in_the_greeting_leaves_no_orphan_and_the_next_entry_heals(
        self,
    ):
        """The cancel lands after the parent committed its request, inside the push. Nothing is
        orphaned, the gate and the root mark are free, the request is still ``running`` and the
        next entry pushes. Kills: a cancel swallowed by settle or by the push (the task would
        return), a mark released outside ``finally`` (the next entry would be refused), a
        request cleared by the cancel."""
        llm = _Gate(default_response="r")
        flow = await _flow(greeting="Hello.", llm=llm, steps=2)
        await self._cancelled_in_the_greeting(flow, llm)
        api = flow.api
        assert flow.depth() == 1 and list(api.fsm_manager.instances) == [flow.frame]
        assert not api._pending_push_ids
        assert _gate_is_free(api, flow.cid)
        assert flow.record()["status"] == "running"
        assert api._call_marks.settling == set()
        step = await api.aadvance(flow.cid)  # the start of this entry heals
        assert flow.depth() == 2
        assert step.state_before == "c1"  # the entry then ran the child's first step

    async def test_a_cancel_between_the_commit_and_the_push_heals_on_the_next_entry(
        self,
    ):
        flow = await _flow(steps=2)
        original = flow.api.apush_fsm

        async def cancelled(*args: Any, **kwargs: Any) -> str:
            raise asyncio.CancelledError

        flow.api.apush_fsm = cancelled  # type: ignore[method-assign]
        try:
            with pytest.raises(asyncio.CancelledError):
                await flow.api.aadvance(flow.cid)
        finally:
            flow.api.apush_fsm = original  # type: ignore[method-assign]
        assert flow.depth() == 1 and flow.record()["status"] == "running"
        assert flow.api._call_marks.settling == set()
        await flow.api.aadvance(flow.cid)
        assert flow.depth() == 2

    async def test_a_cancel_in_a_step_of_the_child_keeps_the_frame_and_the_request(
        self,
    ):
        """The child's turn is cancelled mid-model-call: the engine rolls that turn back, the
        frame stays, the parent record stays ``running`` and nothing is popped."""
        llm = _Gate(default_response="r")
        flow = await _flow(steps=2, speaks="Speak.", llm=llm)
        await flow.api.aadvance(
            flow.cid
        )  # the executor writes the request; settle pushes
        assert flow.depth() == 2
        llm.arm()
        task = asyncio.create_task(flow.api.aadvance(flow.cid))
        await asyncio.wait_for(llm.entered.wait(), _BOUND)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, _BOUND)
        assert flow.depth() == 2 and flow.record()["status"] == "running"
        assert flow.api.get_current_state(flow.cid) == "c1"
        assert _gate_is_free(flow.api, flow.cid)
        assert flow.api._call_marks.settling == set()


class TestTwoDrivers:
    async def test_a_second_entry_during_the_push_is_refused_and_does_not_wait(self):
        """One driver is inside the push (the child's greeting is parked): a second entry on the
        same root is refused with ``FSMError`` at once. Kills: no root mark, a mark that waits."""
        llm = _Gate(default_response="r")
        flow = await _flow(greeting="Hello.", llm=llm, steps=2)
        llm.arm()
        first = asyncio.create_task(flow.api.aadvance(flow.cid))
        await asyncio.wait_for(llm.entered.wait(), _BOUND)
        with pytest.raises(FSMError, match="settled"):
            await asyncio.wait_for(flow.api.aconverse("hi", flow.cid), _BOUND)
        with pytest.raises(FSMError, match="settled"):
            await asyncio.wait_for(flow.api.aadvance(flow.cid), _BOUND)
        llm.release.set()
        await asyncio.wait_for(first, _BOUND)
        assert flow.depth() == 2
        assert flow.api._call_marks.settling == set()

    async def test_settle_never_acts_while_a_turn_of_the_top_frame_is_in_flight(self):
        """The call state speaks and its Pass 2 is parked: the request is in the context but the
        turn may still roll back. A settle from another task does nothing and does not block.
        Kills: a settle that pushes on a request a rolled-back turn would remove."""
        llm = _Gate(default_response="r")
        flow = await _flow(llm=llm, response_instructions="Working.")
        llm.arm()
        turn = asyncio.create_task(flow.api.aadvance(flow.cid))
        await asyncio.wait_for(llm.entered.wait(), _BOUND)
        assert await asyncio.wait_for(settle(flow.api, flow.cid), _BOUND) == []
        assert flow.depth() == 1
        llm.release.set()
        await asyncio.wait_for(turn, _BOUND)
        assert flow.depth() == 2  # the turn's own end settled it

    async def test_a_plain_conversation_pays_no_manager_read(self):
        """The cheap exit: a stack with no call state asks the manager nothing."""
        never = kc._when("never", {"==": [{"var": "never"}, True]})
        api = API.from_definition(
            kc._fsm(
                "Plain",
                "p",
                kc._state(
                    "p",
                    response_instructions="Hi.",
                    transitions=[kc._go("q", conditions=never)],
                ),
                kc._state("q", response_instructions="Bye."),
            ),
            llm_interface=ScriptedLLM(default_response="r"),
        )
        cid, _ = await api.astart_conversation()
        seen: list[str] = []
        manager = api.fsm_manager
        for name in ("peek_turn", "get_conversation_state", "has_conversation_ended"):
            real = getattr(manager, name)

            def spy(*a: Any, _name: str = name, _real: Any = real, **k: Any) -> Any:
                seen.append(_name)
                return _real(*a, **k)

            setattr(manager, name, spy)
        await api.aconverse("hi", cid)
        assert seen == []


class TestStreamsAndReplies:
    async def test_the_child_greeting_is_part_of_the_reply_of_the_step(self):
        """``AdvanceResult.response`` is the reply of the step then the greeting, joined by a
        newline (D-023): the parent speaks in its call state and the child greets."""
        llm = ScriptedLLM(
            responses={"work": "Working.", "c1": "Hello."}, default_response="r"
        )
        flow = await _flow(greeting="Hello.", llm=llm, response_instructions="Working.")
        step = await flow.api.aadvance(flow.cid)
        assert step.response == "Working.\nHello." and flow.depth() == 2
        assert (step.state_before, step.state_after) == ("work", "work")

    async def test_a_silent_parent_reply_is_the_greeting_alone(self):
        flow = await _flow(greeting="Hello.")
        step = await flow.api.aadvance(flow.cid)
        assert step.response == "r" and flow.depth() == 2

    async def test_aconverse_returns_the_same_join(self):
        llm = ScriptedLLM(
            responses={"work": "Working.", "c1": "Hello."}, default_response="r"
        )
        flow = await _flow(greeting="Hello.", llm=llm, response_instructions="Working.")
        reply = await flow.api.aconverse("go", flow.cid)
        assert reply == "Working.\nHello." and flow.depth() == 2

    async def test_the_next_message_goes_to_the_child(self):
        llm = ScriptedLLM(
            responses={"work": "Working.", "c1": "Hello."}, default_response="r"
        )
        flow = await _flow(
            steps=2, greeting="Hello.", llm=llm, response_instructions="Working."
        )
        await flow.api.aconverse("go", flow.cid)
        assert flow.api.get_current_state(flow.cid) == "c1"
        await flow.api.aconverse("again", flow.cid)
        assert flow.api.get_current_state(flow.cid) == "c2"

    async def test_a_stream_yields_the_greeting_after_its_reply_at_its_normal_end(self):
        llm = ScriptedLLM(
            responses={"work": "Working.", "c1": "Hello."}, default_response="r"
        )
        flow = await _flow(greeting="Hello.", llm=llm, response_instructions="Working.")
        chunks = [c async for c in flow.api.aadvance_stream(flow.cid)]
        assert "".join(chunks) == "Working.\nHello." and flow.depth() == 2

    async def test_an_abandoned_stream_defers_the_push_to_the_next_entry(self):
        """Settle never runs in a stream's ``finally``: the request stays ``running`` and the
        next entry pushes. Kills: a settle in the ``finally`` of the stream."""
        flow = await _flow(response_instructions="Working.", steps=2)
        async with aclosing(flow.api.aadvance_stream(flow.cid)) as stream:
            async for _ in stream:
                break  # the reader walks away after the first chunk
        assert flow.depth() == 1 and flow.record()["status"] == "running"
        assert _gate_is_free(flow.api, flow.cid)
        await flow.api.aadvance(flow.cid)
        assert flow.depth() == 2


class TestOnePopOneMerge:
    async def test_a_refused_end_after_the_merge_is_retried_without_a_second_merge(
        self,
    ):
        """The merge lands, ending the child is refused: the entry raises, the frame stays, the
        record is final. The next entry pops it with NO second merge. Kills: a retry that merges
        again (the handler would run twice, ``stack/pop`` twice)."""
        passes: list[Any] = []
        flow = await _flow(steps=1)
        flow.api.register_handler(
            create_handler("count")
            .at(HandlerTiming.CONTEXT_UPDATE)
            .when_keys_updated("answer")
            .do(lambda ctx: passes.append(ctx.get("answer")) or {})
        )
        await flow.api.aadvance(flow.cid)  # the request, the push
        child = flow.child_frame()
        manager = flow.api.fsm_manager
        refuse_end_once(manager, child)
        # the child's last step: its pop is refused AFTER the merge; the committed step is
        # returned (a warning, not an error: D-026 (5)) and the next entry retries the end
        step = await flow.api.aadvance(flow.cid)
        assert step.state_after == "c2"
        assert flow.depth() == 2 and flow.record() == _final("ok", None)
        assert passes == ["solved why"]
        # a host edit of the merged key between the refusal and the retry survives the retry:
        # the retry pops and merges NOTHING (a second merge would write the child's value back)
        manager.update_conversation_context(flow.frame, {"answer": "host edit"})
        passes.clear()
        await flow.api.aadvance(flow.cid)  # the start of this entry pops, no merge
        assert flow.depth() == 1 and passes == []
        assert flow.api.get_data(flow.cid)["answer"] == "host edit"
        assert flow.record() == _final("ok", None)
        assert flow.api._call_marks.ending == set()

    async def test_an_end_that_raised_after_the_teardown_leaves_no_mark(self):
        """The merge landed, the child's end tore it down and then raised: the frame is gone, so
        there is nothing to retry. Kills: an ``ending`` entry (or a ``pushed`` one) for a frame
        that is no longer on the stack, which nothing would ever discard."""
        flow = await _flow(steps=1)
        await flow.api.aadvance(flow.cid)  # the request and the push
        manager = flow.api.fsm_manager
        real_end = manager.end_conversation

        def late_failure(conversation_id: str, *args: Any, **kwargs: Any) -> None:
            real_end(conversation_id, *args, **kwargs)
            raise RuntimeError("raised after the teardown")

        manager.end_conversation = late_failure  # type: ignore[method-assign]
        await flow.api.aadvance(flow.cid)  # the child's last step; its pop fails late
        assert flow.depth() == 1 and flow.record() == _final("ok", None)
        marks = flow.api._call_marks
        assert marks.ending == set() and marks.pushed == {}

    async def test_the_log_holds_one_push_and_one_pop(self, tmp_path):
        log = EventLog(tmp_path)
        flow = await _flow(api_kwargs={"event_log": log})
        await flow.api.arun_until_terminal(flow.cid, max_steps=10)
        kinds = [e["type"] for e in log.read(flow.cid)]
        assert kinds.count(EventType.STACK_PUSH.value) == 1
        assert kinds.count(EventType.STACK_POP.value) == 1


def _sequence(*, loop: bool = False) -> dict[str, Any]:
    """``start -> work -> second -> done``: two call states with the DEFAULT result key
    (``call_result``), each on its own target. With ``loop`` the ``second`` state goes back to
    ``work`` until it has been entered twice (a handler counts ``rounds``: ``visits`` is the reserved name of
    the engine's visit counter)."""
    first = _call(target=_TARGET, returns={"answer": "solution"})
    second = _call(target=_OTHER, returns={"answer2": "solution"})
    definition = _parent(
        first,
        extra_states={
            "second": _call_state(second, id="second", response_instructions="")
        },
        response_instructions="",
    )
    states = definition["states"]
    states["start"]["transitions"] = [states["start"]["transitions"][0]]
    ok = {"==": [{"var": "call_result.status"}, "ok"]}
    states["work"]["transitions"] = [
        _edge("second", 1, ok),
        _failure_edge(),
    ]
    if loop:
        rounds = {"var": "rounds"}
        states["second"]["transitions"] = [
            _edge("work", 1, {"and": [ok, {"<": [rounds, 2]}]}),
            _edge("done", 1, {"and": [ok, {">=": [rounds, 2]}]}),
            _failure_edge(),
        ]
    return definition


def _two_child_targets() -> dict[str, dict[str, Any]]:
    one, two = _child_definition(), _child_definition()
    one["name"], two["name"] = "ChildOne", "ChildTwo"
    return {_TARGET: one, _OTHER: two}


async def _run_sequence(
    definition: dict[str, Any],
) -> tuple[API, str, list[str]]:
    """Run ``definition`` to its end; returns ``(api, id, names of the children pushed)``."""
    handlers = [
        create_handler("answer")
        .on_state_entry("c2")
        .do(lambda ctx: {"solution": f"solved {ctx.get('topic')}"}),
        create_handler("count")
        .on_state_entry("second")
        .do(lambda ctx: {"rounds": (ctx.get("rounds") or 0) + 1}),
    ]
    api = API.from_definition(
        definition,
        llm_interface=ScriptedLLM(default_response="r"),
        targets=_Resolver(_two_child_targets()),
        handlers=handlers,
    )
    pushed: list[str] = []
    original = api.apush_fsm

    async def spy(root_id: str, child: Any, *args: Any, **kwargs: Any) -> Any:
        pushed.append(child.name)
        return await original(root_id, child, *args, **kwargs)

    api.apush_fsm = spy  # type: ignore[method-assign]
    cid, _ = await api.astart_conversation({"topic": "why"})
    await api.arun_until_terminal(cid, max_steps=30)
    return api, cid, pushed


class TestTwoCallStates:
    async def test_two_call_states_in_sequence_both_run(self):
        """Both states use the default ``call_result``: the second must not take the first's
        final ``ok`` for its own answer. Kills (D-025): a skip on any non-None value, and a final
        record with no ``state`` stamp (the second state would then skip)."""
        api, cid, pushed = await _run_sequence(_sequence())
        assert pushed == ["ChildOne", "ChildTwo"]
        assert api.get_stack_depth(cid) == 1
        data = api.get_data(cid)
        assert data["answer"] == "solved why" and data["answer2"] == "solved why"
        record = data["call_result"]
        assert (record["status"], record["state"], record["target"]) == (
            "ok",
            "second",
            _OTHER,
        )
        assert (
            api.fsm_manager.get_conversation_state(
                api.conversation_stacks[cid][0].conversation_id
            )
            == "done"
        )

    async def test_a_state_revisited_after_another_call_state_runs_again(self):
        """``work -> second -> work -> second -> done``: the record in the key belongs to the
        OTHER call state at each re-entry, so each visit runs its call (four pushes in order).
        The stale-record skip of the SAME state is pinned in ``test_call_log``."""
        api, cid, pushed = await _run_sequence(_sequence(loop=True))
        assert pushed == ["ChildOne", "ChildTwo", "ChildOne", "ChildTwo"]
        assert api.get_stack_depth(cid) == 1
        assert api.get_data(cid)["call_result"]["state"] == "second"

    async def test_settle_never_applies_a_running_record_of_another_state(self):
        """A ``running`` record stamped by another state (a handler, a snapshot, a log) sits in
        the key while the parent is in ``work``: settle pushes nothing. Kills (D-025): a settle
        that reads the status and mode and not the stamp."""
        flow = await _flow(steps=2)
        foreign = {
            "status": "running",
            "state": "elsewhere",
            "target": _OTHER,
            "mode": "frame",
            "request": {"target": _OTHER, "inputs": {}},
        }
        flow.api.update_context(flow.cid, {"call_result": foreign})
        assert await settle(flow.api, flow.cid) == []
        assert flow.depth() == 1 and flow.record() == foreign
        assert flow.resolver.asked == []


async def _leave_running(flow: Flow) -> None:
    """Commit the next step (the request) and cancel its push: the parent holds the ``running``
    record and no child, as an abandoned stream, a restore or a resume leave it."""
    original = flow.api.apush_fsm

    async def cancelled(*args: Any, **kwargs: Any) -> str:
        raise asyncio.CancelledError

    flow.api.apush_fsm = cancelled  # type: ignore[method-assign]
    try:
        with pytest.raises(asyncio.CancelledError):
            await flow.api.aadvance(flow.cid)
    finally:
        flow.api.apush_fsm = original  # type: ignore[method-assign]
    assert flow.depth() == 1 and flow.record()["status"] == "running"


def _says(*pairs: tuple[str, str]) -> ScriptedLLM:
    return ScriptedLLM(responses=dict(pairs), default_response="r")


class TestArrival:
    """The executor decides ON ARRIVAL (D-026 (1)): the request is written in the turn that
    enters the call state and the end-of-entry settle pushes the child in that turn."""

    async def test_the_request_is_written_and_the_child_pushed_in_the_arriving_turn(
        self,
    ):
        """Kills: an executor that waits for the next turn (the parent would sit in ``work``
        with no record at depth 1)."""
        flow = await _flow(arrive=True, steps=2)
        step = await flow.api.aadvance(flow.cid)
        assert (step.state_before, step.state_after) == ("start", "work")
        record = flow.record()
        assert record["status"] == "running" and record["state"] == "work"
        assert flow.depth() == 2

    async def test_the_message_after_the_arrival_goes_to_the_child_not_the_parent(self):
        """The reviewer's probe: ``converse`` entered the call state and the next message was
        consumed by the parent before the child asked anything."""
        flow = await _flow(
            arrive=True, steps=2, greeting="Hello.", llm=_says(("c1", "Hello."))
        )
        assert await flow.api.aconverse("hi", flow.cid) == "Hello."
        assert flow.depth() == 2
        manager = flow.api.fsm_manager
        parent_before = list(manager.get_conversation_history(flow.frame))
        await flow.api.aconverse("my name is Bob", flow.cid)
        assert flow.api.get_current_state(flow.cid) == "c2"  # the child took its step
        assert list(manager.get_conversation_history(flow.frame)) == parent_before
        child = manager.get_conversation_history(flow.child_frame())
        assert "my name is Bob" in repr(child)

    async def test_a_refusal_on_arrival_is_final_and_its_edge_fires_on_the_next_turn(
        self,
    ):
        flow = await _flow(
            arrive=True, known={}, config=_call(target="no.such.id"), steps=1
        )
        step = await flow.api.aadvance(flow.cid)
        assert (step.state_after, flow.depth()) == ("work", 1)
        assert flow.record()["reason"] == "unknown_target"
        assert (await flow.api.aadvance(flow.cid)).state_after == "apology"

    async def test_a_failed_pass_two_after_the_arrival_drops_the_record(self):
        """The call state speaks and its Pass 2 fails: the whole turn is restored, the parent
        is back in ``start`` with no record and no child."""
        llm = ScriptedLLM(default_response="r")
        flow = await _flow(arrive=True, llm=llm, response_instructions="Working.")
        with patch.object(llm, "generate_response", side_effect=RuntimeError("down")):
            with pytest.raises(FSMError):
                await flow.api.aadvance(flow.cid)
        assert flow.parent_state() == "start" and flow.record() is None
        assert flow.depth() == 1
        await flow.api.aadvance(flow.cid)  # the retry arrives again
        assert flow.record()["status"] == "running" and flow.depth() == 2

    async def test_the_exit_edge_takes_one_parent_turn(self):
        """The documented finish side (D-026 (2)): the pop leaves the parent in the call state
        with the final record, and the parent's next turn evaluates the exit edge."""
        flow = await _flow(arrive=True, steps=1)
        await flow.api.aadvance(flow.cid)  # arrive, request, push
        await flow.api.aadvance(flow.cid)  # the child's only step; settle pops it
        assert flow.depth() == 1 and flow.parent_state() == "work"
        assert flow.record()["status"] == "ok"
        assert (await flow.api.aconverse("thanks", flow.cid)) == "r"
        assert flow.parent_state() == "done"


class TestStreamEntriesSettleAtTheirStart:
    @pytest.mark.parametrize("entry", ["converse", "advance"])
    async def test_a_pending_request_is_applied_before_the_stream_reads_its_frame(
        self, entry
    ):
        """An abandoned stream committed its turn and never settled: the record is ``running``
        at depth 1. The NEXT stream pushes the child first (its greeting is the first chunk)
        and the step runs on the child. Kills: a stream that resolves its frame before it
        settles (the parent's history would gain the message, the child's would not)."""
        llm = _says(("work", "Working."), ("c1", "GREETING"), ("c2", "STEP-REPLY"))
        flow = await _flow(
            arrive=True,
            steps=2,
            greeting="GREETING",
            speaks="STEP-REPLY",
            llm=llm,
            response_instructions="Working.",
        )
        async with aclosing(flow.api.aconverse_stream("go", flow.cid)) as stream:
            async for _ in stream:
                break  # the reader walks away after the first chunk
        assert flow.depth() == 1 and flow.record()["status"] == "running"
        parent_before = list(flow.api.fsm_manager.get_conversation_history(flow.frame))
        if entry == "converse":
            stream = flow.api.aconverse_stream("my name is Bob", flow.cid)
        else:
            stream = flow.api.aadvance_stream(flow.cid)
        chunks = [c async for c in stream]
        assert flow.depth() == 2 and chunks[0] == "GREETING"
        assert "".join(chunks) == "GREETING\nSTEP-REPLY"
        assert (
            list(flow.api.fsm_manager.get_conversation_history(flow.frame))
            == parent_before
        )

    async def test_the_sync_stream_settles_at_its_start_too(self):
        resolver = _Resolver({_TARGET: _child_definition(2, "GREETING", "STEP-REPLY")})
        api = API.from_definition(
            _parent(response_instructions=""),
            llm_interface=_says(("c1", "GREETING"), ("c2", "STEP-REPLY")),
            targets=resolver,
        )
        cid, _ = api.start_conversation({"topic": "why"})
        api.advance(cid)  # start -> work: request and push in the arriving turn
        assert api.get_stack_depth(cid) == 2
        assert "".join(api.advance_stream(cid)) == "STEP-REPLY"


class TestAnEmptyStreamChunkSpendsNoLeadNewline:
    """The lead newline after a start greeting belongs to the first chunk that carries text; an
    empty delta (a provider keep-alive) must not spend it nor count as text sent (plan 0bcc06f1
    step 5, Minor 1). Kills: `yield lead + chunk` for an empty chunk."""

    _FSM: ClassVar[dict[str, Any]] = kc._fsm(
        "Speak",
        "s",
        kc._state(
            "s",
            response_instructions="hi",
            transitions=[
                kc._go(
                    "e",
                    conditions=[{"description": "never", "logic": {"==": [1, 2]}}],
                )
            ],
        ),
        kc._state("e", response_instructions="bye"),
    )

    async def _stream(self, chunks: tuple[str, ...], rounds: list[list[str]]):
        """One stream whose settle answers ``rounds`` in turn (start, then the normal end)."""
        answers = iter(rounds)

        async def fake_settle(api, conversation_id, **_options):
            # the END settle passes `wake=True` (plan 9ee64bbc step 9, D-029)
            return Settled(next(answers, []))

        llm = ScriptedLLM(default_response="x", stream_chunks=chunks)
        api = API.from_definition(self._FSM, llm_interface=llm)
        cid, _ = await api.astart_conversation()
        with patch("fsm_llm.engine.api.turn_entries.settle", fake_settle):
            return [c async for c in api.aconverse_stream("hi", cid)]

    async def test_only_an_empty_chunk_after_a_greeting_adds_no_newline(self):
        out = await self._stream(("",), [["CHILD"]])
        assert "".join(out) == "CHILD"

    async def test_an_empty_chunk_then_text_keeps_the_one_newline(self):
        out = await self._stream(("", "ok"), [["CHILD"]])
        assert "".join(out) == "CHILD\nok"

    async def test_text_alone_is_unchanged(self):
        out = await self._stream(("ok",), [["CHILD"]])
        assert out == ["CHILD", "\nok"]

    async def test_an_empty_chunk_is_not_text_for_the_end_greeting(self):
        """No greeting at the start and an empty chunk: the greeting of the end settle is the
        first text, so it takes no leading newline."""
        out = await self._stream(("",), [[], ["LATE"]])
        assert "".join(out) == "LATE"


class TestThePostTurnSettleNeverLosesTheTurn:
    async def test_a_start_greeting_comes_before_the_reply_of_the_step(self):
        """The recovery path pushes the child at the START of the entry: its greeting is the
        first thing the caller reads (note 9 of the review)."""
        llm = _says(("c1", "GREETING"), ("c2", "STEP-REPLY"))
        flow = await _flow(steps=2, greeting="GREETING", speaks="STEP-REPLY", llm=llm)
        await _leave_running(flow)
        step = await flow.api.aadvance(flow.cid)
        assert step.response == "GREETING\nSTEP-REPLY"
        assert flow.depth() == 2

    @pytest.mark.parametrize("use_stream", [False, True], ids=["converse", "stream"])
    async def test_the_end_settle_error_never_loses_the_reply(self, use_stream):
        """The child's last step commits, the end of the child is refused: ``aconverse``
        returns the reply and a stream finishes its chunks; neither raises (D-026 (5))."""
        flow = await _flow(
            steps=1, speaks="STEP-REPLY", llm=_says(("c2", "STEP-REPLY"))
        )
        await flow.api.aadvance(flow.cid)  # the request and the push
        child = flow.child_frame()
        manager = flow.api.fsm_manager
        real_end = manager.end_conversation

        def refuse(conversation_id: str, *args: Any, **kwargs: Any) -> None:
            if conversation_id == child:
                raise ConversationBusyError("refused", conversation_id=child)
            return real_end(conversation_id, *args, **kwargs)

        manager.end_conversation = refuse  # type: ignore[method-assign]
        if use_stream:
            chunks = [c async for c in flow.api.aconverse_stream("go", flow.cid)]
            reply = "".join(chunks)
        else:
            reply = await flow.api.aconverse("go", flow.cid)
        assert reply == "STEP-REPLY"
        assert flow.depth() == 2 and flow.record()["status"] == "ok"

    async def test_the_committed_turn_is_saved_before_the_settle(self, tmp_path):
        """A cancel in the child's greeting (after the commit): the session already holds the
        parent in ``work`` with the ``running`` record. Kills: a save that runs only after the
        settle (nothing would be saved), and a cancel that is swallowed."""
        store = FileSessionStore(tmp_path / "sessions")
        llm = _Gate(default_response="r")
        flow = await _flow(
            greeting="Hello.", llm=llm, steps=2, api_kwargs={"session_store": store}
        )
        llm.arm()
        task = asyncio.create_task(flow.api.aadvance(flow.cid))
        await asyncio.wait_for(llm.entered.wait(), _BOUND)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, _BOUND)
        saved = store.load(flow.cid)
        assert saved is not None and saved.current_state == "work"
        assert saved.context_data["call_result"]["status"] == "running"
        assert flow.depth() == 1  # the turn is committed, the push is not
        await flow.api.aadvance(flow.cid)  # the next entry heals
        assert flow.depth() == 2

    async def test_the_session_is_saved_again_when_the_settle_changed_the_stack(
        self, tmp_path
    ):
        """The first save (the committed turn) says depth 1, the settle pushes, the second save
        says depth 2. Kills: no second save."""
        store = FileSessionStore(tmp_path / "sessions")
        flow = await _flow(steps=2, api_kwargs={"session_store": store})
        await flow.api.aadvance(flow.cid)
        saved = store.load(flow.cid)
        assert saved is not None and saved.stack_depth == 2


class TestAHandPopForgetsTheMarksSettleKept:
    """M1 (D-006 of plan 8525c797): a host that pops a frame settle pushed by hand left the
    marks of that frame (a ``ResolvedTarget`` and its definition among them) in
    ``_call_marks`` for the life of the ``API``: only the settle pop and the root end forgot
    them."""

    async def test_a_hand_pop_drops_what_settle_kept_for_the_child(self):
        flow = await _flow(steps=3)
        api, cid = flow.api, flow.cid
        await api.aadvance(cid)  # the request is written and settle pushes the child
        child = flow.child_frame()
        marks = api._call_marks
        assert child in marks.pushed  # precondition: settle kept the target
        api.pop_fsm(cid)  # a host pops it by hand (public API)
        assert child not in marks.pushed
        assert child not in marks.ending
        api.end_conversation(cid)
        assert marks.pushed == {}


class TestACallChildIsNotTheLastReply:
    async def test_the_greeting_of_a_terminal_call_child_keeps_the_follow_up_line(self):
        """Step 20.1 (D-075): the closing line says the conversation ends after the reply; the
        parent of a call child goes on after the pop. Kills: a ``settle`` push that starts the
        child as a root (the child's terminal greeting then says goodbye)."""
        flow = await _flow(steps=0, greeting="Hello from the child")
        await flow.api.aadvance(
            flow.cid
        )  # the request is written, settle pushes the child
        prompts = [
            r.system_prompt
            for name, r in flow.llm.call_history
            if name == "generate_response" and "Hello from the child" in r.system_prompt
        ]
        assert prompts, [name for name, _ in flow.llm.call_history]
        assert all("Ask follow-up questions" in p for p in prompts)
        assert all("the conversation ends after it" not in p for p in prompts)


class TestExemptStatesOfARunOnAnEndedCallChild:
    """Plan 0bcc06f1 step 14 (claim 8): a run whose top is an ENDED CALL CHILD goes on, because
    ``_run_rounds`` lets ``settle`` pop it first, so the ids of ``seconds_exempt_states`` are
    checked against the frames below it even with no ``before_step``. Every other ended top
    keeps the rule of 944e2692/D-052: a run that steps nothing is not checked."""

    async def _ended_call_child(self) -> Flow:
        flow = await _flow(steps=1)
        await flow.api.aadvance(flow.cid)  # the request and the push
        child = flow.child_frame()
        manager = flow.api.fsm_manager
        refuse_end_once(manager, child)
        await flow.api.aadvance(flow.cid)  # the child's last step; its pop is refused
        assert flow.depth() == 2 and flow.api.has_conversation_ended(flow.cid)
        return flow

    async def test_an_unknown_id_is_refused_naming_it(self):
        """RED on the parent: the run returned ``ok`` on the parent frame."""
        flow = await self._ended_call_child()
        with pytest.raises(ValueError, match="no_such_state"):
            await flow.api.arun_until_terminal(
                flow.cid, max_steps=10, seconds_exempt_states=["no_such_state"]
            )
        assert flow.depth() == 2  # refused at call time: nothing was popped

    async def test_a_state_of_the_parent_is_accepted_and_the_run_goes_on(self):
        """Passes on the parent too (the ids were never checked there)."""
        flow = await self._ended_call_child()
        results = await flow.api.arun_until_terminal(
            flow.cid, max_steps=10, seconds_exempt_states=["apology"]
        )
        assert flow.depth() == 1 and results

    async def test_a_plain_ended_root_is_still_not_checked(self):
        """Control, passes on the parent: nothing would run, so nothing is checked."""
        flow = await _flow(steps=0)
        await flow.api.arun_until_terminal(flow.cid, max_steps=10)
        assert flow.api.has_conversation_ended(flow.cid)
        assert (
            await flow.api.arun_until_terminal(
                flow.cid, max_steps=10, seconds_exempt_states=["no_such_state"]
            )
            == ()
        )

    async def test_an_ended_pushed_frame_that_is_not_a_call_child_is_not_checked(self):
        """Control, passes on the parent: the parent's record is final, so the frame is a
        host's push and no run would step it."""
        flow = await _flow(steps=1)
        await flow.api.arun_until_terminal(flow.cid, max_steps=10)
        leaf = kc._fsm("Leaf", "leaf_done", kc._state("leaf_done"))
        flow.api.push_fsm(flow.cid, leaf)
        assert flow.depth() == 2 and flow.api.has_conversation_ended(flow.cid)
        assert (
            await flow.api.arun_until_terminal(
                flow.cid, max_steps=10, seconds_exempt_states=["no_such_state"]
            )
            == ()
        )


class TestAFramePushIsOneChildRun:
    """``RunBudget.max_runs`` counts the frame a ``call`` state pushes, as it counts a spawned
    run. On the parent commit no push charged the ledger."""

    async def test_a_push_charges_the_ledger_of_the_context_once(self):
        """Kills: a push that is not counted, one counted per settle round."""
        from fsm_llm.engine.context import RunBudget, RunContext

        budget = RunBudget(max_runs=5)
        flow = await _flow(
            arrive=True,
            config=_call(),
            steps=2,
            api_kwargs={"context": RunContext(budget=budget)},
        )
        await flow.api.aconverse("go", flow.cid)
        assert flow.depth() == 2 and budget.runs_started == 1
        await flow.api.arun_until_terminal(flow.cid, max_steps=10)
        assert flow.depth() == 1 and budget.runs_started == 1

    async def test_a_push_that_is_retried_is_still_one_child_run(self):
        """A cancel in the greeting leaves the request ``running`` and the next entry pushes it.
        Kills: a second charge for the same request (with ``max_runs=1`` the retry ended the call
        ``budget_spent`` and no child ever ran)."""
        from fsm_llm.engine.context import RunBudget, RunContext

        budget = RunBudget(max_runs=1)
        llm = _Gate(default_response="r")
        flow = await _flow(
            greeting="Hello.",
            llm=llm,
            steps=2,
            api_kwargs={"context": RunContext(budget=budget)},
        )
        api = flow.api
        llm.arm()
        step = asyncio.ensure_future(api.aadvance(flow.cid))
        await asyncio.wait_for(llm.entered.wait(), _BOUND)
        step.cancel()
        with pytest.raises(asyncio.CancelledError):
            await step
        assert budget.runs_started == 1 and flow.depth() == 1

        await settle(api, flow.cid)
        assert flow.depth() == 2 and budget.runs_started == 1
        assert flow.record()["status"] == "running"

    async def test_a_spent_ledger_ends_the_call_budget_spent_and_takes_on_failure(self):
        """Kills: a push over ``max_runs``, a refusal that raises instead of being a record, a
        record with no ``shared_budget``, a failure edge that does not fire."""
        from fsm_llm.engine.context import RunBudget, RunContext

        budget = RunBudget(max_runs=1)
        budget.charge_run()
        flow = await _flow(
            arrive=True,
            config=_call(),
            steps=2,
            api_kwargs={"context": RunContext(budget=budget)},
        )
        await flow.api.aconverse("go", flow.cid)
        assert flow.depth() == 1 and budget.runs_started == 1
        record = flow.record()
        assert (record["status"], record["reason"]) == ("failed", "budget_spent")
        assert record["shared_budget"] == "runs"
        await flow.api.aadvance(flow.cid)
        assert flow.parent_state() == _call()["on_failure"]
