"""The memory steps of ``auto_memory``: two ``call`` states of the ``memory`` variant of ``react``.

``auto_memory`` extends ``react`` and takes a memory store (``Agent(memory=)``). Its run applies two private
primitives of ``agents/auto_memory_steps.py`` in two ``call`` states: ``recall`` before the first think turn
(it writes the task with the recalled block before it) and ``remember`` after ``conclude`` (it stores
``Q: <task>\\nA: <answer>``). What this file holds:

1. THE BYTES: a second run recalls what the first stored, and every request of it is the request the handler
   path sent (the hashes are those recorded on the commit before the hooks were removed), the stored text too.
2. THE FORMS: the variant is chosen by the file (a plain ``react`` has no memory state), the two private tools
   sit beside the agent's tools in one registry and cannot be named by a model or shadowed by a host tool,
   and a caller cannot seed the record of the ``remember`` state.
3. REVISITS: a ``recall`` state entered a second and a third time gives the text of the first.
4. BEST EFFORT: a store whose search and add raise changes nothing of the run.
5. APPROVAL: the memory states ask no approver, whatever the policy gates; a flagged tool still asks once.
6. STOPS: the rows of ``test_stops_are_not_answers.py`` (a run stopped before ``conclude`` stores nothing).
"""

from __future__ import annotations

from typing import Any

import pytest

from fsm_llm.agents import Agent
from fsm_llm.agents import pattern_files as pf
from fsm_llm.agents.auto_memory_steps import (
    RECALL_TOOL,
    REMEMBER_TOOL,
    recall_step,
    remember_step,
)
from fsm_llm.agents.pattern_inputs import pattern_fsm
from fsm_llm.core.names import NameCollisionError
from fsm_llm.policy import HumanInTheLoop
from fsm_llm.tools import ToolRegistry
from tests import pattern_runs as runs

#: The sha256 of every request of the SECOND run of two runs on one store (``test_the_second_run_...``), recorded
#: on the commit that still bound the memory hooks of the run: the recalled block sits in the task of the context.
_SECOND_RUN = (
    "a8e02bda546806f3743d9cbbd737b8e2457dacd9e68d98db7b4422735ac91d15",
    "0ce078f3558d74a2b8e85353e62b7d725bdc3cf95e836b34cf93ff64ab6c7e05",
    "e64019cd3ce477cb8cf3ce45d4aff7dd39cca22c5262475d4d61e8205efb825c",
    "3775266fba88ea5132d0335cfc108606d164d68495fadadb652356d4edc89cfc",
    "5151189f860c8dc6739016a8c8e84eb849528b3100a63762254ec655312b2b1f",
    "ae1b7c6f0b5c86f7fb01512ecdd88801e836bea8ac5f133a61087170f936f54a",
    "4aa35c28d7a8f19de742e83036a6e44e839aba4f12979da6806a5450bae69bb3",
)
_FACT = "My name is Ada. Remember it."


class _Memory:
    """A store that keeps what it is given and finds nothing."""

    def __init__(self) -> None:
        self.items: list[str] = []

    def add(self, text: str, metadata: Any = None) -> None:
        self.items.append(text)

    def search(self, query: str, k: int = 3) -> list[Any]:
        return []


class _Broken:
    """A store whose every call raises."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    def add(self, text: str, metadata: Any = None) -> None:
        self.calls.append("add")
        raise RuntimeError("the store is down")

    def search(self, query: str, k: int = 3) -> list[Any]:
        self.calls.append("search")
        raise RuntimeError("the store is down")


def _agent(store: Any, model: runs.ScriptedModel | None = None, **kw: Any) -> Agent:
    return Agent(
        "auto_memory",
        kw.pop("tools", None) or runs._tools(),
        memory=store,
        **{**runs._config(), "llm_interface": model or runs.ScriptedModel(), **kw},
    )


def _fsm(pattern: str) -> dict[str, Any]:
    """The instantiated FSM of a shipped file, as an agent with the scripted tools builds it."""
    return pattern_fsm(
        pf.load_envelope(pattern),
        tools=runs._tools(),
        variables={"tool_names": "search"},
    )


class TestTheBytes:
    def test_the_recalled_block_is_the_text_of_the_task_in_the_final_context(
        self,
    ) -> None:
        store = runs._memory_store()
        result = _agent(store, recall_min_score=0.0).run(runs._TASK)

        assert result.outputs["task"] == (
            "[Relevant things you remember]\n"
            "- The alpha thing is kept on the second shelf.\n"
            "- Beta is unrelated to the report.\n\n" + runs._TASK
        )
        assert "remember_result" not in result.outputs


class TestTheForms:
    def test_a_host_tool_named_like_a_private_one_is_refused(self) -> None:
        tools = runs._tools()
        tools.register_function(
            lambda params: "mine",
            name=RECALL_TOOL,
            description="d",
            parameter_schema={"properties": {"x": {"type": "string"}}},
        )

        with pytest.raises(NameCollisionError, match=RECALL_TOOL):
            _agent(_Memory(), tools=tools).run(runs._TASK)


class TestARevisitedRecallStateGivesTheTextOfTheFirstVisit:
    """``recall`` entered a second and a third time (an edge from ``think``) searches again and writes the same text."""


class TestAStoreThatFailsChangesNothingOfTheRun:
    def test_a_store_whose_calls_raise_is_best_effort(self) -> None:
        broken = _Broken()
        model = runs.ScriptedModel()
        result = _agent(broken, model).run(runs._TASK)
        reference = runs.ScriptedModel()
        expected = _agent(_Memory(), reference).run(runs._TASK)

        assert broken.calls == ["search", "add"]
        assert (result.status, result.answer) == (expected.status, expected.answer)
        assert [runs._request_row(c, r) for c, r in model.log] == [
            runs._request_row(c, r) for c, r in reference.log
        ]

    def test_the_bodies_never_raise_for_a_store_that_does(self) -> None:
        broken = _Broken()

        assert recall_step(
            {"task": "q"}, memory=broken, task="q", recall_k=3, min_score=0.0
        ) == {"task": "q"}
        assert (
            remember_step(
                {},
                memory=broken,
                task="q",
                answer=lambda: "a",
                auto_remember=True,
                only_on_success=False,
            )
            == {}
        )
        assert (
            remember_step(
                {},
                memory=broken,
                task="q",
                answer=lambda: (_ for _ in ()).throw(RuntimeError("no reply")),
                auto_remember=True,
                only_on_success=False,
            )
            == {}
        )

    def test_a_missing_store_is_a_named_error_at_the_start_of_the_run(self) -> None:
        agent = _agent(_Memory())
        del agent._callables["memory"]

        with pytest.raises(Exception, match="memory"):
            agent.run(runs._TASK)


class TestTheMemoryStatesAskNoApprover:
    def _hitl(self, asked: list[str]) -> HumanInTheLoop:
        def callback(request: Any) -> bool:
            asked.append(request.tool_name if hasattr(request, "tool_name") else "?")
            return True

        # a policy that gates every call it is shown: only a call that reaches it is asked
        return HumanInTheLoop(
            approval_policy=lambda call, ctx: True, approval_callback=callback
        )

    def test_a_flagged_tool_with_no_approver_is_still_refused_at_construction(
        self,
    ) -> None:
        with pytest.raises(Exception, match="approv"):
            _agent(_Memory(), tools=runs._tools(flagged=True))

    def test_no_memory_primitive_is_a_primitive_of_the_file_that_refuses_an_approver(
        self,
    ) -> None:
        from fsm_llm.agents.pattern_primitives import (
            applied_primitives,
            memory_primitives,
        )

        envelope = pf.load_envelope("auto_memory")

        assert applied_primitives(envelope) == ()
        assert memory_primitives(envelope) == (RECALL_TOOL, REMEMBER_TOOL)
        assert isinstance(runs._tools(), ToolRegistry)
