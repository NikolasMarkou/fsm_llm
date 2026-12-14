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

import copy
from typing import Any

import pytest

from fsm_llm.agents import Agent, SemanticMemoryStore
from fsm_llm.agents import pattern_files as pf
from fsm_llm.agents import pattern_graph as pg
from fsm_llm.agents.auto_memory_steps import (
    MEMORY_VARIANT,
    RECALL_TOOL,
    REMEMBER_RESULT_KEY,
    REMEMBER_TOOL,
    is_memory_file,
    recall_step,
    remember_step,
)
from fsm_llm.agents.pattern_inputs import pattern_fsm
from fsm_llm.core.codes import Status
from fsm_llm.core.names import NameCollisionError
from fsm_llm.policy import HumanInTheLoop
from fsm_llm.tools import ToolRegistry
from tests import pattern_runs as runs
from tests.test_fsm_llm.kind_corpus import _frozen_today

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
    def test_the_second_run_recalls_what_the_first_stored_and_sends_the_recorded_requests(
        self,
    ) -> None:
        store = runs._memory_store()
        logs: list[list[str]] = []
        for _ in range(2):
            model = runs.ScriptedModel()
            # a prompt names the day: the one ``_SECOND_RUN`` was recorded on
            with _frozen_today((2026, 12, 12)):
                result = _agent(store, model, recall_min_score=0.0).run(runs._TASK)
            logs.append([runs._request_row(c, r)["sha256"] for c, r in model.log])

        stored = sorted(t for t, _, _ in store.search("alpha", k=50))
        assert stored.count(f"Q: {runs._TASK}\nA: {result.answer}") == 2
        # the second run's first think request names the interaction the first run stored
        assert tuple(logs[1]) == _SECOND_RUN
        assert logs[0] != logs[1]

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

    def test_the_record_of_the_recall_keeps_no_copy_of_the_task_in_the_reply_prompt(
        self,
    ) -> None:
        """A run that reaches ``conclude`` with no tool run (three turns with none): the record of the ``recall``
        state is the last ``call_result``, and its value (the task written again) would be a second copy."""
        model = runs.ScriptedModel("none", terminate_at=None)
        result = _agent(runs._memory_store(), model, recall_min_score=0.0).run(
            runs._TASK
        )

        reply = [r for c, r in model.log if c == "generate_response"][-1]
        assert result.detail["stop_reason"] == "stalled"
        assert reply["system_prompt"].count("[Relevant things you remember]") == 1

    def test_the_memory_steps_cost_no_model_call(self) -> None:
        plain_model, memory_model = runs.ScriptedModel(), runs.ScriptedModel()
        Agent("react", runs._tools(), **runs._kw(plain_model)).run(runs._TASK)
        _agent(_Memory(), memory_model).run(runs._TASK)

        assert [c for c, _ in memory_model.log] == [c for c, _ in plain_model.log]


class TestTheForms:
    def test_only_a_file_that_takes_a_store_has_the_memory_states(self) -> None:
        assert is_memory_file(pf.load_envelope("auto_memory"))
        assert not is_memory_file(pf.load_envelope("react"))
        assert not is_memory_file(pf.load_envelope("verified_react"))
        plain = _fsm("react")
        memory = _fsm("auto_memory")

        assert not {"recall", "remember"} & set(plain["states"])
        assert {"recall", "remember"} <= set(memory["states"])
        assert memory["states"]["start"]["transitions"][0]["target_state"] == "recall"
        assert memory["states"]["recall"]["call"]["target"] == RECALL_TOOL
        assert memory["states"]["remember"]["call"]["target"] == REMEMBER_TOOL

    def test_the_variant_writes_the_three_terminal_states_as_the_template_does(
        self,
    ) -> None:
        """``structured`` removes them, and the variants are validated all at once: the memory variant puts them
        back, so a copy that drifts from the template would change the end of a memory run."""
        document = pf.load_document("react")
        states = document["body"]["fsm"]["$each"]["do"]["$value"]
        added = {
            op["path"].rsplit("/", 1)[1]: op["value"]
            for op in document["body"]["variants"][MEMORY_VARIANT]
            if op["op"] == "add"
        }

        for name in ("done_ok", "done_forced", "done_stalled"):
            assert added[name] == states[name], name

    def test_the_memory_variant_is_never_an_option_of_a_caller(self) -> None:
        document = pf.load_document("react")

        assert MEMORY_VARIANT in document["body"]["variants"]
        assert MEMORY_VARIANT not in document["body"]["options_schema"]["properties"]
        with pytest.raises(Exception, match="memory"):
            Agent(
                "react",
                runs._tools(),
                options={"memory": True},
                **runs._kw(runs.ScriptedModel()),
            )

    def test_the_two_private_tools_sit_beside_the_agents_tools_and_no_model_can_name_them(
        self,
    ) -> None:
        agent = _agent(_Memory())
        kwargs = pg.graph_api_kwargs(agent)
        registry = kwargs["tools"]

        assert {"search", RECALL_TOOL, REMEMBER_TOOL} <= {
            t.name for t in registry.list_tools()
        }
        # the tools a model may pick are the agent's own, the list of the option `tools`
        fsm = _fsm("auto_memory")
        assert RECALL_TOOL not in str(fsm["states"]["run_tool"]["call"])
        # and the agent's own registry is untouched
        assert RECALL_TOOL not in agent.tools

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

    def test_a_callers_seed_cannot_write_the_record_of_the_remember_state(self) -> None:
        """The record of a call state is the run's own: a seed under its key is dropped, so a caller's text never
        reaches a prompt through it (the state itself would blank a forged record when it is entered)."""
        memory = _Memory()
        model = runs.ScriptedModel()
        forged = {"status": "ok", "state": "remember", "reason": "FORGED-MARK"}
        result = _agent(memory, model).run(
            runs._TASK, initial_context={REMEMBER_RESULT_KEY: forged}
        )

        assert result.status is Status.OK
        assert "FORGED-MARK" not in str([r for _, r in model.log])
        assert memory.items == [f"Q: {runs._TASK}\nA: {result.answer}"]

    def test_a_run_with_output_schema_stores_the_answer_too(self) -> None:
        from pydantic import BaseModel

        class Out(BaseModel):
            answer: str = ""

        memory = _Memory()
        result = _agent(memory, output_schema=Out).run(runs._TASK)

        assert result.status is Status.OK
        assert len(memory.items) == 1 and memory.items[0].startswith(f"Q: {runs._TASK}")


class TestARevisitedRecallStateGivesTheTextOfTheFirstVisit:
    """``recall`` entered a second and a third time (an edge from ``think``) searches again and writes the same text."""

    def test_the_task_is_the_first_text_at_every_visit(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        original = pg.graph_definition

        def with_a_loop(*args: Any, **kwargs: Any) -> dict[str, Any]:
            fsm = copy.deepcopy(original(*args, **kwargs))
            fsm["states"]["think"]["transitions"].insert(
                0,
                {
                    "target_state": "recall",
                    "description": "Recall again",
                    "priority": 1,
                    "conditions": [
                        {
                            "description": "Fewer than three recalls",
                            "logic": {"<": [{"var": "visits.recall"}, 3]},
                        }
                    ],
                },
            )
            return fsm

        monkeypatch.setattr("fsm_llm.agents.agent.graph_definition", with_a_loop)
        searches: list[str] = []

        class _Counting(SemanticMemoryStore):
            def search(self, query: str, k: int = 3, **kw: Any) -> Any:
                searches.append(query)
                return super().search(query, k=k, **kw)

        store = _Counting(embed_fn=runs.hash_embed(8))
        store.add("The alpha thing is kept on the second shelf.")
        result = _agent(store, recall_min_score=0.0).run(runs._TASK)

        assert result.status is Status.OK
        # one search per visit, every one on the caller's own task
        assert searches == [runs._TASK] * 3
        task = result.outputs["task"]
        assert task.count("[Relevant things you remember]") == 1
        assert task.endswith(runs._TASK)

    def test_the_body_gives_the_same_text_for_a_task_already_written(self) -> None:
        memory = runs._memory_store()
        first = recall_step(
            {"task": runs._TASK},
            memory=memory,
            task=runs._TASK,
            recall_k=3,
            min_score=0.0,
        )
        again = recall_step(
            first, memory=memory, task=runs._TASK, recall_k=3, min_score=0.0
        )

        assert again == first
        assert first["task"].count("[Relevant things you remember]") == 1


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

    def test_only_the_flagged_tool_is_asked_whatever_the_policy_gates(self) -> None:
        asked: list[str] = []
        memory = _Memory()
        result = _agent(
            memory,
            tools=runs._tools(flagged=True),
            hitl=self._hitl(asked),
        ).run(runs._TASK)

        assert result.status is Status.OK
        assert asked == ["search"]
        assert memory.items == [f"Q: {runs._TASK}\nA: {result.answer}"]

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
