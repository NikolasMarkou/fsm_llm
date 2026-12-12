"""The workflow half of the request rows: one workflow per step type that drives a model or pauses.

``AutoStep``, ``ConditionStep`` and ``RetryStep`` over plain actions are already run by the run
context parity golden and the monitor workflow presets; they are not repeated here (``RetryStep``
appears once more, around a model step).

Interface contract: ``workflow_rows() -> dict[str, Callable[[Path], dict]]``, rows named
``workflow/<case>`` in the shape of ``request_rows_corpus``: ``requests`` and ``result`` (status,
error, history, hooks and public context of the instance) or ``error``. The two helpers every row
of both modules is built with live here: ``model_rows(calls)`` and ``recorded(body)``.

No row depends on a clock: the timer has a zero delay, the wait is ended by an event, and the
parallel step has one model branch, so requests have one order.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any

from tests import run_context_rig as rig

#: rows whose steps make no model request
NO_MODEL = ("workflow/switch", "workflow/api", "workflow/timer")


def model_rows(calls: list[tuple[str, Any]]) -> list[dict[str, str]]:
    """``rig.request_row`` of every ``(call, request model)``, in call order."""
    return [
        rig.request_row(call, json.loads(request.model_dump_json()))
        for call, request in calls
    ]


def recorded(body: Callable[[], dict[str, Any]]) -> dict[str, Any]:
    """``body`` as plain data, under the frozen date; an error is data, never propagated."""
    with rig.frozen_today():
        try:
            return rig.plain(body())
        except Exception as exc:
            return {"error": rig.error_of(exc)}


def _llm_double(**kwargs: Any) -> Any:
    from fsm_llm.testing import ScriptedLLM

    kwargs.setdefault("default_response", "verdict: approve")
    return ScriptedLLM(**kwargs)


def _ask(step_id: str, llm: Any, next_step_id: str = "", **kwargs: Any) -> Any:
    from fsm_llm.workflows import llm_step

    return llm_step(
        step_id,
        step_id,
        llm,
        "Judge the claim: {claim}",
        context_mapping={"claim": "claim"},
        output_mapping={"verdict": r"verdict: (\w+)"},
        next_step_id=next_step_id,
        **kwargs,
    )


def _flow(first: Any, *rest: Any) -> Any:
    from fsm_llm.workflows import create_workflow

    workflow = create_workflow("flow", "flow")
    workflow.with_initial_step(first)
    for step in rest:
        workflow.with_step(step)
    return workflow


def _note(step_id: str, value: str) -> Any:
    from fsm_llm.workflows import auto_step

    return auto_step(step_id, step_id, "", action=lambda ctx: {"took": value})


def _run(
    definition: Any,
    context: dict[str, Any],
    after_start: Callable[[Any, str], Any] | None = None,
) -> dict[str, Any]:
    return recorded(
        lambda: {
            "result": rig.run_async(
                rig._run_workflow(definition, context, 20, after_start)
            )
        }
    )


def _with_double(
    build: Callable[[Any], Any],
    context: dict[str, Any],
    after_start: Callable[[Any, str], Any] | None = None,
) -> dict[str, Any]:
    llm = _llm_double()
    record = _run(build(llm), context, after_start)
    record["requests"] = model_rows(llm.call_history)
    return record


_CLAIM = {"claim": "water boils at 100 C"}


def _llm_row(work_dir: Path) -> dict[str, Any]:
    return _with_double(lambda llm: _flow(_ask("ask", llm)), dict(_CLAIM))


def _parallel_row(work_dir: Path) -> dict[str, Any]:
    from fsm_llm.workflows import ParallelStep

    def build(llm: Any) -> Any:
        both = ParallelStep(
            step_id="both",
            name="both",
            steps=[_ask("ask", llm), _note("note", "branch")],
            next_step_id="",
        )
        return _flow(both)

    return _with_double(build, dict(_CLAIM))


def _retry_row(work_dir: Path) -> dict[str, Any]:
    from fsm_llm.core.definitions import LLMResponseError
    from fsm_llm.testing import ScriptedLLM
    from fsm_llm.workflows import retry_step

    class FailsOnce(ScriptedLLM):
        def generate_response(self, request: Any) -> Any:
            response = super().generate_response(request)
            if len(self.call_history) == 1:
                raise LLMResponseError("the first call fails")
            return response

    llm = FailsOnce(default_response="verdict: approve")
    step = retry_step(
        "again", "again", _ask("ask", llm), max_retries=2, backoff_factor=0.0
    )
    record = _run(_flow(step), dict(_CLAIM))
    record["requests"] = model_rows(llm.call_history)
    return record


def _wait_row(work_dir: Path) -> dict[str, Any]:
    from fsm_llm.workflows import WorkflowEvent, wait_event_step

    async def deliver(engine: Any, instance_id: str) -> None:
        await engine.process_event(
            WorkflowEvent(
                event_type="claim_arrived",
                payload={"text": "ice floats on water"},
                instance_id=instance_id,
            )
        )

    def build(llm: Any) -> Any:
        wait = wait_event_step("wait", "wait", "claim_arrived", "ask")
        wait.config.event_mapping = {"claim": "text"}
        return _flow(wait, _ask("ask", llm))

    return _with_double(build, {}, deliver)


def _timer_row(work_dir: Path) -> dict[str, Any]:
    from fsm_llm.workflows import TimerStep, WorkflowStatus

    async def expire(engine: Any, instance_id: str) -> None:
        # Wait for the END of the run, never for the end of the wait: the instance is RUNNING again as
        # soon as the timer fires, while the step after it still runs on a worker thread, and how far
        # it got when this poll looks depends on the platform (Windows 3.11 reads it half done).
        for _ in range(2000):
            if engine.get_instance(instance_id).status == WorkflowStatus.COMPLETED:
                return
            await asyncio.sleep(0.001)
        raise AssertionError("the zero delay timer never ran the workflow to its end")

    timer = TimerStep(step_id="pause", name="pause", delay_seconds=0, next_step_id="n")
    record = _run(_flow(timer, _note("n", "after the timer")), {}, expire)
    record["requests"] = []
    return record


def _switch_row(work_dir: Path) -> dict[str, Any]:
    from fsm_llm.workflows import switch_step

    switch = switch_step(
        "route", "route", "intent", {"buy": "buy", "browse": "browse"}, "other"
    )
    steps = [_note(name, name) for name in ("buy", "browse", "other")]
    record = _run(_flow(switch, *steps), {"intent": "browse"})
    record["requests"] = []
    return record


def _api_row(work_dir: Path) -> dict[str, Any]:
    from fsm_llm.workflows import api_step

    def lookup(**params: Any) -> dict[str, Any]:
        return {"user": {"name": f"user {params['number']}"}}

    call = api_step(
        "call",
        "call",
        lookup,
        "ok",
        "bad",
        input_mapping={"number": "number"},
        output_mapping={"name": "user.name"},
    )
    record = _run(_flow(call, _note("ok", "ok"), _note("bad", "bad")), {"number": 7})
    record["requests"] = []
    return record


def _conversation_row(work_dir: Path) -> dict[str, Any]:
    from fsm_llm.workflows import conversation_step
    from tests.test_fsm_llm.event_log_parity_cells import Provider, patched
    from tests.test_fsm_llm_synthesis.conftest import good_fsm

    class Answering(Provider):
        """The parity provider, answering the field extraction of a turn with a message."""

        def _route(self, kwargs: dict[str, Any]) -> str:
            asked = str(kwargs["messages"][0]["content"])
            if not asked.startswith("Extract the field 'answer'"):
                return super()._route(kwargs)
            return json.dumps(
                {"field_name": "answer", "value": "42", "confidence": 0.9}
            )

    provider = Answering()
    step = conversation_step(
        "talk",
        "talk",
        fsm_definition=good_fsm(),
        model="gpt-4o",
        auto_messages=["the answer is 42"],
        context_mapping={"collected": "answer"},
    )
    with patched(provider):
        record = _run(_flow(step), {})
    record["requests"] = [
        rig.request_row("completion", json.loads(json.dumps(sent, default=str)))
        for sent in provider.received
    ]
    return record


def _agent_row(pattern: str, work_dir: Path) -> dict[str, Any]:
    from fsm_llm.agents import Agent
    from fsm_llm.workflows import agent_step
    from tests import pattern_runs as pr

    model = pr.ScriptedModel()
    # the pattern id: the step reads an `Agent` result (`RunResult`); the request bytes are the golden's
    agent = Agent(pattern, pr._tools(many=True), max_iterations=5, llm_interface=model)
    step = agent_step(
        "work",
        "work",
        agent,
        task_template="Look up {topic}",
        context_mapping={"found": "answer"},
    )
    record = _run(_flow(step), {"topic": "the boiling point"})
    record["requests"] = [rig.request_row(c, r) for c, r in model.log]
    return record


def _executable_row(work_dir: Path) -> dict[str, Any]:
    from fsm_llm.core.verify.executable import read_envelope as parse_executable
    from fsm_llm.engine.context import RunContext
    from fsm_llm.engine.executables import ExecutableRegistry
    from fsm_llm.workflows.executable import workflow_adapter

    document = rig._workflow_document(1)
    document["contract"] = {"inputs": ["topic"], "outputs": ["answer"]}
    document["requires"]["executables"] = ["demo"]
    document["body"]["steps"]["s1"] = {
        "type": "ExecutableStep",
        "step_id": "s1",
        "name": "s1",
        "target": "demo",
        "inputs": {"topic": "topic"},
        "returns": {"answer": "result"},
    }
    llm = _llm_double(extraction_data={"result": "42"}, default_response="r")

    def body() -> dict[str, Any]:
        registry = ExecutableRegistry()
        registry.add_document(rig._fsm_documents()["short"])
        run = workflow_adapter(parse_executable(document)).run(
            {"topic": "t"},
            context=RunContext(llm_interface=llm, registry=registry),
        )
        return {"result": run.model_dump()}

    record = recorded(body)
    record["requests"] = model_rows(llm.call_history)
    return record


def workflow_rows() -> dict[str, Callable[[Path], dict[str, Any]]]:
    """Row name to its run."""
    return {
        "workflow/llm": _llm_row,
        "workflow/conversation": _conversation_row,
        "workflow/agent_react": partial(_agent_row, "react"),
        "workflow/agent_plan_execute": partial(_agent_row, "plan_execute"),
        "workflow/executable": _executable_row,
        "workflow/parallel": _parallel_row,
        "workflow/retry": _retry_row,
        "workflow/wait_event": _wait_row,
        "workflow/timer": _timer_row,
        "workflow/switch": _switch_row,
        "workflow/api": _api_row,
    }
