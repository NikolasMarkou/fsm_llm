"""The workflow builder: Python sugar that writes an FSM and the tools its states apply.

A workflow is no engine of its own. ``Workflow`` collects steps and ``build`` writes a
definition plus a ``ToolRegistry``; ``API`` runs them (one evaluator). A step over a Python
function is a ``call`` state applying that function as a primitive: ``takes`` are the context
keys it is called with (its parameter names) and ``gives`` the keys of the dict it returns.
A step function takes no other input and writes no other key.

Interface contract:

- ``Workflow(name, description="")``. Every method below adds one state and returns the
  workflow; an id is an ASCII identifier, unique in the flow, and ``END`` or ``FAILED`` name
  the two terminal states. A step with no ``next`` goes to the step declared after it, the
  last one to ``END``. ``build`` raises ``WorkflowDefinitionError`` for a bad id, an unknown
  target and anything the FSM loader refuses, and runs nothing.
- ``step(id, fn, takes, gives, next, when, on_error, retries, timeout_seconds,
  requires_approval, after)``: *fn* (sync or ``async``) as a primitive. ``when`` is a list of
  ``(JsonLogic, target)`` tried in order before ``next``. A failed call (the function raised,
  timed out, or returned no key of ``gives``) is retried *retries* times with no delay, then
  goes to ``on_error`` (default ``FAILED``).
- ``branch(id, cases, default)``: no call; the first true ``(JsonLogic, target)`` wins.
- ``switch(id, key, cases, default)``: ``branch`` on the value of context key *key*.
- ``assign(id, values, next)``: ``set`` of the state (context key to JsonLogic expression).
- ``parallel(id, parts, next, on_error)``: *parts* are ``(id, fn, takes, gives)``, run at
  once; each part's keys are merged when all succeeded.
- ``wait(id, notice, correlation_key, gives, next, on_error)``: suspends until
  ``API.notify``; ``gives`` maps a context key to ``value`` or ``value.<field>``.
- ``call(id, target, takes, gives, next, on_error)``: a ``call`` to an executable of the
  host's registry (``API(targets=)``) or a tool; ``gives`` maps a context key to an output.
- ``state(id, spec)``: any FSM state as a dict (an ``llm`` state, an extraction).
- ``after=`` on any step switches the flow to dependency order: steps run in waves, a wave of
  several function steps as one ``parallel`` state.
- ``build() -> (definition, tools)``; ``api(**api_kwargs) -> API``; ``run(context,
  max_steps, **api_kwargs) -> RunResult`` runs a flow to its end (a flow that suspends at a
  ``wait`` returns ``running``: use ``api()`` to notify it). A flow no state of which calls a
  model needs none.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

from fsm_llm import API
from fsm_llm.constants import has_internal_prefix
from fsm_llm.core.codes import Reason, Status
from fsm_llm.core.definitions import (
    FSMDefinition,
    LLMResponseError,
    ResponseGenerationRequest,
    ResponseGenerationResponse,
)
from fsm_llm.core.results import RunResult
from fsm_llm.llm import LLMInterface
from fsm_llm.tools import ToolRegistry

from .exceptions import WorkflowDefinitionError

__all__ = ["END", "FAILED", "Workflow"]

#: The terminal state of a flow that finished, and of one that did not.
END = "end"
FAILED = "failed"
#: The steps a run takes at most when the caller names no bound.
DEFAULT_MAX_STEPS = 1000

_Step = dict[str, Any]


class _NoModel(LLMInterface):
    """The interface of a flow that asks no model: any request is a failure."""

    model = "none"

    def generate_response(
        self, request: ResponseGenerationRequest
    ) -> ResponseGenerationResponse:
        raise LLMResponseError("this workflow was run with no model")


def _edge(target: str, priority: int, logic: Any = None) -> dict[str, Any]:
    edge: dict[str, Any] = {
        "target_state": target,
        "description": f"to {target}",
        "priority": priority,
    }
    if logic is not None:
        edge["conditions"] = [{"description": f"to {target}", "logic": logic}]
    return edge


def _status_is(result_key: str, *statuses: str) -> dict[str, Any]:
    return {"in": [{"var": f"{result_key}.status"}, list(statuses)]}


class Workflow:
    """A flow of steps, written as an FSM. See the module docstring."""

    def __init__(self, name: str, description: str = "") -> None:
        self.name = name
        self.description = description or name
        self._steps: dict[str, _Step] = {}
        self._tools = ToolRegistry()

    # -- steps ----------------------------------------------------------------------------

    def step(
        self,
        id: str,
        fn: Callable[..., Any],
        *,
        takes: Sequence[str] = (),
        gives: Sequence[str] = (),
        next: str | None = None,
        when: Sequence[tuple[Any, str]] = (),
        on_error: str = FAILED,
        retries: int = 0,
        timeout_seconds: float | None = None,
        requires_approval: bool = False,
        after: Sequence[str] = (),
    ) -> Workflow:
        self._function(id, fn, takes, timeout_seconds, requires_approval)
        return self._add(
            id,
            kind="call",
            call={"target": id, "inputs": list(takes)},
            returns={key: f"value.{key}" for key in gives},
            next=next,
            when=list(when),
            on_error=on_error,
            retries=retries,
            after=after,
        )

    def call(
        self,
        id: str,
        target: str,
        *,
        takes: Sequence[str] | Mapping[str, Any] = (),
        gives: Mapping[str, str] | None = None,
        next: str | None = None,
        when: Sequence[tuple[Any, str]] = (),
        on_error: str = FAILED,
        retries: int = 0,
        after: Sequence[str] = (),
    ) -> Workflow:
        inputs = dict(takes) if isinstance(takes, Mapping) else list(takes)
        return self._add(
            id,
            kind="call",
            call={"target": target, "inputs": inputs},
            returns=dict(gives or {}),
            next=next,
            when=list(when),
            on_error=on_error,
            retries=retries,
            after=after,
        )

    def parallel(
        self,
        id: str,
        parts: Sequence[tuple[str, Callable[..., Any], Sequence[str], Sequence[str]]],
        *,
        next: str | None = None,
        on_error: str = FAILED,
        after: Sequence[str] = (),
    ) -> Workflow:
        for part, fn, takes, _ in parts:
            self._function(part, fn, takes, None, False)
        return self._add(
            id,
            kind="parallel",
            parts=[(part, list(takes), list(gives)) for part, _, takes, gives in parts],
            next=next,
            on_error=on_error,
            after=after,
        )

    def branch(
        self,
        id: str,
        cases: Sequence[tuple[Any, str]],
        default: str | None = None,
        *,
        after: Sequence[str] = (),
    ) -> Workflow:
        return self._add(id, kind="pure", when=list(cases), next=default, after=after)

    def switch(
        self,
        id: str,
        key: str,
        cases: Mapping[Any, str],
        default: str | None = None,
        *,
        after: Sequence[str] = (),
    ) -> Workflow:
        when = [
            ({"==": [{"var": key}, value]}, target) for value, target in cases.items()
        ]
        return self.branch(id, when, default, after=after)

    def assign(
        self,
        id: str,
        values: Mapping[str, Any],
        *,
        next: str | None = None,
        after: Sequence[str] = (),
    ) -> Workflow:
        return self._add(id, kind="pure", set=dict(values), next=next, after=after)

    def wait(
        self,
        id: str,
        notice: str,
        *,
        correlation_key: str,
        gives: Mapping[str, str] | None = None,
        next: str | None = None,
        on_error: str = FAILED,
        after: Sequence[str] = (),
    ) -> Workflow:
        return self._add(
            id,
            kind="wait",
            wait={"notice": notice, "correlation_key": correlation_key},
            returns=dict(gives or {}),
            next=next,
            on_error=on_error,
            after=after,
        )

    def state(
        self, id: str, spec: Mapping[str, Any], *, after: Sequence[str] = ()
    ) -> Workflow:
        """A state written by hand. With no ``transitions`` it goes to the next step."""
        return self._add(id, kind="raw", spec=dict(spec), after=after)

    def _add(self, id: str, **step: Any) -> Workflow:
        if not (isinstance(id, str) and id.isascii() and id.isidentifier()):
            raise WorkflowDefinitionError(f"a step id is an identifier, got {id!r}")
        if id in self._steps or id in (END, FAILED):
            raise WorkflowDefinitionError(f"step id {id!r} is already taken")
        step["after"] = list(step.get("after") or ())
        self._steps[id] = step
        return self

    def _function(
        self,
        name: str,
        fn: Callable[..., Any],
        takes: Sequence[str],
        timeout_seconds: float | None,
        requires_approval: bool,
    ) -> None:
        if not callable(fn):
            raise WorkflowDefinitionError(f"step {name!r} needs a function")
        self._tools.register_function(
            fn,
            name=name,
            description=f"Step {name} of workflow {self.name}",
            # any value: the step names its keys, the function judges their types
            parameter_schema={
                "type": "object",
                "properties": {key: {} for key in takes},
                "required": list(takes),
            },
            timeout_seconds=timeout_seconds,
            requires_approval=requires_approval,
        )

    # -- the graph ------------------------------------------------------------------------

    def build(self) -> tuple[dict[str, Any], ToolRegistry]:
        """The FSM of the flow and the tools its states apply."""
        if not self._steps:
            raise WorkflowDefinitionError(f"workflow {self.name!r} has no step")
        steps, order = self._ordered()
        states: dict[str, Any] = {}
        handler_only: set[str] = set()
        for index, id in enumerate(order):
            step = steps[id]
            following = order[index + 1] if index + 1 < len(order) else END
            states.update(self._states(id, step, following))
            if step["kind"] == "wait":
                handler_only.add(step["wait"]["correlation_key"])
        reached = {
            edge["target_state"]
            for state in states.values()
            for edge in state.get("transitions", ())
        }
        for name, status in ((END, Status.OK), (FAILED, Status.FAILED)):
            if name in reached:
                states[name] = self._terminal(name, {"status": status.value})
        definition: dict[str, Any] = {
            "name": self.name,
            "description": self.description,
            "initial_state": order[0],
            "version": "5.0",
            "states": states,
        }
        if handler_only:
            definition["handler_only_keys"] = sorted(handler_only)
        if unknown := sorted(reached - set(states)):
            raise WorkflowDefinitionError(f"unknown step(s) {unknown}")
        try:
            FSMDefinition.model_validate(definition)
        except ValueError as error:
            raise WorkflowDefinitionError(
                f"workflow {self.name!r} is not a valid FSM: {error}"
            ) from error
        return definition, self._tools

    def _ordered(self) -> tuple[dict[str, _Step], list[str]]:
        """The steps and their order: as declared, or by ``after`` in waves."""
        if not any(step["after"] for step in self._steps.values()):
            return self._steps, list(self._steps)
        steps = dict(self._steps)
        pending = {id: set(step["after"]) for id, step in steps.items()}
        if missing := sorted(set().union(*pending.values()) - set(steps)):
            raise WorkflowDefinitionError(f"after= names unknown step(s) {missing}")
        order: list[str] = []
        done: set[str] = set()
        while pending:
            wave = [id for id, needs in pending.items() if needs <= done]
            if not wave:
                raise WorkflowDefinitionError(f"after= has a cycle in {list(pending)}")
            for id in wave:
                del pending[id]
            done.update(wave)
            if len(wave) == 1:
                order.append(wave[0])
                continue
            if any(steps[id]["kind"] != "call" or steps[id]["when"] for id in wave):
                raise WorkflowDefinitionError(
                    f"the steps {wave} are ready together: only plain function steps "
                    "can run at once"
                )
            name = "_".join(("wave", *wave))[:60]
            steps[name] = {
                "kind": "parallel",
                "parts": [
                    (id, steps[id]["call"]["inputs"], list(steps[id]["returns"]))
                    for id in wave
                ],
                "next": None,
                "on_error": FAILED,
                "after": [],
            }
            order.append(name)
        return steps, order

    def _states(self, id: str, step: _Step, following: str) -> dict[str, Any]:
        """The state of *step*, and for a ``parallel`` the state that merges its parts."""
        if step["kind"] == "raw":
            spec = {"id": id, "description": id, "purpose": id, **step["spec"]}
            spec.setdefault("transitions", [_edge(following, 100)])
            return {id: spec}
        state = self._silent(id)
        onward = step["next"] or following
        more: dict[str, Any] = {}
        if step["kind"] == "parallel":
            merged = f"{id}_merged"
            values = {
                key: {"var": f"{id}_result_all.{position}.value.{key}"}
                for position, (_, _, gives) in enumerate(step["parts"])
                for key in gives
            }
            if values:
                more[merged] = {
                    **self._silent(merged),
                    "set": values,
                    "transitions": [_edge(onward, 100)],
                }
                onward = merged
        result = f"{id}_result"
        error = step.get("on_error", FAILED)
        succeeded = None
        edges: list[dict[str, Any]] = []
        if step["kind"] == "pure":
            if "set" in step:
                state["set"] = step["set"]
        else:
            succeeded = _status_is(result, Status.OK.value)
            failed = _status_is(result, Status.FAILED.value, Status.ABORTED.value)
            if retries := step.get("retries"):
                again = {"and": [failed, {"<=": [{"var": f"visits.{id}"}, retries]}]}
                edges.append(_edge(id, 10, again))
            state[step["kind"]] = self._form(step, result, error)
            edges.append(_edge(error, 900, failed))
        for position, (logic, target) in enumerate(step.get("when", ())):
            guard = logic if succeeded is None else {"and": [succeeded, logic]}
            edges.append(_edge(target, 100 + position, guard))
        edges.append(_edge(onward, 800, succeeded))
        state["transitions"] = edges
        return {id: state, **more}

    @staticmethod
    def _form(step: _Step, result: str, error: str) -> dict[str, Any]:
        """The ``call``, ``parallel`` or ``wait`` form of *step*."""
        shared = {"on_failure": error, "result_key": result}
        if step["kind"] == "parallel":
            branches = [
                {"target": part, "inputs": takes} for part, takes, _ in step["parts"]
            ]
            return {
                "branches": branches,
                "returns": {f"{result}_all": "value"},
                **shared,
            }
        form = {**step[step["kind"]], **shared}
        if step["returns"]:
            form["returns"] = step["returns"]
        return form

    @staticmethod
    def _silent(id: str) -> dict[str, Any]:
        """A state that asks no model and says nothing."""
        return {
            "id": id,
            "description": id,
            "purpose": id,
            "response_instructions": "",
        }

    def _terminal(self, id: str, result: dict[str, Any]) -> dict[str, Any]:
        return {**self._silent(id), "result": result}

    # -- running --------------------------------------------------------------------------

    def api(self, **api_kwargs: Any) -> API:
        """An ``API`` of the flow with its tools (and *api_kwargs*)."""
        definition, tools = self.build()
        if not (api_kwargs.get("llm_interface") or api_kwargs.get("model")):
            api_kwargs["llm_interface"] = _NoModel()
        api_kwargs.setdefault("tools", tools)
        return API.from_definition(definition, **api_kwargs)

    def _reason(self, outputs: Mapping[str, Any]) -> Reason | None:
        """Why the last step that did not succeed failed, read from its record."""
        for id in reversed(list(self._steps)):
            record = outputs.get(f"{id}_result")
            if isinstance(record, dict) and record.get("status") != Status.OK.value:
                reason = record.get("reason")
                return None if reason is None else Reason(reason)
        return None

    def run(
        self,
        context: Mapping[str, Any] | None = None,
        *,
        max_steps: int = DEFAULT_MAX_STEPS,
        max_seconds: float | None = None,
        **api_kwargs: Any,
    ) -> RunResult:
        """Run the flow to its end over *context* and end the conversation."""
        api = self.api(**api_kwargs)
        try:
            conversation_id, _ = api.start_conversation(dict(context or {}))
            api.run_until_terminal(
                conversation_id, max_steps=max_steps, max_seconds=max_seconds
            )
            state = api.get_current_state(conversation_id)
            outputs = {
                key: value
                for key, value in api.get_data(conversation_id).items()
                if not has_internal_prefix(key)
            }
            suspended = api.get_suspension(conversation_id)
            if suspended is not None:
                return RunResult(
                    status=Status.RUNNING, reason=suspended, outputs=outputs
                )
            if state == END:
                return RunResult(status=Status.OK, outputs=outputs)
            return RunResult(
                status=Status.FAILED, reason=self._reason(outputs), outputs=outputs
            )
        finally:
            api.close()
