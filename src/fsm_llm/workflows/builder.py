"""The workflow builder: Python sugar that writes an FSM and the tools its states apply.

A workflow is no engine of its own. ``Workflow`` collects steps and ``build`` writes a
definition plus a ``ToolRegistry``; ``API`` runs them (one evaluator). A step over a Python
function is a ``call`` state applying that function as a primitive: ``takes`` are the context
keys it is called with (its parameter names) and ``gives`` the keys of the dict it returns.
A step function takes no other input and writes no other key. It is registered as the tool
``step_<id>``, so no step id selects a target of the host's registry.

Every ``Workflow`` method that adds a step returns the workflow; one that raises adds
nothing. An id is an ASCII identifier, unique in the flow; ``END`` and ``FAILED`` name the
two terminal states. A step with no ``next`` goes to the step declared after it, the last one
to ``END``. ``after=`` switches the flow to dependency order: steps ready together are one
``parallel`` state (a wave).
"""

from __future__ import annotations

from collections.abc import Callable, Container, Mapping, Sequence
from typing import TYPE_CHECKING, Any

from fsm_llm import API
from fsm_llm.core.codes import Reason, Status
from fsm_llm.core.definitions import (
    FSMDefinition,
    LLMResponseError,
    ResponseGenerationRequest,
    ResponseGenerationResponse,
    RunBudgetExceededError,
)
from fsm_llm.core.definitions.call_chain import edge, silent_state, status_in
from fsm_llm.core.names import NameCollisionError
from fsm_llm.core.results import RunResult
from fsm_llm.core.state_kinds import kind_of
from fsm_llm.engine.api.suspension import run_suspension
from fsm_llm.llm import LLMInterface, ModelNotConfiguredError, resolve_model
from fsm_llm.llm.failures import reason_of_llm_error
from fsm_llm.runtime.filtering import visible_outputs
from fsm_llm.tools import ToolRegistry

from .exceptions import WorkflowDefinitionError

if TYPE_CHECKING:
    from fsm_llm.engine.executables.adapters import GraphExecutable

__all__ = ["END", "FAILED", "Workflow"]

#: The terminal state of a flow that finished, and of one that did not.
END = "end"
FAILED = "failed"
#: The steps a run takes at most when the caller names no bound.
DEFAULT_MAX_STEPS = 1000
# The priorities of the edges of a step, lowest wins: a retry, then its `when` cases (this
# number and up), the way onward, the failure.
RETRY_PRIORITY = 10
WHEN_PRIORITY = 100
ONWARD_PRIORITY = 800
ERROR_PRIORITY = 900
# A spent wait deadline goes to `on_timeout` before the way onward and the failure edge, which
# the same record (`failed/budget_spent`) also passes.
TIMEOUT_PRIORITY = 50
# Never register a step function under its bare id: a `call` resolves a frame before a tool, so a step named like a host target would run that target.
#: The tool of a function step is ``step_<id>``.
STEP_TOOL_PREFIX = "step_"
# What a step may set that a wave (one `parallel` state) cannot keep, with its default.
_WAVE_DROPS: dict[str, Any] = {
    "retries": 0,
    "on_error": FAILED,
    "next": None,
    "when": [],
    "approval": False,
}
# The fields of a conversation that make the model extract: a flow with none needs no model.
_EXTRACTS = (
    "extraction_instructions",
    "required_context_keys",
    "field_extractions",
    "classification_extractions",
)

_Step = dict[str, Any]
_Part = (
    tuple[str, Callable[..., Any], Sequence[str], Sequence[str]]
    | tuple[str, Callable[..., Any], Sequence[str], Sequence[str], float | None]
)


class _NoModel(LLMInterface):
    """The interface of a flow that asks no model: any request is a failure."""

    model = "none"

    def generate_response(
        self, request: ResponseGenerationRequest
    ) -> ResponseGenerationResponse:
        raise LLMResponseError("this workflow was run with no model")


def _tool_name(id: str) -> str:
    return f"{STEP_TOOL_PREFIX}{id}"


def _asks_a_model(
    definition: Mapping[str, Any], tools: Container[str], frames: bool
) -> bool:
    """True when a state of *definition* answers or extracts, or (with *frames*: the host
    gave a registry) a ``call`` names a target that is no tool, a pattern that may ask the
    model by itself. A silent state does neither."""
    for state in definition["states"].values():
        call, form = state.get("call"), state.get("conversation")
        if (
            state.get("llm")
            or (
                form
                and (
                    (form.get("response_instructions") != "" and not form.get("say"))
                    or any(form.get(field) for field in _EXTRACTS)
                )
            )
            or (frames and call is not None and call.get("target") not in tools)
        ):
            return True
    return False


class Workflow:
    """A flow of steps, written as an FSM (the common rules are in the module docstring)."""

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
        """*fn* (sync or ``async``) as a primitive, called with the context keys *takes*.

        ``when`` is a list of ``(JsonLogic, target)`` tried in order before ``next``.
        A failed call (the function raised, timed out, or returned no key of
        *gives*) is retried *retries* times with no delay, for each entry into the
        step, then goes to ``on_error``.
        """
        staged = ToolRegistry()
        self._function(staged, id, fn, takes, timeout_seconds, requires_approval)
        return self._add(
            id,
            staged,
            kind="call",
            call={"target": _tool_name(id), "inputs": list(takes)},
            returns={key: f"value.{key}" for key in gives},
            next=next,
            when=list(when),
            on_error=on_error,
            retries=retries,
            approval=requires_approval,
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
        """A ``call`` to an executable of the host's registry (``API(targets=)``) or
        a tool (``API(tools=)``); *gives* maps a context key to an output of the target.

        A pattern that holds a tool is asked under the approver of its own agent: a
        flow with an approver cannot call it.
        """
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
        parts: Sequence[_Part],
        *,
        next: str | None = None,
        on_error: str = FAILED,
        after: Sequence[str] = (),
    ) -> Workflow:
        """Run *parts* at once: each is ``(id, fn, takes, gives)`` or the same with a
        fifth ``timeout_seconds``.

        Each part's keys are merged when all succeeded; a part that returns no key
        of its ``gives`` fails the step, as it does a ``step``.
        """
        staged = ToolRegistry()
        for part, fn, takes, _, *limit in parts:
            self._function(staged, part, fn, takes, limit[0] if limit else None, False)
        return self._add(
            id,
            staged,
            kind="parallel",
            parts=[
                (_tool_name(part), list(takes), {k: f"value.{k}" for k in gives})
                for part, _, takes, gives, *_ in parts
            ],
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
        """No call: the first true ``(JsonLogic, target)`` of *cases* wins, else *default*."""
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
        """``branch`` on the value of context key *key*: *cases* maps a value to a target."""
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
        """Set context keys: *values* maps a key to a JsonLogic expression."""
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
        timeout_seconds: float | None = None,
        on_timeout: str | None = None,
        after: Sequence[str] = (),
    ) -> Workflow:
        """Suspend until ``API.notify`` sends *notice*; *gives* maps a context key to
        ``value`` or ``value.<field>``.

        The correlation key is handler-only, so no step gives it: give another key
        and ``assign`` it. ``timeout_seconds`` and ``on_timeout`` (both or neither;
        a step id) end the wait ``failed/budget_spent`` once that long passed,
        checked when the run is touched (a notify, a run loop, ``Runner.expire``),
        and go to ``on_timeout`` instead of ``on_error``.
        """
        timeout = {"timeout_seconds": timeout_seconds, "on_timeout": on_timeout}
        return self._add(
            id,
            kind="wait",
            wait={
                "notice": notice,
                "correlation_key": correlation_key,
                **{k: v for k, v in timeout.items() if v is not None},
            },
            returns=dict(gives or {}),
            next=next,
            on_error=on_error,
            after=after,
        )

    def state(
        self, id: str, spec: Mapping[str, Any], *, after: Sequence[str] = ()
    ) -> Workflow:
        """Any FSM state as a dict (an ``llm`` state, an extraction). With no
        ``transitions`` it goes to the next step."""
        return self._add(id, kind="raw", spec=dict(spec), after=after)

    def _add(
        self, id: str, staged: ToolRegistry | None = None, /, **step: Any
    ) -> Workflow:
        if not (isinstance(id, str) and id.isascii() and id.isidentifier()):
            raise WorkflowDefinitionError(f"a step id is an identifier, got {id!r}")
        if id in self._steps or id in (END, FAILED):
            raise WorkflowDefinitionError(f"step id {id!r} is already taken")
        step["after"] = list(step.get("after") or ())
        tools = staged.list_tools() if staged else []
        for tool in tools:
            if tool.name in self._tools:
                raise WorkflowDefinitionError(
                    f"tool name {tool.name!r} is already taken"
                )
        # nothing below can raise: the call adds its tools and its step, or neither
        for tool in tools:
            self._tools.register(tool)
        self._steps[id] = step
        return self

    def _function(
        self,
        staged: ToolRegistry,
        name: str,
        fn: Callable[..., Any],
        takes: Sequence[str],
        timeout_seconds: float | None,
        requires_approval: bool,
    ) -> None:
        if not callable(fn):
            raise WorkflowDefinitionError(f"step {name!r} needs a function")
        if _tool_name(name) in staged:
            raise WorkflowDefinitionError(f"part id {name!r} is already taken")
        staged.register_function(
            fn,
            name=_tool_name(name),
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
        """The FSM of the flow and the tools its states apply; it runs nothing.

        Raises ``WorkflowDefinitionError`` for a flow with no step, an unknown
        target or ``after=`` id, an ``after=`` cycle, anything the FSM loader
        refuses, a state of the builder's own (``<id>_merged``, ``<id>_retry``,
        ``wave_<ids>``) that a step of that name would replace, and a step in a
        wave that is no call, sets ``next``, ``when``, ``on_error``, ``retries`` or
        ``requires_approval`` (the form would drop them) or gives anything but
        ``value`` or ``value.<field>``.
        """
        if not self._steps:
            raise WorkflowDefinitionError(f"workflow {self.name!r} has no step")
        steps, order = self._ordered()
        states: dict[str, Any] = {}
        handler_only: set[str] = set()
        for index, id in enumerate(order):
            step = steps[id]
            following = order[index + 1] if index + 1 < len(order) else END
            for name, state in self._states(id, step, following).items():
                if name in states or name in (END, FAILED):
                    raise WorkflowDefinitionError(
                        f"step id {name!r} is already taken (the builder writes a state "
                        f"of that name for {id!r})"
                    )
                states[name] = state
            if step["kind"] == "wait":
                handler_only.add(step["wait"]["correlation_key"])
        reached = {
            edge["target_state"]
            for state in states.values()
            for edge in state.get("transitions", ())
        }
        for name, status in ((END, Status.OK), (FAILED, Status.FAILED)):
            if name in reached:
                states[name] = silent_state(name, result={"status": status.value})
        definition: dict[str, Any] = {
            "name": self.name,
            "description": self.description,
            "initial_state": order[0],
            "version": "6.0",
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
            name = "_".join(("wave", *wave))[:60]
            if name in steps:
                raise WorkflowDefinitionError(
                    f"step id {name!r} is already taken (the builder writes a state of "
                    f"that name for the wave {wave})"
                )
            steps[name] = {
                "kind": "parallel",
                "parts": [self._wave_part(id, steps[id], wave) for id in wave],
                "next": None,
                "on_error": FAILED,
                "after": [],
            }
            order.append(name)
        return steps, order

    @staticmethod
    def _wave_part(
        id: str, step: _Step, wave: Sequence[str]
    ) -> tuple[str, Any, dict[str, str]]:
        """``(target, inputs, returns)`` of *step* as a branch of the wave, or a refusal."""
        dropped = [
            name for name, kept in _WAVE_DROPS.items() if step.get(name, kept) != kept
        ]
        if step["kind"] != "call" or dropped:
            what = f"sets {dropped}" if dropped else f"is a {step['kind']} step"
            raise WorkflowDefinitionError(
                f"step {id!r} cannot join the wave {list(wave)}: it {what}, and the steps "
                "ready together run as one `parallel` state, which keeps none of that "
                "(only function and tool steps can run at once)"
            )
        if bad := [
            o
            for o in step["returns"].values()
            if o != "value" and not o.startswith("value.")
        ]:
            raise WorkflowDefinitionError(
                f"step {id!r} cannot join the wave {list(wave)}: a branch gives "
                f"'value' or 'value.<field>', not {bad}"
            )
        return step["call"]["target"], step["call"]["inputs"], dict(step["returns"])

    def _states(self, id: str, step: _Step, following: str) -> dict[str, Any]:
        """The state of *step*, and the states the builder writes for it: for a ``parallel``
        the one that merges its parts, for a step with ``retries`` the one that counts them."""
        if step["kind"] == "raw":
            spec = {"id": id, "description": id, **step["spec"]}
            if isinstance(form := spec.get("conversation"), dict):
                spec["conversation"] = {"purpose": id, **form}
            spec.setdefault("transitions", [edge(following, WHEN_PRIORITY)])
            return {id: spec}
        state = silent_state(id)
        onward = step["next"] or following
        more: dict[str, Any] = {}
        result = f"{id}_result"
        error = step.get("on_error", FAILED)
        succeeded = None
        edges: list[dict[str, Any]] = []
        if step["kind"] == "pure":
            if "set" in step:
                state["set"] = step["set"]
        else:
            ok = status_in(result, Status.OK.value)
            failed = status_in(result, Status.FAILED.value, Status.ABORTED.value)
            succeeded = ok
            if step["kind"] == "parallel":
                # a part that gave no key it declared fails the step, as a `step` does
                paths = [
                    f"{result}_all.{position}.{output}"
                    for position, (_, _, returns) in enumerate(step["parts"])
                    for output in returns.values()
                ]
                if paths:
                    succeeded = {"and": [ok, {"!": [{"missing": paths}]}]}
                    failed = {"or": [failed, {"and": [ok, {"missing": paths}]}]}
                    onward = self._merge(id, step, onward, more)
            if retries := step.get("retries"):
                self._retry(id, retries, failed, edges, more, state)
            state[step["kind"]] = self._form(step, result, error)
            if step["kind"] == "wait" and "on_timeout" in step["wait"]:
                spent = {"==": [{"var": f"{result}.reason"}, Reason.BUDGET_SPENT.value]}
                timed_out = {"and": [failed, spent]}
                edges.append(
                    edge(step["wait"]["on_timeout"], TIMEOUT_PRIORITY, timed_out)
                )
            edges.append(edge(error, ERROR_PRIORITY, failed))
        for position, (logic, target) in enumerate(step.get("when", ())):
            guard = logic if succeeded is None else {"and": [succeeded, logic]}
            edges.append(edge(target, WHEN_PRIORITY + position, guard))
        edges.append(edge(onward, ONWARD_PRIORITY, succeeded))
        state["transitions"] = edges
        return {id: state, **more}

    @staticmethod
    def _merge(id: str, step: _Step, onward: str, more: dict[str, Any]) -> str:
        """Write the state that merges the parts of *step*; the target the step goes to now."""
        merged = f"{id}_merged"
        values = {
            key: {"var": f"{id}_result_all.{position}.{output}"}
            for position, (_, _, returns) in enumerate(step["parts"])
            for key, output in returns.items()
        }
        more[merged] = {
            **silent_state(merged),
            "set": values,
            "transitions": [edge(onward, WHEN_PRIORITY)],
        }
        return merged

    @staticmethod
    def _retry(
        id: str,
        retries: int,
        failed: dict[str, Any],
        edges: list[dict[str, Any]],
        more: dict[str, Any],
        state: dict[str, Any],
    ) -> None:
        """Retries counted for each entry: the step leaves through ``<id>_retry``, which counts
        the attempt and flags the re-entry, and the step starts again at 0 on any other entry."""
        tries, flag, again = f"{id}_tries", f"{id}_retrying", f"{id}_retry"
        state["set"] = {
            tries: {"if": [{"var": flag}, {"var": tries}, 0]},
            flag: False,
        }
        counted = {"<": [{"var": tries}, retries]}
        edges.append(edge(again, RETRY_PRIORITY, {"and": [failed, counted]}))
        more[again] = {
            **silent_state(again),
            "set": {tries: {"+": [{"var": tries}, 1]}, flag: True},
            "transitions": [edge(id, WHEN_PRIORITY)],
        }

    @staticmethod
    def _form(step: _Step, result: str, error: str) -> dict[str, Any]:
        """The ``call``, ``parallel`` or ``wait`` form of *step*."""
        shared = {"on_failure": error, "result_key": result}
        if step["kind"] == "parallel":
            branches = [
                {"target": target, "inputs": inputs}
                for target, inputs, _ in step["parts"]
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

    # -- running --------------------------------------------------------------------------

    def as_executable(
        self, id: str, *, takes: Sequence[str] = (), gives: Sequence[str] = ()
    ) -> GraphExecutable:
        """This flow as an executable under *id*: register it and a ``call`` state applies it.

        *takes* are the context keys the caller hands over and *gives* the keys it may
        read back; the flow sees nothing else of its caller. Its step functions go with
        it, private to it. Raises ``WorkflowDefinitionError`` for what ``build`` refuses,
        a step that takes a key neither *takes* nor a step gives, a *gives* no step
        writes and an *id* or a key that is no name.
        """
        # lazy: a flow that is only run loads no executable module
        from fsm_llm.core.definitions.executable import (
            ExecutableError,
            parse_executable,
        )
        from fsm_llm.engine.executables.adapters import GraphExecutable

        definition, tools = self.build()
        states = FSMDefinition.model_validate(definition).states.values()
        own = frozenset(definition.get("handler_only_keys", ()))
        written = own.union(
            *(kind_of(state).produced_keys(state, frozenset()) for state in states)
        )
        needed = set().union(*(kind_of(state).read_keys(state) for state in states))
        if missing := sorted(needed - written - set(takes)):
            raise WorkflowDefinitionError(
                f"workflow {self.name!r} takes {missing}, which no step gives: name "
                "them in takes="
            )
        if absent := sorted(set(gives) - written):
            raise WorkflowDefinitionError(
                f"no step of workflow {self.name!r} gives {absent}"
            )
        document = {
            "schema": "fsm-llm/executable",
            "schema_version": "2.0",
            "id": id,
            "name": self.name,
            "description": self.description,
            "contract": {"inputs": list(takes), "outputs": list(gives)},
            "body": {"fsm": definition},
        }
        try:
            envelope = parse_executable(document)
        except ExecutableError as error:
            raise WorkflowDefinitionError(
                f"workflow {self.name!r} is no executable {id!r}: {error}"
            ) from error
        return GraphExecutable(envelope, tools=tools.subset(tools.tool_names))

    def api(self, **api_kwargs: Any) -> API:
        """An ``API`` of the flow with its tools; *api_kwargs* are those of ``API``
        (``tools=`` joins the flow's).

        The model is the one every entry point takes (``model=``, then
        ``LLM_MODEL``); a flow no state of which asks a model runs with none
        configured.
        """
        definition, tools = self.build()
        if (outside := api_kwargs.get("tools")) is not None:
            joined = ToolRegistry()
            for tool in (*tools.list_tools(), *outside.list_tools()):
                try:
                    joined.register(tool)
                except NameCollisionError as error:
                    raise NameCollisionError(
                        f"{error} (a tool of the host, or the function of step "
                        f"{tool.name.removeprefix(STEP_TOOL_PREFIX)!r}, takes the name "
                        f"{tool.name!r} the builder gives a step function)",
                        namespace=error.namespace,
                        name=error.name,
                    ) from error
            tools = joined
        api_kwargs["tools"] = tools
        if api_kwargs.get("targets") is not None:
            for name, state in definition["states"].items():
                for branch in (state.get("parallel") or {}).get("branches", ()):
                    if branch["target"] not in tools.tool_names:
                        raise WorkflowDefinitionError(
                            f"step {name!r} runs {branch['target']!r} at once with other "
                            "steps, and only a tool can: a call to an executable takes a "
                            "step of its own"
                        )
        if not (api_kwargs.get("llm_interface") or api_kwargs.get("model")):
            try:
                resolve_model()
            except ModelNotConfiguredError:
                # no model configured: a flow that asks none still runs, and one that does
                # gets the error `API` gives every entry point
                frames = api_kwargs.get("targets") is not None
                if not _asks_a_model(definition, set(tools.tool_names), frames):
                    api_kwargs["llm_interface"] = _NoModel()
        return API.from_definition(definition, **api_kwargs)

    def run(
        self,
        context: Mapping[str, Any] | None = None,
        *,
        max_steps: int = DEFAULT_MAX_STEPS,
        max_seconds: float | None = None,
        **api_kwargs: Any,
    ) -> RunResult:
        """Run the flow to its end over *context* and close its ``API``.

        The status and reason are those of the terminal state (else of the step
        that failed); a spent budget is ``aborted/budget_spent``, a flow suspended
        at a ``wait`` is ``running`` (to notify it, hold the ``API`` from ``api()``
        instead) and a flow that stands still on a gate is
        ``aborted/needs_user_input``. ``outputs`` are the context without internal
        and secret-named entries. ``max_seconds`` is read between steps and
        interrupts none: a step that blocks needs its own ``timeout_seconds``.
        """
        api = self.api(**api_kwargs)
        try:
            conversation_id, _ = api.start_conversation(dict(context or {}))
            status: Status = Status.OK
            reason: Reason | None = None
            try:
                results = api.run_until_terminal(
                    conversation_id, max_steps=max_steps, max_seconds=max_seconds
                )
            except RunBudgetExceededError:
                status, reason = Status.ABORTED, Reason.BUDGET_SPENT
            except LLMResponseError as error:  # the greeting of a frame a call pushed
                status, reason = Status.FAILED, reason_of_llm_error(error)
            else:
                suspended = run_suspension(api, conversation_id, results)
                if suspended is not None:
                    # a run that stood still on a gate waits on nothing anyone can notify
                    stalled = suspended is Reason.NEEDS_USER_INPUT
                    status = Status.ABORTED if stalled else Status.RUNNING
                    reason = suspended
                elif results and results[-1].result is not None:
                    status, reason = (
                        results[-1].result.status,
                        results[-1].result.reason,
                    )
            outputs = visible_outputs(api.get_data(conversation_id))
            if status in (Status.FAILED, Status.ABORTED) and reason is None and results:
                record = outputs.get(f"{results[-1].state_before}_result")
                if (
                    isinstance(record, Mapping)
                    and record.get("mode") == "parallel"
                    and record.get("status") == Status.OK.value
                ):  # the parts ran and one gave no key it declared
                    reason = Reason.RETURN_KEYS_MISSING
            return RunResult(status=status, reason=reason, outputs=outputs)
        finally:
            api.close()
