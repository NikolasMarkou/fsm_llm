"""``Agent``: a pattern file run through the one engine body.

``Agent`` derives the FSM of a pattern file from the caller's settings, builds the
``RunContext`` of the run and awaits ``FsmInstance.arun``. It loops over nothing and
starts no thread: the engine body is the only runner.
"""

from __future__ import annotations

import copy
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import partial
from typing import Any

from pydantic import BaseModel

from fsm_llm import API
from fsm_llm.agents.agent_context import AgentRunContext, HostObjects
from fsm_llm.agents.agent_hitl import HitlGateMixin, approving_patterns
from fsm_llm.agents.agent_verdict import AgentVerdict
from fsm_llm.agents.auto_memory_steps import (
    MEMORY_CALLABLE,
    RESPOND_TOOL,
    is_memory_file,
)
from fsm_llm.agents.constants import (
    Defaults,
)
from fsm_llm.agents.definitions import config_for_interface
from fsm_llm.agents.fsm_definitions.native_fc import (
    check_system_policy,
    native_run_inputs,
    native_step_ceiling,
)
from fsm_llm.agents.outcome import (
    _prompt_overflow_error,
    _with_instructions,
    adopt_context,
    run_owned_keys,
)
from fsm_llm.agents.pattern_graph import (
    graph_api_kwargs,
    graph_definition,
    graph_options,
    graph_run_output_keys,
    graph_step_ceiling,
    graph_upkeep,
    is_graph_pattern,
    refuse_unsupported,
)
from fsm_llm.agents.pattern_inputs import (
    RESPOND_KEYWORD,
    derived_options,
    extra_callables,
    extra_texts,
    pattern_iterations,
    pattern_keywords,
    refuse_reserved_options,
    resolved_options,
    takes_tools,
)
from fsm_llm.agents.pattern_primitives import (
    CHECK_TOOL,
    applied_primitives,
    applies_tools,
    last_reply,
    plan_step_ceiling,
    runs_tools,
    step_primitives,
)
from fsm_llm.agents.pattern_specs import spec_of
from fsm_llm.agents.reasoning_tool import ReasonToolMixin
from fsm_llm.agents.run_guards import RunScope, stopped_result
from fsm_llm.agents.settings import AgentSettings
from fsm_llm.agents.swarm_steps import (
    is_swarm,
    pop_swarm_keywords,
    swarm_run_objects,
    swarm_upkeep,
)
from fsm_llm.agents.tools import refuse_execute_without_gated
from fsm_llm.aio import run_sync
from fsm_llm.core.definitions import AgentError
from fsm_llm.core.definitions.executable import ExecutableEnvelope, adapter_label
from fsm_llm.core.definitions.fsm import definition_digest
from fsm_llm.core.results import RunResult
from fsm_llm.engine.context import RunContext
from fsm_llm.engine.executables.adapters import FsmInstance, GraphExecutable
from fsm_llm.engine.kinds.call_inputs import InputSide, filter_caller_inputs
from fsm_llm.engine.turn.message_pipeline import refuse_handler_keywords
from fsm_llm.logging import logger
from fsm_llm.policy import HumanInTheLoop
from fsm_llm.tools import ToolRegistry

__all__ = ["Agent"]

#: The id of the react file with a ``reason`` tool (``ReasonToolMixin``): no file of its own, ``react`` is run.
_REASONING_REACT = "reasoning_react"

#: The ``AgentSettings`` fields a file's option is applied to, in the order they are read (the ones
#: this class has a keyword for).
_SETTINGS = (
    "max_iterations",
    "timeout_seconds",
    "temperature",
    "max_tokens",
    "max_history_size",
    "enable_prompt_cache",
    "auto_summarize_after",
)


@dataclass(frozen=True)
class PreparedRun:
    """One run of a pattern, built and not started (``Agent._prepare_run``)."""

    definition: Any
    record: dict[str, Any]
    graph_kwargs: dict[str, Any]
    ceiling: int
    agent_type: str
    seed: dict[str, Any]
    seconds_exempt: frozenset[str]


class Agent(HitlGateMixin, AgentVerdict, AgentRunContext, ReasonToolMixin):
    """One agent pattern, run on the core engine; ``run`` returns a core ``RunResult``.

    Args:
        pattern: The id of a shipped pattern file (``react``, ``rewoo``, ...) or a
            loaded ``ExecutableEnvelope`` of a graph pattern.
        tools: The ``ToolRegistry`` of the run. A pattern that runs no tool takes none.
        hitl: The ``HumanInTheLoop`` the engine asks before a gated tool call. A pattern
            that asks no approval refuses it.
        llm_interface, event_log: Win over the ones of *context*.
        context: A ``RunContext``: only its interface, log, cancel token, shared budget
            and ``max_seconds`` are used.
        model, temperature, max_tokens, seed: For the interface ``Agent`` builds when
            none is given.
        max_iterations, timeout_seconds, instructions, output_schema, ...: The settings
            of ``AgentSettings``. A given option of the file wins over a setting, and a
            setting over the file's default.
        handler_timeout: Seconds a host callable the pattern runs as a tool may take.
        roles: The ``RoleCatalog`` of the run's ``API``.
        options, **pattern_kwargs: The options of the file (``max_reflections=3``) and
            the pattern's own keywords (``chain``, ``worker_factory``, ``memory``, ...).

    Raises ``AgentError`` for a construction refusal and ``TypeError`` for a keyword the
    pattern does not take.
    """

    #: The scope of the attempt a private primitive keeps its error and its seed in (``_for_attempt``).
    _scope: RunScope | None = None
    #: The label of a run in logs and errors when it is not the id of the file (``reasoning_react``).
    _agent_type: str | None = None

    def __init__(
        self,
        pattern: str | ExecutableEnvelope,
        tools: ToolRegistry | None = None,
        *,
        hitl: HumanInTheLoop | None = None,
        llm_interface: Any = None,
        context: RunContext | None = None,
        event_log: Any = None,
        model: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        max_iterations: int | None = None,
        timeout_seconds: float | None = None,
        max_history_size: int | None = None,
        enable_prompt_cache: bool = False,
        instructions: str | None = None,
        output_schema: type | None = None,
        verification_fn: Callable[..., Any] | None = None,
        force_final_tool: str | None = None,
        reflect_every_n: int | None = None,
        seed: int | None = None,
        auto_summarize_after: int | None = None,
        handler_timeout: float | None = None,
        roles: Any = None,
        options: Mapping[str, Any] | None = None,
        **pattern_kwargs: Any,
    ) -> None:
        refuse_handler_keywords(
            "Agent", {k: v for k, v in pattern_kwargs.items() if k == "handlers"}
        )
        reasoning = pattern == _REASONING_REACT
        if reasoning:
            # the react file with a `reason` tool in the agent's view of the registry (``ReasonToolMixin``)
            pattern = "react"
            reasoning_model = pattern_kwargs.pop("reasoning_model", None)
            reasoning_registry = pattern_kwargs.pop("reasoning_registry", None)
            tools = self._reason_view(tools if tools is not None else ToolRegistry())
        if isinstance(pattern, str):
            # read on the first agent (the package import loads no pattern file)
            from fsm_llm.agents.pattern_files import load_envelope

            envelope = load_envelope(pattern)
        else:
            envelope = pattern
        self._refuse_unserved(envelope)
        self.envelope = envelope
        body = envelope.body
        wanted = envelope.requires.tools
        if wanted == "none":
            # a file that takes_tools takes a registry: its private step runs it or it applies
            # tools by name
            if tools is not None and not takes_tools(envelope):
                workers = "worker_factory" in spec_of(envelope).keywords
                raise TypeError(
                    f"Agent does not accept tools= for the pattern {envelope.id!r}, which runs "
                    "none"
                    + (
                        ": give them to the agents worker_factory= makes"
                        if workers
                        else ""
                    )
                )
            if hitl is not None:
                raise TypeError(
                    f"Agent does not accept hitl= for the pattern {envelope.id!r}, which asks "
                    f"no approval; these do: {approving_patterns()}"
                )
        elif tools is None or len(tools) == 0:
            raise AgentError(
                f"pattern {envelope.id!r} requires tools and none were given"
                if tools is None
                else "Cannot create agent with empty tool registry"
            )
        if isinstance(wanted, list) and (
            absent := [n for n in wanted if tools is None or n not in tools]
        ):
            raise AgentError(
                f"pattern {envelope.id!r} requires the tools {absent}, which the registry lacks"
            )
        if hitl is not None and applied_primitives(envelope):
            raise AgentError(
                f"pattern {envelope.id!r} asks no approval: a HumanInTheLoop given to "
                "it could never be consulted"
            )
        targets, memory = pop_swarm_keywords(envelope, pattern_kwargs)
        given, extras = pattern_keywords(envelope, pattern_kwargs, options or {})
        refuse_reserved_options(envelope, given)
        declared = body.options_schema.properties
        config_named = [n for n in _SETTINGS if n in declared]
        derived = derived_options(envelope, extras, given)
        self._options = {
            **resolved_options(envelope, given, config_named=config_named),
            **derived,
        }
        self._run_output_keys = spec_of(envelope).run_outputs
        self._texts = extra_texts(envelope, extras, self._options)
        self._callables = extra_callables(envelope, extras)
        if is_memory_file(envelope):
            # a memory file reads a store: the host's, else a new one
            from fsm_llm.agents.semantic_memory import SemanticMemoryStore

            self._callables.setdefault(MEMORY_CALLABLE, SemanticMemoryStore())
        # an interface and a log: the keyword, else the context's (one factory call per agent)
        adopted: dict[str, Any] = {
            "llm_interface": llm_interface,
            "event_log": event_log,
        }
        self._context = adopt_context(self, context, adopted)
        self._targets, self._team_memory = swarm_run_objects(
            envelope, self._options, targets, memory, self._context
        )
        if self._context is not None and self._context.tools is not None:
            raise AgentError(
                "Agent takes its tools from tools=, not from context.tools: one source only"
            )
        self._interface = adopted["llm_interface"]
        self._event_log = adopted["event_log"]
        # the host named a model or a sampling setting of its own (a frame cannot honour one
        # without an interface: ``agents.frames``)
        self._own_model_settings = any(
            value is not None for value in (model, temperature, max_tokens)
        )
        owned_elsewhere = (
            self._interface is None
            and self._context is not None
            and self._context.llm_factory is not None
        )
        config = (
            AgentSettings(model=model)
            if model is not None
            else config_for_interface(
                AgentSettings,
                self._interface,
                model_owned_elsewhere=owned_elsewhere,
            )
        )
        updates: dict[str, Any] = {
            "temperature": temperature,
            "max_tokens": max_tokens,
            "max_history_size": max_history_size,
            "timeout_seconds": timeout_seconds,
            "instructions": instructions,
            "output_schema": output_schema,
            "verification_fn": verification_fn,
            "force_final_tool": force_final_tool,
            "reflect_every_n": reflect_every_n,
            "auto_summarize_after": auto_summarize_after,
            "enable_prompt_cache": enable_prompt_cache or None,
            "max_iterations": max_iterations,
        }
        for name in config_named:
            # a given option of the file, then a setting of the host, then the file's default
            if name in given:
                updates[name] = given[name]
            elif updates.get(name) is None and name in body.options:
                updates[name] = body.options[name]
        config = config.updated(**{k: v for k, v in updates.items() if v is not None})
        seconds = self._context.max_seconds if self._context else None
        if seconds is not None and seconds < config.timeout_seconds:
            config = config.updated(timeout_seconds=seconds)
        self.config: AgentSettings = config
        self.tools = tools
        self.hitl = hitl
        # the role catalog is handed to the run's API through the executable, as `hitl` is
        self._host = HostObjects(
            handler_timeout=handler_timeout, seed=seed, roles=roles
        )
        if spec_of(envelope).native:
            # standing instructions of the system message, read at run time; the answer parser of the primitives
            policy = extras.get("system_policy")
            self.system_policy = check_system_policy(
                policy if policy is not None else config.instructions
            )
            self._callables["parse_structured"] = self._try_parse_structured_output
        self._refuse_prompt_cache_with_injected_interface()
        self._refuse_run_start()
        if reasoning:
            self._agent_type = _REASONING_REACT
            self._solve_context = self._context_of_a_solve(
                reasoning_model, self._event_log
            )
            self._registry = reasoning_registry
        if (
            MEMORY_CALLABLE in self._callables
            and tools is not None
            and extras.get(RESPOND_KEYWORD, True)
            and "respond" not in tools
        ):
            # the memory preset gives a conversational turn a valid action; a `respond` of the caller wins
            tools.register(RESPOND_TOOL)
        logger.info(
            f"Agent {envelope.id!r} started with {0 if tools is None else len(tools)} tools"
        )

    @staticmethod
    def _refuse_unserved(envelope: ExecutableEnvelope) -> None:
        """``AgentError`` for a file that is no graph pattern."""
        if adapter_label(envelope) != "pattern" or not is_graph_pattern(envelope):
            raise AgentError(
                f"pattern {envelope.id!r} is not served by Agent yet: it is no graph pattern"
            )

    # -- the run ------------------------------------------------------------------------------

    def _refuse_run_start(self) -> None:
        """The refusals checked at construction and at every run start."""
        # A file runs tools when `requires.tools` is not "none" or its private primitive runs them, never by the claim "some" alone; a runner with no approval path refuses a flagged tool.
        # a graph with a private primitive gets that registry alone: no tool of the agent can be named, so
        # a flagged one is refused only for a file that CLAIMS tools or a primitive that runs them
        primitives = applied_primitives(self.envelope)
        if runs_tools(primitives) or (
            primitives and self.envelope.requires.tools != "none"
        ):
            self._refuse_flagged_tools()
        elif not primitives and self.envelope.requires.tools == "none":
            self._refuse_flagged_tools()  # it applies host tools by name and takes no hitl=
        elif not primitives:
            self._refuse_unapprovable_flagged_tools()
        refuse_unsupported(self)

    def run(
        self, task: str, initial_context: dict[str, Any] | None = None
    ) -> RunResult:
        """Run the pattern on *task*: the sync name of ``arun``, with no event loop."""
        return run_sync(self.arun(task, initial_context))

    def __call__(
        self, task: str, initial_context: dict[str, Any] | None = None
    ) -> RunResult:
        """Callable shorthand: ``agent("task")`` is ``agent.run("task")``."""
        return self.run(task, initial_context)

    # No per-run state on `self`: an agent shared across concurrent run() calls would race, so each call builds its own call-local scope.
    def _for_attempt(self, scope: RunScope) -> Agent:
        """``self``, or a shallow copy that holds this attempt's *scope*.

        A file with a private primitive gets a copy per run, so a shared agent races
        nothing.
        """
        if not applied_primitives(self.envelope) and not step_primitives(self.envelope):
            return self
        attempt = copy.copy(self)
        attempt._scope = scope
        return attempt

    def _held_stop(self, run: RunResult | None) -> RunResult | None:
        """The value of the run-ending error in the attempt's holder, else ``None``."""
        # A worker's timeout or budget error is read here, after the run, from the holder of the attempt's scope; never inside the delegation, by hook name, or from a holder on self.
        if self._scope is None:
            return None
        error = self._scope.holder.error
        return None if error is None else stopped_result(error, run)

    def _outputs_so_far(self, api: API) -> dict[str, Any]:
        """The public context of the run so far; ``{}`` without one conversation."""
        ids = api.list_active_conversations()
        return self._public_outputs(api.get_data(ids[0])) if len(ids) == 1 else {}

    def _step_ceiling(self, iterations: int) -> int:
        """The core step ceiling: the native rule, the plan rule or the graph's."""
        if spec_of(self.envelope).native:
            return native_step_ceiling(iterations)[0]
        if CHECK_TOOL in applied_primitives(self.envelope):
            replans = self._options.get("max_replans", Defaults.MAX_REPLANS)
            return plan_step_ceiling(iterations, replans)[0]
        return graph_step_ceiling(
            iterations, self.envelope.body.agent_block.step_budget
        )[0]

    async def arun(
        self, task: str, initial_context: dict[str, Any] | None = None
    ) -> RunResult:
        """Run the pattern on *task* and return its ``RunResult``.

        *initial_context* seeds the run; keys the run owns are dropped from it. A spent
        budget or timeout is the value ``aborted/budget_spent`` and a cancel
        ``aborted/cancelled``; any other error of a run is an ``AgentError`` chained
        from it.
        """
        self._refuse_run_start()
        scope = RunScope(
            task=task,
            seed=initial_context,
            deadline=time.monotonic() + self.config.timeout_seconds,
        )
        return await self._for_attempt(scope)._arun_attempt(task, initial_context)

    def _prepare_run(
        self, task: str, initial_context: dict[str, Any] | None
    ) -> PreparedRun:
        """What one run of the pattern on *task* is made of. No model call, no I/O.

        The one builder of ``arun`` and of the run's frame twin (``agents.frames``).
        """
        envelope = self.envelope
        primitives = applied_primitives(envelope)
        caller = filter_caller_inputs(
            initial_context,
            side=InputSide.IN_PROCESS,
            source="initial_context",
            owned=run_owned_keys(graph_run_output_keys(envelope)),
        )
        # a private primitive calls `execute(call)` with no grant: nothing passes `gated=` then
        if not primitives or applies_tools(envelope):
            # an agent that reads `execute` needs the gated keyword (see `refuse_execute_without_gated`)
            refuse_execute_without_gated(self.tools)
        hidden = graph_run_output_keys(envelope)
        own_outputs = spec_of(envelope).run_outputs
        if primitives:
            # the pattern's own outputs stay out of the field prompt keys
            hidden |= own_outputs
        options = graph_options(envelope, self._options, self.config.max_iterations)
        texts = dict(self._texts)
        if spec_of(envelope).native:
            # the tools, the forced tool and the system message are read now (a tool may be added since)
            more, variables = native_run_inputs(
                self.tools.get_json_schemas() if self.tools is not None else [],
                self.config.force_final_tool,
                self.config.output_schema is not None,
                self.system_policy,
            )
            options.update(more)
            # a copy of the file that writes its own instructions declares no such variable
            texts.update(
                {k: v for k, v in variables.items() if k in envelope.variables}
            )
        fsm = graph_definition(
            envelope,
            tools=self.tools,
            approval=self._hitl_active,
            options=options,
            output_schema=self.config.output_schema,
            task=task,
            initial_context=caller,
            hidden=hidden,
            text_variables=texts or None,
            reflect_every_n=self.config.reflect_every_n,
        )
        try:
            definition, _ = API.process_fsm_definition(
                _with_instructions(fsm, self.config.instructions)
            )
        except (
            ValueError
        ) as exc:  # instructions beside the tools overflow a prompt slot of the core
            error = _prompt_overflow_error(exc, self.config.instructions, self.tools)
            if error is None:
                raise
            raise error from exc
        record = {"options": dict(self._options), "variables": {}}
        # once: the registry and the catalog the run's `API` is given are one pair
        graph_kwargs = graph_api_kwargs(self)
        # the keys the pattern writes for itself are dropped again at the seed, as the seed of the one body does (`Agent._seed`)
        seeded = (
            filter_caller_inputs(
                caller,
                side=InputSide.IN_PROCESS,
                source="initial_context",
                owned=run_owned_keys(own_outputs),
            )
            if own_outputs
            else caller
        )
        return PreparedRun(
            definition=definition,
            record=record,
            graph_kwargs=graph_kwargs,
            ceiling=self._step_ceiling(
                pattern_iterations(envelope, self._options, self.config.max_iterations)
            ),
            agent_type=self._agent_type or envelope.id,
            seed=self._seed(task, seeded),
            seconds_exempt=self._seconds_exempt(definition.states),
        )

    def _setup_run(self, api: Any, agent_type: str) -> Callable[[str, int], None]:
        """Ready *api* for a run and return the upkeep hook to call before each step."""
        if self._scope is not None and step_primitives(self.envelope):
            # `memory_remember` and `verify_answer` read the last reply of the run, and the verifier the public
            # context so far: readers, never the conversation itself
            self._scope.reply = partial(last_reply, api)
            self._scope.outputs = partial(self._outputs_so_far, api)
        hook = graph_upkeep(
            api,
            self.envelope,
            hitl=self.hitl,
            scope=self._scope,
            summarize_after=self.config.auto_summarize_after,
        )
        if is_swarm(self.envelope):
            return swarm_upkeep(api, hook, self._team_memory)
        return hook

    async def _arun_attempt(
        self, task: str, initial_context: dict[str, Any] | None
    ) -> RunResult:
        """One run of the pattern on *task*, on the copy that holds its scope.

        A run-ending error a worker left in the holder outranks the failure it caused.
        A run that was stopped names its iterations and tools like one that ended.
        """
        plan = self._prepare_run(task, initial_context)
        instance = FsmInstance(
            GraphExecutable(
                self.envelope,
                approver=plan.graph_kwargs.get("approver"),
                roles=plan.graph_kwargs.get("roles", self._host.roles),
            ),
            plan.definition,
            plan.record,
            definition_digest(plan.definition),
        )
        holder: dict[str, API] = {}
        seen: dict[str, Any] = {"id": "", "steps": 0}

        def setup(api: API) -> Callable[[str, int], None]:
            holder["api"] = api
            upkeep = self._setup_run(api, plan.agent_type)

            def before_step(conversation_id: str, step: int) -> None:
                seen.update(id=conversation_id, steps=step)
                upkeep(conversation_id, step)

            return before_step

        def finish(result: RunResult, data: Mapping[str, Any]) -> RunResult:
            return self._verdict(holder["api"], result, data, plan.agent_type)

        try:
            result = await instance.arun(
                {"task": task},
                context=self._run_context(plan.ceiling, plan.graph_kwargs),
                seed=plan.seed,
                setup=setup,
                finish=finish,
                seconds_exempt_states=plan.seconds_exempt,
            )
        except Exception as error:
            if (stop := self._held_stop(None)) is None:
                if isinstance(error, AgentError):
                    raise
                raise AgentError(
                    f"{plan.agent_type.title()} execution failed: {error}",
                    details={"task": task},
                ) from error
            result = stop
        result = self._held_stop(result) or result
        if "iterations_used" in result.detail:
            return result
        data = holder["api"].get_data(seen["id"]) if seen["id"] else {}
        facts = {"stop_reason": None, **self._run_facts(dict(data), seen["steps"])}
        return result.model_copy(update={"detail": {**facts, **result.detail}})

    def as_executable(self, id: str) -> Any:
        """This agent as a ``call`` target under *id*, for the registry of an ``API``.

        ``AgentError`` for a setting only a run of its own can honour.
        """
        from fsm_llm.agents.executables import PatternExecutable

        return PatternExecutable(id, agent=self)

    def parsed(self, result: RunResult) -> BaseModel | None:
        """The ``output_schema`` instance read from the answer and the public context of *result*.

        ``None`` when no schema was set or no source validates. Never raises.
        """
        parsed: BaseModel | None = self._try_parse_structured_output(
            result.answer or "", dict(result.outputs)
        )
        return parsed
