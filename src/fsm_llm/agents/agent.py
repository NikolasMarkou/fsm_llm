"""``Agent``: a pattern file run through the one engine body, returning a core ``RunResult``.

``Agent`` is the object surface of ``agents`` over ``FsmInstance.arun`` (plan f2de25c6 D-002, D-003):
it derives the FSM of a pattern file from the caller's settings (``pattern_graph``, ``pattern_inputs``),
builds the ``RunContext`` of the run (interface, limits, tools, log, cancel token, ``api_settings``)
and awaits ``FsmInstance.arun`` with its three seams: ``seed`` (the caller's ``initial_context`` and
the run's own keys), ``setup`` (the lifecycle handlers of every agent run and the graph upkeep hook)
and ``finish`` (the agent verdict: the one outcome rule of ``agents.base``). It loops over nothing and
starts no thread: the engine body is the only runner.

Scope of this class today (strangler, plan f2de25c6 steps 1, 3 and 4.1): the GRAPH patterns of the files
``react``, ``reflexion``, ``rewoo``, ``debate``, ``maker_checker``, ``evaluator_optimizer``,
``plan_execute``, ``prompt_chain``, ``orchestrator``, ``adapt``, ``self_consistency`` and
``parallel_react`` and the react presets ``verified_react``, ``auto_memory``, ``code-review``, ``summarize``
and ``data-extraction`` (and a user file that needs no more than they do): the run hooks of a file through the
seam of ``run_hooks.drive`` (D-026) and, natively, ``agents.rewoo_cut_off_answer`` and
``agents.raise_run_ending_error``, the private primitives of those files and the wrapped host callables
``evaluation_fn`` and the chain's gates; any other file is an ``AgentError`` naming it. The classes of
``agents`` stay the product path until the last consumer moves.

Interface contract:

- ``Agent(pattern, tools=None, *, hitl=None, llm_interface=None, context=None, event_log=None,
  model=None, temperature=None, max_tokens=None, max_iterations=None, timeout_seconds=None,
  max_history_size=None, enable_prompt_cache=False, transition_config=None, instructions=None,
  output_schema=None, verification_fn=None, reflect_every_n=None, auto_summarize_after=None,
  handler_timeout=None, options=None, **pattern_kwargs)``: *pattern* is the id of a shipped file or a loaded ``PatternEnvelope``. The
  settings are validated by ``AgentConfig`` and follow the precedence of a standalone
  ``PatternAgent``: a given option of the file, then a setting the host gave, then the file's default
  (``max_iterations``). ``pattern_kwargs`` are the options of the file (``max_reflections=3``,
  ``max_rounds=2``, ``max_revisions=3``) and the pattern's own keywords (``pattern_inputs``:
  ``proposer_persona``, ``critic_persona`` and ``judge_persona`` of ``debate``, ``maker_instructions``
  and ``checker_instructions`` of ``maker_checker``, ``evaluation_fn`` of ``evaluator_optimizer``,
  ``chain`` of ``prompt_chain``, ``worker_factory`` of ``orchestrator``, ``num_samples`` and
  ``aggregation_fn`` of ``self_consistency``, ``memory`` (a new ``SemanticMemoryStore`` when none is given)
  and ``enable_respond`` of a file that binds the memory hooks); ``verification_fn`` and ``reflect_every_n``
  are read by the hooks ``agents.verify_retry`` and ``agents.periodic_reflection`` and ``auto_summarize_after``
  registers the observation summarizer; a file with ``requires.tools``
  ``none`` takes no ``tools`` and no ``hitl`` (``TypeError``), except ``plan_execute``, ``orchestrator``
  and ``adapt``, which take ``tools`` (``pattern_inputs.OPTIONAL_TOOLS``) and no ``hitl``. ``context=``
  gives the agent the interface, log, cancel token, shared budget and ``max_seconds`` of a
  ``RunContext`` and nothing else (never its ``tools``, ``callables`` or ``max_steps``: ``AgentError``
  or ``ValueError``); an explicit ``llm_interface=`` or ``event_log=`` wins. Refusals at construction
  are ``AgentError`` (``TypeError`` for a keyword it does not take, such as ``roles=``).
- ``run(task, initial_context=None) -> RunResult`` is the sync name (``run_sync``) of ``arun``, the one
  body; ``__call__`` is ``run``. ``status`` follows the outcome rule (``status_of_stop_reason``);
  ``detail`` holds ``stop_reason``, ``iterations_used``, ``tools_used`` and ``trace`` (the dumped
  ``AgentTrace``); ``outputs`` is the public context. A spent step budget or ``timeout_seconds`` is the
  value ``aborted/budget_spent`` and a set cancel token ``aborted/cancelled`` (the engine's values), and
  so is a run-ending error a worker or sub-run left in the run's holder for a file that binds
  ``agents.raise_run_ending_error`` (``run_guards.stopped_result``, D-024); any other error of a run is an
  ``AgentError`` chained from it.
- ``parsed(result)``: the instance of ``output_schema`` read from the answer and the public context of
  *result*, or ``None``.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Callable, Mapping
from typing import Any

from pydantic import BaseModel

from fsm_llm import API
from fsm_llm.agents.agent_verdict import AgentVerdict
from fsm_llm.agents.base.helpers import (
    _output_response_format,
    _prompt_overflow_error,
    _with_instructions,
    adopt_context,
    reject_misplaced_kwargs,
    run_owned_keys,
)
from fsm_llm.agents.base.hitl_gate import HitlGateMixin
from fsm_llm.agents.base.registration import RegistrationMixin
from fsm_llm.agents.constants import (
    ContextKeys,
    Defaults,
    ErrorMessages,
)
from fsm_llm.agents.definitions import (
    AgentConfig,
    config_with,
    default_agent_config,
)
from fsm_llm.agents.pattern_callables import (
    EVALUATION_TOOL,
    GATE_CALLABLES,
    wrapped_callables,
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
    OPTIONAL_TOOLS,
    PATTERN_RUN_OUTPUTS,
    PATTERN_SEED_EXTRAS,
    RESPOND_KEYWORD,
    derived_options,
    extra_callables,
    extra_texts,
    pattern_iterations,
    pattern_keywords,
    refuse_reserved_options,
    resolved_options,
)
from fsm_llm.agents.pattern_primitives import (
    ADAPT_TOOL,
    CHECK_TOOL,
    DELEGATE_TOOL,
    DESCRIBE_TOOL,
    PLAN_TOOL,
    RECORD_TOOL,
    SAMPLE_TOOL,
    VOTE_TOOL,
    applied_primitives,
    plan_step_ceiling,
    runs_tools,
)
from fsm_llm.agents.run_guards import run_holder, stopped_result
from fsm_llm.agents.run_hooks.drive import (
    AFTER_RUN,
    BEFORE_RUN,
    hook_calls,
    iteration_hook,
    open_scope,
    run_after,
)
from fsm_llm.agents.run_hooks.hooks import (
    MEMORY_CALLABLE,
    NATIVE_HOOKS,
    RAISE_HOOK,
    hook_callables,
)
from fsm_llm.agents.run_hooks.memory import RESPOND_TOOL
from fsm_llm.agents.run_hooks.seam import RUN_RESULT, HookContext, Retry
from fsm_llm.agents.tools import refuse_execute_without_gated
from fsm_llm.aio import run_sync
from fsm_llm.constants import CONTEXT_KEY_OUTPUT_RESPONSE_FORMAT
from fsm_llm.core.definitions import AgentError
from fsm_llm.core.definitions.executable import PatternEnvelope
from fsm_llm.core.definitions.fsm import definition_digest
from fsm_llm.core.results import RunResult
from fsm_llm.engine.api.helpers import llm_settings_for
from fsm_llm.engine.context import CancelToken, RunContext
from fsm_llm.engine.executables.adapters import FsmBodyExecutable, FsmInstance
from fsm_llm.engine.kinds.call_inputs import InputSide, filter_caller_inputs
from fsm_llm.llm import LiteLLMInterface
from fsm_llm.logging import logger
from fsm_llm.policy import HumanInTheLoop
from fsm_llm.tools import ToolRegistry

__all__ = ["Agent"]

#: What this class serves beyond a plain tool loop (see the module text): the private primitives, the
#: wrapped host callables and the run hooks a file may bind. Each later step of plan f2de25c6 widens
#: one of them with the pattern that needs it.
_SERVED_PRIMITIVES = frozenset(
    {
        PLAN_TOOL,
        DESCRIBE_TOOL,
        CHECK_TOOL,
        DELEGATE_TOOL,
        ADAPT_TOOL,
        SAMPLE_TOOL,
        VOTE_TOOL,
        RECORD_TOOL,
    }
)
_SERVED_CALLABLES = frozenset({EVALUATION_TOOL, GATE_CALLABLES})

#: The ``AgentConfig`` fields a file's option is applied to, in the order they are read (the same
#: set as ``pattern_agent._FILE_CONFIG_FIELDS``; this class takes the ones it has a keyword for).
_SETTINGS = (
    "max_iterations",
    "timeout_seconds",
    "temperature",
    "max_tokens",
    "max_history_size",
    "enable_prompt_cache",
    "reflect_every_n",
    "auto_summarize_after",
)


def _handler_seconds(value: Any) -> Any:
    """The ``handler_timeout`` a run's ``API`` is given: *value* itself, except that a number no wait can
    reach (``inf``, or too large for a float) is no limit, so ``None``. A bool or a non-number stays as it is
    (the context refuses it)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return value
    try:
        seconds = float(value)
    except OverflowError:
        return None
    return value if math.isfinite(seconds) else None


class Agent(HitlGateMixin, AgentVerdict, RegistrationMixin):
    """Run a graph pattern file on ``FsmInstance.arun``; see the module docstring."""

    takes_context = True
    #: A stop of a sub-run or worker comes back as a value (``run_guards.stopped_result``), never a raise.
    stops_are_values = True
    #: The scope of the attempt a private primitive keeps its error and its seed in (``_for_attempt``).
    _scope: dict[str, Any] | None = None

    def __init__(
        self,
        pattern: str | PatternEnvelope,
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
        transition_config: Any = None,
        instructions: str | None = None,
        output_schema: type | None = None,
        verification_fn: Callable[..., Any] | None = None,
        reflect_every_n: int | None = None,
        auto_summarize_after: int | None = None,
        handler_timeout: float | None = None,
        options: Mapping[str, Any] | None = None,
        **pattern_kwargs: Any,
    ) -> None:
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
            # a file that runs no tool of its own: tools= and hitl= are named here, so say it (a file of
            # OPTIONAL_TOOLS takes a registry: its private step runs it, or the host's workers read it)
            named = (("tools", tools),) if envelope.id not in OPTIONAL_TOOLS else ()
            reject_misplaced_kwargs(
                "Agent",
                {k: v for k, v in (*named, ("hitl", hitl)) if v is not None},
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
        given, extras = pattern_keywords(envelope, pattern_kwargs, options or {})
        refuse_reserved_options(envelope, given)
        declared = body.options_schema.properties
        config_named = [n for n in _SETTINGS if n in declared]
        derived = derived_options(envelope, extras, given)
        self._options = {
            **resolved_options(envelope, given, config_named=config_named),
            **derived,
        }
        self._run_output_keys = PATTERN_RUN_OUTPUTS.get(envelope.id, frozenset())
        self._texts = extra_texts(envelope, extras, self._options)
        self._callables = extra_callables(envelope, extras)
        if MEMORY_CALLABLE in hook_callables(body.run.hooks):
            # the memory hooks read a store: the host's, else a new one (as `AutoMemoryReactAgent` did)
            from fsm_llm.agents.semantic_memory import SemanticMemoryStore

            self._callables.setdefault(MEMORY_CALLABLE, SemanticMemoryStore())
        if "chain" in extras:
            # a gate is the host's function of a step; a step with none is not gated (``chain_options``)
            self._callables[GATE_CALLABLES] = [
                step.validation_fn for step in extras["chain"]
            ]
        # an interface and a log: the keyword, else the context's (one factory call per agent)
        adopted: dict[str, Any] = {
            "llm_interface": llm_interface,
            "event_log": event_log,
        }
        self._context = adopt_context(self, context, adopted)
        if self._context is not None and self._context.tools is not None:
            raise AgentError(
                "Agent takes its tools from tools=, not from context.tools: one source only"
            )
        self._interface = adopted["llm_interface"]
        self._event_log = adopted["event_log"]
        owned_elsewhere = (
            self._interface is None
            and self._context is not None
            and self._context.llm_factory is not None
        )
        config = (
            AgentConfig(model=model)
            if model is not None
            else default_agent_config(
                self._interface, model_owned_elsewhere=owned_elsewhere
            )
        )
        updates: dict[str, Any] = {
            "temperature": temperature,
            "max_tokens": max_tokens,
            "max_history_size": max_history_size,
            "timeout_seconds": timeout_seconds,
            "instructions": instructions,
            "output_schema": output_schema,
            "transition_config": transition_config,
            "verification_fn": verification_fn,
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
        config = config_with(
            config, **{k: v for k, v in updates.items() if v is not None}
        )
        seconds = self._context.max_seconds if self._context else None
        if seconds is not None and seconds < config.timeout_seconds:
            config = config_with(config, timeout_seconds=seconds)
        self.config: AgentConfig = config
        self.tools = tools
        self.hitl = hitl
        self._api_kwargs: dict[str, Any] = {"llm_interface": self._interface}
        if handler_timeout is not None:
            self._api_kwargs["handler_timeout"] = handler_timeout
        self._refuse_prompt_cache_with_injected_interface()
        self._refuse_run_start()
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
    def _refuse_unserved(envelope: PatternEnvelope) -> None:
        """``AgentError`` for a file this class does not run yet (see the module docstring)."""
        body = envelope.body
        if not is_graph_pattern(envelope):
            raise AgentError(
                f"pattern {envelope.id!r} is not served by Agent yet: it is no graph pattern"
            )
        if (
            set(applied_primitives(envelope)) - _SERVED_PRIMITIVES
            or wrapped_callables(envelope) - _SERVED_CALLABLES
        ):
            raise AgentError(
                f"pattern {envelope.id!r} is not served by Agent yet: it applies a private "
                "primitive or wraps a host callable this version has no seam for"
            )
        if body.run.run_output_keys or body.run.seconds_exempt:
            raise AgentError(
                f"pattern {envelope.id!r} sets run fields that have no seam in this version"
            )

    # -- the run ------------------------------------------------------------------------------

    def _refuse_run_start(self) -> None:
        """The refusals of the file's HITL shape (construction and every run start): a flagged tool
        that a private primitive runs with no approval path, or that nobody can decide on, and what
        a graph has no form for (``pattern_graph.refuse_unsupported``)."""
        # a graph with a private primitive gets that registry alone: no tool of the agent can be named, so
        # a flagged one is refused only for a file that CLAIMS tools or a primitive that runs them
        primitives = applied_primitives(self.envelope)
        if runs_tools(primitives) or (
            primitives and self.envelope.requires.tools != "none"
        ):
            self._refuse_flagged_tools()
        if not primitives:
            self._refuse_unapprovable_flagged_tools()
        refuse_unsupported(self)

    def _refuse_prompt_cache_with_injected_interface(self) -> None:
        """``AgentError`` when ``enable_prompt_cache`` meets an injected ``llm_interface``."""
        if self.config.enable_prompt_cache and self._interface is not None:
            raise AgentError(ErrorMessages.PROMPT_CACHE_WITH_INTERFACE)

    def _make_interface(self) -> LiteLLMInterface:
        """The interface of one run when none was given: the config's model and sampling."""
        extra: dict[str, Any] = (
            {"caching": True} if self.config.enable_prompt_cache else {}
        )
        return LiteLLMInterface(
            model=self.config.model,
            temperature=self.config.temperature,
            max_tokens=self.config.max_tokens,
            **extra,
        )

    def _run_context(self, ceiling: int) -> RunContext:
        """The ``RunContext`` of one run: the agent's settings over the cancel token and the shared
        ledger of the context it was given."""
        host = self._context
        settings: dict[str, Any] = {}
        if self.config.max_history_size is not None:
            settings["max_history_size"] = self.config.max_history_size
        if self.config.transition_config is not None:
            settings["transition_config"] = self.config.transition_config
        if (
            timeout := _handler_seconds(self._api_kwargs.get("handler_timeout"))
        ) is not None:
            settings["handler_timeout"] = timeout
        # the registry the run's `API` serves: the agent's, a view of it, or a private one
        tools = graph_api_kwargs(self).get("tools")
        return RunContext(
            llm_interface=self._interface,
            llm_factory=None if self._interface is not None else self._make_interface,
            event_log=self._event_log,
            max_steps=ceiling,
            max_seconds=self.config.timeout_seconds,
            cancel=host.cancel if host is not None else CancelToken(),
            budget=host.budget if host is not None else None,
            tools=tools,
            api_settings=settings or None,
        )

    def run(
        self, task: str, initial_context: dict[str, Any] | None = None
    ) -> RunResult:
        """The sync name of ``arun``, driven with no event loop."""
        return run_sync(self.arun(task, initial_context))

    def __call__(
        self, task: str, initial_context: dict[str, Any] | None = None
    ) -> RunResult:
        """Callable shorthand: ``agent("task")`` is ``agent.run("task")``."""
        return self.run(task, initial_context)

    def _for_attempt(self, scope: dict[str, Any]) -> Agent:
        """``self``, or for a file with a private primitive a shallow copy that holds this attempt's *scope*
        (the task, the caller's ``initial_context``, the instant the clock runs out, and where a primitive
        keeps the error that ends the run): a copy per run, so a shared agent races nothing."""
        if not applied_primitives(self.envelope):
            return self
        attempt = copy.copy(self)
        attempt._scope = scope
        return attempt

    def _hook_context(self) -> HookContext:
        """A new per-attempt context for the run hooks (``HookContext`` is read only)."""
        return HookContext(
            config=self.config, options=self._options, callables=self._callables
        )

    def _before_run(self, task: str) -> str:
        """The task the attempts run on: the ``before_run`` hooks of the seam applied in declared order."""
        for call in hook_calls(
            self.envelope.body.run.hooks,
            BEFORE_RUN,
            self._hook_context,
            skip=NATIVE_HOOKS,
        ):
            task = call(task)
        return task

    def _held_stop(self, run: RunResult | None) -> RunResult | None:
        """The value of the run-ending error a worker left in the holder, for a file that binds
        ``agents.raise_run_ending_error``; else ``None``."""
        if self._scope is None or not any(
            hook.hook == RAISE_HOOK for hook in self.envelope.body.run.hooks
        ):
            return None
        error = run_holder(self._scope).error
        return None if error is None else stopped_result(error, run)

    def _step_ceiling(self, iterations: int) -> int:
        """The core step ceiling: the plan rule for a file that applies ``CHECK_TOOL``, else the graph's."""
        if CHECK_TOOL in applied_primitives(self.envelope):
            replans = self._options.get("max_replans", Defaults.MAX_REPLANS)
            return plan_step_ceiling(iterations, replans)[0]
        return graph_step_ceiling(iterations, self.envelope.body.run.step_budget)[0]

    def _create_api(self, fsm_def: dict[str, Any], *, with_extras: bool = False) -> API:
        """An ``API`` for a FSM a private primitive runs of its own (a sample): the agent's interface or
        model settings, never the graph's tools and approver. ``with_extras`` is the keyword of
        ``BaseAgent._create_api`` that ``pattern_primitives`` passes to both classes; here the extras
        are always left out, so ``True`` is an ``AgentError`` rather than a silent no-op."""
        if with_extras:
            raise AgentError("Agent builds no API with the graph's tools and approver")
        self._refuse_prompt_cache_with_injected_interface()
        if self._context:  # a cancelled context starts nothing, not even a greeting
            self._context.cancel.raise_if_cancelled()
        kwargs = dict(self._api_kwargs)
        if self.config.transition_config is not None:
            kwargs["transition_config"] = self.config.transition_config
        if (
            self.config.max_history_size is not None
            and "max_history_size" not in kwargs
        ):
            kwargs["max_history_size"] = self.config.max_history_size
        if self.config.enable_prompt_cache and "caching" not in kwargs:
            kwargs["caching"] = True
        try:
            return API.from_definition(
                _with_instructions(fsm_def, self.config.instructions),
                **llm_settings_for(
                    kwargs,
                    model=self.config.model,
                    temperature=self.config.temperature,
                    max_tokens=self.config.max_tokens,
                ),
                **kwargs,
            )
        except ValueError as exc:
            error = _prompt_overflow_error(exc, self.config.instructions, self.tools)
            if error is None:
                raise
            raise error from exc

    # DECISION plan-2026-12-09T152531-f2de25c6/D-026
    # `arun` is the ONE seam of the run hooks on an `Agent` (the seam of `PatternAgent.run`, D-032 of plan
    # a555dcfe, re-targeted): `before_run` once, then attempts, each with its own `HookContext` (`RUN_TASK`,
    # `RUN_ATTEMPT`, `RUN_RESULT` in its scope) and its `after_run` hooks in a `finally`; a `Retry` runs another
    # attempt on the base task plus its note. Do NOT cap the attempts here (the retry hook owns its bound), do
    # NOT wrap `arun` in a second loop and do NOT hand an `on_iteration` hook the `api` (its writer refuses
    # internal-prefixed keys: no grant path).
    async def arun(
        self, task: str, initial_context: dict[str, Any] | None = None
    ) -> RunResult:
        """Run the pattern on *task* (the one body; see the module docstring)."""
        self._refuse_run_start()
        base = self._before_run(task)
        note: str | None = None
        attempt = 0
        while True:
            hooks = self._hook_context()
            open_scope(
                hooks.scope, task, attempt, initial_context, self.config.timeout_seconds
            )
            try:
                hooks.scope[RUN_RESULT] = await self._arun_once(
                    base if note is None else f"{base}\n\n{note}",
                    initial_context,
                    hooks.scope,
                )
            finally:
                retry = self._after_run(hooks)
            if retry is None:
                result: RunResult = hooks.scope[
                    RUN_RESULT
                ]  # a hook may have replaced it
                return result
            note, attempt = retry.note, attempt + 1

    def _after_run(self, hooks: HookContext) -> Retry | None:
        """The ``after_run`` hooks of the seam in declared order (the first ``Retry`` ends the chain)."""
        return run_after(
            hook_calls(
                self.envelope.body.run.hooks,
                AFTER_RUN,
                lambda: hooks,
                skip=NATIVE_HOOKS,
            )
        )

    async def _arun_once(
        self, task: str, initial_context: dict[str, Any] | None, scope: dict[str, Any]
    ) -> RunResult:
        """One attempt on *task*: ``_arun_attempt`` on the copy that holds the *scope*, and the value of
        the run-ending error a worker left in the holder (it outranks the failure it caused, D-024)."""
        attempt = self._for_attempt(scope)
        try:
            result = await attempt._arun_attempt(task, initial_context)
        except Exception:
            if (stop := attempt._held_stop(None)) is not None:
                return stop
            raise
        return attempt._held_stop(result) or result

    async def _arun_attempt(
        self, task: str, initial_context: dict[str, Any] | None
    ) -> RunResult:
        """One run of the pattern on *task*, on the copy that holds its scope (``_for_attempt``)."""
        envelope = self.envelope
        primitives = applied_primitives(envelope)
        caller = filter_caller_inputs(
            initial_context,
            side=InputSide.IN_PROCESS,
            source="initial_context",
            owned=run_owned_keys(graph_run_output_keys(envelope)),
        )
        # a private primitive calls `execute(call)` with no grant: nothing passes `gated=` then
        if not primitives:
            # an agent that reads `execute` needs the gated keyword (see `refuse_execute_without_gated`)
            refuse_execute_without_gated(self.tools)
        hidden = graph_run_output_keys(envelope)
        own_outputs = PATTERN_RUN_OUTPUTS.get(envelope.id, frozenset())
        if primitives:
            # the pattern's own outputs stay out of the field prompt keys
            hidden |= own_outputs
        fsm = graph_definition(
            envelope,
            tools=self.tools,
            approval=self._hitl_active,
            options=graph_options(envelope, self._options, self.config.max_iterations),
            output_schema=self.config.output_schema,
            task=task,
            initial_context=caller,
            hidden=hidden,
            text_variables=self._texts or None,
        )
        definition, _ = API.process_fsm_definition(
            _with_instructions(fsm, self.config.instructions)
        )
        record = {"options": dict(self._options), "variables": {}}
        instance = FsmInstance(
            FsmBodyExecutable(envelope, approver=self.hitl),
            definition,
            record,
            definition_digest(definition),
        )
        ceiling = self._step_ceiling(
            pattern_iterations(envelope, self._options, self.config.max_iterations)
        )
        agent_type = envelope.body.run.agent_type or envelope.id
        holder: dict[str, API] = {}

        def setup(api: API) -> Callable[[str, int], None]:
            holder["api"] = api
            self._register_lifecycle_handlers(api, agent_type)
            upkeep = graph_upkeep(api, envelope, hitl=self.hitl, scope=self._scope)
            hooked = iteration_hook(
                api, envelope.body.run.hooks, self._hook_context, skip=NATIVE_HOOKS
            )
            if hooked is None:
                return upkeep

            def before_step(conversation_id: str, step: int) -> None:
                upkeep(conversation_id, step)
                hooked(conversation_id, step)  # after the agent's own upkeep, as ever

            return before_step

        def finish(result: RunResult, data: Mapping[str, Any]) -> RunResult:
            return self._verdict(holder["api"], result, data, agent_type)

        # the keys the pattern writes for itself are dropped again at the seed, as `_init_context` does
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
        try:
            return await instance.arun(
                {"task": task},
                context=self._run_context(ceiling),
                seed=self._seed(task, seeded),
                setup=setup,
                finish=finish,
            )
        except AgentError:
            raise
        except Exception as error:
            raise AgentError(
                f"{agent_type.title()} execution failed: {error}",
                details={"task": task},
            ) from error

    def _seed(self, task: str, caller: Mapping[str, Any]) -> dict[str, Any]:
        """The context a run starts with: the caller's keys, then the run's own (``_init_context`` of
        ``BaseAgent``, same keys and order); the file's ``context_seed`` last."""
        reserved = {
            ContextKeys.TASK,
            ContextKeys.AGENT_TRACE,
            ContextKeys.ITERATION_COUNT,
            ContextKeys.MAX_ITERATIONS_REACHED,
        }
        if conflicts := reserved & caller.keys():
            logger.warning(
                f"initial_context contains reserved keys that will be overwritten: {conflicts}"
            )
        seed: dict[str, Any] = dict(caller)
        seed[ContextKeys.TASK] = task
        seed[ContextKeys.AGENT_TRACE] = []
        seed[ContextKeys.ITERATION_COUNT] = 0
        # DECISION plan-2026-09-24T091842-c1d5bfbc/D-007 (moved with the seed): the forced-stop flag
        # starts False and only the limiter and stall states write True; the model never can.
        seed[ContextKeys.MAX_ITERATIONS_REACHED] = False
        seed[ContextKeys.OBSERVATION_COUNT] = 0
        response_format = _output_response_format(self.config.output_schema)
        if response_format is not None:
            seed[CONTEXT_KEY_OUTPUT_RESPONSE_FORMAT] = response_format
        # the file's seed, a deep copy, over the pattern's own extras (a seed value of a file holds no dict)
        seed.update(copy.deepcopy(dict(PATTERN_SEED_EXTRAS.get(self.envelope.id, {}))))
        seed.update(copy.deepcopy(dict(self.envelope.body.run.context_seed)))
        return seed

    def parsed(self, result: RunResult) -> BaseModel | None:
        """The ``output_schema`` instance read from the answer and the public context of *result*.

        ``None`` when no schema was set or no source validates. Never raises.
        """
        parsed: BaseModel | None = self._try_parse_structured_output(
            result.answer or "", dict(result.outputs)
        )
        return parsed
