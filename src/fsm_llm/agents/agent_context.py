"""``AgentRunContext``: the interface, the run context and the sample API of an ``Agent`` (plan f2de25c6 step 4.2: a
pure move out of ``agent.py``, which has to stay under its size ceiling).

Interface contract (a mixin of ``Agent``: it reads ``config``, ``tools``, ``envelope`` and the private ``_interface``,
``_event_log``, ``_context`` and ``_host`` the class sets):

- ``HostObjects``: what the host gave the agent for the ``API`` of its runs, beside its interface (``_interface``).
- ``_make_interface(model=None) -> LiteLLMInterface``: the interface the agent builds when none was given (of one run,
  and of the solve of a ``reason`` call), for *model* or ``config.model``.
- ``_run_context(ceiling, graph_kwargs) -> RunContext``: the ``RunContext`` of one run: the agent's settings over the cancel token
  and the shared ledger of the context it was given; *graph_kwargs* is the ONE ``graph_api_kwargs(agent)`` of the run (its
  private registry and its catalog must be the same objects the run's ``API`` is given).
- ``_create_api(fsm_def) -> API``: an ``API`` for a FSM a private primitive runs of its own.
- ``_refuse_prompt_cache_with_injected_interface()``: ``AgentError`` when ``enable_prompt_cache`` meets an injected
  ``llm_interface``.
- ``_register_lifecycle_handlers(api, agent_type)``: the ERROR, context-compactor and (opt-in) observation-summarizer
  handlers every run registers on its ``API`` (moved here from the deleted ``RegistrationMixin``, step 9.6).
- ``_handler_seconds(value)``: the ``handler_timeout`` a run's ``API`` is given.
- ``_seconds_exempt(states) -> frozenset[str]``: the state ids of one run's FSM in which a spent ``timeout_seconds``
  does not end the run (the ``seconds_exempt_states`` of the run loop; plan f2de25c6 D-050).
"""

from __future__ import annotations

import copy
import math
from collections.abc import Collection, Mapping
from dataclasses import dataclass
from typing import Any

from fsm_llm import API
from fsm_llm.agents.constants import (
    ContextKeys,
    ErrorMessages,
    HandlerNames,
    HandlerPriorities,
    NativeFCStates,
)
from fsm_llm.agents.fsm_definitions.native_fc import native_seed
from fsm_llm.agents.outcome import (
    _output_response_format,
    _prompt_overflow_error,
    _with_instructions,
)
from fsm_llm.agents.pattern_specs import spec_of
from fsm_llm.agents.settings import AgentSettings
from fsm_llm.agents.summarization import make_observation_summarizer
from fsm_llm.constants import CONTEXT_KEY_OUTPUT_RESPONSE_FORMAT
from fsm_llm.context import ContextCompactor
from fsm_llm.core.definitions import AgentError
from fsm_llm.core.definitions.executable import ExecutableEnvelope
from fsm_llm.engine.api.helpers import llm_settings_for
from fsm_llm.engine.context import CancelToken, RunContext
from fsm_llm.handlers import HandlerTiming
from fsm_llm.llm import LiteLLMInterface
from fsm_llm.logging import logger
from fsm_llm.tools import ToolRegistry

#: The keys of one step that are dropped before the next (a run's compactor, and a frame's upkeep).
TRANSIENT_KEYS = (
    ContextKeys.TOOL_RESULT,
    ContextKeys.TOOL_STATUS,
    ContextKeys.TOOL_ERROR,
)

__all__ = ["TRANSIENT_KEYS", "AgentRunContext", "HostObjects"]


@dataclass(frozen=True)
class HostObjects:
    """The ``API`` keywords of an agent's runs that the host gave, beside the interface (``Agent._interface``).

    A field at its default was not given: ``api_kwargs()`` leaves it out.
    """

    handler_timeout: float | None = None
    seed: int | None = None
    handlers: tuple[Any, ...] = ()
    roles: Any = None

    def api_kwargs(self) -> dict[str, Any]:
        """The given fields under their ``API`` keyword names, in a new dict."""
        given: dict[str, Any] = {}
        if self.handler_timeout is not None:
            given["handler_timeout"] = self.handler_timeout
        if self.seed is not None:
            given["seed"] = self.seed
        if self.handlers:
            given["handlers"] = list(self.handlers)
        if self.roles is not None:
            given["roles"] = self.roles
        return given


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


class AgentRunContext:
    """The run-context methods of ``Agent`` (see the module docstring)."""

    config: AgentSettings
    tools: ToolRegistry | None
    _interface: Any
    _event_log: Any
    _context: RunContext | None
    _host: HostObjects
    envelope: ExecutableEnvelope
    #: The registry the run's ``API`` resolves ``call`` targets in (the members of a swarm).
    _targets: Any

    def _refuse_prompt_cache_with_injected_interface(self) -> None:
        """``AgentError`` when ``enable_prompt_cache`` meets an injected ``llm_interface``."""
        # DECISION plan-2026-10-01T093600-944e2692/D-038: refuse, never drop (moved here from the deleted
        # base class, plan f2de25c6 step 7.2). Do NOT add `caching` only when no interface is injected (the flag would then be
        # ignored silently), and do NOT let core's refusal name a `caching` kwarg the caller never passed. See D-038.
        if self.config.enable_prompt_cache and self._interface is not None:
            raise AgentError(ErrorMessages.PROMPT_CACHE_WITH_INTERFACE)
        if self._host.seed is not None and self._interface is not None:
            raise AgentError(
                "seed is a setting of the LLM interface an agent builds: it cannot be given beside llm_interface"
            )

    def _make_interface(self, model: str | None = None) -> LiteLLMInterface:
        """The interface the agent builds when none was given: *model*, else the config's, and the config's sampling."""
        extra: dict[str, Any] = (
            {"caching": True} if self.config.enable_prompt_cache else {}
        )
        if self._host.seed is not None:
            extra["seed"] = self._host.seed
        return LiteLLMInterface(
            model=model or self.config.model,
            temperature=self.config.temperature,
            max_tokens=self.config.max_tokens,
            **extra,
        )

    def _run_context(self, ceiling: int, graph_kwargs: dict[str, Any]) -> RunContext:
        """The ``RunContext`` of one run: the agent's settings over the cancel token and the shared
        ledger of the context it was given."""
        # DECISION plan-2026-09-30T062855-07ad3f8c/D-030 (moved here from the deleted run drivers, plan f2de25c6 step
        # 7.2): the run loop, the step cap and the wall-clock budget are core's (`run_until_terminal`, through
        # `FsmInstance.arun`); the ceiling and `max_seconds` below are only handed to it. Do NOT bring back a `while`
        # loop, a step counter or a synthetic `converse` turn in this package, and do NOT filter `[state]` markers: a
        # step has no user message and a silent state returns no text. If a pattern needs a budget or loop behaviour
        # core cannot express, extend core's loop with a core test. See decisions.md D-030.
        host = self._context
        settings: dict[str, Any] = {}
        if self.config.max_history_size is not None:
            settings["max_history_size"] = self.config.max_history_size
        if self.config.transition_config is not None:
            settings["transition_config"] = self.config.transition_config
        if (timeout := _handler_seconds(self._host.handler_timeout)) is not None:
            settings["handler_timeout"] = timeout
        # the registry the run's `API` serves: the agent's, a view of it, or a private one
        tools = graph_kwargs.get("tools")
        return RunContext(
            llm_interface=self._interface,
            llm_factory=None if self._interface is not None else self._make_interface,
            event_log=self._event_log,
            max_steps=ceiling,
            max_seconds=self.config.timeout_seconds,
            cancel=host.cancel if host is not None else CancelToken(),
            budget=host.budget if host is not None else None,
            tools=tools,
            registry=self._targets,
            api_settings=settings or None,
        )

    def _seconds_exempt(self, states: Collection[str]) -> frozenset[str]:
        """The state ids among *states* (the built FSM's) in which a spent clock does not end the run:
        for ``native_fc``, ``NativeFCStates.SECONDS_EXEMPT`` (once the model loop is done the run finishes,
        so an answer in hand is never lost, D-032 of plan 944e2692). Ids the FSM does not have (a removal
        variant dropped them) are left out, as the core run loop refuses an unknown id."""
        if not spec_of(self.envelope).native:
            return frozenset()
        return frozenset(NativeFCStates.SECONDS_EXEMPT & set(states))

    def _create_api(self, fsm_def: dict[str, Any]) -> API:
        """An ``API`` for a FSM a private primitive runs of its own (a sample): the agent's interface or
        model settings, never the graph's tools and approver."""
        self._refuse_prompt_cache_with_injected_interface()
        if self._context:  # a cancelled context starts nothing, not even a greeting
            self._context.cancel.raise_if_cancelled()
        kwargs = {"llm_interface": self._interface, **self._host.api_kwargs()}
        if self.config.transition_config is not None:
            kwargs["transition_config"] = self.config.transition_config
        if self.config.max_history_size is not None:
            kwargs["max_history_size"] = self.config.max_history_size
        if self.config.enable_prompt_cache:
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

    def _seed(self, task: str, caller: Mapping[str, Any]) -> dict[str, Any]:
        """The context a run starts with: the caller's keys, then the run's own (the keys a run seeds, in this order); the file's ``context_seed`` last."""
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
        seed.update(copy.deepcopy(dict(spec_of(self.envelope).seed)))
        seed.update(copy.deepcopy(dict(self.envelope.body.agent_block.context_seed)))
        return native_seed(seed, task) if spec_of(self.envelope).native else seed

    def _register_lifecycle_handlers(self, api: API, agent_type: str) -> None:
        """Register the ERROR, context-compactor and summarizer handlers.

        Shared by every run (``Agent`` registers them in ``setup``), so every run
        path registers the exact same lifecycle handlers.
        """

        def _error_handler(ctx: dict[str, Any]) -> dict[str, Any]:
            logger.warning(
                f"Agent error in {agent_type}: state={ctx.get('_current_state', '?')}"
            )
            return {}

        api.register_handler(
            api.create_handler(HandlerNames.ERROR)
            .with_priority(HandlerPriorities.ERROR)
            .at(HandlerTiming.ERROR)
            .do(_error_handler)
        )

        compactor = ContextCompactor(transient_keys=set(TRANSIENT_KEYS))
        api.register_handler(
            api.create_handler(HandlerNames.CONTEXT_COMPACTOR)
            .with_priority(HandlerPriorities.END_CONVERSATION)
            .at(HandlerTiming.PRE_PROCESSING)
            .do(compactor.compact)
        )

        # Opt-in observation summarization (config.auto_summarize_after).
        # No-op for agents that don't accumulate observations.
        if self.config.auto_summarize_after:
            summarizer = make_observation_summarizer(self.config.auto_summarize_after)
            api.register_handler(
                api.create_handler(HandlerNames.OBSERVATION_SUMMARIZER)
                .with_priority(HandlerPriorities.END_CONVERSATION)
                .at(HandlerTiming.PRE_PROCESSING)
                .do(summarizer)
            )
