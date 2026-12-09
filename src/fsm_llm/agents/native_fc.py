"""
NativeFunctionCallingReactAgent: a ReAct loop on provider-native function
calling, run by core as an FSM.

The stock agents select tools by typed field extraction (the model writes
``tool_name``/``tool_input`` into context). This agent instead declares the
registry's tools to the provider (``tools=registry.get_json_schemas()``) and
reads the structured ``tool_calls`` the model returns, through core's
llm state (``State.llm``, ``LLMInterface.complete``).

``build_native_fc_fsm`` (``fsm_definitions/native_fc.py``) is the graph, with no
handler: ``call_model`` (one model turn with the tools) -> ``run_tools`` (a private
primitive, ``native_fc_turns``, runs each call through ``ToolRegistry.execute``) ->
``call_model``, then at most one forced final-tool turn, at most one
``output_schema`` repair turn, and ``conclude``. ``BaseAgent._standard_run`` drives it on core's bounded run;
every model request goes through the run's ``LLMInterface`` (inject one with
``llm_interface=``, the test and metering seam).

Example::

    from fsm_llm.agents import AgentConfig, ToolRegistry
    from fsm_llm.agents.native_fc import NativeFunctionCallingReactAgent

    agent = NativeFunctionCallingReactAgent(
        tools=registry, config=AgentConfig(model="gpt-4o-mini"),
    )
    result = agent.run("What is the weather in Paris?")

``system_policy`` appends caller-owned STANDING instructions (rules, gates,
output shape: anything true for every turn of the dispatch) to the system
message, leaving the user turn to carry only that turn's task. It is read at
``run()`` time, so a caller that obtains the agent from a factory may set the
attribute afterwards. Default ``None`` reproduces the base system message
byte for byte.
"""

from __future__ import annotations

from typing import Any, ClassVar

from fsm_llm.agents.constants import (
    NativeFCStates,
)
from fsm_llm.tools import ToolRegistry

from .definitions import AgentConfig, AgentTrace
from .fsm_definitions.native_fc import (
    NATIVE_SYSTEM_PROMPT,
    build_native_fc_fsm,
    check_system_policy,
    native_seed,
    native_step_ceiling,
    native_system_message,
)
from .native_fc_turns import _FORCE_WRITE_PROMPT as _FORCE_WRITE_PROMPT
from .native_fc_turns import _REPAIR_PROMPT as _REPAIR_PROMPT
from .pattern_agent import PatternAgent
from .pattern_inputs import PATTERN_RUN_OUTPUTS
from .pattern_judges import native_answer, native_clean

_SYSTEM_PROMPT = NATIVE_SYSTEM_PROMPT  # the name the tests of this class read


class NativeFunctionCallingReactAgent(PatternAgent):
    """ReAct loop driven by provider-native function calling, run by core.

    Args:
        tools: Tool registry (non-empty, no ``requires_approval`` tool: this
            pattern has no approval gate).
        config: AgentConfig (model, max_iterations = model loop turns,
            timeout, temperature, output_schema, force_final_tool, ...).
        system_policy: Standing instructions appended to the system message.
            ``None`` (the default) falls back to ``config.instructions``; when
            both are unset the system message is the base prompt.
        seed: Optional sampling seed sent with every model request (an
            ``api_kwargs`` entry of the run's ``LiteLLMInterface``). ``None``
            (the default) sends no ``seed`` key at all.
        **api_kwargs: Passed to ``API.from_definition`` like every pattern's
            (``llm_interface=`` injects the interface every model turn uses).
    """

    tools: ToolRegistry  # always set (``PatternAgent.tools`` may be None)

    # Keys the run writes for itself; a caller's ``initial_context`` never
    # seeds them (``filter_caller_inputs``; ``_init_context`` resets the transcript).
    _run_output_keys: ClassVar[frozenset[str]] = PATTERN_RUN_OUTPUTS["native_fc"]
    # DECISION plan-2026-10-01T093600-944e2692/D-032: past the model loop the
    # run finishes even when the clock is spent, so a final answer in hand is
    # never lost to the forced or repair turn (e1f63a9 checked the clock only
    # before loop turns). Do NOT add a clock check, a deadline flag or a loop
    # in this agent: core's `seconds_exempt_states` carries it. See D-032.
    _seconds_exempt_states: ClassVar[frozenset[str]] = NativeFCStates.SECONDS_EXEMPT

    def __init__(
        self,
        tools: ToolRegistry,
        config: AgentConfig | None = None,
        system_policy: str | None = None,
        *,
        seed: int | None = None,
        **api_kwargs: Any,
    ) -> None:
        from .base import reject_misplaced_kwargs
        from .pattern_files import load_envelope  # lazy: reads the file

        # the base denylist (`hitl=` is a TypeError here): `PatternAgent` names `hitl` itself
        reject_misplaced_kwargs(type(self).__name__, api_kwargs)
        super().__init__(
            load_envelope("native_fc"),
            tools=tools,
            config=config,
            callables={"parse_structured": self._try_parse_structured_output},
            **api_kwargs,
        )
        self.seed = seed
        self.system_policy = (
            system_policy if system_policy is not None else self.config.instructions
        )

    @property
    def system_policy(self) -> str | None:
        """Standing instructions appended to the system message, or ``None``.

        Public and settable after construction on purpose (see
        :meth:`_system_message`); setting anything but a ``str`` or ``None``
        raises ``TypeError``.
        """
        return self._system_policy

    @system_policy.setter
    def system_policy(self, value: str | None) -> None:
        self._system_policy = check_system_policy(value)

    @property
    def seed(self) -> int | None:
        """The sampling seed of every model request, or ``None`` (no key).

        Stored as the ``seed`` entry of the agent's ``api_kwargs``, which
        ``_create_api`` reads at each ``run()``: setting it after construction
        takes effect on the next run.
        """
        seed = self._api_kwargs.get("seed")
        return seed if isinstance(seed, int) else None

    @seed.setter
    def seed(self, value: int | None) -> None:
        if value is None:
            self._api_kwargs.pop("seed", None)
        else:
            self._api_kwargs["seed"] = value

    def _system_message(self) -> str:
        """Return this run's system message: the base prompt plus any policy.

        Interface contract (1 call site, :meth:`_fsm_for_run`; the attribute it reads is
        public because callers set it post-construction): reads ``self.system_policy`` at
        CALL time, not at construction (``native_system_message``, which holds the rule).
        """
        return native_system_message(self.system_policy)

    def _fsm_for_run(
        self, task: str, initial_context: dict[str, Any] | None
    ) -> dict[str, Any]:
        """The FSM of one run through ``build_native_fc_fsm``: the tools, the system message,
        ``config.force_final_tool`` and ``config.output_schema`` are read now."""
        # DECISION plan-2026-10-01T093600-944e2692/D-028: this agent is an FSM run by core
        # (`_standard_run`, through `PatternAgent.run`); its model turns are llm states. Do NOT
        # bring back a loop over model turns, a provider call, a request builder or an injectable
        # completion function here: every request rule lives once in core's `llm` package (D-027)
        # and the test seam is `llm_interface=`. See decisions.md D-009, D-028.
        return build_native_fc_fsm(
            self.tools.get_json_schemas(),
            instructions=self._system_message(),
            force_final_tool=self.config.force_final_tool,
            repair=self.config.output_schema is not None,
        )

    def _init_context(
        self,
        task: str,
        initial_context: dict[str, Any] | None = None,
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """The standard context plus the transcript, which is the task as the one user turn."""
        return native_seed(super()._init_context(task, initial_context, extra), task)

    # The one pass over the final context before it is returned and judged.
    def _build_trace(self, final_context: dict[str, Any], iteration: int) -> AgentTrace:
        """The base trace, taken after the final context is cleaned (``pattern_judges.native_clean``)."""
        native_clean(final_context)
        return super()._build_trace(final_context, iteration)

    def _step_ceiling(self, max_iterations: int) -> tuple[int, str]:
        """Two core steps per model loop turn plus the post-loop turns."""
        return native_step_ceiling(max_iterations)

    def _extract_answer(
        self,
        final_context: dict[str, Any],
        responses: list[str],
        extra_keys: list[str] | None = None,
    ) -> str:
        """The run's answer, exactly as the turns recorded it (``""`` if none).

        Every state is silent, so there is no reply to fall back to.
        """
        return native_answer(final_context)

    def _try_parse_structured_output(
        self, answer: str, context: dict[str, Any] | None = None
    ) -> Any:
        """Parse *answer* against ``config.output_schema``; context is ignored.

        The answer is this pattern's only structured source: a context key
        named like a schema field (a caller's ``initial_context`` entry, a
        handler key) must never stand in for what the model answered.
        """
        return super()._try_parse_structured_output(answer)
