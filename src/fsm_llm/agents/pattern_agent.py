"""``PatternAgent``: the agent that runs a pattern file.

A pattern is an executable document of kind ``pattern`` (see ``pattern_files``): a static FSM
template, named variants, typed holes and a run block. A file binds no handler: its tools, its
approval and its private steps are ``call`` states the engine applies (``pattern_graph``, GRAPH
mode). ``PatternAgent`` is the one run body on ``BaseAgent._standard_run``: per run it instantiates
the template (``pattern_inputs.pattern_fsm``) and builds a fresh ``HookContext`` for the run hooks.
The pattern agent classes are thin subclasses; a user file runs through it as it stands.

Interface contract:

- ``PatternAgent(envelope, tools=None, config=None, hitl=None, options=None, callables=None,
  **api_kwargs)``: ``envelope`` is a LOADED ``PatternEnvelope`` (a preset already resolved).
  ``tools`` is required and non-empty when the file lists ``tools`` in ``requires.callables`` or is
  a graph whose ``requires.tools`` is not ``none`` (a graph that declares the ``without_tools``
  variant needs none); every tool named in ``requires.tools`` must be registered. ``options`` are
  the caller's options: a boolean option with the name of a variant selects it; an option named
  ``approval`` or like an input the agent derives is refused (``AgentError``). ``callables`` are
  named host objects a hook or a private step reads.
- The run block: ``agent_type``, ``answer_keys``, ``success_keys``, ``evidence_keys``, ``judged``,
  ``context_seed`` and the hooks. ``before_run`` rewrites the task once; ``after_run`` hooks run in
  declared order when each attempt's loop ends, also when it raised, and may replace the result in
  ``context.scope[RUN_RESULT]`` or return a ``Retry`` (another attempt on the task plus its note);
  ``on_iteration`` hooks run at every step and write only through a writer that refuses an
  internal-prefixed key. ``run_output_keys`` and ``seconds_exempt`` are not supported and are
  REFUSED at construction (``AgentError``), never ignored; so is ``step_budget`` on a file that is
  no graph (a graph reads it as its steps per iteration, ``_step_ceiling``).
- HITL, fail closed: a graph run hands ``hitl`` to the engine as ``API(approver=)``, which asks once
  per gated call, and a flagged tool the run could not ask about is refused at construction and at
  the start of every run (``_refuse_run_start``; that includes a file whose private primitive runs
  tools and a non-graph file that claims tools). A ``HumanInTheLoop`` given to a graph that applies
  a private primitive, or to a file that is no graph, is refused at construction. A file whose
  ``requires.tools`` is ``none`` refuses ``tools=`` and ``hitl=`` as ``reject_misplaced_kwargs``
  does.
- ``run(task, initial_context=None) -> AgentResult`` and ``run_stream(...)``: one call-local
  ``HookContext`` per attempt, never stored on ``self``. A subclass that builds the FSM another way
  overrides ``_fsm_for_run(task, initial_context)``.
"""

from __future__ import annotations

import copy
import time
from collections.abc import Awaitable, Callable, Iterator, Mapping
from functools import partial
from typing import Any

from fsm_llm import API
from fsm_llm.agents.constants import Defaults, LogMessages
from fsm_llm.agents.pattern_callables import GATE_CALLABLES, wrapped_callables
from fsm_llm.agents.pattern_chain import chain_cut_off, keep_gate_turn
from fsm_llm.agents.pattern_graph import (
    answer_marked_cut,
    carried_cut_off,
    carry_cut_off,
    cut_observations,
    graph_api_kwargs,
    graph_fsm,
    graph_run_output_keys,
    graph_step_ceiling,
    is_graph_pattern,
    refusal_keeper,
    refuse_unsupported,
)
from fsm_llm.agents.pattern_inputs import (
    TOOLLESS_VARIANT,
    pattern_fsm,
    refuse_reserved_options,
    resolved_options,
)
from fsm_llm.agents.pattern_primitives import (
    CHECK_TOOL,
    applied_primitives,
    drop_record_value,
    failed_critical_call,
    plan_step_ceiling,
    runs_tools,
)
from fsm_llm.agents.pattern_tools import records_results
from fsm_llm.agents.run_hooks import (
    RUN_ATTEMPT,
    RUN_DEADLINE,
    RUN_RESULT,
    RUN_SEED,
    RUN_TASK,
    HookContext,
    Retry,
)
from fsm_llm.agents.run_hooks.hooks import RETRY_HOOKS
from fsm_llm.constants import has_internal_prefix, is_forbidden_context_entry
from fsm_llm.core.definitions import AgentError
from fsm_llm.core.definitions.executable import PatternEnvelope
from fsm_llm.core.definitions.executable_pattern import PatternBody
from fsm_llm.engine.executables.namespaces import HANDLERS
from fsm_llm.engine.kinds.call_inputs import InputSide, filter_caller_inputs
from fsm_llm.handlers import HandlerErrorMode
from fsm_llm.logging import logger
from fsm_llm.policy import HumanInTheLoop
from fsm_llm.tools import ToolRegistry

from .base import (
    BaseAgent,
    caller_prompt_keys,
    pattern_run_output_keys,
    reject_misplaced_kwargs,
)
from .base.helpers import adopt_context, run_owned_keys
from .definitions import AgentConfig, AgentResult, config_with, default_agent_config

__all__ = ["PatternAgent"]

_NO_SEAM = ("step_budget", "run_output_keys", "seconds_exempt")
#: The run fields of `_NO_SEAM` a graph pattern serves: `step_budget` is its steps per iteration (`_step_ceiling`).
_GRAPH_SERVED = frozenset({"step_budget"})
_BEFORE_RUN, _AFTER_RUN, _ON_ITERATION = "before_run", "after_run", "on_iteration"


#: The ``AgentConfig`` fields a file's option is APPLIED to (D-033): limits and numbers. An option
#: named like another field (``instructions``, ``force_final_tool``, ``output_schema``, ...) stays a
#: plain option of the file and never reaches the config: only a declared text variable puts text into
#: a prompt, and a model-written preset must not pick the forced tool (D-035).
_FILE_CONFIG_FIELDS = frozenset(
    {
        "max_iterations",
        "timeout_seconds",
        "temperature",
        "max_tokens",
        "max_history_size",
        "enable_prompt_cache",
        "reflect_every_n",
        "auto_summarize_after",
    }
)


def _config_option_names(body: PatternBody) -> list[str]:
    """The options of the file that are applied to the ``AgentConfig`` (``_FILE_CONFIG_FIELDS``)."""
    return [n for n in body.options_schema.properties if n in _FILE_CONFIG_FIELDS]


def _config_from_options(
    config: AgentConfig | None,
    body: PatternBody,
    given: Mapping[str, Any],
    llm_interface: Any,
) -> AgentConfig | None:
    """*config* with the options of the file that are applied to ``AgentConfig`` fields.

    Only a ``PatternAgent`` itself applies them (a preset or a user file): a thin class such as
    ``PromptChainAgent`` owns its options (its ``max_iterations`` is a step budget, not the config's).
    Precedence: an option the caller gave, then a field the host's *config* set itself, then the file's
    default. ``model`` is not one of them, so the config, the interface or ``LLM_MODEL`` decides it.
    With no such option the result is *config* as it is (possibly ``None``).
    """
    fields = _config_option_names(body)
    if not fields:
        return config
    base = config or default_agent_config(llm_interface)
    own = base.model_fields_set if config is not None else set()
    updates = {
        n: given[n] if n in given else body.options[n]
        for n in fields
        if n in given or (n in body.options and n not in own)
    }
    return config_with(base, **updates) if updates else config


class PatternAgent(BaseAgent):
    """Run a pattern file on ``_standard_run``; see the module docstring."""

    #: The scope of the attempt a copy of the agent runs (``_for_attempt``).
    _scope: dict[str, Any] | None = None

    def __init__(
        self,
        envelope: PatternEnvelope,
        tools: ToolRegistry | None = None,
        config: AgentConfig | None = None,
        hitl: HumanInTheLoop | None = None,
        options: Mapping[str, Any] | None = None,
        callables: Mapping[str, Any] | None = None,
        **api_kwargs: Any,
    ) -> None:
        body = envelope.body
        # graph mode (``pattern_graph``): a template body or a private primitive
        self._graph = is_graph_pattern(envelope)
        if unsupported := [
            f
            for f in _NO_SEAM
            if getattr(body.run, f) and not (self._graph and f in _GRAPH_SERVED)
        ]:
            raise AgentError(
                f"pattern {envelope.id!r} sets run fields {unsupported} that have no "
                "seam in this version; they are refused, not ignored"
            )
        # DECISION plan-2026-11-24T043150-a555dcfe/D-035
        # "This file runs tools" is decided by a `requires.tools` that is not "none" (a list of
        # names or "some"), never by the claim "some" alone, and by what its private primitive does
        # (`runs_tools`). A runner with no approval path refuses a flagged tool. Do NOT narrow this
        # back to `== "some"`, and do NOT trust a claim over what the file applies.
        self._executes_tools = envelope.requires.tools != "none"
        # a private primitive of a graph runs tools with no approval path (`pattern_primitives`)
        self._primitives = applied_primitives(envelope)
        self._ungated_runner = runs_tools(self._primitives)
        # a hook that can ask for a retry needs the finished result: a stream goes through `run` (D-035)
        self._retrying = any(hook.hook in RETRY_HOOKS for hook in body.run.hooks)
        # a graph template that declares `without_tools` runs with no tool at all (D-001 of plan 791517ca): the
        # variant is selected for a `None` or empty registry (`pattern_fsm`); react and reflexion declare none
        toolless_ok = self._graph and TOOLLESS_VARIANT in body.variants
        if not toolless_ok and (
            "tools" in envelope.requires.callables
            or (self._graph and envelope.requires.tools != "none")
        ):
            if tools is None:
                raise AgentError(
                    f"pattern {envelope.id!r} requires tools and none were given"
                )
            self._require_tools(tools)
        wanted = envelope.requires.tools
        if isinstance(wanted, list) and (
            absent := [n for n in wanted if tools is None or n not in tools]
        ):
            raise AgentError(
                f"pattern {envelope.id!r} requires the tools {absent}, which the registry lacks"
            )
        refuse_reserved_options(envelope, options or {})
        # the ONE resolved mapping (D-035): the caller's options checked against the schema plus the
        # file's defaults, read by the handler context, the hooks and the FSM builder alike; the
        # defaults of an option the config carries are left to the config (see `resolved_options`)
        standalone = type(self) is PatternAgent
        self._options = resolved_options(
            envelope,
            options or {},
            config_named=_config_option_names(body) if standalone else (),
        )
        if envelope.requires.tools == "none":
            # a pattern with no tools: `tools=` and `hitl=` are named here, so the base denylist
            # (which looks at **api_kwargs) would never see them (D-003 of plan 06a5ec0a)
            reject_misplaced_kwargs(
                type(self).__name__,
                {k: v for k, v in (("tools", tools), ("hitl", hitl)) if v is not None},
            )
        if hitl is not None and (not self._graph or self._primitives):
            raise AgentError(
                f"pattern {envelope.id!r} asks no approval: a HumanInTheLoop given to "
                "it could never be consulted"
            )
        # a context supplies the interface the config below reads (D-008 of plan 7efd5cb4)
        context = adopt_context(self, api_kwargs.pop("context", None), api_kwargs)
        # a class that stands behind a file owns its options (D-033)
        if standalone:
            config = _config_from_options(
                config, body, options or {}, api_kwargs.get("llm_interface")
            )
        super().__init__(config, context=context, **api_kwargs)
        self.envelope = envelope
        self.tools = tools
        self.hitl = hitl
        self._callables = dict(callables or {})
        self._refuse_run_start()
        # DECISION plan-2026-09-12T065608-089d0ec7/D-014
        # No per-run state on `self` (none is ever assigned anywhere in this class): an object
        # shared across concurrent run()/run_stream() calls is the D-004/D-014 race. Each call
        # builds its own call-LOCAL HookContext (see `run`).
        logger.info(
            LogMessages.AGENT_STARTED.format(
                tool_count=len(tools) if tools is not None else 0,
                model=self.config.model,
            )
        )

    @property
    def _agent_type(self) -> str:
        return self.envelope.body.run.agent_type or self.envelope.id

    def _refuse_run_start(self) -> None:
        """The flagged-tool refusal of the file's HITL shape (construction and every run start)."""
        # a graph with a private primitive gets that registry alone: no tool of the agent can be named,
        # so a flagged one is refused only for a file that CLAIMS tools (D-035) or a primitive that runs them
        private = self._graph and bool(self._primitives)
        if self._ungated_runner or (
            self._executes_tools and (private or not self._graph)
        ):
            self._refuse_flagged_tools()
        if self._graph and not private:
            self._refuse_unapprovable_flagged_tools()
        if self._graph:
            refuse_unsupported(self)

    def _fsm_for_run(
        self, task: str, initial_context: dict[str, Any] | None
    ) -> dict[str, Any]:
        """The FSM of one run: the file instantiated under the agent's state."""
        if self._graph:
            return graph_fsm(self, task, initial_context)
        return pattern_fsm(
            self.envelope,
            tools=self.tools,
            task_description=task[: Defaults.MAX_TASK_PREVIEW_LENGTH],
            options=self._options,
            output_schema=self.config.output_schema,
            # a pattern leaves its own outputs out of the caller's prompt keys
            context_keys=caller_prompt_keys(
                initial_context, pattern_run_output_keys(self)
            ),
            variables=self._text_variables(),
        )

    def _text_variables(self) -> dict[str, str] | None:
        """The agent's own text variables of the file (such as the maker and checker prompts of
        ``MakerCheckerAgent``); none by default.
        """
        return None

    def _extra_api_kwargs(self) -> dict[str, Any]:
        """A graph run's ``API`` gets the agent's tools and approver (``pattern_graph``); no other run does."""
        return graph_api_kwargs(self) if self._graph else {}

    def _before_step_hook(
        self, api: API, conversation_id: str
    ) -> Callable[[int], Awaitable[None]]:
        """Core's ``before_step`` of a run; in graph mode it first keeps the cut-off record of a speaking step
        (a gated chain: of the turn that entered a gate, ``pattern_chain.keep_gate_turn``, which also fails the
        run for a gate that did not complete under ``handler_error_mode="raise"``)."""
        hook = super()._before_step_hook(api, conversation_id)
        if not self._graph:
            return hook
        gates = self._wraps_gates()
        raising = self._api_kwargs.get("handler_error_mode") == HandlerErrorMode.RAISE
        records = records_results(self.envelope)
        refusals = (
            refusal_keeper(api, conversation_id)
            if records and self.hitl is not None
            else None
        )

        async def graph_hook(step: int) -> None:
            if records:
                cut_observations(api, conversation_id)
            if refusals:
                refusals()
            if self._primitives:
                drop_record_value(api, conversation_id, self._primitives)
            failed = self._primitives and failed_critical_call(
                api, conversation_id, self._primitives, self._scope
            )
            if gates:
                keep_gate_turn(api, conversation_id, raise_errors=raising)
            else:
                carry_cut_off(api, conversation_id, step)
            await hook(step)  # a cancel or a spent budget outranks a failed primitive
            if failed:
                raise failed

        return graph_hook

    def _wraps_gates(self) -> bool:
        """Whether this graph applies the host's gate functions (a chain)."""
        return self._graph and GATE_CALLABLES in wrapped_callables(self.envelope)

    def _run_cut_off(self, api: API, conversation_id: str) -> dict[str, Any]:
        """A chain is judged on its last turn plus the gate-entering turn before it, never on the
        reply of an earlier step (``pattern_chain.chain_cut_off``); else the base rule."""
        if not self._wraps_gates():
            return super()._run_cut_off(api, conversation_id)
        return chain_cut_off(
            api, conversation_id, self._last_turn_cut_off(api, conversation_id)
        )

    def _carried_cut_off(self, api: API, conversation_id: str) -> dict[str, Any]:
        """The cut-off record of the last speaking step of a graph run (``pattern_graph``); else ``{}``.

        A run whose private vote marked its answer ``answer_truncated`` (a sample the engine cut at
        its share of a merged return, D-053) is cut in its answer keys, like a reply cut at
        ``max_tokens``."""
        if not self._graph:
            return {}
        record = carried_cut_off(api, conversation_id)
        if not record and answer_marked_cut(api, conversation_id):
            return {"fields": list(self.envelope.body.run.answer_keys)}
        return record

    def _step_ceiling(self, max_iterations: int) -> tuple[int, str]:
        """The core step ceiling: the graph rule in graph mode (a plan runner has its own,
        ``plan_step_ceiling``), else the base ``max_iterations * 3``."""
        if CHECK_TOOL in self._primitives:
            return plan_step_ceiling(
                max_iterations,
                self._options.get("max_replans", Defaults.MAX_REPLANS),
            )
        if self._graph:
            return graph_step_ceiling(
                max_iterations, self.envelope.body.run.step_budget
            )
        return super()._step_ceiling(max_iterations)

    def _hook_context(self) -> HookContext:
        """A new per-attempt context for the run hooks."""
        return HookContext(
            config=self.config, options=self._options, callables=self._callables
        )

    def _run_inputs(
        self,
        task: str,
        initial_context: dict[str, Any] | None,
        hooks: HookContext | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any], HookContext]:
        """The FSM, initial context and call-local hook context of one run, shared by ``run`` and
        ``run_stream`` so the two cannot drift.

        The flagged-tool refusal comes first: a registry can gain a flagged tool after construction.
        """
        self._refuse_run_start()
        hooks = hooks or self._hook_context()
        if self._graph:
            # the keys the graph writes for itself are never a caller's to seed (`graph_run_output_keys`)
            initial_context = filter_caller_inputs(
                initial_context,
                side=InputSide.IN_PROCESS,
                source="initial_context",
                owned=run_owned_keys(graph_run_output_keys(self.envelope)),
            )
        fsm_def = self._fsm_for_run(task, initial_context)
        seed = self._context_seed() or None
        context = self._init_context(task, initial_context, extra=seed)
        return fsm_def, context, hooks

    def _context_seed(self) -> dict[str, Any]:
        """The seed of one run: the file's, a deep copy (a pattern with a config-bound key adds it)."""
        return copy.deepcopy(dict(self.envelope.body.run.context_seed))

    def _budget_kwargs(self) -> dict[str, Any]:
        """The ``max_iterations`` of a run when the pattern has its own (default: none, the
        config's); a pattern whose budget depends on its input overrides it (``PromptChainAgent``:
        three per step)."""
        return {}

    def _run_kwargs(self) -> dict[str, Any]:
        run = self.envelope.body.run
        return {
            "extra_answer_keys": list(run.answer_keys) or None,
            "execution_evidence_keys": list(run.evidence_keys) or None,
            "judged": run.judged,
            "success_keys": list(run.success_keys) or None,
        }

    def _run_loop(
        self,
        task: str,
        initial_context: dict[str, Any] | None,
        hooks: HookContext,
    ) -> AgentResult:
        """One attempt: the FSM of the file run on *task* with this attempt's call-local context."""
        fsm_def, context, _ = self._run_inputs(task, initial_context, hooks)
        return self._for_attempt(hooks)._standard_run(
            task,
            fsm_def,
            context,
            self._agent_type,
            **self._run_kwargs(),
            **self._budget_kwargs(),
        )

    def _for_attempt(self, hooks: HookContext) -> PatternAgent:
        """``self``, or for a file with a private primitive a shallow copy that knows this attempt's
        scope, where the primitive keeps its error (and ``after_run`` hooks read a worker's)."""
        if not self._primitives:
            return self
        attempt = copy.copy(self)
        attempt._scope = hooks.scope
        return attempt

    def _open_scope(
        self,
        hooks: HookContext,
        task: str,
        attempt: int,
        initial_context: dict[str, Any] | None,
    ) -> None:
        """Put what the hooks and a private primitive read of an attempt into its scope: the task, the
        attempt number, the caller's ``initial_context`` and the instant its wall clock runs out."""
        hooks.scope.update(
            {
                RUN_TASK: task,
                RUN_ATTEMPT: attempt,
                RUN_SEED: initial_context,
                RUN_DEADLINE: time.monotonic() + self.config.timeout_seconds,
            }
        )

    # DECISION plan-2026-11-24T043150-a555dcfe/D-032
    # `run` is the ONE seam of the run hooks: `before_run` once, then attempts, each with its own
    # context (`RUN_TASK`, `RUN_ATTEMPT`, `RUN_RESULT` in its scope) and its `after_run` hooks in a
    # `finally`; a `Retry` runs another attempt on the base task plus its note. Do NOT add a second
    # wrapper around `run` (a class override that loops or persists is the pattern the file
    # replaced), do NOT cap the attempts here (the retry hook owns its bound), do NOT hand an
    # `on_iteration` hook the `api` (its writer refuses internal-prefixed keys: no grant path) and do
    # NOT run an `on_iteration` hook before `super()._on_loop_iteration`.
    def run(
        self, task: str, initial_context: dict[str, Any] | None = None
    ) -> AgentResult:
        """Run the pattern on *task* (one call-local ``HookContext`` per attempt; see the module docstring)."""
        base = self._before_run(task)
        note: str | None = None
        attempt = 0
        while True:
            hooks = self._hook_context()
            self._open_scope(hooks, task, attempt, initial_context)
            try:
                hooks.scope[RUN_RESULT] = self._run_loop(
                    base if note is None else f"{base}\n\n{note}",
                    initial_context,
                    hooks,
                )
            finally:
                retry = self._after_run(hooks)
            if retry is None:
                result: AgentResult = hooks.scope[
                    RUN_RESULT
                ]  # a hook may have replaced it
                return result
            note, attempt = retry.note, attempt + 1

    def run_stream(
        self, task: str, initial_context: dict[str, Any] | None = None
    ) -> Iterator[str]:
        """Run the pattern, streaming the reply of each speaking state (lazy, like ``run``).

        ``before_run`` applies; the ``after_run`` hooks run with an empty result slot. A file that binds a
        hook which can ask for a retry (``run_hooks.hooks.RETRY_HOOKS``) is run whole and yields its answer
        once, so it never ships an unverified one.
        """
        if self._retrying:
            yield self.run(task, initial_context).answer
            return
        # `RUN_TASK` keeps the task as the caller gave it and the stream runs on the rewrite, as
        # `run` does: storing the rewrite would have `agents.memory_remember` persist the recalled
        # memories as if the user had said them. Do NOT store `base` in the scope.
        base = self._before_run(task)
        fsm_def, context, hooks = self._run_inputs(base, initial_context)
        self._open_scope(hooks, task, 0, initial_context)
        try:
            yield from self._for_attempt(hooks)._standard_run_stream(
                base,
                fsm_def,
                context,
                self._agent_type,
                **self._budget_kwargs(),
            )
        finally:
            self._after_run(hooks)

    def _hook_calls(
        self, at: str, hooks: HookContext | None = None
    ) -> Iterator[Callable[..., Any]]:
        """The hooks of the file at position *at*, each built when reached from its registered
        factory (a context is made only when some hook is bound there)."""
        bound = [hook for hook in self.envelope.body.run.hooks if hook.at == at]
        context = (hooks or self._hook_context()) if bound else None
        for hook in bound:
            call = HANDLERS.resolve(hook.hook)(context, hook)
            if not callable(call):
                raise AgentError(f"{hook.hook!r} is not a hook")
            yield call

    def _before_run(self, task: str) -> str:
        """The task the attempts run on: the ``before_run`` hooks applied in declared order."""
        for call in self._hook_calls(_BEFORE_RUN):
            task = call(task)
        return task

    # DECISION plan-2026-11-24T043150-a555dcfe/D-022
    # The `after_run` hooks run in a `finally`, in declared order: a worker's budget or timeout error
    # left in the run's holder must re-raise even when the loop itself raised (the `finally` the
    # orchestrator had). Do NOT run them only on success, do NOT swallow a hook error, do NOT accept a
    # non-callable as a hook. A model-origin document never binds a hook (V7). A
    # hook may replace the result of a finished run through `hooks.scope[RUN_RESULT]` (D-025 of
    # this plan: REWOO's cut-off answer); on a raising loop or a stream the slot is empty. D-032 adds
    # the other two positions and the `Retry` verdict on top of this one seam.
    def _after_run(self, hooks: HookContext) -> Retry | None:
        """Call the file's ``after_run`` hooks, in declared order, each built from this attempt's
        context; the first ``Retry`` ends the chain (the attempt is discarded), an error of a hook
        propagates (the hooks after it do not run), as the ``finally`` it replaced did."""
        for call in self._hook_calls(_AFTER_RUN, hooks):
            verdict = call()
            if isinstance(verdict, Retry):
                return verdict
            if verdict is not None:
                raise AgentError(f"an after_run hook returned {verdict!r}, not a Retry")
        return None

    def _on_loop_iteration(
        self, api: API, conversation_id: str, iteration: int
    ) -> None:
        """The ``on_iteration`` hooks with the step number, a reader of the conversation data and a
        writer that refuses an internal-prefixed key."""
        super()._on_loop_iteration(api, conversation_id, iteration)
        for call in self._hook_calls(_ON_ITERATION):
            call(
                iteration,
                partial(api.get_data, conversation_id),
                partial(self._hook_write, api, conversation_id),
            )

    @staticmethod
    def _hook_write(api: API, conversation_id: str, update: Mapping[str, Any]) -> None:
        """The one writer of an ``on_iteration`` hook: no internal-prefixed key (the grant is one) and
        no secret-looking entry (``is_forbidden_context_entry``, the one rule; the names only are shown)."""
        if internal := sorted(k for k in update if has_internal_prefix(k)):
            raise AgentError(f"a hook may not write the internal keys {internal}")
        if secret := sorted(
            k for k, v in update.items() if is_forbidden_context_entry(k, v)
        ):
            raise AgentError(
                f"a hook may not write the secret-looking entries {secret}"
            )
        api.update_context(conversation_id, dict(update))

    def _register_handlers(self, api: API) -> None:
        """A pattern binds no handler (only the lifecycle handlers of ``BaseAgent`` run)."""
