"""
Structured Reasoning Engine for FSM-LLM
=======================================

Enhanced with loop prevention, context management, and standardized handling.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Generator
from contextlib import closing
from typing import Any, cast

from fsm_llm import API, FSMError, RunBudgetExceededError
from fsm_llm.engine.api.helpers import llm_settings_for
from fsm_llm.engine.context import RunCancelledError, RunContext
from fsm_llm.engine.executables import ExecutableRegistry
from fsm_llm.engine.fsm.budget import check_turn_limits
from fsm_llm.engine.kinds.primitives import check_tools, with_private_tools
from fsm_llm.llm import implements_complete, interface_model, resolve_model
from fsm_llm.logging import logger

from .constants import SOLVE_DRIVER_KEYS, ContextKeys, OrchestratorStates
from .exceptions import ReasoningExecutionError
from .primitives import private_primitives
from .solving import failed_step, final_solution, reasoning_summary, solve_graph
from .stream import SolveLock, SolveStream

#: What ``ReasoningEngine.model`` shows when an injected interface states no model.
_INJECTED_MODEL_LABEL = "injected-llm-interface"


class ReasoningEngine:
    """
    Main reasoning engine with enhanced error handling and flow control.
    """

    def __init__(
        self,
        model: str | None = None,
        *,
        registry: ExecutableRegistry | None = None,
        context: RunContext | None = None,
        **kwargs,
    ):
        """
        Initialize the reasoning engine.

        :param model: The LLM model to use; ``None`` reads env ``LLM_MODEL``
        :param registry: The ``ExecutableRegistry`` the solve chooses its strategy from: every
            eligible strategy in it (``selection.strategy_choices``) is a target of the
            orchestrator's call and an intent of the classifier (plan baa37f40 D-033); it must
            hold a strategy named ``analytical`` and at least one other. ``None`` is the nine
            built-ins. Read once, here: a later change of the registry does not reach this engine
        :param context: A ``RunContext`` (D-009 of plan 7efd5cb4): its interface, log, cancel
            token, shared budget and per-run limits, never its ``callables``; an explicit
            ``llm_interface`` or ``event_log`` wins. Each run loop of a solve (orchestrator,
            nested classifier, stream) calls its own ``context.step_hook()``; a set token ends a
            solve with ``ReasoningExecutionError`` chained from ``RunCancelledError`` (set-once:
            a long-lived engine on a cancelled context is dead for later solves, ``close()``
            still works). The limits of ``solve_problem`` default to the narrower of the engine's
            and the context's; an explicit one above the context's is a ``ValueError``
        :param kwargs: Additional arguments for the API

        Raises ``ModelNotConfiguredError`` when no model is named (argument or
        ``LLM_MODEL``) and no ``llm_interface`` is injected: there is no
        built-in model. An injected interface owns its model, so none is
        needed then.

        Thread safety: ``solve_problem()`` is serialized via an internal lock
        so that only one solve runs at a time on a given engine instance.

        Raises ``TypeError`` for a ``registry`` that is not an ``ExecutableRegistry`` and for a
        ``targets=`` keyword (the targets of the orchestrator are the registry), and
        ``ReasoningRegistryError`` for a registry that cannot serve a solve.
        """
        # `targets=` would be swallowed by `**kwargs` into BOTH APIs below: refuse it by name
        if "targets" in kwargs:
            raise TypeError(
                "ReasoningEngine takes registry=, not targets=: the targets of the "
                "orchestrator are the strategies of its registry"
            )
        if registry is not None and not isinstance(registry, ExecutableRegistry):
            raise TypeError(
                f"registry must be an ExecutableRegistry, got {type(registry).__name__}"
            )
        # DECISION plan-2026-11-26T022222-7efd5cb4/D-009
        # A context supplies interface, log, cancel, shared ledger and limits ONLY (`adopt_into`
        # BEFORE the model is resolved): never its `callables`, and no grant exists here. Do NOT
        # swallow `RunCancelledError` in `_solve` (it is wrapped and chained by `_failed_solve`
        # like any failure) or build the step hook once per engine (one closure per run keeps
        # the last-step state of a run apart).
        if context is not None and not isinstance(context, RunContext):
            raise TypeError(
                f"context must be a RunContext, got {type(context).__name__}"
            )
        self._context = context
        if context is not None:
            context.adopt_into(kwargs)
        self._solve_lock = SolveLock()
        self.api_kwargs = kwargs.copy()
        # DECISION plan-2026-11-12T073150-d454fd62/D-005
        # The model is resolved through llm.resolve_model only, which raises
        # ModelNotConfiguredError when nothing is set. Do NOT give the
        # parameter a built-in default model again, and do NOT read the
        # environment here by hand. An injected interface needs no model.
        injected = kwargs.get("llm_interface")
        if injected is not None:
            self.model = interface_model(injected) or model or _INJECTED_MODEL_LABEL
        else:
            self.model = resolve_model(model)
        model = self.model

        # The strategies this engine may choose, read once (plan baa37f40 D-033)
        if registry is None:
            # lazy: `executables` imports this module
            from .executables import strategy_registry

            registry = strategy_registry()
        self.registry: ExecutableRegistry = registry
        graph = solve_graph(registry)
        self._solve_steps = graph.max_steps
        self._solution_keys = (
            ContextKeys.FINAL_SOLUTION,
            ContextKeys.PROPOSED_SOLUTION,
            *(choice.solution_key for choice in graph.choices),
        )
        # An injected `llm_interface` owns its model: core refuses another
        # one beside it, so `model` goes only to an interface core builds.
        settings = llm_settings_for(self.api_kwargs, model=self.model)
        # One API runs the whole solve: its call states push the classifier and a strategy as
        # frames and apply the private primitives (plan baa37f40 D-031, e2f26d0e D-017).
        kwargs = dict(self.api_kwargs)
        kwargs["tools"] = with_private_tools(
            private_primitives(graph.choices),
            registry,
            check_tools(kwargs.get("tools")),
        )
        self.orchestrator = API.from_definition(
            graph.definition, **settings, targets=graph.targets, **kwargs
        )
        # the classifier is pushed in the middle of a run: refuse a useless interface now
        if not implements_complete(self.orchestrator.llm_interface):
            raise ValueError(
                "State 'recommend_strategy' of the classifier needs an interface that "
                "implements complete (LLMInterface.complete)"
            )
        logger.info(f"Reasoning engine initialized with model: {self.model}")

    def close(self) -> None:
        """End every open conversation; safe to call twice."""
        self.orchestrator.close()

    def __enter__(self) -> ReasoningEngine:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def solve_problem(
        self,
        problem: str,
        initial_context: dict[str, Any] | None = None,
        *,
        max_steps: int | None = None,
        max_seconds: float | None = None,
    ) -> tuple[str, dict[str, Any]]:
        """
        Solve a problem using structured reasoning.

        This method is serialized: only one ``solve_problem`` call executes
        at a time per engine instance.

        :param problem: The problem statement
        :param initial_context: Optional initial context
        :param max_steps: Ceiling on the steps of the one orchestrator run (strategy
            frames included); ``None`` derives it from the orchestrator file
            (``solve_step_budget``, 180 for the shipped file)
        :param max_seconds: Wall-clock ceiling of that run; ``None`` is no limit
        :return: Tuple of (solution, trace_info)
        :raises ValueError: If a limit is not a valid run limit (before any model call)
        :raises ReasoningExecutionError: If reasoning execution fails, a spent budget
            included (chained from ``RunBudgetExceededError``)
        """
        max_steps, max_seconds = self._run_limits(max_steps, max_seconds)
        solve = self._solve(
            problem, initial_context, max_steps, max_seconds, stream=False
        )
        try:
            next(solve)
        except StopIteration as done:
            result: tuple[str, dict[str, Any]] = done.value
            return result
        raise AssertionError("a solve that streams nothing yielded")  # pragma: no cover

    def solve_problem_stream(
        self,
        problem: str,
        initial_context: dict[str, Any] | None = None,
        *,
        max_steps: int | None = None,
        max_seconds: float | None = None,
    ) -> SolveStream:
        """
        Solve a problem and stream its replies as they arrive (plan baa37f40 D-036).

        The same solve as ``solve_problem`` (one body), driven by ``run_until_terminal_stream``:
        iterating the returned ``SolveStream`` yields the start greeting and every chunk of
        every step, the replies of a pushed strategy FSM included, while the strategy runs;
        ``.result()`` is the ``(solution, trace_info)`` tuple once the iterator ended. The limits
        are checked now (``ValueError``); nothing else runs, and the solve lock of the engine is
        not taken, before the first ``next()``. The lock is held until the stream ends, fails or
        is closed (``close()``, a ``with`` block, or dropping the stream), and the orchestrator
        conversation is ended on each of those ways out.

        :param problem: The problem statement
        :param initial_context: Optional initial context
        :param max_steps: As in ``solve_problem``
        :param max_seconds: As in ``solve_problem``
        :return: The ``SolveStream``; iterating it raises what ``solve_problem`` raises
        :raises ValueError: If a limit is not a valid run limit (before any model call)
        """
        max_steps, max_seconds = self._run_limits(max_steps, max_seconds)
        return SolveStream(
            self._solve(problem, initial_context, max_steps, max_seconds, stream=True)
        )

    def _run_hook(self) -> Callable[[int], None] | None:
        """ONE fresh ``before_step`` for one run loop (the context's), or ``None``."""
        return self._context.step_hook() if self._context is not None else None

    def _run_limits(
        self, max_steps: int | None, max_seconds: float | None
    ) -> tuple[int | None, float | None]:
        """The limits of one solve: checked (``ValueError``), then, under a context, an explicit one
        above the context's is refused (``derive``'s rule) and an unset one is the narrower of the
        engine's own default and the context's."""
        check_turn_limits(max_steps, max_seconds)
        context = self._context
        if context is None:
            return max_steps, max_seconds
        for name, mine, new in (
            ("max_steps", context.max_steps, max_steps),
            ("max_seconds", context.max_seconds, max_seconds),
        ):
            if new is not None and mine is not None and new > mine:
                raise ValueError(
                    f"{name} {new!r} is above the context's {mine!r}: a solve never widens it"
                )
        if max_steps is None and context.max_steps is not None:
            max_steps = min(self._solve_steps, context.max_steps)
        return (
            max_steps,
            max_seconds if max_seconds is not None else context.max_seconds,
        )

    # DECISION plan-2026-11-23T122249-baa37f40/D-036
    # ONE body serves `solve_problem` (`stream=False`: never yields, `run_until_terminal`, the
    # request bytes of the parent) and `solve_problem_stream` (`stream=True`: yields the chunks of
    # `run_until_terminal_stream`). The lock is taken HERE, inside the generator, in a `with`: an
    # unstarted stream holds nothing, and every way a generator ends (exhaustion, an error,
    # `close()`, finalisation) releases it. Do NOT take or release the lock outside this `with`
    # (a hand-written release that is not in a `finally` leaks it on an abandoned stream), do NOT
    # end the conversation before the run stream is closed (it stays claimed until then, so
    # `_run_streaming` closes it first), do NOT narrow the last `except` back to the two
    # interrupts (a `GeneratorExit` from `close()` and a `CancelledError` from a model call must
    # end the conversation too), and do NOT give `solve_problem` another driver than
    # `run_until_terminal`.
    def _solve(
        self,
        problem: str,
        initial_context: dict[str, Any] | None,
        max_steps: int | None,
        max_seconds: float | None,
        *,
        stream: bool,
    ) -> Generator[str, None, tuple[str, dict[str, Any]]]:
        """The one solve body; returns ``(solution, trace_info)`` and yields chunks only when
        ``stream`` is true. Holds ``_solve_lock`` from its first step to its end."""
        steps = self._solve_steps if max_steps is None else max_steps
        with self._solve_lock:
            # a cancelled context starts nothing, not even the greeting
            if self._context is not None and self._context.cancel.cancelled:
                raise ReasoningExecutionError(
                    "Reasoning was cancelled before it started"
                ) from RunCancelledError()
            # Initialize context (copy to avoid mutating caller's dict)
            context = dict(initial_context) if initial_context else {}
            # The strategy keys and the call record are the solve's own (D-058, D-060).
            dropped = [
                key for key in SOLVE_DRIVER_KEYS if context.pop(key, None) is not None
            ]
            if dropped:
                logger.warning(
                    f"initial_context keys set by the engine only, ignored: {dropped}"
                )
            context[ContextKeys.PROBLEM_STATEMENT] = problem

            started = time.monotonic()
            # Start orchestrator
            conversation_id, initial_response = self.orchestrator.start_conversation(
                context
            )
            log = logger.bind(conversation_id=conversation_id, package="reasoning")
            log.info(f"Started reasoning process: {conversation_id}")

            try:
                if stream:
                    responses = yield from self._run_streaming(
                        conversation_id, initial_response, steps, max_seconds
                    )
                else:
                    # One message-free run drives the orchestrator, every frame its calls
                    # push (and pop) and every retry.
                    results = self.orchestrator.run_until_terminal(
                        conversation_id,
                        max_steps=steps,
                        max_seconds=max_seconds,
                        before_step=self._run_hook(),
                    )
                    # a pushed child's greeting rides on the reply of the step that pushed it
                    responses = [initial_response] + [
                        result.response
                        for result in results
                        if result.response is not None
                    ]
            except RunBudgetExceededError as e:
                # DECISION plan-2026-10-01T093600-944e2692/D-054 (D-014): an
                # unfinished solve raises, never returns a fallback string as the
                # solution.
                shared = self._context and self._context.stopped_by_ledger(e)
                raise self._failed_solve(
                    conversation_id,
                    f"Reasoning did not finish within the shared run budget ({e.limit} {e.budget})"
                    if shared
                    else f"Reasoning did not finish within {e.limit} {e.budget}",
                ) from e
            except Exception as e:
                raise self._failed_solve(
                    conversation_id, f"Reasoning execution failed: {e}"
                ) from e
            except BaseException:
                # An interrupt, a cancel and the close of a stream reach the caller
                # unwrapped, but end what the solve opened.
                self._end_quietly(conversation_id)
                raise

            state = self.orchestrator.get_current_state(conversation_id)
            if state == OrchestratorStates.SOLVE_FAILED:
                context = self.orchestrator.get_data(conversation_id)
                raise self._failed_solve(conversation_id, failed_step(context))

            # Get final context BEFORE ending the conversation (end_conversation
            # removes the instance, making get_data fail).
            try:
                final_context = self.orchestrator.get_data(conversation_id)
                solution = final_solution(final_context, self._solution_keys)
                steps = final_context.get(ContextKeys.REASONING_TRACE, [])
                trace = {
                    "steps": steps,
                    "total_steps": len(steps),
                    "reasoning_types_used": [
                        final_context.get(ContextKeys.REASONING_TYPE_SELECTED)
                        or "unknown"
                    ],
                    "final_confidence": final_context.get(
                        ContextKeys.SOLUTION_CONFIDENCE, 0.0
                    ),
                    "execution_time_seconds": time.monotonic() - started,
                }
                log.info(f"Problem solved in {len(steps)} steps")
                return solution, {
                    "reasoning_trace": trace,
                    "summary": reasoning_summary(trace),
                    "final_context": final_context,
                    "all_responses": responses,
                }
            finally:
                # Always clean up the conversation, even if post-processing raises
                self._end_quietly(conversation_id)

    def _run_streaming(
        self,
        conversation_id: str,
        initial_response: str,
        max_steps: int,
        max_seconds: float | None,
    ) -> Generator[str, None, list[str]]:
        """Drive the run with ``run_until_terminal_stream``, yielding every chunk.

        Contract: yields the start greeting when it is not empty, then each chunk of each step;
        returns the ``all_responses`` list of the solve: the greeting, then one text per step that
        spoke, the concatenation of that step's chunks (the steps are told apart by the
        ``before_step`` hook, one bucket per step number, so the reply and the greeting a call
        pushed at the end of the step, which the stream yields as ``"\n<greeting>"``, concatenate
        to the string ``advance`` returns). The run stream is closed before this generator ends,
        however it ends, so the conversation is free to be ended.
        """
        steps: dict[int, list[str]] = {}
        current: list[str] = []
        check = self._run_hook()

        def begin_step(step: int) -> None:
            nonlocal current
            if check is not None:
                check(step)
            current = steps.setdefault(step, [])

        if initial_response:
            yield initial_response
        run = self.orchestrator.run_until_terminal_stream(
            conversation_id,
            max_steps=max_steps,
            max_seconds=max_seconds,
            before_step=begin_step,
        )
        with closing(cast("Generator[str, None, None]", run)) as chunks:
            for chunk in chunks:
                current.append(chunk)
                yield chunk
        return [initial_response] + [
            "".join(texts) for texts in steps.values() if texts
        ]

    def _failed_solve(
        self, conversation_id: str, message: str
    ) -> ReasoningExecutionError:
        """End a solve whose run raised; return the error to raise.

        Contract: reads the partial context, ends the conversation (a failure
        to end is logged), and returns ``ReasoningExecutionError(message)``
        with ``details={conversation_id, responses_so_far, partial_context}``
        for the caller to raise ``from`` the run's error; ``partial_context``
        is ``None`` when core cannot read it (``_read_partial_context``).
        ``responses_so_far`` is the greeting plus the replies in the history of
        the frame on top (best effort: the run's results are lost with the error).
        """
        # DECISION plan-2026-10-01T093600-944e2692/D-058: every failed solve
        # (spent budget or any error, e.g. a prompt over core's cap on the
        # final step) carries what it had. Do NOT end the conversation before
        # reading it: the live read is the documented one, while after
        # end_conversation core answers get_data only from its bounded
        # ended-conversation cache, which may already have evicted it.
        partial_context = self._read_partial_context(conversation_id)
        replies = self._replies_so_far(conversation_id)
        self._end_quietly(conversation_id)
        return ReasoningExecutionError(
            message,
            details={
                "conversation_id": conversation_id,
                "responses_so_far": 1 + replies,
                "partial_context": partial_context,
            },
        )

    def _replies_so_far(self, conversation_id: str) -> int:
        """The exchanges in the history of the frame on top, ``0`` when core cannot read it."""
        try:
            return len(self.orchestrator.get_conversation_history(conversation_id))
        except (FSMError, ValueError):
            return 0

    def _read_partial_context(self, conversation_id: str) -> dict[str, Any] | None:
        """The context of the frame on top of a solve that did not finish.

        Must run before the conversation is ended. Returns ``None`` (with a
        WARNING) when core cannot read it, so the caller's error still
        reports the unfinished solve and the conversation is still ended.
        """
        try:
            data: dict[str, Any] = self.orchestrator.get_data(conversation_id)
            return data
        except (FSMError, ValueError) as read_err:
            # get_data raises FSMError, or ValueError for a conversation
            # whose stack is gone (core's `api.handle_conversation_errors`).
            logger.warning(
                f"Could not read the partial context of {conversation_id}: {read_err}"
            )
            return None

    def _end_quietly(self, conversation_id: str) -> None:
        """End the conversation of a solve; a failure to end is a WARNING."""
        try:
            self.orchestrator.end_conversation(conversation_id)
        except Exception as error:
            logger.warning(f"Could not end conversation {conversation_id}: {error}")
