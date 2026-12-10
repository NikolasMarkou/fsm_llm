"""
Swarm Pattern — Emergent Agent Coordination.

Agents hand off to each other dynamically by returning the next agent ID,
a handoff message, and optional context. The swarm runner loops until an
agent returns no next_agent or the max handoff limit is reached.
"""

from __future__ import annotations

import math
import time
from collections.abc import Mapping
from typing import Any, ClassVar

from fsm_llm.agents.constants import Defaults, StopReason
from fsm_llm.aio import aoffload
from fsm_llm.core.codes import Reason, Status, status_of_stop_reason
from fsm_llm.core.results import RunResult
from fsm_llm.engine.kinds.call_inputs import InputSide, filter_caller_inputs
from fsm_llm.logging import logger
from fsm_llm.memory import WorkingMemory
from fsm_llm.tools import require_int_limit

from .exceptions import AgentTimeoutError
from .outcome import pattern_run_output_keys, run_owned_keys
from .run_guards import RUN_ENDING_ERRORS, ending_error_of, stopped_result

# DECISION plan-2026-09-29T103145-06a5ec0a/D-045: per-hop routing outputs.
# The swarm reads them from one agent's result and never forwards them: an
# agent echoes its initial context into its result, so a forwarded
# ``next_agent`` would re-request the same handoff every hop. For the same
# reason a ``handoff_message`` equal to the one the agent was handed is an
# echo, not a new message. Do NOT forward these keys or trust an echoed message.
_ROUTING_KEYS = frozenset({"next_agent", "handoff_context"})


class SwarmAgent:
    """Emergent coordination pattern where agents hand off to each other.

    Each member is an ``Agent`` (or anything whose ``run`` returns a ``RunResult``); it runs to
    completion, and its result is inspected for a ``next_agent`` key in ``outputs`` (the public
    context of the run). If present, the named agent is run next on the original task, with the
    handoff message (``handoff_message``, default: the previous answer) and the accumulated context
    in its ``initial_context``. ``max_handoffs`` is the number of handoffs allowed; a request past it
    stops the run (a forced stop, ``detail["stop_reason"] == "max_iterations"``). A handoff to a name
    not in the swarm stops it with ``no_result`` (the requested work never ran). A member that does
    not return a ``RunResult`` is a ``TypeError`` naming it: its ``next_agent`` could never be read.

    ``run`` returns a core ``RunResult``; a stop of the swarm (``timeout_seconds`` spent, a member
    that stopped on a budget or a cancel) is the value ``aborted/budget_spent`` or
    ``aborted/cancelled``, never a raise.

    Nothing in the shipped patterns writes ``next_agent``: a member agent
    hands off only when its own code, a handler or a tool writes it into
    its context (there are no transfer tools). ``handoff_context`` must be
    a mapping; anything else is ignored with a WARNING.

    Example::

        from fsm_llm.agents import Agent
        from fsm_llm.agents.swarm import SwarmAgent

        swarm = SwarmAgent(
            agents={"triage": triage_agent, "billing": billing_agent, "support": support_agent},
            entry_agent="triage",
            max_handoffs=5,
        )
        result = swarm.run("I need help with my bill")

    ``memory`` receives two metadata writes per hop (``current_agent``,
    ``handoff_count``). Each ``set`` is atomic, but the pair is not: with
    concurrent ``run()`` calls on one instance the last writer wins and the
    two keys may come from different runs. Nothing in ``run()`` reads them
    back; they exist for callers observing a shared ``WorkingMemory``.

    # DECISION plan-2026-12-09T152531-f2de25c6/D-029
    The members are ``Agent`` objects and the swarm keeps its Python loop over their ``run`` (D-008:
    a Law 2 debt until the loop is a graph of frames); it is a plain class, with no base class
    and no settings record (``timeout_seconds`` is its own keyword). ``arun`` runs the sync loop on
    a worker thread (``aoffload``): a cancelled await leaves that thread running. Do NOT read a
    member's ``final_context``, ``trace`` or ``structured_output`` (an ``Agent`` has none: the read
    would find nothing and the handoff would be dropped silently), do NOT guess at a member that
    returns another type, and do NOT raise a stop: it is a value (D-004).
    """

    takes_context: ClassVar[bool] = False  # runs member agents, owns no model

    def __init__(
        self,
        agents: dict[str, Any],
        entry_agent: str,
        max_handoffs: int = 10,
        memory: WorkingMemory | None = None,
        *,
        timeout_seconds: float = Defaults.TIMEOUT_SECONDS,
    ) -> None:
        # DECISION plan-2026-11-06T093029-0068b055/D-012: no **api_kwargs. A swarm
        # builds no API (its members own theirs), so forwarded kwargs such as
        # llm_interface= or even bogus=1 were accepted and inert. Do NOT add them
        # back, an alias or a raising stub; a mistyped name is a plain TypeError.
        # DECISION plan-2026-11-12T073150-d454fd62/D-025
        # A swarm owns no model: it builds no API and its members hold their
        # own interfaces and settings. Do NOT ask for a model here: it would raise
        # ``ModelNotConfiguredError`` for a swarm of members that each have an
        # injected interface (review gate 1 sweep). The only setting is ``timeout_seconds``.
        if (
            isinstance(timeout_seconds, bool)
            or not isinstance(timeout_seconds, (int, float))
            or not math.isfinite(timeout_seconds)
            or timeout_seconds <= 0
        ):
            raise ValueError(
                f"timeout_seconds must be a finite number above 0, got {timeout_seconds!r}"
            )
        if not agents:
            raise ValueError("SwarmAgent requires at least one agent")
        if entry_agent not in agents:
            raise ValueError(
                f"Entry agent '{entry_agent}' not found in agents. "
                f"Available: {sorted(agents.keys())}"
            )
        self.timeout_seconds = float(timeout_seconds)
        self._agents = dict(agents)
        self._entry_agent = entry_agent
        self._max_handoffs = require_int_limit("max_handoffs", max_handoffs, minimum=0)
        self._memory = memory if memory is not None else WorkingMemory()

    def __call__(
        self, task: str, initial_context: dict[str, Any] | None = None
    ) -> RunResult:
        """Callable shorthand: ``swarm("task")`` is ``swarm.run("task")``."""
        return self.run(task, initial_context)

    async def arun(
        self, task: str, initial_context: dict[str, Any] | None = None
    ) -> RunResult:
        """The loop of ``run`` on a worker thread (inline under ``run_sync``): a cancelled await returns
        at once and the loop keeps running to its end."""
        return await aoffload(self.run, task, initial_context)

    # `workflows.AgentStep` keeps the engine executor for an `arun` that only offloads `run` (D-065)
    arun._fsm_llm_offloads_run = True  # type: ignore[attr-defined]

    def run(
        self,
        task: str,
        initial_context: dict[str, Any] | None = None,
    ) -> RunResult:
        """Run the swarm starting from the entry agent.

        The swarm loops: run agent -> check for handoff -> run next agent.
        Terminates when an agent returns no next_agent or max handoffs reached.
        """
        start_time = time.monotonic()
        context = _without_routing_keys(
            filter_caller_inputs(
                initial_context,
                side=InputSide.IN_PROCESS,
                source="SwarmAgent initial_context",
                owned=run_owned_keys(),
            )
        )
        context["task"] = task

        current_agent_name = self._entry_agent
        handoff_count = 0
        all_traces: list[dict[str, Any]] = []
        all_tool_calls: list[Any] = []
        iterations = 0
        last_result: RunResult | None = None
        # Set when the handoff cap cut off a requested handoff (forced stop).
        capped = False
        unrouted = False
        handoff_chain: list[str] = [current_agent_name]

        logger.info(
            f"Swarm started with entry agent '{current_agent_name}', "
            f"max_handoffs={self._max_handoffs}"
        )

        while True:
            if time.monotonic() - start_time > self.timeout_seconds:
                return stopped_result(AgentTimeoutError(self.timeout_seconds))

            agent = self._agents.get(current_agent_name)
            if agent is None:
                logger.error(f"Agent '{current_agent_name}' not found in swarm")
                break

            # Every agent works on the original task; the handoff message
            # travels in its context (PAT-08: it used to replace the task).
            agent_context = {
                **context,
                "_swarm_agent_name": current_agent_name,
                "_swarm_handoff_count": handoff_count,
                "_swarm_history": list(handoff_chain),
            }

            # Store swarm metadata in working memory
            self._memory.set("metadata", "current_agent", current_agent_name)
            self._memory.set("metadata", "handoff_count", handoff_count)

            try:
                result = agent.run(task, initial_context=agent_context)
            except RUN_ENDING_ERRORS as e:
                return stopped_result(e)
            except Exception as e:
                logger.error(f"Agent '{current_agent_name}' failed: {e}")
                return _swarm_result(
                    f"Swarm failed at agent '{current_agent_name}': {e}",
                    status_of_stop_reason(StopReason.NO_RESULT.value),
                    StopReason.NO_RESULT,
                    all_tool_calls,
                    iterations,
                    {
                        **context,
                        "_swarm_handoff_chain": handoff_chain,
                        "_swarm_handoff_count": handoff_count,
                        "_swarm_traces": all_traces,
                        "_swarm_error": str(e),
                    },
                )
            if not isinstance(result, RunResult):
                raise TypeError(
                    f"swarm member '{current_agent_name}' returned "
                    f"{type(result).__name__}, not a RunResult: a member is an Agent "
                    "(its next_agent could not be read from anything else)"
                )
            # DECISION plan-2026-12-09T152531-f2de25c6/D-051
            # A member the engine stopped (a cancel, a spent budget or clock) ends the swarm with its own value,
            # as its raise did; a member that hit `max_iterations` is a FORCED stop that ships an answer and may
            # still hand off (`ending_error_of` is None for it). Do NOT test `aborted/budget_spent` alone here.
            if ending_error_of(result) is not None:
                return result
            last_result = result

            # Record trace and accumulate tool calls from all agents
            trace = result.detail.get("trace") or {}
            all_traces.append(
                {
                    "agent": current_agent_name,
                    "success": result.success,
                    "answer_preview": result.answer[:200] if result.answer else "",
                }
            )
            all_tool_calls.extend(trace.get("tool_calls") or [])
            iterations += int(result.detail.get("iterations_used") or 0)

            # Check for handoff
            next_agent = result.outputs.get("next_agent")
            handoff_message = result.outputs.get("handoff_message")
            if handoff_message is None or handoff_message == agent_context.get(
                "handoff_message"
            ):
                # Absent, or the message this agent was handed echoed back
                # through its outputs: the agent's own answer travels.
                handoff_message = result.answer
            handoff_context = result.outputs.get("handoff_context") or {}

            if not next_agent:
                logger.info(
                    f"Swarm completed at agent '{current_agent_name}' "
                    f"after {handoff_count} handoffs"
                )
                break

            # max_handoffs is the number of handoffs allowed: the cap refuses
            # the request past it (PAT-08: it used to allow max_handoffs - 1).
            if handoff_count >= self._max_handoffs:
                logger.warning(
                    f"Swarm reached max handoffs ({self._max_handoffs}), stopping"
                )
                capped = True
                break

            if next_agent not in self._agents:
                logger.error(
                    f"Handoff target '{next_agent}' not found in swarm. "
                    f"Available: {sorted(self._agents.keys())}"
                )
                # D-051 of plan 06a5ec0a: the agent asked for work it could
                # not do itself; dropping that request is not a success.
                unrouted = True
                break

            handoff_count += 1
            # Update context for next agent
            # handoff_context is model-written: it may not seed the next
            # agent's run outputs or approval grant (D-002 of plan 06a5ec0a).
            if isinstance(handoff_context, Mapping):
                context.update(
                    _without_routing_keys(
                        filter_caller_inputs(
                            handoff_context,
                            side=InputSide.IN_PROCESS,
                            source="SwarmAgent handoff_context",
                            owned=run_owned_keys(
                                pattern_run_output_keys(self._agents[next_agent])
                            ),
                        )
                    )
                )
            else:
                logger.warning(
                    f"SwarmAgent: agent '{current_agent_name}' returned a "
                    f"non-mapping handoff_context "
                    f"({type(handoff_context).__name__}); ignored"
                )
            context["handoff_message"] = handoff_message
            context["previous_agent"] = current_agent_name
            context["previous_answer"] = result.answer

            current_agent_name = next_agent
            handoff_chain.append(current_agent_name)
            logger.info(
                f"Handoff #{handoff_count}: "
                f"'{handoff_chain[-2]}' → '{current_agent_name}'"
            )

        elapsed = time.monotonic() - start_time

        # Build final result from last agent
        if last_result is None:
            return _swarm_result(
                "Swarm produced no results",
                status_of_stop_reason(StopReason.NO_RESULT.value),
                StopReason.NO_RESULT,
                [],
                0,
                context,
            )

        final_context = {
            **last_result.outputs,
            "_swarm_handoff_chain": handoff_chain,
            "_swarm_handoff_count": handoff_count,
            "_swarm_traces": all_traces,
            "_swarm_elapsed_seconds": elapsed,
        }

        # A requested handoff the cap refused is a forced stop: the last
        # answer ships with a status that is not ok (D-011). A handoff to an unknown
        # agent is no_result: the requested work never ran (D-051). Otherwise
        # the last agent's own outcome is forwarded, status included.
        stop: Any
        if capped:
            stop, outcome = StopReason.MAX_ITERATIONS, None
        elif unrouted:
            stop, outcome = StopReason.NO_RESULT, None
        else:
            stop = last_result.detail.get("stop_reason")
            outcome = (last_result.status, last_result.reason)
        return _swarm_result(
            last_result.answer or "",
            outcome or status_of_stop_reason(stop.value),
            stop,
            all_tool_calls,
            iterations,
            final_context,
        )

    @property
    def agents(self) -> dict[str, Any]:
        """Return the agent registry."""
        return dict(self._agents)

    @property
    def entry_agent(self) -> str:
        """Return the entry agent name."""
        return self._entry_agent

    def add_agent(self, name: str, agent: Any) -> SwarmAgent:
        """Add an agent to the swarm. Returns self for chaining."""
        self._agents[name] = agent
        return self


def _swarm_result(
    answer: str,
    outcome: tuple[Status, Reason | None],
    stop_reason: StopReason | str | None,
    tool_calls: list[Any],
    iterations: int,
    final_context: dict[str, Any],
) -> RunResult:
    """The ``RunResult`` of a swarm: *final_context* as ``outputs`` (the ``_swarm_*`` keys are
    the swarm's own and ship unfiltered), the summed trace under ``detail`` with the keys an
    ``Agent`` result has (``stop_reason``, ``iterations_used``, ``tools_used``, ``trace``)."""
    status, reason = outcome
    return RunResult(
        status=status,
        reason=reason,
        answer=answer,
        outputs=final_context,
        detail={
            "kind": "pattern",
            "stop_reason": getattr(stop_reason, "value", stop_reason),
            "iterations_used": iterations,
            "tools_used": sorted(
                {c["tool_name"] for c in tool_calls if isinstance(c, Mapping)}
            ),
            "trace": {"tool_calls": tool_calls, "total_iterations": iterations},
        },
    )


def _without_routing_keys(context: dict[str, Any]) -> dict[str, Any]:
    """Return *context* without the per-hop ``_ROUTING_KEYS``."""
    return {k: v for k, v in context.items() if k not in _ROUTING_KEYS}
