"""How a run of an FSM body becomes its ``RunResult`` (``RunOutcomeMixin`` of ``FsmInstance``).

A pure move out of ``adapters.py`` (plan 9ee64bbc step 7, D-023: the module would otherwise pass
the size headroom when step 7 adds the resumable run). ``FsmInstance`` inherits the four methods;
their contracts are in their docstrings and in the docstring of ``adapters``.

- ``_outcome(api, conversation_id, results, greeting, context, identity, finish, *, keep=False)``:
  the result of a run whose step loop returned (a suspension, an ended run, the host's ``finish``
  verdict); with *keep* a suspension is ``running`` with its handle (``_drive`` detaches it).
- ``_identity()``: both digests of a run of this instance.
- ``_stopped(status, reason, handle, identity, **detail)``: the result of a stop.
- ``_finished(data, *, answer, steps, final_state, handle, identity, terminal=None, strict=True)``:
  the result of a run that ended (the declared outputs, the strategy answer, a terminal result).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

from fsm_llm.core.codes import Reason, Status
from fsm_llm.core.definitions import AdvanceResult, StateResult
from fsm_llm.core.definitions.executable import StrategyEnvelope
from fsm_llm.core.results import Identity, RunResult
from fsm_llm.engine.api import API
from fsm_llm.engine.context import RunContext

if TYPE_CHECKING:
    from .adapters import FinishSeam, FsmBodyExecutable

__all__ = ["RunOutcomeMixin"]


class RunOutcomeMixin:
    """The result mapping of ``FsmInstance`` (see the module docstring)."""

    if TYPE_CHECKING:
        # Provided by ``FsmInstance`` (declared for mypy only).
        executable: FsmBodyExecutable
        instance_identity: str

    def _outcome(
        self,
        api: API,
        conversation_id: str,
        results: Sequence[AdvanceResult],
        greeting: str | None,
        context: RunContext,
        identity: Identity,
        finish: FinishSeam | None,
        *,
        keep: bool = False,
    ) -> RunResult:
        """The result of a run whose step loop returned (the values: the module docstring).

        Contract: called inside the ``try`` of ``_drive`` with the conversation live. A dwell
        stop is mapped after ``context.raise_if_stopped()`` (a set token or a spent ledger raises
        to the stop arms): ``running`` with the conversation as handle when *keep* (the run keeps
        its continuation in its event log: ``_drive`` detaches it), else ``aborted``; an ended run
        is ``_finished`` and, with *finish*, the host's verdict (``TypeError`` when it is no
        ``RunResult``).
        """
        # DECISION plan-2026-12-11T071623-9ee64bbc/D-020
        # A run the loop stopped without ending (its dwell rule) is `aborted/<reason>` with
        # `detail["suspended"]`, ended once in `finally` as D-059 says. Do NOT map it before
        # `raise_if_stopped` (the loop cannot see the token and ledger carried in
        # `before_step`: a cancel or a spent ledger must still win), do NOT give it a handle
        # (the conversation is ended, nothing can resume it: D-004) or an answer, and do NOT
        # call `finish` for it (a stop is no verdict). The one exception is a run that keeps
        # its continuation (`keep`: resumable, on a log that stores values): `running` with its
        # handle, detached by `_drive` (D-024), still no answer and no `finish`.
        suspended = results[-1].suspended if results else None
        if suspended is not None:
            context.raise_if_stopped()
            return self._stopped(
                Status.RUNNING if keep else Status.ABORTED,
                suspended,
                conversation_id if keep else None,
                identity,
                suspended=True,
                steps_done=len(results),
            )
        data = api.get_data(conversation_id)
        final_state = api.get_current_state(conversation_id)
        spoken = [r.response for r in results if r.response]
        finished = self._finished(
            data,
            answer=(spoken[-1] if spoken else greeting) or None,
            steps=len(results),
            final_state=final_state,
            handle=conversation_id,
            identity=identity,
            terminal=results[-1].result if results else None,
            strict=finish is None,
        )
        if finish is None:
            return finished
        verdict = finish(finished, data)
        if not isinstance(verdict, RunResult):
            raise TypeError(
                f"finish must return a RunResult, got {type(verdict).__name__}"
            )
        return verdict

    def _identity(self) -> Identity:
        """Both digests of a run of this instance: the template's and the instance's."""
        return Identity(
            template_identity=self.executable.template_identity,
            instance_identity=self.instance_identity,
        )

    def _stopped(
        self,
        status: Status,
        reason: Reason,
        handle: str | None,
        identity: Identity,
        **detail: Any,
    ) -> RunResult:
        return RunResult(
            status=status,
            reason=reason,
            detail={"kind": self.executable.kind, **detail},
            identity=identity,
            handle=handle,
        )

    def _finished(
        self,
        data: Mapping[str, Any],
        *,
        answer: str | None,
        steps: int,
        final_state: str,
        handle: str,
        identity: Identity,
        terminal: StateResult | None = None,
        strict: bool = True,
    ) -> RunResult:
        owner = self.executable
        envelope = owner.envelope
        detail = {"kind": owner.kind, "steps": steps, "final_state": final_state}
        if isinstance(envelope, StrategyEnvelope):
            strategy = envelope.body.strategy
            source = {
                orchestrator: data[key]
                for orchestrator, key in strategy.results.items()
                if data.get(key) is not None
            }
            solution = source.get(strategy.solution_key)
            answer = solution if isinstance(solution, str) and solution else answer
        else:
            source = dict(data)
        declared = owner.contract.outputs
        absent = [key for key in declared if key not in source]
        if absent and strict:
            return RunResult(
                status=Status.FAILED,
                reason=Reason.RETURN_KEYS_MISSING,
                answer=answer,
                detail={**detail, "missing": absent},
                identity=identity,
                handle=handle,
            )
        outputs = (
            {key: source[key] for key in declared if key in source}
            if declared
            else (source if isinstance(envelope, StrategyEnvelope) else {})
        )
        return RunResult(
            status=terminal.status if terminal is not None else Status.OK,
            reason=terminal.reason if terminal is not None else None,
            outputs=outputs,
            answer=answer,
            detail=detail,
            identity=identity,
            handle=handle,
        )
