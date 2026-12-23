"""Module-level records and helpers of the turn pipeline: the turn snapshot and record, the
Pass-2 temperature, the transition-classification record and the silent-state test.

Helpers the kind executors also use live in ``engine/kinds/records.py``.
"""

from __future__ import annotations

import copy
import dataclasses
from typing import Any

from fsm_llm.constants import (
    CONTEXT_KEY_RESPONSE_TEMPERATURE,
    METADATA_KEY_TRANSITION_CLASSIFICATION,
)
from fsm_llm.core.definitions import (
    FSMInstance,
    State,
    TransitionEvaluationResult,
)


def _response_temperature(instance: FSMInstance) -> float | None:
    """The conversation's Pass-2 sampling temperature, or ``None``.

    ``context.data[CONTEXT_KEY_RESPONSE_TEMPERATURE]`` unchanged. Every Pass-2 request
    carries it and ``ResponseGenerationRequest`` refuses a bad value, so it fails the
    turn instead of being dropped or coerced.
    """
    # The per-conversation Pass 2 temperature travels on the request, so an injected interface gets it too; never coerce or drop a bad value.
    value: float | None = instance.context.data.get(CONTEXT_KEY_RESPONSE_TEMPERATURE)
    return value


def _record_transition_classification(
    instance: FSMInstance, record: dict[str, Any]
) -> None:
    """Store the turn's transition-classification record under
    ``metadata[METADATA_KEY_TRANSITION_CLASSIFICATION]``."""
    # Metadata is the only home of this record; never also write it to a `context.data` key, two stores drift.
    instance.context.metadata[METADATA_KEY_TRANSITION_CLASSIFICATION] = record


def _is_silent(state: State) -> bool:
    """True when ``state`` says nothing: it has no conversation, or one whose
    ``response_instructions`` is ``""``.

    ``None`` (the field left out) is not silent: that state gets a default reply prompt.
    """
    return state.conversation is None or state.conversation.response_instructions == ""


_NOT_CAPTURED: Any = object()


@dataclasses.dataclass(slots=True)
class _TurnSnapshot:
    """The in-memory instance state a failed turn rolls back: the ONE list of it.

    ``capture`` records ``current_state`` and deep-copies ``context.data`` and
    ``context.metadata``. The whole-turn form (the default) also keeps the working memory,
    the three introspection records and the history (a copy of ``exchanges`` and the
    ``summary``, the user message of a message turn included). ``whole_turn=False`` is the
    per-transition snapshot, which keeps none of these. ``restore`` leaves the turn's user
    message in place: the manager arms pop it.
    """

    state: str
    data: dict[str, Any]
    metadata: dict[str, Any]
    working_memory: Any
    last_extraction_response: Any = _NOT_CAPTURED
    last_transition_decision: Any = _NOT_CAPTURED
    last_response_generation: Any = _NOT_CAPTURED
    exchanges: Any = _NOT_CAPTURED
    summary: Any = _NOT_CAPTURED

    @classmethod
    def capture(
        cls, instance: FSMInstance, *, whole_turn: bool = True
    ) -> _TurnSnapshot:
        return cls(
            state=instance.current_state,
            data=copy.deepcopy(instance.context.data),
            working_memory=(
                copy.deepcopy(instance.context.working_memory)
                if whole_turn
                else _NOT_CAPTURED
            ),
            metadata=copy.deepcopy(instance.context.metadata),
            last_extraction_response=(
                instance.last_extraction_response if whole_turn else _NOT_CAPTURED
            ),
            last_transition_decision=(
                instance.last_transition_decision if whole_turn else _NOT_CAPTURED
            ),
            last_response_generation=(
                instance.last_response_generation if whole_turn else _NOT_CAPTURED
            ),
            # The whole-turn snapshot holds the HISTORY too, so an interrupt after Pass 2
            # added the reply leaves no stale reply for a retry. Do NOT capture a length and
            # truncate to it (adding a reply trims the oldest exchanges into `summary`: copy
            # the list and the summary), do NOT restore it in the per-transition snapshot, and
            # do NOT pop the user message here (the manager arms do).
            exchanges=(
                [dict(e) for e in instance.context.conversation.exchanges]
                if whole_turn
                else _NOT_CAPTURED
            ),
            summary=(
                instance.context.conversation.summary if whole_turn else _NOT_CAPTURED
            ),
        )

    def restore_turn_records(self, instance: FSMInstance) -> None:
        """Put back only ``last_transition_decision`` and ``last_response_generation``.

        For a turn whose Pass 1 raised an ``Exception``: Pass 1 keeps what it committed, but
        these two records were cleared at the turn start, so the failed turn leaves the
        previous turn's. A per-transition snapshot holds none and this does nothing.
        """
        if self.working_memory is not _NOT_CAPTURED:
            instance.last_transition_decision = self.last_transition_decision
            instance.last_response_generation = self.last_response_generation

    def restore(self, instance: FSMInstance) -> None:
        instance.current_state = self.state
        instance.context.data.clear()
        instance.context.data.update(self.data)
        # A whole-turn capture sets all six fields below; the per-transition one sets none.
        if self.working_memory is not _NOT_CAPTURED:
            instance.context.working_memory = self.working_memory
            instance.last_extraction_response = self.last_extraction_response
            self.restore_turn_records(instance)
            conversation = instance.context.conversation
            conversation.exchanges[:] = self.exchanges
            conversation.summary = self.summary
        instance.context.metadata.clear()
        instance.context.metadata.update(self.metadata)


@dataclasses.dataclass(slots=True)
class _TurnRecord:
    """What one turn of ``MessagePipeline._run_turn`` did; returned only when it succeeded.

    ``transition_outcome`` is ``None`` when no evaluation ran (terminal state). ``response``
    is the Pass-2 text, or ``None`` when the turn ended on a silent state.
    """

    state_before: str
    state_after: str
    transition_outcome: TransitionEvaluationResult | None = None
    response: str | None = None
