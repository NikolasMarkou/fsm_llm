"""Transition evaluation of ``MessagePipeline`` (``TransitionsMixin``): rule evaluation, the
classifier tie-break on AMBIGUOUS, the classifier cache and context, and the state transition.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import time
from typing import Any

from pydantic import ValidationError

from fsm_llm.aio import acall, run_sync
from fsm_llm.constants import (
    CLASSIFIER_HISTORY_EXCHANGES,
    DEFAULT_TRANSITION_CLASSIFICATION_CONFIDENCE,
    MAX_CLASSIFIER_CACHE_SIZE,
    TRANSITION_CLASSIFICATION_FALLBACK_INTENT,
    TRANSITION_CLASSIFICATION_THRESHOLD_KEY,
)
from fsm_llm.core.codes import Purpose
from fsm_llm.core.definitions import (
    ClassificationError,
    ClassificationPromptConfig,
    ClassificationResult,
    ClassificationSchema,
    FSMInstance,
    IntentDefinition,
    InvalidTransitionError,
    State,
    TransitionEvaluation,
    TransitionEvaluationResult,
    TransitionOption,
)
from fsm_llm.engine.classification import Classifier
from fsm_llm.engine.kinds.records import (
    _CLASSIFICATION_SOFT_FAIL_EXCEPTIONS,
    _classification_record,
)
from fsm_llm.handlers import HandlerTiming
from fsm_llm.llm import implements_complete
from fsm_llm.llm.purpose import purpose_scope
from fsm_llm.logging import logger

from .events import record_transition
from .records import (
    _record_transition_classification,
    _TurnRecord,
    _TurnSnapshot,
)
from .surface import _PipelineSurface


class TransitionsMixin(_PipelineSurface):
    """Transition evaluation, the classifier cache and the state transition."""

    # ----------------------------------------------------------
    # Pass 1: Transition evaluation and execution
    # ----------------------------------------------------------

    def _execute_transition_evaluation_and_execution(
        self,
        instance: FSMInstance,
        user_message: str | None,
        conversation_id: str,
        *,
        turn: _TurnRecord | None = None,
    ) -> tuple[bool, str | None]:
        """``run_sync`` over ``_aexecute_transition_evaluation_and_execution``, the one body."""
        return run_sync(
            self._aexecute_transition_evaluation_and_execution(
                instance, user_message, conversation_id, turn=turn
            )
        )

    async def _aexecute_transition_evaluation_and_execution(
        self,
        instance: FSMInstance,
        user_message: str | None,
        conversation_id: str,
        *,
        turn: _TurnRecord | None = None,
    ) -> tuple[bool, str | None]:
        """Evaluate transitions and execute if one is selected.

        ``turn``, when given, receives ``evaluation.result_type``.
        """
        log = logger.bind(conversation_id=conversation_id)
        log.debug("Executing transition evaluation and execution")

        current_state = self.get_state(instance, conversation_id)

        if not current_state.transitions:
            log.debug("Terminal state reached - no transitions to evaluate")
            return False, None

        previous_state_id = instance.current_state

        # The gate reads the committed context only; never pass `extracted_data` as a third argument, it would re-apply the model's value over a handler's overwrite.
        evaluation = self.transition_evaluator.evaluate_transitions(
            current_state, instance.context
        )
        # The outcome travels on the per-turn record; never widen the return tuples for it or store it on `FSMInstance` or the pipeline.
        if turn is not None:
            turn.transition_outcome = evaluation.result_type

        target_state = None

        if evaluation.result_type == TransitionEvaluationResult.DETERMINISTIC:
            target_state = evaluation.deterministic_transition
            log.info(f"Deterministic transition selected: {target_state}")

        elif evaluation.result_type == TransitionEvaluationResult.AMBIGUOUS:
            target_state = await self._aresolve_ambiguous_transition(
                evaluation, user_message, instance, conversation_id
            )
            log.info(
                f"LLM-assisted transition selected: {target_state}"
                if target_state
                else "LLM-assisted resolution selected no transition (stay)"
            )

        elif evaluation.result_type == TransitionEvaluationResult.BLOCKED:
            log.warning(f"Transitions blocked: {evaluation.blocked_reason}")
            record_transition(current_state, evaluation, None, executed=False)
            return False, None

        if target_state:
            self._execute_state_transition(instance, target_state, conversation_id)
            record_transition(current_state, evaluation, target_state, executed=True)
            return True, previous_state_id

        record_transition(current_state, evaluation, None, executed=False)
        return False, None

    # ----------------------------------------------------------
    # Classification-based extraction
    # ----------------------------------------------------------

    def _get_classifier(
        self,
        schema: ClassificationSchema,
        prompt_config: ClassificationPromptConfig | None,
        *,
        model: str | None = None,
    ) -> Classifier:
        """Return the cached ``Classifier`` for this exact configuration, or build it.

        A ``model`` that is ``None``, blank or equal to the conversation interface's ``model``
        gives a classifier that sends through ``self.llm_interface``. Any other ``model`` gives
        a classifier with its own interface built from the model name only (no api_key, api_base
        or timeout of the conversation's interface is inherited). Raises ``ClassificationError``
        (soft at both call sites) when the conversation interface does not implement
        ``complete``; other construction errors propagate unchanged.

        A ``MessagePipeline`` is shared across conversations, so the hit check, the
        construction, the eviction and the insert run under the cache lock as one unit.
        """
        # Classify through the conversation's own interface unless the entry names another model (no inherited credentials); cache by content plus `id(interface)` under one lock.
        # Not `llm_for`: a role's model serves extraction and reply calls only, never the
        # classifier or the tie-break.
        llm = self.llm_interface
        interface_model = getattr(llm, "model", None)
        # A blank or whitespace-only entry model counts as unset (Classifier would refuse
        # it with a ValueError that fails every turn of the state).
        own_model = (
            model if model and model.strip() and model != interface_model else None
        )
        # An interface without `complete` is a ClassificationError (the turn stays, WARNING); never let Classifier's ValueError escape or widen the soft-fail tuple.
        payload = json.dumps(
            {
                "schema": schema.model_dump(),
                "config": (
                    dataclasses.asdict(prompt_config) if prompt_config else None
                ),
                "model": own_model,
                "interface": None if own_model else id(llm),
            },
            sort_keys=True,
        )
        key = hashlib.sha256(payload.encode()).hexdigest()
        cache = self._classifier_cache
        with self._classifier_cache_lock:
            hit = cache.get(key)
            if hit is not None:
                return hit
            if own_model:
                classifier = Classifier(
                    schema=schema, model=own_model, config=prompt_config
                )
            else:
                try:
                    classifier = Classifier(
                        schema=schema, llm_interface=llm, config=prompt_config
                    )
                except ValueError as e:
                    if implements_complete(llm):
                        raise
                    raise ClassificationError(
                        f"{type(llm).__name__} does not implement complete "
                        "(LLMInterface.complete), so it cannot classify"
                    ) from e
            if len(cache) >= MAX_CLASSIFIER_CACHE_SIZE:
                cache.pop(next(iter(cache)), None)
            cache[key] = classifier
        return classifier

    async def _aresolve_ambiguous_transition(
        self,
        evaluation: TransitionEvaluation,
        user_message: str | None,
        instance: FSMInstance,
        conversation_id: str,
    ) -> str | None:
        """Resolve an ambiguous transition with the classifier over the tied options.

        Returns the selected target state id, or ``None`` when no transition should happen
        (classifier failure, a confidence below the schema's threshold, or the fallback
        intent). "Stay" must be ``None`` and never ``instance.current_state``: the caller
        treats any truthy return as a transition. Raises ``InvalidTransitionError`` for an
        intent that is not one of the tied targets.
        """
        log = logger.bind(conversation_id=conversation_id)
        log.debug(
            f"Resolving ambiguous transition with {len(evaluation.available_options)} options"
        )

        current_state = self.get_state(instance, conversation_id)

        try:
            # Inside the try: a construction failure degrades to "stay" like a classify()
            # failure, and a tie set the schema cannot hold arrives as ClassificationError.
            schema = self._build_transition_classification_schema(
                current_state,
                evaluation.available_options,
            )
            # the conversation's own interface, never `llm_for` (see `_get_classifier`)
            classifier = self._get_classifier(schema, None)
            # the tie-break shares the `classification` call type with the classifier of
            # `classification_extractions`: only this scope tells them apart in the log
            with purpose_scope(Purpose.TIE_BREAK):
                result: ClassificationResult = await acall(
                    classifier,
                    "classify",
                    user_message,
                    context=self._build_classifier_context(
                        instance,
                        current_state,
                        conversation_id,
                        user_message=user_message,
                    ),
                )
        except _CLASSIFICATION_SOFT_FAIL_EXCEPTIONS as e:
            # Stay only for the classes of the shared soft-fail tuple; a programming error propagates, never widen this to `except Exception`.
            log.warning(
                f"Classification failed during ambiguous transition resolution: {e}"
            )
            log.warning("Falling back to current state (no transition)")
            _record_transition_classification(
                instance, {"error": str(e), "fallback": True}
            )
            # "Stay" is None, not the current state (that ran the transition handlers); never guard with `target != current_state`, declared self-loops must fire.
            return None

        log.debug(
            f"Classification result: intent={result.intent}, "
            f"confidence={result.confidence:.2f}"
        )

        # Below `confidence_threshold` means stay; compare against the schema here, never call `classifier.is_low_confidence()` (a patched Classifier returns a truthy mock).
        record = _classification_record(result, schema.confidence_threshold)
        low_confidence = "low_confidence" in record

        _record_transition_classification(instance, record)

        # Store as transition decision for debugging
        instance.last_transition_decision = result

        if low_confidence:
            log.warning(
                f"Transition classification below threshold in state "
                f"'{current_state.id}': intent={result.intent}, "
                f"confidence={result.confidence:.2f}, "
                f"threshold={schema.confidence_threshold} -- staying in state"
            )
            # Stay is None, as for a classifier failure above.
            return None

        # Handle fallback intent (low confidence or unknown) — stay in current state
        if result.intent == TRANSITION_CLASSIFICATION_FALLBACK_INTENT:
            log.info(
                "Classification returned fallback intent — staying in current state"
            )
            # None, not the current state, as for a classifier failure above.
            return None

        # Validate the classified intent is a valid target state
        valid_targets = {opt.target_state for opt in evaluation.available_options}
        if result.intent not in valid_targets:
            raise InvalidTransitionError(
                f"Classification returned unknown target '{result.intent}'. "
                f"Valid options: {sorted(valid_targets)}"
            )

        log.info(
            f"Classification-based transition selected: {result.intent} "
            f"(confidence={result.confidence:.2f})"
        )
        return result.intent

    def _build_classifier_context(
        self,
        instance: FSMInstance,
        state: State,
        conversation_id: str,
        context_keys: list[str] | None = None,
        *,
        user_message: str | None,
    ) -> dict[str, Any]:
        """Per-call classifier context: ``{"history", "purpose", "data"}``.

        ``history`` is the last ``CLASSIFIER_HISTORY_EXCHANGES`` exchanges without the
        in-flight user message (the classifier receives that as its user turn); with
        ``user_message`` of ``None`` a trailing user entry is a past message and stays.
        ``data`` is ``get_user_visible_data()`` (WorkingMemory included) scoped by the
        state's ``read_keys`` and then narrowed to ``context_keys``. Security filtering and
        sanitization happen where it is rendered.
        """
        # One builder for both classifier call sites; never pass raw context data or skip the scope, and the result is never a cache-key input.
        history = instance.context.conversation.get_recent(CLASSIFIER_HISTORY_EXCHANGES)
        if user_message is not None and history and "user" in history[-1]:
            history = history[:-1]
        # `read_keys` always applies first and `context_keys` only narrows it; never let `context_keys` replace `read_keys`.
        data = self._apply_context_scope(
            instance.context.get_user_visible_data(),
            state,
            conversation_id,
            context_keys,
            role=self.role_for(instance, state),
        )
        return {"history": history, "purpose": state.purpose, "data": data}

    # ----------------------------------------------------------
    # Classification schema builder
    # ----------------------------------------------------------

    @staticmethod
    def _build_transition_classification_schema(
        state: State,
        options: list[TransitionOption],
    ) -> ClassificationSchema:
        """Build a ClassificationSchema from transition options, merging the descriptions and
        threshold of the state's ``transition_classification`` dict config when it has one."""
        # a dict is manual mode (the user's descriptions and threshold), anything else auto
        config = state.transition_classification
        manual = config if isinstance(config, dict) else {}
        intents = []
        for opt in options:
            description = (
                manual.get(opt.target_state, {}).get("description")
                or opt.description
                or f"Transition to {opt.target_state}"
            )
            intents.append(
                IntentDefinition(name=opt.target_state, description=description)
            )
        confidence_threshold = manual.get(
            TRANSITION_CLASSIFICATION_THRESHOLD_KEY,
            DEFAULT_TRANSITION_CLASSIFICATION_CONFIDENCE,
        )

        # Add fallback intent for low-confidence cases
        intents.append(
            IntentDefinition(
                name=TRANSITION_CLASSIFICATION_FALLBACK_INTENT,
                description="None of the above options clearly match the user's intent",
            )
        )

        # A tie set the schema cannot hold is a ClassificationError (stay, WARNING); never truncate the candidates or add ValidationError to the soft-fail tuple.
        try:
            return ClassificationSchema(
                intents=intents,
                fallback_intent=TRANSITION_CLASSIFICATION_FALLBACK_INTENT,
                confidence_threshold=confidence_threshold,
            )
        except ValidationError as e:
            raise ClassificationError(
                f"Cannot classify the tied transitions from state '{state.id}': {e}"
            ) from e

    def _execute_state_transition(
        self, instance: FSMInstance, target_state: str, conversation_id: str
    ) -> None:
        """Execute state transition with PRE/POST handler integration and rollback."""
        log = logger.bind(conversation_id=conversation_id)
        old_state = instance.current_state

        self.execute_handlers(
            instance,
            HandlerTiming.PRE_TRANSITION,
            current_state=old_state,
            target_state=target_state,
        )

        # Snapshot and restore metadata with data: a None-delta deletion also pops the provenance digest, so a data-only rollback would desync them.
        snapshot = _TurnSnapshot.capture(instance, whole_turn=False)

        instance.current_state = target_state
        instance.context.data.update(
            {
                "_previous_state": old_state,
                "_current_state": target_state,
                "_transition_timestamp": time.time(),
            }
        )

        # The arrival effects of the new state sit inside this snapshot: a failed arrival is a
        # failed transition and is restored like a failing POST_TRANSITION handler. They run
        # BEFORE those handlers, which then see their writes.
        try:
            self.apply_arrival(instance, conversation_id)
        except Exception as arrival_err:
            log.warning(
                f"Arrival effects of state '{target_state}' failed "
                f"({type(arrival_err).__name__}: {arrival_err}), rolling back state "
                f"from {target_state} to {old_state}"
            )
            snapshot.restore(instance)
            raise

        try:
            self.execute_handlers(
                instance,
                HandlerTiming.POST_TRANSITION,
                current_state=target_state,
                target_state=target_state,
            )
        except Exception as handler_err:
            log.warning(
                f"POST_TRANSITION handler failed ({type(handler_err).__name__}: {handler_err}), rolling back state from {target_state} to {old_state}"
            )
            snapshot.restore(instance)
            raise

        # A call or llm state entered again starts a new call: blank after the handlers, so a
        # handler that cleared the record leaves nothing to blank.
        self.blank_stale_record(instance, conversation_id)

        log.info(f"State transition executed: {old_state} -> {target_state}")
