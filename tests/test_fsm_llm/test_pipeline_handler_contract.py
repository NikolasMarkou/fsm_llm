"""Integration-seam regression tests for the handler failure contract (S1).

These tests deliberately drive every assertion through ``API.converse`` /
``MessagePipeline`` rather than calling ``HandlerSystem.execute_handlers``
directly.  That distinction is the whole point of this file: the pre-existing
``critical=True`` tests (``test_logging_unit.py::TestHandlerCriticalFlag``) call
``HandlerSystem`` directly and therefore passed while the production path --
``MessagePipeline.execute_handlers`` -- silently swallowed every critical
handler failure under the default ``handler_error_mode="continue"``.

Contract under test:
  1. Anything escaping ``HandlerSystem.execute_handlers`` propagates all the way
     out of ``API.converse``, regardless of ``handler_error_mode``.
  2. Context written by handlers that ran and *succeeded before* the failing
     handler at the same timing point survives the raise.
  3. A non-critical handler raising under ``"continue"`` is still swallowed
     (no behavior change for the common case).

Two boundaries of that contract are pinned explicitly below, because both were
asserted in the iteration-1 artifacts before any test covered them:

  * ``TestPostTransitionHandlerFailure`` pins the ACTUAL POST_TRANSITION
    semantics: guarantee 2 does NOT extend across a transition rollback.  The
    rollback wins, on purpose.  This test documents truth, not an aspiration --
    do not "fix" the rollback to make it pass differently.
  * ``TestCriticalHandlerAtPostTransitionExtraction`` pins CONTEXT_UPDATE at the
    *second* of its two call sites (post-transition re-extraction), which sits
    inside a broad ``except Exception`` that used to swallow handler failures.

As of F1/D-002 (plan-2026-09-12T065608-089d0ec7, EXECUTE Step 1),
``TestPartialHandlerResultsPreserved.test_earlier_handler_context_survives_critical_failure``
pins a THIRD boundary: guarantee 2 also does NOT extend across a PRE_PROCESSING
(or POST_PROCESSING) handler failure any more, because ``MessagePipeline.process()``/
``process_stream()`` now wrap those handler calls in the same turn-atomicity
restore used for Pass 2. See the updated ``D-006`` comment in
``engine/turn/message_pipeline.py::execute_handlers`` for the full rationale.

As of the D-002/D-017 completion-fix (step 1.1, same plan),
``TestPostProcessingHandlerFailureRollsBackTransition`` pins a FOURTH,
BROADER boundary the third one understated: POST_PROCESSING is wrapped
INSIDE the SAME ``try`` as Pass 2 (``_execute_response_generation_pass``),
not in its own separate block like PRE_PROCESSING is. So a POST_PROCESSING
handler failure rolls back not just its own partial merge, but Pass 1's
ALREADY-COMMITTED state transition and extracted data too -- the entire
pre-turn snapshot, exactly like a Pass-2 failure would. See D-017 in
decisions.md.
"""

from __future__ import annotations

import pytest

from fsm_llm.core.definitions import FSMDefinition
from fsm_llm.engine.api.conversation import API
from fsm_llm.handlers import BaseHandler, HandlerExecutionError, HandlerTiming
from fsm_llm.testing import MockLLM2Interface
from tests.test_fsm_llm.support import _TWO_STATE

# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------


class _RecordingHandler(BaseHandler):
    """Succeeds and writes ``result`` into the context at ``timing``."""

    def __init__(self, name, timing, result, priority=100, critical=False):
        super().__init__(name=name, priority=priority, critical=critical)
        self._timing = timing
        self._result = result

    def should_execute(
        self, timing, current_state, target_state, context, updated_keys=None
    ):
        return timing == self._timing

    def execute(self, context):
        return dict(self._result)


class _ExplodingHandler(BaseHandler):
    """Always raises at ``timing``."""

    def __init__(self, name, timing, priority=100, critical=False):
        super().__init__(name=name, priority=priority, critical=critical)
        self._timing = timing

    def should_execute(
        self, timing, current_state, target_state, context, updated_keys=None
    ):
        return timing == self._timing

    def execute(self, context):
        raise RuntimeError(f"boom in {self.name}")


def _fsm_definition():
    """Two-state FSM with no field/classification extractions (keeps the mock trivial)."""
    return FSMDefinition.model_validate(
        {
            "name": "handler_contract_fsm",
            "description": "FSM for handler failure contract tests",
            "version": "4.1",
            "initial_state": "start",
            "states": {
                "start": {
                    "id": "start",
                    "description": "Start state",
                    "purpose": "Collect nothing; exercise handler timings",
                    "response_instructions": "Reply politely",
                    "transitions": [
                        {
                            "target_state": "done",
                            "description": "User is finished",
                            "priority": 100,
                            "conditions": [
                                {
                                    "description": "finished flag present",
                                    "requires_context_keys": ["finished"],
                                }
                            ],
                        }
                    ],
                },
                "done": {
                    "id": "done",
                    "description": "Terminal state",
                    "purpose": "Say goodbye",
                    "transitions": [],
                },
            },
        }
    )


def _make_api(mock_llm2_interface, handlers, handler_error_mode="continue"):
    api = API.from_definition(
        _fsm_definition(),
        llm_interface=mock_llm2_interface,
        handler_error_mode=handler_error_mode,
        handlers=list(handlers),
    )
    conversation_id, _ = api.start_conversation()
    return api, conversation_id


# ----------------------------------------------------------------------
# (a) critical handler failure must escape API.converse
# ----------------------------------------------------------------------


class TestCriticalHandlerPropagatesThroughPipeline:
    def test_critical_pre_processing_failure_raises_out_of_converse(
        self, mock_llm2_interface
    ):
        """SC-1: critical=True + handler_error_mode='continue' -> converse raises."""
        api, conv_id = _make_api(
            mock_llm2_interface,
            [
                _ExplodingHandler(
                    "critical_pre",
                    HandlerTiming.PRE_PROCESSING,
                    critical=True,
                )
            ],
        )

        with pytest.raises(HandlerExecutionError, match="critical_pre"):
            api.converse("hello", conv_id)

    def test_critical_post_processing_failure_raises_out_of_converse(
        self, mock_llm2_interface
    ):
        """SC-1 (d): the shared wrapper covers more than PRE_PROCESSING."""
        api, conv_id = _make_api(
            mock_llm2_interface,
            [
                _ExplodingHandler(
                    "critical_post",
                    HandlerTiming.POST_PROCESSING,
                    critical=True,
                )
            ],
        )

        with pytest.raises(HandlerExecutionError, match="critical_post"):
            api.converse("hello", conv_id)

    def test_non_critical_handler_raises_under_raise_mode(self, mock_llm2_interface):
        """Pre-existing behavior: handler_error_mode='raise' still propagates."""
        api, conv_id = _make_api(
            mock_llm2_interface,
            [_ExplodingHandler("plain_pre", HandlerTiming.PRE_PROCESSING)],
            handler_error_mode="raise",
        )

        with pytest.raises(HandlerExecutionError, match="plain_pre"):
            api.converse("hello", conv_id)


# ----------------------------------------------------------------------
# (b) partial results from already-succeeded handlers survive the raise
# ----------------------------------------------------------------------


class TestPartialHandlerResultsPreserved:
    def test_earlier_handler_context_survives_critical_failure(
        self, mock_llm2_interface
    ):
        """SC-2, AS NARROWED by F1/D-002 (plan-2026-09-12T065608-089d0ec7,
        EXECUTE Step 1): 'continue' means 'keep what worked' at the
        ``execute_handlers`` layer, but ``MessagePipeline.process()`` now
        wraps the PRE_PROCESSING handler call in its own turn-atomicity
        restore-on-exception block (reusing the pre-turn snapshot already
        taken for Pass-2 rollback). A critical PRE_PROCESSING handler raising
        is exactly the case that restore now catches, so the sibling
        handler's partial delta is wiped along with everything else before
        the exception reaches ``API.converse``'s caller.  This is a
        deliberate narrowing of the previously-documented survival window
        (see the updated D-006 comment in ``engine/turn/message_pipeline.py::execute_handlers``),
        not a relaxation of this test: the partial merge still happens one
        statement earlier (as ``TestPartialHandlerResultsPreserved`` docs
        above still describe at the ``execute_handlers`` layer), it just no
        longer survives the turn once ``process()`` reverts to the pre-turn
        snapshot. POST_TRANSITION was already documented as NOT surviving
        (``TestPostTransitionHandlerFailure``); PRE_PROCESSING now joins it.
        """
        api, conv_id = _make_api(
            mock_llm2_interface,
            [
                _RecordingHandler(
                    "validator",
                    HandlerTiming.PRE_PROCESSING,
                    {"validated": True},
                    priority=10,
                ),
                _ExplodingHandler(
                    "critical_pre",
                    HandlerTiming.PRE_PROCESSING,
                    priority=20,
                    critical=True,
                ),
            ],
        )

        with pytest.raises(HandlerExecutionError, match="critical_pre"):
            api.converse("hello", conv_id)

        assert "validated" not in api.get_data(conv_id)

    def test_partial_context_empty_when_first_handler_fails(self, mock_llm2_interface):
        """Edge case: failure in the first handler -> merge is a no-op, raise still fires."""
        api, conv_id = _make_api(
            mock_llm2_interface,
            [
                _ExplodingHandler(
                    "critical_first",
                    HandlerTiming.PRE_PROCESSING,
                    priority=10,
                    critical=True,
                ),
                _RecordingHandler(
                    "never_runs",
                    HandlerTiming.PRE_PROCESSING,
                    {"validated": True},
                    priority=20,
                ),
            ],
        )

        with pytest.raises(HandlerExecutionError, match="critical_first"):
            api.converse("hello", conv_id)

        assert "validated" not in api.get_data(conv_id)


# ----------------------------------------------------------------------
# (c) non-regression: non-critical failures under "continue" stay swallowed
# ----------------------------------------------------------------------


class TestNonCriticalContinueUnchanged:
    def test_non_critical_failure_still_completes_the_turn(self, mock_llm2_interface):
        """SC-3: the common case must be byte-identical to pre-fix behavior."""
        api, conv_id = _make_api(
            mock_llm2_interface,
            [_ExplodingHandler("plain_pre", HandlerTiming.PRE_PROCESSING)],
        )

        response = api.converse("hello", conv_id)

        assert isinstance(response, str)
        assert response

    def test_successful_handlers_are_unaffected(self, mock_llm2_interface):
        """A timing point where nothing raises behaves exactly as before."""
        api, conv_id = _make_api(
            mock_llm2_interface,
            [
                _RecordingHandler(
                    "ok_pre",
                    HandlerTiming.PRE_PROCESSING,
                    {"validated": True},
                    priority=10,
                )
            ],
        )

        response = api.converse("hello", conv_id)

        assert isinstance(response, str)
        assert api.get_data(conv_id)["validated"] is True


# ----------------------------------------------------------------------
# (d) transition-path helpers
# ----------------------------------------------------------------------


class _StateScopedExplodingHandler(BaseHandler):
    """Raises at ``timing``, but only when ``current_state`` matches ``only_state``.

    CONTEXT_UPDATE fires at two distinct call sites in one turn
    (``_aexecute_extraction_and_transition_pass``: once before the transition with
    ``current_state`` still the OLD state, once after it during post-transition
    re-extraction with ``current_state`` already the NEW state).  Scoping on
    ``current_state`` is what lets a test target the second site specifically.
    """

    def __init__(self, name, timing, only_state, priority=100, critical=False):
        super().__init__(name=name, priority=priority, critical=critical)
        self._timing = timing
        self._only_state = only_state
        self.seen_states = []

    def should_execute(
        self, timing, current_state, target_state, context, updated_keys=None
    ):
        if timing != self._timing:
            return False
        self.seen_states.append(current_state)
        return current_state == self._only_state

    def execute(self, context):
        raise RuntimeError(f"boom in {self.name}")


def _transitioning_fsm_definition():
    """FSM that transitions on turn 1 AND has an unfilled field in the target state.

    ``start`` needs ``finished``; supplying it fires the transition to ``done``.
    ``done`` needs ``followup``, which is still missing at transition time, so the
    pipeline runs post-transition re-extraction in ``done`` -- the code path that
    owns the second CONTEXT_UPDATE call site.
    """
    return FSMDefinition.model_validate(
        {
            "name": "handler_contract_transition_fsm",
            "description": "FSM that transitions and then re-extracts",
            "version": "4.1",
            "initial_state": "start",
            "states": {
                "start": {
                    "id": "start",
                    "description": "Start state",
                    "purpose": "Collect the finished flag",
                    "required_context_keys": ["finished"],
                    "response_instructions": "Reply politely",
                    "transitions": [
                        {
                            "target_state": "done",
                            "description": "User is finished",
                            "priority": 100,
                            "conditions": [
                                {
                                    "description": "finished flag present",
                                    "requires_context_keys": ["finished"],
                                }
                            ],
                        }
                    ],
                },
                "done": {
                    "id": "done",
                    "description": "Terminal state",
                    "purpose": "Collect the followup",
                    "required_context_keys": ["followup"],
                    "response_instructions": "Say goodbye",
                    "transitions": [],
                },
            },
        }
    )


def _make_transitioning_api(handlers):
    """API whose mock LLM supplies BOTH fields, so turn 1 transitions and re-extracts."""
    llm = MockLLM2Interface(extraction_data={"finished": "yes", "followup": "abc"})
    api = API.from_definition(
        _transitioning_fsm_definition(),
        llm_interface=llm,
        handler_error_mode="continue",
        handlers=list(handlers),
    )
    conversation_id, _ = api.start_conversation()
    return api, conversation_id


# ----------------------------------------------------------------------
# (e) POST_TRANSITION: the rollback overrides partial-result preservation
# ----------------------------------------------------------------------


class TestPostTransitionHandlerFailure:
    """Pins the ACTUAL semantics at POST_TRANSITION, which are NOT SC-2's.

    ``MessagePipeline.execute_handlers`` merges the failing batch's partial
    context into the instance, but ``_execute_state_transition`` then clears the
    context and restores the snapshot it took BEFORE POST_TRANSITION ran.  So the
    rollback wins and the partial delta is discarded.

    That is deliberate: a half-applied transition (new state kept, or context
    mutated by handlers that ran for a transition which was then undone) is worse
    than a lost partial delta.  These assertions therefore encode the real
    behavior.  If a future change makes ``saved`` survive here, that is a
    behavior change to argue for explicitly -- not a test to relax.
    """

    def test_critical_post_transition_failure_raises_and_rolls_back(self):
        api, conv_id = _make_transitioning_api(
            [
                _RecordingHandler(
                    "saver",
                    HandlerTiming.POST_TRANSITION,
                    {"saved": True},
                    priority=10,
                ),
                _ExplodingHandler(
                    "critical_post_transition",
                    HandlerTiming.POST_TRANSITION,
                    priority=20,
                    critical=True,
                ),
            ]
        )

        with pytest.raises(HandlerExecutionError, match="critical_post_transition"):
            api.converse("hello", conv_id)

        # 1. State rolled back to the pre-transition state.
        assert api.get_current_state(conv_id) == "start"

        # 2. Context restored to the pre-POST_TRANSITION snapshot: data extracted
        #    earlier in the turn survives (it predates the snapshot) ...
        data = api.get_data(conv_id)
        assert data["finished"] == "yes"

        # 3. ... but the successful sibling handler's delta does NOT. The rollback
        #    intentionally overrides the partial-result merge at this timing point.
        assert "saved" not in data


# ----------------------------------------------------------------------
# (f) CONTEXT_UPDATE at the post-transition re-extraction call site
# ----------------------------------------------------------------------


class TestCriticalHandlerAtPostTransitionExtraction:
    """The critical-handler contract must not depend on FSM topology.

    The post-transition re-extraction block is wrapped in a broad
    ``except Exception`` logging "Post-transition extraction failed (non-fatal)".
    That tolerance is for EXTRACTION failures; before the D-012 fix it also
    swallowed HANDLER failures, so the same critical CONTEXT_UPDATE handler
    failed the turn when no transition occurred and was silently ignored when one
    did.
    """

    def test_critical_context_update_at_second_call_site_propagates(self):
        handler = _StateScopedExplodingHandler(
            "critical_context_update_post",
            HandlerTiming.CONTEXT_UPDATE,
            only_state="done",
            critical=True,
        )
        api, conv_id = _make_transitioning_api([handler])

        with pytest.raises(HandlerExecutionError, match="critical_context_update_post"):
            api.converse("hello", conv_id)

        # Both CONTEXT_UPDATE call sites were exercised in this single turn: the
        # pre-transition one (still in "start") and the post-transition
        # re-extraction one (already in "done"). Without both, this test would be
        # passing for the wrong reason.
        assert handler.seen_states == ["start", "done"]

    def test_non_critical_context_update_failure_still_non_fatal(self):
        """Non-regression: the "non-fatal" tolerance is preserved for everything else."""
        handler = _StateScopedExplodingHandler(
            "plain_context_update_post",
            HandlerTiming.CONTEXT_UPDATE,
            only_state="done",
            critical=False,
        )
        api, conv_id = _make_transitioning_api([handler])

        response = api.converse("hello", conv_id)

        assert isinstance(response, str)
        assert handler.seen_states == ["start", "done"]


# ----------------------------------------------------------------------
# (g) CONTEXT_UPDATE at the PRE-transition call site: scoped rollback
# ----------------------------------------------------------------------


class _DisarmableExplodingHandler(BaseHandler):
    """Raises at ``timing`` while ``armed``; succeeds once disarmed.

    Models a downstream validation service that is down and then recovers, which
    is what makes the "is the conversation permanently stuck?" question testable.
    """

    def __init__(self, name, timing, only_state, priority=100, critical=False):
        super().__init__(name=name, priority=priority, critical=critical)
        self._timing = timing
        self._only_state = only_state
        self.armed = True

    def should_execute(
        self, timing, current_state, target_state, context, updated_keys=None
    ):
        return timing == self._timing and current_state == self._only_state

    def execute(self, context):
        if self.armed:
            raise RuntimeError(f"boom in {self.name}")
        return {}


class TestPreTransitionContextUpdateRollback:
    """SC-5 / D-005: the FIRST CONTEXT_UPDATE call site rolls its own commit back.

    ``instance.context.update(extracted_data)`` runs one statement before this
    handler fires.  Without the scoped rollback the LLM-extracted field stayed in
    context permanently while ``engine/fsm/turns.py``'s ``except FSMError`` popped the user
    message out of history -- so ``get_data()`` and ``get_conversation_history()``
    disagreed, and the extraction skip-guard meant a retry never re-extracted.
    """

    def _api(self, handlers):
        return _make_transitioning_api(handlers)

    def test_context_and_history_agree_after_critical_failure(self):
        """SC-5, half 1: neither surface shows the failed turn."""
        api, conv_id = self._api(
            [
                _DisarmableExplodingHandler(
                    "critical_context_update_pre",
                    HandlerTiming.CONTEXT_UPDATE,
                    only_state="start",
                    critical=True,
                )
            ]
        )

        with pytest.raises(HandlerExecutionError, match="critical_context_update_pre"):
            api.converse("i am finished", conv_id)

        data = api.get_data(conv_id)
        history = api.get_conversation_history(conv_id)
        user_turns = [e for e in history if "user" in e]

        # The two surfaces AGREE: the turn is absent from both.
        assert "finished" not in data
        assert user_turns == []

        # And the transition it would have unlocked did not happen.
        assert api.get_current_state(conv_id) == "start"

    def test_retry_re_extracts_and_does_not_bypass_the_critical_gate(self):
        """SC-5, half 2: the retry is neither blocked nor silently waved through.

        Un-rolled-back, ``finished`` stayed in context, so the
        ``existing.get(...) is None`` skip-guard emptied the retry's
        ``extracted_data``; the pre-transition CONTEXT_UPDATE site then never
        fired at all and turn 2 transitioned to "done" WITHOUT the still-failing
        critical handler ever running.  Asserting only "the retry eventually
        succeeds" would be satisfied by exactly that strictly worse outcome
        (a permanently-down validator silently bypassed), so turn 2 is pinned
        while the handler is still armed.
        """
        handler = _DisarmableExplodingHandler(
            "critical_context_update_pre",
            HandlerTiming.CONTEXT_UPDATE,
            only_state="start",
            critical=True,
        )
        api, conv_id = self._api([handler])

        with pytest.raises(HandlerExecutionError):
            api.converse("i am finished", conv_id)

        # Turn 2, handler still down: the field is re-extracted, so the gate
        # fires again and still refuses. No silent bypass, no advance to "done".
        with pytest.raises(HandlerExecutionError):
            api.converse("i am finished", conv_id)
        assert api.get_current_state(conv_id) == "start"

        # Turn 3, handler recovered: the identical message now completes, which
        # proves the conversation was never permanently blocked either.
        handler.armed = False
        response = api.converse("i am finished", conv_id)

        assert isinstance(response, str)
        assert api.get_data(conv_id)["finished"] == "yes"
        assert api.get_current_state(conv_id) == "done"

    def test_successful_sibling_handler_delta_still_survives(self):
        """D-005 shape (c) is SCOPED, not shape (a)'s full-context restore.

        Rolling back all of ``context.data`` here would silently reverse the D-006
        partial-delta guarantee at this timing point.  Only the extraction commit
        is reverted; a successful sibling handler's delta is kept.
        """
        api, conv_id = self._api(
            [
                _RecordingHandler(
                    "auditor",
                    HandlerTiming.CONTEXT_UPDATE,
                    {"audit_seen": True},
                    priority=10,
                ),
                _DisarmableExplodingHandler(
                    "critical_context_update_pre",
                    HandlerTiming.CONTEXT_UPDATE,
                    only_state="start",
                    priority=20,
                    critical=True,
                ),
            ]
        )

        with pytest.raises(HandlerExecutionError, match="critical_context_update_pre"):
            api.converse("i am finished", conv_id)

        data = api.get_data(conv_id)
        assert data["audit_seen"] is True
        assert "finished" not in data


# ----------------------------------------------------------------------
# (h) POST_PROCESSING: a failure here rolls back Pass 1's ALREADY-COMMITTED
#     transition too, not just its own partial merge (D-002/D-017)
# ----------------------------------------------------------------------


class TestPostProcessingHandlerFailureRollsBackTransition:
    """Pins the concern-10 gap flagged by ``findings/review-iter-1.md``.

    ``MessagePipeline.process()``/``process_stream()`` wrap POST_PROCESSING
    INSIDE the same restore-on-exception block as Pass 2
    (``_execute_response_generation_pass``) -- one ``try`` spans both, not two
    separate ones. Pass 1 (extraction + transition evaluation + the state
    transition itself) already ran and committed BEFORE this ``try`` even
    starts, so when a POST_PROCESSING handler raises here, the restore
    reverts the WHOLE pre-turn snapshot -- current_state included -- even
    though Pass 1's transition had nothing to do with the failing handler and
    was, on its own, a legitimate commit.

    This is intended behavior, not a bug: turn atomicity ("a failed turn
    leaves no trace") is the stronger, simpler invariant D-002 already chose
    for PRE_PROCESSING, and POST_TRANSITION was rolled back on this same
    reasoning even earlier (``TestPostTransitionHandlerFailure``). A state
    transition that a later step in the SAME turn undoes via a raised
    exception is exactly the case turn-atomicity exists to guard against --
    a half-turn (new state kept, response never generated) is not an
    improvement over a whole-turn rollback. See D-017 in decisions.md.
    """

    def test_post_processing_failure_rolls_back_the_transition(self):
        api, conv_id = _make_transitioning_api(
            [
                _ExplodingHandler(
                    "critical_post_processing",
                    HandlerTiming.POST_PROCESSING,
                    critical=True,
                )
            ]
        )

        with pytest.raises(HandlerExecutionError, match="critical_post_processing"):
            api.converse("i am finished", conv_id)

        # 1. The state transition Pass 1 already committed ("start" -> "done")
        #    is undone -- not just the failing handler's own partial merge.
        assert api.get_current_state(conv_id) == "start"

        # 2. Data extracted during Pass 1 ("finished") is rolled back with it:
        #    the WHOLE pre-turn snapshot is restored, not a scoped subset.
        assert "finished" not in api.get_data(conv_id)

    def test_non_critical_post_processing_failure_keeps_the_transition(self):
        """Non-regression: the common ``"continue"`` case is unaffected.

        A non-critical POST_PROCESSING handler raising under the default
        ``handler_error_mode="continue"`` is swallowed by ``execute_handlers``
        and never escapes to ``process()``'s restore-on-exception block, so
        Pass 1's transition survives exactly as before this test existed.
        """
        api, conv_id = _make_transitioning_api(
            [_ExplodingHandler("plain_post_processing", HandlerTiming.POST_PROCESSING)]
        )

        response = api.converse("i am finished", conv_id)

        assert isinstance(response, str)
        assert api.get_current_state(conv_id) == "done"
        assert api.get_data(conv_id)["finished"] == "yes"


# ----------------------------------------------------------------------
# (i) the transition gate decides on the COMMITTED context (F-CP-01)
# ----------------------------------------------------------------------


class _StartOnlyContextUpdateHandler(BaseHandler):
    """CONTEXT_UPDATE handler that runs in ``start`` and returns ``result``."""

    def __init__(self, name, result):
        super().__init__(name=name, priority=100)
        self._result = result
        self.calls = 0

    def should_execute(
        self, timing, current_state, target_state, context, updated_keys=None
    ):
        return timing == HandlerTiming.CONTEXT_UPDATE and current_state == "start"

    def execute(self, context):
        self.calls += 1
        return dict(self._result)


def _approval_fsm_definition():
    """``start`` extracts ``approved``; the gate fires only for ``approved == "yes"``."""
    return FSMDefinition.model_validate(
        {
            "name": "approval_gate_fsm",
            "description": "Gate on an extracted key a handler may edit",
            "version": "4.1",
            "initial_state": "start",
            "states": {
                "start": {
                    "id": "start",
                    "description": "Start state",
                    "purpose": "Collect the approval",
                    "required_context_keys": ["approved"],
                    "response_instructions": "Reply politely",
                    "transitions": [
                        {
                            "target_state": "e",
                            "description": "Approved",
                            "priority": 100,
                            "conditions": [
                                {
                                    "description": "approved is yes",
                                    "requires_context_keys": ["approved"],
                                    "logic": {"==": [{"var": "approved"}, "yes"]},
                                }
                            ],
                        }
                    ],
                },
                "e": {
                    "id": "e",
                    "description": "Terminal state",
                    "purpose": "Wrap up",
                    "response_instructions": "Say goodbye",
                    "transitions": [],
                },
            },
        }
    )


class TestContextUpdateOverwriteReachesTheGate:
    """A CONTEXT_UPDATE handler's edit of an extracted key is what the gate sees.

    The gate used to overlay the model's extracted value on the context AFTER
    the handlers ran, so a validator, veto or sanitiser that rewrote or
    removed an extracted key could not influence the transition it guarded.
    """

    @staticmethod
    def _api(handler):
        llm = MockLLM2Interface(extraction_data={"approved": "yes"})
        api = API.from_definition(
            _approval_fsm_definition(),
            llm_interface=llm,
            handler_error_mode="continue",
            handlers=[handler] if handler is not None else [],
        )
        conversation_id, _ = api.start_conversation()
        return api, conversation_id

    def test_control_without_handler_still_fires(self):
        api, conv_id = self._api(None)

        api.converse("approve it", conv_id)

        assert api.get_current_state(conv_id) == "e"

    def test_handler_that_rewrites_the_key_blocks_the_transition(self):
        handler = _StartOnlyContextUpdateHandler("veto", {"approved": "no"})
        api, conv_id = self._api(handler)

        api.converse("approve it", conv_id)

        assert handler.calls == 1
        assert api.get_data(conv_id)["approved"] == "no"
        assert api.get_current_state(conv_id) == "start"

    def test_handler_that_deletes_the_key_blocks_the_transition(self):
        handler = _StartOnlyContextUpdateHandler("veto", {"approved": None})
        api, conv_id = self._api(handler)

        api.converse("approve it", conv_id)

        assert handler.calls == 1
        assert "approved" not in api.get_data(conv_id)
        assert api.get_current_state(conv_id) == "start"

    def test_handler_that_rewrites_the_key_blocks_the_transition_streaming(self):
        handler = _StartOnlyContextUpdateHandler("veto", {"approved": "no"})
        api, conv_id = self._api(handler)

        list(api.converse_stream("approve it", conv_id))

        assert handler.calls == 1
        assert api.get_data(conv_id)["approved"] == "no"
        assert api.get_current_state(conv_id) == "start"

    def test_handler_that_confirms_the_value_lets_the_transition_fire(self):
        handler = _StartOnlyContextUpdateHandler("normaliser", {"approved": "yes"})
        api, conv_id = self._api(handler)

        api.converse("approve it", conv_id)

        assert api.get_current_state(conv_id) == "e"


class TestExecuteHandlersTakesItsStateArgumentsByKeyword:
    """REVIEW-C6: ``MessagePipeline.execute_handlers`` lost its third positional
    parameter ``conversation_id``; an old positional call bound the id to
    ``current_state`` with no error."""

    def test_an_old_positional_call_raises(self):
        from fsm_llm.handlers import HandlerTiming

        api = API.from_definition(_TWO_STATE, llm_interface=MockLLM2Interface())
        cid, _ = api.start_conversation()
        pipeline = api.fsm_manager._pipeline
        instance = api.fsm_manager.instances[cid]
        with pytest.raises(TypeError):
            pipeline.execute_handlers(instance, HandlerTiming.PRE_PROCESSING, cid, "s")
        pipeline.execute_handlers(
            instance, HandlerTiming.PRE_PROCESSING, current_state="s"
        )


class _Recorder:
    """A stand-in for the bound logger: records the level of every call."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []

    def __getattr__(self, level: str):
        return lambda message, *a, **k: self.calls.append((level, str(message)))


class TestManagerNits:
    """Small manager defects of plan 8525c797 step 11."""

    def test_has_conversation_ended_logs_at_debug_not_info(self):
        api = API.from_definition(_TWO_STATE, llm_interface=MockLLM2Interface())
        cid, _ = api.start_conversation()
        api.fsm_manager.instances[cid].current_state = "e"  # the terminal state
        log = _Recorder()
        assert api.fsm_manager.has_conversation_ended(cid, log=log) is True
        assert [level for level, _ in log.calls] == ["debug"]

    def test_a_mode_beside_a_handler_system_is_refused(self):
        from fsm_llm.engine.fsm.manager import FSMManager
        from fsm_llm.handlers import HandlerSystem

        llm = MockLLM2Interface()
        system = HandlerSystem(handler_error_mode="raise")
        with pytest.raises(ValueError, match="handler_error_mode"):
            FSMManager(
                llm_interface=llm, handler_system=system, handler_error_mode="raise"
            )
        with pytest.raises(ValueError, match="handler_error_mode"):
            FSMManager(
                llm_interface=llm, handler_system=system, handler_error_mode="continue"
            )
        assert FSMManager(llm_interface=llm, handler_system=system).handler_system is (
            system
        )

    def test_a_mode_alone_still_configures_the_manager_system(self):
        from fsm_llm.engine.fsm.manager import FSMManager

        llm = MockLLM2Interface()
        raising = FSMManager(llm_interface=llm, handler_error_mode="raise")
        assert raising.handler_system.handler_error_mode.value == "raise"
        default = FSMManager(llm_interface=llm)
        assert default.handler_system.handler_error_mode.value == "continue"

    def test_a_mismatched_release_in_update_context_surfaces(self, monkeypatch):
        """The gate is ticket-owned, so a release that raises is a defect: it is no longer
        swallowed (``except RuntimeError: pass``)."""
        api = API.from_definition(_TWO_STATE, llm_interface=MockLLM2Interface())
        cid, _ = api.start_conversation()
        gate = api.fsm_manager._conversation_locks[cid]
        real_release = gate.release

        def mismatched(*args, **kwargs):
            real_release(*args, **kwargs)
            raise RuntimeError("mismatched release")

        monkeypatch.setattr(gate, "release", mismatched)
        with pytest.raises(RuntimeError, match="mismatched release"):
            api.fsm_manager.update_conversation_context(cid, {"k": 1})
