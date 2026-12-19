"""
Comprehensive unit tests for the FSM-LLM handler system.

Tests cover: HandlerSystem, HandlerBuilder, LambdaHandler, BaseHandler,
HandlerExecutionError, priority ordering, context cascading, and metadata tracking.
"""

from __future__ import annotations

import copy
import json
import threading
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from fsm_llm import API
from fsm_llm.context.commit import clear_keys_delta
from fsm_llm.core.definitions import FSMDefinition, FSMError, State, Transition
from fsm_llm.handlers import (
    BaseHandler,
    HandlerExecutionError,
    HandlerSystem,
    HandlerSystemError,
    HandlerTiming,
    LambdaHandler,
    clear_keys_on_entry,
    create_handler,
)
from fsm_llm.llm import LiteLLMInterface
from tests.test_fsm_llm.support import (
    _c3_fsm,
    _c_log_capture,
    _fake_response,
    _greeter_fsm,
    _mock_llm,
    _raw_data,
    _reentry_fsm,
    _Session,
    _stream_chunk,
)

# ── Helpers ───────────────────────────────────────────────────


class AlwaysRunHandler(BaseHandler):
    """A handler that always runs and returns a fixed dict."""

    def __init__(self, name="always_run", priority=100, result=None):
        super().__init__(name=name, priority=priority)
        self._result = result or {}

    def should_execute(
        self, timing, current_state, target_state, context, updated_keys=None
    ):
        return True

    def execute(self, context):
        return self._result.copy()


class FailingHandler(BaseHandler):
    """A handler whose execute() always raises."""

    def __init__(self, name="failing", priority=100, error=None):
        super().__init__(name=name, priority=priority)
        self._error = error or RuntimeError("boom")

    def should_execute(
        self, timing, current_state, target_state, context, updated_keys=None
    ):
        return True

    def execute(self, context):
        raise self._error


class NeverRunHandler(BaseHandler):
    """A handler that never runs (default BaseHandler behavior)."""

    pass


# ══════════════════════════════════════════════════════════════
# 1. HandlerSystem initialization
# ══════════════════════════════════════════════════════════════


class TestHandlerSystemInit:
    """Tests for HandlerSystem.__init__ with valid and invalid handler_error_mode."""

    def test_init_invalid_mode_raises(self):
        with pytest.raises(ValueError, match="Invalid handler_error_mode"):
            HandlerSystem(handler_error_mode="skip")

    def test_init_invalid_mode_nonsense(self):
        with pytest.raises(ValueError, match="Invalid handler_error_mode"):
            HandlerSystem(handler_error_mode="explode")


class TestHandlerErrorMode:
    """HandlerErrorMode is the one closed vocabulary for handler_error_mode."""

    def test_rejects_everything_else(self, subtests):
        for bad in ["bogus", "", None, 3, 1.5]:
            with subtests.test(bad=bad):
                with pytest.raises(
                    ValueError, match="Invalid handler_error_mode"
                ) as exc:
                    HandlerSystem(handler_error_mode=bad)
                assert repr(bad) in str(exc.value)


# ══════════════════════════════════════════════════════════════
# 2. HandlerSystem.register_handler
# ══════════════════════════════════════════════════════════════


class TestHandlerSystemRegister:
    """Registration and priority-sorted ordering."""


# ══════════════════════════════════════════════════════════════
# 3-4. HandlerSystem.execute_handlers — continue & raise modes
# ══════════════════════════════════════════════════════════════


class TestHandlerSystemExecuteContinue:
    """execute_handlers with handler_error_mode='continue'."""

    def test_handler_failure_continues_to_next(self):
        hs = HandlerSystem(handler_error_mode="continue")
        hs.register_handler(FailingHandler(name="fail1", priority=10))
        hs.register_handler(AlwaysRunHandler(name="ok", priority=20, result={"x": 1}))

        result = hs.execute_handlers(HandlerTiming.PRE_PROCESSING, "s1", None, {})
        assert result["x"] == 1


class TestHandlerSystemExecuteRaise:
    """execute_handlers with handler_error_mode='raise'."""

    def test_handler_failure_raises_handler_execution_error(self):
        hs = HandlerSystem(handler_error_mode="raise")
        hs.register_handler(FailingHandler(name="fail_handler"))

        with pytest.raises(HandlerExecutionError) as exc_info:
            hs.execute_handlers(HandlerTiming.PRE_PROCESSING, "s1", None, {})
        assert exc_info.value.handler_name == "fail_handler"
        assert isinstance(exc_info.value.original_error, RuntimeError)

    def test_raise_mode_stops_at_first_failure(self):
        """After a raise, subsequent handlers should not execute."""
        hs = HandlerSystem(handler_error_mode="raise")
        tracker = []
        h1 = AlwaysRunHandler(name="h1", priority=10, result={"a": 1})
        h1_orig_execute = h1.execute

        def h1_tracked(ctx):
            tracker.append("h1")
            return h1_orig_execute(ctx)

        h1.execute = h1_tracked

        hs.register_handler(h1)
        hs.register_handler(FailingHandler(name="fail", priority=20))

        h3 = AlwaysRunHandler(name="h3", priority=30, result={"c": 3})
        h3_orig_execute = h3.execute

        def h3_tracked(ctx):
            tracker.append("h3")
            return h3_orig_execute(ctx)

        h3.execute = h3_tracked

        hs.register_handler(h3)

        with pytest.raises(HandlerExecutionError):
            hs.execute_handlers(HandlerTiming.PRE_PROCESSING, "s1", None, {})
        # h1 should have run, h3 should NOT have run
        assert "h1" in tracker
        assert "h3" not in tracker


# ══════════════════════════════════════════════════════════════
# 5. execute_handlers — empty handler list
# ══════════════════════════════════════════════════════════════


class TestHandlerSystemExecuteEmpty:
    """execute_handlers with no handlers registered."""

    def test_empty_handlers_returns_empty_dict(self):
        hs = HandlerSystem()
        result = hs.execute_handlers(
            HandlerTiming.PRE_PROCESSING, "s1", None, {"existing": True}
        )
        assert result == {}

    def test_no_matching_handlers_returns_empty_dict(self):
        """All handlers return should_execute=False."""
        hs = HandlerSystem()
        hs.register_handler(NeverRunHandler(name="never"))
        result = hs.execute_handlers(HandlerTiming.PRE_PROCESSING, "s1", None, {})
        assert result == {}


# ══════════════════════════════════════════════════════════════
# 5b. execute_handlers — deferred deep-copy (D-020)
# ══════════════════════════════════════════════════════════════


class TestExecuteHandlersDeepCopyDeferral:
    """D-020 / fresh-audit-sweep.md finding. ``execute_handlers`` used to
    ``copy.deepcopy(context)`` unconditionally, BEFORE checking whether any
    registered handler at this timing would actually pass its own
    ``should_execute()`` filter for the current state/target. ``should_execute``
    never mutates ``context`` (confirmed by reading ``BaseHandler``'s default
    and ``LambdaHandler``'s implementation -- both read-only), so the copy can
    be deferred until the first handler confirmed to run, or skipped
    entirely when none will.
    """


class TestExecuteHandlersDeepCopyFailureIsNotSwallowed:
    """D-025 (iter-3 completion-fix) / review-iter-3.md WARNING 2.

    D-020 moved ``copy.deepcopy(context)`` INSIDE the per-handler ``try:``
    block that was meant to catch handler EXECUTION errors. That meant a
    non-deep-copyable context value (e.g. a live ``threading.Lock`` a caller
    left in ``context``) with a handler that WOULD qualify:

    * under the default ``handler_error_mode="continue"``: silently produced ``{}``
      -- no exception, the handler simply never ran -- instead of the bare
      ``TypeError`` it raised pre-D-020.
    * under ``handler_error_mode="raise"``: raised ``HandlerExecutionError``
      attributed to the qualifying handler, even though that handler was
      NEVER actually invoked -- the deep-copy failed before ``execute()``
      was ever called.

    D-025 hoists the deep-copy back out of the handler-execution ``try:``
    (it still only runs once ``should_execute()`` has confirmed a qualifying
    handler was found, preserving D-020's deferral benefit) so a
    non-deep-copyable context value raises loudly, in both error modes,
    out of ``execute_handlers`` itself.
    """

    def _context_with_non_deep_copyable_value(self):
        return {"lock": threading.Lock(), "a": 1}

    def test_continue_mode_raises_instead_of_silently_swallowing(self):
        hs = HandlerSystem(handler_error_mode="continue")
        hs.register_handler(AlwaysRunHandler(name="qualifies", result={"x": 1}))

        with pytest.raises(TypeError):
            hs.execute_handlers(
                HandlerTiming.PRE_PROCESSING,
                "s1",
                None,
                self._context_with_non_deep_copyable_value(),
            )

    def test_raise_mode_raises_a_copy_failure_not_a_handler_attribution(self):
        hs = HandlerSystem(handler_error_mode="raise")
        hs.register_handler(AlwaysRunHandler(name="qualifies", result={"x": 1}))

        # The deep-copy failure must surface as the plain TypeError it is,
        # not get wrapped into a HandlerExecutionError that names "qualifies"
        # as the failing handler -- that handler never actually ran.
        with pytest.raises(TypeError) as excinfo:
            hs.execute_handlers(
                HandlerTiming.PRE_PROCESSING,
                "s1",
                None,
                self._context_with_non_deep_copyable_value(),
            )
        assert "qualifies" not in str(excinfo.value)

    def test_handler_genuinely_never_ran_when_copy_fails(self):
        """The qualifying handler's ``execute()`` must never be reached."""
        ran = []
        hs = HandlerSystem(handler_error_mode="continue")
        hs.register_handler(
            create_handler("would_run").do(lambda ctx: ran.append(True) or {})
        )

        with pytest.raises(TypeError):
            hs.execute_handlers(
                HandlerTiming.PRE_PROCESSING,
                "s1",
                None,
                self._context_with_non_deep_copyable_value(),
            )

        assert ran == [], "handler's execute() ran despite the deep-copy failure"


# ══════════════════════════════════════════════════════════════
# 6. Handler returning None, empty dict, non-dict
# ══════════════════════════════════════════════════════════════


class TestHandlerReturnValues:
    """LambdaHandler.execute normalizes non-dict returns."""

    def test_handler_returning_none(self):
        handler = create_handler("none_handler").do(lambda ctx: None)
        result = handler.execute({"key": "value"})
        assert result == {}

    def test_handler_returning_empty_dict(self):
        handler = create_handler("empty_handler").do(lambda ctx: {})
        result = handler.execute({"key": "value"})
        assert result == {}

    def test_none_result_does_not_update_output_context(self):
        """When a handler returns None, the HandlerSystem should not update output."""
        hs = HandlerSystem()
        hs.register_handler(
            create_handler("nil").at(HandlerTiming.PRE_PROCESSING).do(lambda ctx: None)
        )
        result = hs.execute_handlers(HandlerTiming.PRE_PROCESSING, "s1", None, {})
        # Only metadata, no other keys (None result is skipped)
        assert "new_key" not in result


# ══════════════════════════════════════════════════════════════
# 7. HandlerBuilder — fluent API
# ══════════════════════════════════════════════════════════════


class TestHandlerBuilderFluentAPI:
    """Fluent API methods: .at(), .on_state(), .on_states(), .with_priority(), .do(), .build()."""


# ══════════════════════════════════════════════════════════════
# 8. HandlerBuilder — missing .do() raises ValueError
# ══════════════════════════════════════════════════════════════


class TestHandlerBuilderMissingDo:
    """build() without .do() must raise ValueError."""

    def test_build_without_do_raises(self):
        builder = create_handler("no_do")
        with pytest.raises(ValueError, match="Execution lambda is required"):
            builder.build()


# ══════════════════════════════════════════════════════════════
# 9. HandlerBuilder — all timing points
# ══════════════════════════════════════════════════════════════


class TestAllTimingPoints:
    """Every HandlerTiming value can be used with the builder."""

    def test_handler_rejects_non_matching_timing(self, subtests):
        for timing in list(HandlerTiming):
            with subtests.test(timing=timing):
                # Pick a different timing
                other = next(t for t in HandlerTiming if t != timing)
                handler = (
                    create_handler(f"t_{timing.name}").at(timing).do(lambda ctx: {})
                )
                assert not handler.should_execute(other, "s1", None, {})


# ══════════════════════════════════════════════════════════════
# 10. LambdaHandler.should_execute — filters
# ══════════════════════════════════════════════════════════════


class TestLambdaHandlerShouldExecute:
    """Tests for LambdaHandler.should_execute condition filtering."""


# ══════════════════════════════════════════════════════════════
# 11. LambdaHandler.execute — sync and async
# ══════════════════════════════════════════════════════════════


class TestLambdaHandlerExecute:
    """Sync and async execution paths."""

    def test_none_return_becomes_empty_dict(self):
        handler = create_handler("none_return").do(lambda ctx: None)
        result = handler.execute({})
        assert result == {}

    def test_execute_failure_is_wrapped_once_by_the_handler_system(self):
        """The caller-facing contract: one wrap, raw cause preserved."""

        def bad_fn(ctx):
            raise ValueError("bad value")

        system = HandlerSystem(handler_error_mode="raise")
        system.register_handler(
            create_handler("bad").at(HandlerTiming.PRE_PROCESSING).do(bad_fn)
        )

        with pytest.raises(HandlerExecutionError) as exc_info:
            system.execute_handlers(HandlerTiming.PRE_PROCESSING, "start", None, {})

        assert exc_info.value.handler_name == "bad"
        assert isinstance(exc_info.value.original_error, ValueError)
        assert str(exc_info.value).count("Error in handler") == 1


# ══════════════════════════════════════════════════════════════
# 12. LambdaHandler — with custom condition lambda
# ══════════════════════════════════════════════════════════════


class TestLambdaHandlerCustomCondition:
    """Custom condition lambda via .when()."""

    def test_custom_condition_fails(self):
        handler = (
            create_handler("cond")
            .when(lambda t, s, ts, ctx, uk: ctx.get("score", 0) > 50)
            .do(lambda ctx: {"bonus": True})
        )
        assert not handler.should_execute(
            HandlerTiming.PRE_PROCESSING, "s1", None, {"score": 30}
        )

    def test_multiple_conditions_all_must_pass(self):
        handler = (
            create_handler("multi")
            .when(lambda t, s, ts, ctx, uk: ctx.get("a", 0) > 0)
            .when(lambda t, s, ts, ctx, uk: ctx.get("b", 0) > 0)
            .do(lambda ctx: {})
        )
        assert handler.should_execute(
            HandlerTiming.PRE_PROCESSING, "s1", None, {"a": 1, "b": 2}
        )
        assert not handler.should_execute(
            HandlerTiming.PRE_PROCESSING, "s1", None, {"a": 1, "b": -1}
        )
        assert not handler.should_execute(
            HandlerTiming.PRE_PROCESSING, "s1", None, {"a": -1, "b": 2}
        )

    def test_condition_exception_raises_handler_error(self):
        """A failing condition lambda should raise HandlerExecutionError."""
        handler = (
            create_handler("exc_cond")
            .when(lambda t, s, ts, ctx, uk: 1 / 0)  # ZeroDivisionError
            .do(lambda ctx: {})
        )
        with pytest.raises(HandlerExecutionError):
            handler.should_execute(HandlerTiming.PRE_PROCESSING, "s1", None, {})


# ══════════════════════════════════════════════════════════════
# 13. HandlerExecutionError wrapping
# ══════════════════════════════════════════════════════════════


class TestHandlerExecutionError:
    """HandlerExecutionError preserves handler name and original error."""

    def test_error_attributes(self):
        orig = ValueError("some detail")
        err = HandlerExecutionError("my_handler", orig)
        assert err.handler_name == "my_handler"
        assert err.original_error is orig

    def test_error_message_format(self):
        orig = RuntimeError("connection refused")
        err = HandlerExecutionError("api_handler", orig)
        assert "api_handler" in str(err)
        assert "connection refused" in str(err)

    def test_is_subclass_of_handler_system_error(self):
        err = HandlerExecutionError("h", Exception("x"))
        assert isinstance(err, HandlerSystemError)


# ══════════════════════════════════════════════════════════════
# 14. Priority ordering — lower number executes first
# ══════════════════════════════════════════════════════════════


class TestPriorityOrdering:
    """Handlers execute in priority order (lower numbers first)."""


# ══════════════════════════════════════════════════════════════
# 15. Context cascading — later handlers see earlier updates
# ══════════════════════════════════════════════════════════════


class TestContextCascading:
    """Later handlers see context updates from earlier handlers."""


# ══════════════════════════════════════════════════════════════
# 16. Handler execution metadata (tracked internally, not in user context)
# ══════════════════════════════════════════════════════════════


class TestHandlerMetadata:
    """Handler internal metadata must not leak into user-facing context output."""

    def test_none_result_handler_does_not_pollute_context(self):
        hs = HandlerSystem()
        hs.register_handler(create_handler("nil").do(lambda ctx: None))
        result = hs.execute_handlers(HandlerTiming.PRE_PROCESSING, "s1", None, {})
        assert "_handler_metadata" not in result
        assert result == {}


# ══════════════════════════════════════════════════════════════
# Bonus: BaseHandler defaults
# ══════════════════════════════════════════════════════════════


class TestBaseHandler:
    """BaseHandler default behavior."""

    def test_default_execute_returns_empty_dict(self):
        h = BaseHandler(name="base")
        assert h.execute({}) == {}


# ══════════════════════════════════════════════════════════════
# Bonus: LambdaHandler.__str__
# ══════════════════════════════════════════════════════════════


class TestLambdaHandlerStr:
    """String representation."""


# ══════════════════════════════════════════════════════════════
# Bonus: create_handler convenience function
# ══════════════════════════════════════════════════════════════


class TestCreateHandlerFunction:
    """create_handler() returns a HandlerBuilder."""


# ══════════════════════════════════════════════════════════════
# F-14: HandlerBuilder.critical()
# ══════════════════════════════════════════════════════════════


class TestHandlerBuilderCritical:
    """``.critical()`` is the fluent path to a critical handler (F-14).

    Before this existed, the only way to get one from ``create_handler()`` was to
    mutate ``handler.critical`` on the built instance.
    """

    # ── The flag must be WIRED, not merely set ────────────────

    def test_built_critical_handler_actually_raises_in_continue_mode(self):
        """End-to-end through the real firing site.

        An attribute-only assertion would be satisfied by a builder that sets the
        flag and wires it to nothing, so this drives ``execute_handlers`` in
        ``handler_error_mode="continue"`` -- where a NON-critical failure is swallowed.
        """
        system = HandlerSystem(handler_error_mode="continue")
        system.register_handler(
            create_handler("boom")
            .at(HandlerTiming.PRE_PROCESSING)
            .critical()
            .do(lambda ctx: 1 / 0)
        )

        with pytest.raises(HandlerExecutionError) as exc_info:
            system.execute_handlers(
                HandlerTiming.PRE_PROCESSING, "greeting", None, {}, None
            )

        assert "boom" in str(exc_info.value)


# ── clear_keys_on_entry / clear_keys_delta (moved from agents) ─────────


def _clear_fsm() -> dict:
    """intro (silent, unconditional) -> collect (silent, blocked) -> done."""
    return {
        "name": "clearing",
        "description": "clear_keys_on_entry through a real turn",
        "initial_state": "intro",
        "states": {
            "intro": {
                "id": "intro",
                "description": "Intro",
                "purpose": "Move on",
                "response_instructions": "",
                "transitions": [
                    {"target_state": "collect", "description": "Go", "priority": 100}
                ],
            },
            "collect": {
                "id": "collect",
                "description": "Collect",
                "purpose": "Wait",
                "response_instructions": "",
                "transitions": [
                    {
                        "target_state": "done",
                        "description": "Never",
                        "priority": 100,
                        "conditions": [
                            {
                                "description": "never",
                                "logic": {"==": [{"var": "go"}, "now"]},
                            }
                        ],
                    }
                ],
            },
            "done": {
                "id": "done",
                "description": "Done",
                "purpose": "End",
                "response_instructions": "Say done",
            },
        },
    }


class TestClearKeysDelta:
    def test_set_keys_become_none_unset_keys_left_out(self):
        context = {"a": 1, "b": None, "d": "", "e": False}
        assert clear_keys_delta(["a", "b", "c", "d", "e"], context) == {
            "a": None,
            "d": None,
            "e": None,
        }

    def test_nothing_to_clear_is_an_empty_delta(self):
        assert clear_keys_delta(["a", "b"], {"other": 1}) == {}

    def test_a_non_collection_of_names_is_refused(self, subtests):
        for keys in ["draft", None, ["draft", 1]]:
            with subtests.test(keys=keys):
                # A bare str was iterated as characters: "draft" cleared "d" and "r"
                # and left "draft" set.
                with pytest.raises(ValueError, match="keys"):
                    clear_keys_delta(keys, {"draft": "x", "d": 1, "r": 2})


class TestClearKeysOnEntry:
    def test_a_non_collection_of_names_is_refused_at_build_time(self, subtests):
        for keys in ["draft", None, ["draft", 1]]:
            with subtests.test(keys=keys):
                with pytest.raises(ValueError, match="keys"):
                    clear_keys_on_entry(keys, state="produce")

    def test_delta_sets_each_held_key_to_none(self):
        handler = clear_keys_on_entry(["draft", "verdict", "draft"], state="p")
        assert handler.execute({"draft": "x", "verdict": True, "keep": 1}) == {
            "draft": None,
            "verdict": None,
        }
        assert handler.execute({"keep": 1}) == {}


class _ErrorHandlerHarness:
    """`API` over a completion that fails on demand; records ERROR handler calls.

    ``fail`` is one of: ``"sync"`` (the non-stream call raises), ``"first"``
    (the stream call raises before any chunk), ``"mid"`` (the stream yields one
    chunk then raises), ``None`` (healthy).
    """

    def __init__(self, fail: str | None, exc: BaseException | None = None):
        self._mode = fail
        self.fail: str | None = None  # armed by ``start`` (greeting must succeed)
        self.exc = exc if exc is not None else RuntimeError("provider down")
        self.error_ctxs: list[dict] = []
        self.handler_raises: BaseException | None = None

    def _completion(self, **kwargs):
        if kwargs.get("stream"):
            if self.fail == "first":
                raise self.exc
            if self.fail == "mid":

                def _gen():
                    yield _stream_chunk("partial")
                    raise self.exc

                return _gen()
            return iter([_stream_chunk("ok")])
        if self.fail == "sync":
            raise self.exc
        return _fake_response(json.dumps({"message": "ok", "reasoning": ""}))

    def _on_error(self, ctx):
        self.error_ctxs.append(dict(ctx))
        if self.handler_raises is not None:
            raise self.handler_raises
        return {}

    def start(self, api):
        """Start the conversation on a healthy LLM, then arm the failure."""
        cid, _ = api.start_conversation()
        self.fail = self._mode
        return cid

    def make_api(self):
        from fsm_llm.handlers import HandlerTiming

        api = API.from_definition(_greeter_fsm(False), model="gpt-4o", api_key="test")
        builder = api.create_handler("err_spy").at(HandlerTiming.ERROR)
        if self.handler_raises is not None:
            builder = builder.critical()
        api.register_handler(builder.do(self._on_error))
        return api

    def patches(self):
        return (
            patch(
                "fsm_llm.llm.providers.litellm.completion", side_effect=self._completion
            ),
            patch(
                "fsm_llm.llm.providers.litellm.get_supported_openai_params",
                return_value=["response_format"],
            ),
        )


class TestErrorHandlersFireForFSMErrorAndStream:
    """ERROR handlers run for LLMResponseError and on the stream path only."""

    def test_converse_llm_outage_fires_error_handler_once_and_reraises_fsmerror(self):
        from fsm_llm.core.definitions import FSMError, LLMResponseError

        h = _ErrorHandlerHarness("sync")
        p1, p2 = h.patches()
        with p1, p2:
            api = h.make_api()
            cid = h.start(api)
            with pytest.raises(FSMError) as ei:
                api.converse("hi", cid)
        assert isinstance(ei.value, LLMResponseError)
        assert len(h.error_ctxs) == 1
        assert "provider down" in h.error_ctxs[0]["_error"]
        assert "_traceback" in h.error_ctxs[0]

    def test_converse_failure_still_rolls_back_the_user_message(self):
        from fsm_llm.core.definitions import FSMError

        h = _ErrorHandlerHarness("sync")
        p1, p2 = h.patches()
        with p1, p2:
            api = h.make_api()
            cid = h.start(api)
            before = len(api.get_conversation_history(cid))
            with pytest.raises(FSMError):
                api.converse("hi", cid)
            assert len(api.get_conversation_history(cid)) == before

    def test_critical_handler_failure_replaces_fsmerror_with_original_as_cause(self):
        from fsm_llm.core.definitions import LLMResponseError
        from fsm_llm.handlers import HandlerExecutionError

        h = _ErrorHandlerHarness("sync")
        h.handler_raises = ValueError("handler exploded")
        p1, p2 = h.patches()
        with p1, p2:
            api = h.make_api()
            cid = h.start(api)
            with pytest.raises(HandlerExecutionError) as ei:
                api.converse("hi", cid)
        assert "handler exploded" in str(ei.value)
        assert isinstance(ei.value.__cause__, LLMResponseError)

    def test_stream_failure_at_first_token_fires_error_handler(self):
        from fsm_llm.core.definitions import FSMError

        h = _ErrorHandlerHarness("first")
        p1, p2 = h.patches()
        with p1, p2:
            api = h.make_api()
            cid = h.start(api)
            with pytest.raises(FSMError):
                list(api.converse_stream("hi", cid))
        assert len(h.error_ctxs) == 1
        assert "provider down" in h.error_ctxs[0]["_error"]

    def test_stream_failure_mid_stream_fires_error_handler(self):
        h = _ErrorHandlerHarness("mid")
        p1, p2 = h.patches()
        got: list[str] = []
        with p1, p2:
            api = h.make_api()
            cid = h.start(api)
            try:
                for tok in api.converse_stream("hi", cid):
                    got.append(tok)
            except Exception:
                pass
        assert got[:1] == ["partial"]
        assert len(h.error_ctxs) == 1

    def test_stream_critical_handler_failure_replaces_error_with_cause(self):
        from fsm_llm.handlers import HandlerExecutionError

        h = _ErrorHandlerHarness("first")
        h.handler_raises = ValueError("handler exploded")
        p1, p2 = h.patches()
        with p1, p2:
            api = h.make_api()
            cid = h.start(api)
            with pytest.raises(HandlerExecutionError) as ei:
                list(api.converse_stream("hi", cid))
        assert ei.value.__cause__ is not None

    def test_generator_close_fires_no_error_handler_and_releases_lock(self):
        h = _ErrorHandlerHarness(None)
        p1, p2 = h.patches()
        with p1, p2:
            api = h.make_api()
            cid = h.start(api)
            gen = api.converse_stream("hi", cid)
            next(gen)
            gen.close()
            # lock released: a following turn is accepted, not "already processed"
            assert api.converse("again", cid)
        assert h.error_ctxs == []

    def test_healthy_turns_fire_no_error_handler(self):
        h = _ErrorHandlerHarness(None)
        p1, p2 = h.patches()
        with p1, p2:
            api = h.make_api()
            cid = h.start(api)
            api.converse("hi", cid)
            list(api.converse_stream("hi again", cid))
        assert h.error_ctxs == []


def _collect_fsm() -> dict:
    """ra05: Pass 1 commits `name` and moves a -> b, Pass 2 can then fail."""
    return {
        "name": "Collect",
        "description": "d",
        "initial_state": "a",
        "persona": "p",
        "states": {
            "a": {
                "id": "a",
                "description": "d",
                "purpose": "collect",
                "response_instructions": "Reply.",
                "field_extractions": [
                    {
                        "field_name": "name",
                        "field_type": "str",
                        "extraction_instructions": "n",
                        "required": True,
                    }
                ],
                "transitions": [
                    {
                        "target_state": "b",
                        "description": "have name",
                        "priority": 1,
                        "conditions": [
                            {
                                "description": "n",
                                "requires_context_keys": ["name"],
                                "logic": {"!=": [{"var": "name"}, None]},
                            }
                        ],
                    }
                ],
            },
            "b": {
                "id": "b",
                "description": "d",
                "purpose": "p",
                "response_instructions": "Reply b.",
                "transitions": [
                    {"target_state": "b", "description": "loop", "priority": 100},
                    {
                        "target_state": "z",
                        "description": "end",
                        "priority": 1,
                        "conditions": [
                            {
                                "description": "never",
                                "requires_context_keys": ["zzz"],
                                "logic": {"==": [{"var": "zzz"}, 1]},
                            }
                        ],
                    },
                ],
            },
            "z": {
                "id": "z",
                "description": "d",
                "purpose": "p",
                "response_instructions": "bye",
                "transitions": [],
            },
        },
    }


class TestErrorHandlerReturnIsNotMerged:
    def test_returned_delta_from_error_handler_is_dropped_sync_and_stream(self):
        """ra05 port: Pass-2 failure after a committed Pass 1."""
        from fsm_llm.core.definitions import FSMError

        fired: list[int] = []
        with _Session(_collect_fsm()) as s:

            def on_error(ctx):
                fired.append(1)
                return {"handler_marker": "set-by-ERROR-handler"}

            s.on(HandlerTiming.ERROR, on_error)
            s.provider.fail_pass2 = True
            with pytest.raises(FSMError):
                s.api.converse("I am Bob", s.cid)
            assert len(fired) == 1
            data = s.api.get_data(s.cid)
            assert "handler_marker" not in data
            # the turn was rolled back: nothing from Pass 1 survived
            assert "name" not in data
            assert s.api.get_current_state(s.cid) == "a"

            fired.clear()
            s.provider.fail_pass2 = False
            s.provider.fail_stream = True
            # advance to b first so the stream turn has a non-terminal state
            s.api.converse("I am Bob", s.cid)
            assert s.api.get_current_state(s.cid) == "b"
            with pytest.raises(FSMError):
                list(s.api.converse_stream("hi again", s.cid))
            assert len(fired) == 1
            assert "handler_marker" not in s.api.get_data(s.cid)

    def test_non_error_handler_delta_is_still_merged(self):
        """Vacuity guard: only ERROR timing stopped merging."""
        with _Session(_reentry_fsm()) as s:
            s.on(HandlerTiming.PRE_PROCESSING, lambda ctx: {"pre_marker": 1})
            s.api.converse("hello", s.cid)
            assert s.api.get_data(s.cid).get("pre_marker") == 1


def _three_field_advance_fsm() -> dict:
    fields = ["alpha", "beta", "gamma"]
    return {
        "name": "ThreeField",
        "description": "advance-turn deepcopy seam",
        "version": "4.1",
        "initial_state": "collect",
        "persona": "x",
        "states": {
            "collect": {
                "id": "collect",
                "description": "collect three fields",
                "purpose": "collect",
                "required_context_keys": fields,
                "field_extractions": [
                    {
                        "field_name": f,
                        "field_type": "str",
                        "extraction_instructions": f"the {f}",
                        "required": True,
                    }
                    for f in fields
                ],
                "response_instructions": "Reply briefly.",
                "transitions": [
                    {
                        "target_state": "done",
                        "description": "all collected",
                        "priority": 10,
                        "conditions": [
                            {
                                "description": "all present",
                                "requires_context_keys": fields,
                                "logic": {"!=": [{"var": "alpha"}, None]},
                            }
                        ],
                    }
                ],
            },
            "done": {
                "id": "done",
                "description": "end",
                "purpose": "end",
                "response_instructions": "Bye.",
                "transitions": [],
            },
        },
    }


class _DeepcopyCounter:
    """Counts TOP-LEVEL ``copy.deepcopy`` calls (the recursive internals of one
    call re-enter the patched module global and are not counted)."""

    def __init__(self):

        self._real = copy.deepcopy
        self.count = 0
        self._depth = 0

    def __call__(self, obj, memo=None, _nil=[]):  # noqa: B006
        if self._depth == 0:
            self.count += 1
        self._depth += 1
        try:
            return self._real(obj, memo) if memo is not None else self._real(obj)
        finally:
            self._depth -= 1


_DUCK_FSM = {
    "name": "S",
    "description": "d",
    "version": "4.1",
    "initial_state": "a",
    "persona": "p",
    "states": {
        "a": {
            "id": "a",
            "description": "d",
            "purpose": "p",
            "response_instructions": "r",
            "transitions": [
                {
                    "target_state": "b",
                    "description": "never",
                    "conditions": [
                        {"description": "never", "logic": {"==": [1, 2]}},
                    ],
                }
            ],
        },
        "b": {
            "id": "b",
            "description": "d",
            "purpose": "p",
            "response_instructions": "r",
            "transitions": [],
        },
    },
}


class _DuckHandlerSystem:
    """A handler system with only ``execute_handlers`` (no ``handlers_at``)."""

    def __init__(self):
        self.calls = 0

    def register_handler(self, handler):
        pass

    def close(self):
        pass

    def execute_handlers(
        self,
        timing,
        current_state,
        target_state,
        context,
        updated_keys=None,
        error_context=None,
    ):
        self.calls += 1
        return {}


def _manager_with(handler_system):
    from fsm_llm.core.definitions import FSMDefinition
    from fsm_llm.engine.fsm.manager import FSMManager

    definition = FSMDefinition(**_DUCK_FSM)
    with (
        patch(
            "fsm_llm.llm.providers.litellm.completion",
            return_value=_fake_response(json.dumps({"message": "ok"})),
        ),
        patch(
            "fsm_llm.llm.providers.litellm.get_supported_openai_params",
            return_value=["response_format"],
        ),
    ):
        llm = LiteLLMInterface(model="gpt-4o", api_key="x")
        manager = FSMManager(
            fsm_loader=lambda fid: definition,
            llm_interface=llm,
            handler_system=handler_system,
        )
        cid, _ = manager.start_conversation("S")
        response = manager.process_message(cid, "hello")
    return response


class _C1SortProbe:
    """A handler whose ``priority`` read can block once, inside a sort.

    ``HandlerSystem.register_handler`` reads ``priority`` from its sort key.
    Armed, the first read signals ``in_sort`` and waits for ``release``, so a
    reader thread observes ``handlers`` from inside the registration's sort.
    """

    name = "c1_probe"
    timings = None

    def __init__(self) -> None:
        self._in_sort: threading.Event | None = None
        self._release: threading.Event | None = None

    def arm(self, in_sort: threading.Event, release: threading.Event) -> None:
        self._in_sort, self._release = in_sort, release

    @property
    def priority(self) -> int:
        in_sort, release = self._in_sort, self._release
        if in_sort is not None and release is not None:
            self._in_sort = self._release = None
            in_sort.set()
            release.wait(2.0)
        return 100

    def should_execute(self, *args: Any, **kwargs: Any) -> bool:
        return False

    def execute(self, context: dict[str, Any]) -> dict[str, Any]:
        return {}


class _C2Handler(BaseHandler):
    """Always runs; ``action(context)`` supplies the returned delta."""

    def __init__(self, name: str, priority: int, action: Any) -> None:
        super().__init__(name=name, priority=priority)
        self._action = action

    def should_execute(self, *args: Any, **kwargs: Any) -> bool:
        return True

    def execute(self, context: dict[str, Any]) -> dict[str, Any]:
        return self._action(context)


class _C2CopyOnce:
    """Deep-copyable exactly once (the second ``deepcopy`` raises)."""

    copies = 0

    def __deepcopy__(self, memo: dict[int, Any]) -> _C2CopyOnce:
        type(self).copies += 1
        if type(self).copies > 1:
            raise TypeError("cannot copy twice")
        return _C2CopyOnce()


def _c3_api(delta_fn: Any, *, state: str = "start") -> tuple[API, str]:
    """An API whose one PRE_PROCESSING handler, in ``state``, returns
    ``delta_fn(context)``. The conversation is advanced to ``state`` first."""
    api = API.from_definition(_c3_fsm(), llm_interface=_mock_llm())
    api.register_handler(
        create_handler("c3_handler")
        .at(HandlerTiming.PRE_PROCESSING)
        .on_state(state)
        .do(delta_fn)
    )
    conv_id, _ = api.start_conversation(initial_context={"note": "keep me"})
    if state != "start":
        api.converse("advance", conv_id)
        assert api.get_current_state(conv_id) == state
    return api, conv_id


class TestStep12C1C3:
    def test_c1_concurrent_register_never_yields_empty_view(self):
        # Straddles the race window: the reader runs while registration is
        # inside its sort. The old in-place ``list.sort`` empties the list for
        # the duration of the sort, so the reader saw zero handlers.
        for _ in range(20):
            system = HandlerSystem()
            probe = _C1SortProbe()
            system.register_handler(probe)
            system.register_handler(_C2Handler("second", 200, lambda ctx: {}))
            in_sort, release = threading.Event(), threading.Event()
            probe.arm(in_sort, release)
            views: list[int] = []

            def _reader(in_sort=in_sort, release=release, system=system, views=views):
                entered = in_sort.wait(2.0)
                views.append(
                    len(system.handlers_at(HandlerTiming.PRE_PROCESSING))
                    if entered
                    else -1
                )
                release.set()

            reader = threading.Thread(target=_reader, daemon=True)
            reader.start()
            system.register_handler(_C2Handler("third", 300, lambda ctx: {}))
            reader.join(5.0)
            assert views == [2]
            assert len(system.handlers) == 3

    def test_c2_timeout_thread_is_daemon(self):
        seen: list[tuple[bool, bool]] = []

        def _record(context: dict[str, Any]) -> dict[str, Any]:
            current = threading.current_thread()
            seen.append((current is not threading.main_thread(), current.daemon))
            return {"ran": True}

        system = HandlerSystem(handler_timeout=5.0)
        system.register_handler(_C2Handler("record", 1, _record))
        result = system.execute_handlers(
            timing=HandlerTiming.PRE_PROCESSING,
            current_state="start",
            target_state=None,
            context={},
        )
        assert result == {"ran": True}
        assert seen == [(True, True)]

    def test_c3_none_delete_of_normal_key_unchanged(self):
        api, conv_id = _c3_api(lambda ctx: {"note": None})
        assert _raw_data(api, conv_id)["note"] == "keep me"
        api.converse("hello", conv_id)
        assert "note" not in _raw_data(api, conv_id)


def _c2_run(system: HandlerSystem, context: dict[str, Any]) -> dict[str, Any]:
    return system.execute_handlers(
        timing=HandlerTiming.PRE_PROCESSING,
        current_state="start",
        target_state=None,
        context=context,
    )


class TestStep12_1:
    """Review-iter-1 W3 (straggler bound) and W4 (in-place write parity)."""


class _C6Handler(BaseHandler):
    """Runs everywhere and returns whatever it was given."""

    def __init__(self, name: str, priority: Any, result: Any = None) -> None:
        super().__init__(name=name, priority=priority)
        self._result = result

    def should_execute(self, *args: Any, **kwargs: Any) -> bool:
        return True

    def execute(self, context: dict[str, Any]) -> Any:
        return self._result


def _c9_fsm_data(name: str = "C9", end_transitions: Any = None) -> dict[str, Any]:
    return {
        "name": name,
        "description": "C9",
        "initial_state": "start",
        "states": {
            "start": {
                "description": "Start",
                "purpose": "Begin",
                "transitions": [{"target_state": "end", "description": "Finish"}],
            },
            "end": {
                "description": "End",
                "purpose": "Stop",
                "transitions": end_transitions,
            },
        },
    }


def _c8_mock_api(converse_effect: Any) -> MagicMock:
    api = MagicMock()
    api.start_conversation.return_value = ("conv-1", "Hello!")
    api.has_conversation_ended.side_effect = [False, True]
    api.converse.side_effect = converse_effect
    api.get_data.return_value = {}
    return api


def _c8_run(api: MagicMock) -> Any:
    import os

    from fsm_llm.runner import main

    with (
        patch.dict(os.environ, {"LLM_MODEL": "test-model"}, clear=True),
        patch("fsm_llm.runner.load_env_file"),
        patch("fsm_llm.runner.API.from_file", return_value=api),
        patch("fsm_llm.runner.setup_file_logging"),
        patch("builtins.input", return_value="hi"),
    ):
        return main("/tmp/c8.json", 5, 1000)


def _c11_sub_fsm() -> FSMDefinition:
    return FSMDefinition(
        name="c11_sub",
        description="C11 sub FSM with a secret-looking default",
        initial_state="ask",
        persona="internal persona text",
        states={
            "ask": State(
                id="ask",
                description="Ask",
                purpose="Ask",
                response_instructions="Respond",
                transitions=[Transition(target_state="done", description="Done")],
            ),
            "done": State(id="done", description="Done", purpose="Done"),
        },
    )


class TestStep14C6C12:
    # -- C6 ---------------------------------------------------------------

    def test_c6_unorderable_priority_rejected_at_registration(self):
        system = HandlerSystem()
        with pytest.raises(TypeError, match="priority"):
            system.register_handler(_C6Handler("stringy", "high"))
        with pytest.raises(ValueError, match="priority"):
            system.register_handler(_C6Handler("nan", float("nan")))
        assert system.handlers == []
        ok = _C6Handler("ok", 5)
        system.register_handler(ok)
        system.register_handler(_C6Handler("ok2", 1.5))
        assert [h.name for h in system.handlers] == ["ok2", "ok"]

    def test_c6_condition_lambda_error_wrapped_once(self):
        from fsm_llm.handlers import HandlerExecutionError

        def _boom(*args: Any) -> bool:
            raise ValueError("cond boom")

        system = HandlerSystem(handler_error_mode="raise")
        system.register_handler(create_handler("cond").when(_boom).do(lambda c: {}))
        with pytest.raises(HandlerExecutionError) as exc_info:
            system.execute_handlers(HandlerTiming.PRE_PROCESSING, "s", None, {})
        err = exc_info.value
        assert not isinstance(err.original_error, HandlerExecutionError)
        assert str(err).count("Error in handler") == 1
        assert "cond boom" in str(err)

    def test_c6_handler_execution_error_pickles(self):
        import pickle

        from fsm_llm.handlers import HandlerExecutionError

        err = HandlerExecutionError("h", ValueError("bad"))
        err.partial_context = {"a": 1}
        back = pickle.loads(pickle.dumps(err))
        assert type(back) is HandlerExecutionError
        assert back.handler_name == "h"
        assert isinstance(back.original_error, ValueError)
        assert back.original_error.args == ("bad",)
        assert back.partial_context == {"a": 1}
        assert str(back) == str(err)

    # -- C7 ---------------------------------------------------------------
    def test_c7_json_log_never_str_of_unknown_objects(self):
        import datetime as dt

        from fsm_llm.logging import _record_to_json

        class _Creds:
            def __str__(self) -> str:
                return "SECRET-TOKEN-VALUE"

        record = {
            "extra": {
                "creds": _Creds(),
                "when": dt.datetime(2026, 9, 22, 1, 2, 3),
            },
            "time": dt.datetime(2026, 9, 22),
            "level": MagicMock(name="INFO"),
            "message": "m",
            "name": "mod",
            "function": "f",
            "line": 1,
            "exception": None,
        }
        record["level"].name = "INFO"
        line = _record_to_json(record)
        assert "SECRET-TOKEN-VALUE" not in line
        entry = json.loads(line)
        assert "_Creds" in entry["creds"]
        assert entry["when"] == "2026-09-22T01:02:03"

    # -- C8 ---------------------------------------------------------------
    def test_c8_turn_error_exit_code_is_1(self):
        api = _c8_mock_api(RuntimeError("turn failed"))
        assert _c8_run(api) == 1
        api.end_conversation.assert_called_once_with("conv-1")

    # -- C9 ---------------------------------------------------------------
    def test_c9_null_transitions_render(self, subtests):
        for style in ["full", "compact", "minimal"]:
            with subtests.test(style=style):
                from fsm_llm.core.visualize import visualize_fsm_ascii

                output = visualize_fsm_ascii(_c9_fsm_data(), style)
                assert "Could not generate diagram" not in output
                assert "end" in output

    # -- C10 --------------------------------------------------------------

    # -- C11 --------------------------------------------------------------

    # -- C12 --------------------------------------------------------------
    def test_c12_lock_timeout_refuses_cleanup(self):
        api = API.from_definition(_c3_fsm(), llm_interface=_mock_llm())
        conv_id, _ = api.start_conversation()
        manager = api.fsm_manager
        busy = MagicMock()
        busy.acquire.return_value = False
        manager._conversation_locks[conv_id] = busy
        with _c_log_capture() as messages:
            with pytest.raises(FSMError, match="still"):
                manager.end_conversation(conv_id)
        assert conv_id in manager.instances
        busy.release.assert_not_called()
        assert any(m.startswith("ERROR|") and conv_id in m for m in messages)


class TestStep4LiveDictProbe:
    """D-039 reverts the P1-3 read-only probe: the uncopied-phase probe gets
    the caller's live dict again, per the pure-predicate contract (D-020)."""


class TestLambdaHandlerNormalisesBareStrings:
    """F-HV-09: a bare ``str`` is one name for all six set arguments."""

    @staticmethod
    def _handler(**sets) -> LambdaHandler:
        args = {
            "states": set(),
            "target_states": set(),
            "required_keys": set(),
            "updated_keys": set(),
        }
        args.update(sets)
        return LambdaHandler(
            name="h",
            condition_lambdas=[],
            execution_lambda=lambda ctx: None,
            timings=None,
            **args,
        )
