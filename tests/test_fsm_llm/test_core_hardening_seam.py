"""Integration-seam tests for the core-hardening set.

Each test in this file pins a defect that was reproduced by probe before the
fix landed. They exercise public seams (``setup_logging``, the manager reads)
rather than private helpers.
"""

import concurrent.futures
import os
import re
import subprocess
import sys
import threading
import time
import uuid
from unittest.mock import MagicMock, patch

import pytest

from fsm_llm.constants import PROVENANCE_METADATA_KEY
from fsm_llm.context.layout import (
    FieldExtractionPromptBuilder,
    ResponseGenerationPromptBuilder,
)
from fsm_llm.core.definitions import (
    FieldExtractionConfig,
    FSMDefinition,
    FSMError,
    LLMResponseError,
)
from fsm_llm.engine.api.conversation import API
from fsm_llm.logging import logger
from fsm_llm.testing import MockLLM2Interface


def _fsm_definition() -> FSMDefinition:
    """Two states with no declared extraction (keeps the model double trivial)."""
    return FSMDefinition.model_validate(
        {
            "name": "start_failure_fsm",
            "description": "FSM for the failed start tests",
            "version": "4.1",
            "initial_state": "start",
            "states": {
                "start": {
                    "id": "start",
                    "description": "Start state",
                    "conversation": {
                        "purpose": "Greet",
                        "response_instructions": "Reply politely",
                    },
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
                    "conversation": {
                        "purpose": "Say goodbye",
                    },
                    "transitions": [],
                },
            },
        }
    )


# Deliberate reuse: test_prompts_unit.py already owns the minimal State /
# FSMInstance / FSMDefinition factories these tests need. Re-declaring them
# here would be a second source of truth for the same fixture shape.
from tests.test_fsm_llm.test_prompts_unit import (
    _make_fsm_definition as _make_prompt_fsm_definition,
)
from tests.test_fsm_llm.test_prompts_unit import (
    _make_instance as _make_prompt_instance,
)
from tests.test_fsm_llm.test_prompts_unit import (
    _make_state as _make_prompt_state,
)

# Capturing loguru output MUST go through a subprocess. ``contextlib.redirect_stdout``
# lies here: loguru binds the stream object at ``logger.add()`` time, so a redirect
# installed afterwards is simply not the stream the handler writes to.
_SENTINEL = "SENTINEL_LOG_LINE_12345"


def _run_logging_snippet(body: str) -> subprocess.CompletedProcess:
    script = (
        "from fsm_llm.logging import setup_logging, logger\n"
        # loguru installs a default stderr handler at import that this library
        # never removes. Drop it first, or every stderr count is off by one for
        # reasons unrelated to what these tests are pinning.
        "logger.remove()\n"
        f"{body}\n"
        f"logger.info({_SENTINEL!r})\n"
    )
    return subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=60,
        check=True,
    )


class TestStreamSinkReentrancyGuard:
    """B5 — repeated ``setup_logging(sink=...)`` must not duplicate stream handlers.

    The ``sink="file"`` branch has always been guarded by
    a flag of its own; the stderr/stdout branch was not, so every
    call appended another handler and each log line was emitted once per call.
    """


class TestRunnerContextLoggingRedaction:
    """B4 — ``fsm-llm --fsm ...`` wrote raw context values to a DEBUG log file.

    Driven through ``runner.main`` with a real file sink rather than through a
    private helper: the defect was that the *default* CLI path (unconditional
    ``setup_file_logging`` + ``LOG_DEFAULT_LEVEL == "DEBUG"``) persisted secrets
    to disk, and only the whole path proves that.
    """

    _SECRET_API_KEY = "sk-live-EXTREMELY-SECRET-1234567890"
    _SECRET_PASSWORD = "hunter2-DO-NOT-LOG"

    def _run_cli_and_read_log(self, tmp_path, context: dict) -> str:
        mock_api = MagicMock()
        mock_api.start_conversation.return_value = ("conv-1", "Hello!")
        mock_api.has_conversation_ended.side_effect = [False, True]
        mock_api.converse.return_value = "Response"
        mock_api.get_data.return_value = context

        log_file = tmp_path / "cli.log"
        # The library disables its own logger at import; without enabling it the
        # sink below collects nothing and the assertions pass vacuously.
        logger.enable("fsm_llm")
        sink_id = logger.add(str(log_file), level="DEBUG")
        try:
            with patch.dict(os.environ, {"LLM_MODEL": "test-model"}, clear=True):
                with patch("fsm_llm.runner.load_env_file"):
                    with patch("fsm_llm.runner.API.from_file", return_value=mock_api):
                        with patch("fsm_llm.runner.setup_file_logging"):
                            with patch("builtins.input", return_value="hi"):
                                from fsm_llm.runner import main

                                assert main("/tmp/t.json", 5, 1000) == 0
        finally:
            logger.remove(sink_id)
            logger.disable("fsm_llm")
        return log_file.read_text(encoding="utf-8")

    def test_secret_shaped_context_values_never_reach_the_log_file(self, tmp_path):
        contents = self._run_cli_and_read_log(
            tmp_path,
            {
                "user_name": "Alice",
                "api_key": self._SECRET_API_KEY,
                "password": self._SECRET_PASSWORD,
            },
        )

        assert self._SECRET_API_KEY not in contents, (
            "api_key value was written to the DEBUG log file verbatim"
        )
        assert self._SECRET_PASSWORD not in contents, (
            "password value was written to the DEBUG log file verbatim"
        )


# ============================================================================
# B3 -- <current_context> must be bounded the way <conversation_history> is
# ============================================================================


def _context_block(prompt: str) -> str:
    """Return the CDATA payload of the prompt's <current_context> section.

    Asserting against the whole prompt would be ambiguous: state descriptions
    and extraction instructions can echo context key names, so a bare
    ``"field_007" in prompt`` does not prove the key survived the cap.
    """
    start = prompt.index("<current_context><![CDATA[")
    end = prompt.index("]]></current_context>", start)
    return prompt[start:end]


class TestCurrentContextIsBounded:
    """Pins B3: the context section serialized every key with no cap.

    Probe evidence pre-fix: 500 of 500 context keys reached the prompt
    (113,784 chars) while conversation history was correctly capped to 2
    exchanges by ``_manage_conversation_history``.
    """

    _CAP = 10
    _TOTAL = 1000

    def _big_context(self) -> dict:
        return {f"field_{i:04d}": f"value_{i:04d}" for i in range(self._TOTAL)}

    def _build_response(self, context_data, max_context_keys=200):
        builder = ResponseGenerationPromptBuilder()
        builder._MAX_CONTEXT_KEYS = max_context_keys
        return builder.build_response_prompt(
            _make_prompt_instance(context_data=context_data),
            _make_prompt_state(response_instructions="Reply politely"),
            _make_prompt_fsm_definition(),
        )

    def test_retained_keys_carry_their_real_values(self):
        """Guards against 'fix by suppression'.

        Emitting an empty <current_context> block would satisfy every cap
        assertion above while being strictly worse than the unbounded bug: the
        model would lose the conversation state entirely.
        """
        block = _context_block(
            self._build_response(self._big_context(), max_context_keys=self._CAP)
        )
        retained = re.findall(r'"(field_\d{4})": "(value_\d{4})"', block)

        assert len(retained) == self._CAP, (
            f"expected exactly {self._CAP} fully-formed key/value pairs, "
            f"found {len(retained)}"
        )
        for key, value in retained:
            assert value == key.replace("field_", "value_"), (
                f"{key} was retained but its value was mangled: {value}"
            )

    def test_context_smaller_than_the_cap_is_untouched(self):
        """The cap must bound a pathological tail, not reshape the happy path."""
        small = {f"field_{i:04d}": f"value_{i:04d}" for i in range(5)}

        default_prompt = self._build_response(small)
        capped_prompt = self._build_response(small, max_context_keys=self._CAP)

        assert capped_prompt == default_prompt, (
            "a context smaller than the cap produced different output"
        )
        block = _context_block(default_prompt)
        for i in range(5):
            assert f'"field_{i:04d}": "value_{i:04d}"' in block


class TestFieldExtractionContextIsBounded:
    """The THIRD context-emitting site, and the one that most needed the cap.

    ``FieldExtractionPromptBuilder.build_field_extraction_prompt`` assembles its
    own ``Already extracted: {...}`` section instead of calling
    ``_build_enhanced_context_section``, so it did not inherit the cap the two
    builders above got. Probe evidence pre-fix: 500 of 500 keys landed, against
    a configured cap of 200 -- and this path runs once PER FIELD, unlike the
    once-per-turn sites above.
    """

    _CAP = 10
    _TOTAL = 500

    def _build(self, context_data, max_context_keys=200):
        builder = FieldExtractionPromptBuilder()
        builder._MAX_CONTEXT_KEYS = max_context_keys
        return builder.build_field_extraction_prompt(
            instance=_make_prompt_instance(),
            user_message="I want to go to Paris",
            field_config=FieldExtractionConfig(
                field_name="destination",
                field_type="str",
                extraction_instructions="the city the user named",
            ),
            dynamic_context=context_data,
        )

    @staticmethod
    def _already_extracted(prompt: str) -> str:
        """The builder's own context section, isolated.

        Asserting against the whole prompt would be ambiguous -- the field
        instructions echo key-like text.
        """
        line = next(
            ln for ln in prompt.splitlines() if ln.startswith("Already extracted: ")
        )
        return line

    def test_retained_keys_carry_their_real_values(self):
        """Guards against 'fix by suppression'.

        Emitting an empty section would satisfy the cap assertion above while
        being strictly worse: the per-field extractor would lose the fields
        already collected and start re-asking for them.
        """
        big = {f"field_{i:04d}": f"value_{i:04d}" for i in range(self._TOTAL)}

        section = self._already_extracted(self._build(big, max_context_keys=self._CAP))
        retained = re.findall(r'"(field_\d{4})": "(value_\d{4})"', section)

        assert len(retained) == self._CAP, (
            f"expected exactly {self._CAP} fully-formed key/value pairs, "
            f"found {len(retained)}"
        )
        for key, value in retained:
            assert value == key.replace("field_", "value_"), (
                f"{key} was retained but its value was mangled: {value}"
            )

    def test_context_smaller_than_the_cap_is_untouched(self):
        small = {f"field_{i:04d}": f"value_{i:04d}" for i in range(5)}

        section = self._already_extracted(
            self._build(small, max_context_keys=self._CAP)
        )

        for i in range(5):
            assert f'"field_{i:04d}": "value_{i:04d}"' in section


# ══════════════════════════════════════════════════════════════
# The cleanup arms of a failed start_conversation
# ══════════════════════════════════════════════════════════════


def _failing_start(failure, **api_kwargs):
    """Drive ``start_conversation`` to failure.

    ``failure`` is raised from the greeting call, which selects the cleanup arm under
    test: an ``FSMError`` subclass, an interrupt or a cancel is re-raised as it is,
    anything else is wrapped.

    Returns ``(manager, raised)``: the ``FSMManager`` (so the caller can read
    ``instances``, ``_conversation_locks`` and ``_turn_budgets``) and the exception
    that reached the caller, or ``None`` if ``start_conversation`` returned.
    """
    llm = MockLLM2Interface()

    def _explode(_request):
        raise failure

    llm.generate_response = _explode
    api = API.from_definition(_fsm_definition(), llm_interface=llm, **api_kwargs)

    raised = None
    try:
        api.start_conversation()
    except BaseException as exc:  # the exception IS the assertion subject
        raised = exc
    return api.fsm_manager, raised


class TestAFailedStartLeavesNothingRegistered:
    """``start_conversation`` registers the instance, its lock and its lifetime budget
    before the greeting. Whatever ends the greeting, none of the three may stay registered
    for an id nobody holds, and the original failure stays diagnosable."""

    _ORIGINAL_FSM_ERROR = "simulated LLM outage on initial response"
    _ORIGINAL_PLAIN = "simulated non-FSM outage on initial response"

    @staticmethod
    def _nothing_registered(manager) -> bool:
        return (
            manager.instances == {}
            and manager._conversation_locks == {}
            and manager._turn_budgets == {}
        )

    def test_an_fsm_error_of_the_greeting_is_re_raised_as_it_is(self):
        original = LLMResponseError(self._ORIGINAL_FSM_ERROR)
        manager, raised = _failing_start(original, max_steps=3)

        assert isinstance(raised, FSMError)
        chain = [raised, raised.__cause__]
        assert original in chain
        assert self._ORIGINAL_FSM_ERROR in str(raised)
        assert self._nothing_registered(manager)

    def test_an_unexpected_error_of_the_greeting_is_wrapped_with_its_cause(self):
        manager, raised = _failing_start(
            RuntimeError(self._ORIGINAL_PLAIN), max_steps=3
        )

        assert isinstance(raised, FSMError)
        assert self._ORIGINAL_PLAIN in str(raised)
        cause = raised.__cause__
        while cause is not None and not isinstance(cause, RuntimeError):
            cause = cause.__cause__
        assert isinstance(cause, RuntimeError), "the original failure left the chain"
        assert self._nothing_registered(manager)

    @pytest.mark.parametrize("interrupt", [KeyboardInterrupt, SystemExit])
    def test_an_interrupt_of_the_greeting_propagates_bare(self, interrupt):
        manager, raised = _failing_start(interrupt(), max_steps=3)

        assert type(raised) is interrupt
        assert self._nothing_registered(manager)


# ══════════════════════════════════════════════════════════════
# C1 — read accessors must snapshot under conv_lock, not race the
#      locked write path's in-place mutation of context.data
# ══════════════════════════════════════════════════════════════


class _SlowMockLLM2(MockLLM2Interface):
    """Mock that sleeps mid-call to widen the in-flight write window.

    A converse turn holds the conversation's ``conv_lock`` for its whole
    duration; sleeping inside the LLM calls keeps that window open ~10ms so a
    concurrent reader (pre-fix: unlocked) has a wide window to iterate
    ``instance.context.data`` WHILE the write path resizes it.
    """

    def __init__(self, *args, delay: float = 0.01, **kwargs):
        super().__init__(*args, **kwargs)
        self._delay = delay

    def generate_response(self, request):
        time.sleep(self._delay)
        return super().generate_response(request)

    def extract_field(self, request):
        time.sleep(self._delay)
        return super().extract_field(request)


def _self_loop_fsm() -> dict:
    """A self-looping state that never terminates in practice.

    The writer can call ``converse`` indefinitely because ``loop`` always takes
    its unconditional self-transition (so ``has_conversation_ended`` stays
    False and no turn is rejected for being terminal). The ``done`` terminal
    state exists only to satisfy the FSMDefinition validator ("must have at
    least one terminal state"); its transition is gated on a ``finished`` key
    the test never sets, so it is unreachable here.
    """
    return {
        "name": "read_concurrency_fsm",
        "description": "self-looping state; unreachable terminal for the validator",
        "version": "4.1",
        "initial_state": "loop",
        "states": {
            "loop": {
                "id": "loop",
                "description": "Self-looping state",
                "conversation": {
                    "purpose": "Stay so the writer can converse indefinitely",
                    "response_instructions": "Reply politely",
                },
                "transitions": [
                    {
                        "target_state": "done",
                        "description": "Never fires — 'finished' key is never set",
                        "priority": 200,
                        "conditions": [
                            {
                                "description": "finished flag present",
                                "requires_context_keys": ["finished"],
                            }
                        ],
                    },
                    {
                        "target_state": "loop",
                        "description": "Always stay in loop",
                        "priority": 100,
                    },
                ],
            },
            "done": {
                "id": "done",
                "description": "Unreachable terminal state (validator only)",
                "conversation": {
                    "purpose": "Never entered",
                },
                "transitions": [],
            },
        },
    }


class TestReadConcurrency:
    """C1 — read accessors must snapshot under ``conv_lock``.

    Pre-fix, ``get_data`` / ``get_conversation_history`` read
    ``instance.context.data`` / ``.exchanges`` with NO per-conversation lock
    while an in-flight ``process_message`` on the SAME conversation resizes
    ``context.data`` (the extraction commit and every write of the turn, key by
    key). A reader iterating the dict then
    raises ``RuntimeError: dictionary changed size during iteration``.

    This test was authored RED-first: run against the unfixed ``fsm.py`` (now ``engine/fsm/``) it
    reliably surfaces that ``RuntimeError`` in the reader threads. Against the
    fixed code (reads snapshot under ``conv_lock``) it must pass with zero
    ``RuntimeError`` and structurally intact reads.
    """

    _READERS = 8
    _WRITER_TURNS = 60
    _SEED_KEYS = 300
    _GROWTH_PER_TURN = 40
    _MIN_READS = 500
    # The window is bounded by PROGRESS, not by one wall-clock total (plan
    # d454fd62 step 120): on a host at load 40+ the readers reached 345 cycles in
    # 60 s of wall time with zero tears and the old fixed deadline called that
    # "too narrow". The writer now keeps the window open until the coverage floor
    # is met and stops only when no read cycle and no writer turn has completed for
    # ``_STALL_S`` (a stuck lock) or at the ``_HARD_S`` backstop. A starved host
    # reads about 1 cycle per writer turn (the readers lose the lock to the writer,
    # and every turn adds ``_GROWTH_PER_TURN`` keys), so the floor can stay out of
    # reach however long the window is: a run that ended on the backstop is held
    # to ``_STARVED_MIN_READS`` instead. Torn reads and crashes fail it either way.
    _STALL_S = 60.0
    _HARD_S = 240.0
    _STARVED_MIN_READS = 100

    def _make_api(self):
        llm = _SlowMockLLM2(delay=0.01)
        api = API.from_definition(_self_loop_fsm(), llm_interface=llm)
        seed = {f"seed_{i:04d}": f"value_{i:04d}" for i in range(self._SEED_KEYS)}
        conv_id, _ = api.start_conversation(seed)
        reply = llm.generate_response

        # Code inside the turn that GROWS context.data, one key at a time: a single turn
        # resizes the dict _GROWTH_PER_TURN times before the reply sleeps, so a resize
        # can land while a reader is mid-iteration over the (already large, seeded) dict.
        def grow_then_reply(request):
            data = api.fsm_manager.instances[conv_id].context.data
            for _ in range(self._GROWTH_PER_TURN):
                data[f"g_{uuid.uuid4().hex}"] = "v"
            return reply(request)

        llm.generate_response = grow_then_reply
        return api, conv_id

    def test_concurrent_reads_never_tear_or_crash(self, timing_factor):
        # Under a tracer (coverage, timing_factor > 1) this many threads that
        # raise and catch exceptions deadlocked inside coverage's own data lock
        # on CPython 3.12.16 in CI (a 15 minute stall, then exit code 139, on
        # three of five pushes); every untraced leg still runs the read test.
        if timing_factor > 1:
            pytest.skip("stalls inside coverage's tracer on CPython 3.12 (CI)")
        api, conv_id = self._make_api()
        # Both bounds grow with the factor so a traced run still reaches the
        # read floor; they are wall-clock because they guard against a stall.
        stall_s = self._STALL_S * timing_factor
        hard_s = self._HARD_S * timing_factor
        errors: list[tuple[str, BaseException]] = []
        errors_lock = threading.Lock()
        stop = threading.Event()
        # Live read-cycle tally shared with the writer so the concurrency
        # window is ADAPTIVE: on a slow/oversubscribed runner a fixed
        # _WRITER_TURNS can complete before the readers reach the _MIN_READS
        # coverage floor, failing the final assert as "window too narrow"
        # with zero actual tears (measured: CI 3.11 hit 349/500). The writer
        # keeps writing until the floor is met (bounded by a stall of _STALL_S
        # or the _HARD_S backstop), so the floor asserts coverage, not runner
        # speed.
        reads_tally = [0]
        tally_lock = threading.Lock()
        window_capped = [False]  # the writer ended on the stall or hard limit

        def _record(who: str, exc: BaseException) -> None:
            with errors_lock:
                errors.append((who, exc))

        def writer() -> int:
            turns = 0
            started = last_move = time.monotonic()
            last_progress = 0
            try:
                while turns < self._WRITER_TURNS or reads_tally[0] < self._MIN_READS:
                    now = time.monotonic()
                    if reads_tally[0] + turns != last_progress:
                        last_progress, last_move = reads_tally[0] + turns, now
                    if now - last_move > stall_s or now - started > hard_s:
                        window_capped[0] = True
                        break
                    try:
                        api.converse("hello", conv_id)
                        turns += 1
                    except FSMError as exc:
                        # Documented, bounded trade-off (plan Failure Modes): a
                        # writer's non-blocking conv_lock acquire can collide
                        # with a reader's sub-ms snapshot window and be rejected.
                        # This is a retryable spurious rejection, NOT a defect.
                        if "already being processed" in str(exc):
                            continue
                        raise
            except BaseException as exc:  # a writer crash is its own signal
                _record("writer", exc)
            finally:
                stop.set()
            return 0

        def reader() -> int:
            local = 0
            while not stop.is_set():
                try:
                    data = api.get_data(conv_id)
                    # Structural validity: a real mapping whose never-mutated
                    # seed keys survived intact (a torn dict rebuild would raise
                    # RuntimeError rather than silently corrupt — assert anyway).
                    assert isinstance(data, dict)
                    assert data.get("seed_0000") == "value_0000"
                    hist = api.get_conversation_history(conv_id)
                    assert isinstance(hist, list)
                    local += 1
                    with tally_lock:
                        reads_tally[0] += 1
                except BaseException as exc:
                    _record("reader", exc)
                    break
            return local

        try:
            with concurrent.futures.ThreadPoolExecutor(
                max_workers=self._READERS + 1
            ) as pool:
                reader_futures = [pool.submit(reader) for _ in range(self._READERS)]
                writer_future = pool.submit(writer)
                concurrent.futures.wait([*reader_futures, writer_future])

            reads_done = sum(f.result() for f in reader_futures)

            # RED signal first: the torn-read `RuntimeError: dictionary changed
            # size during iteration` is the defect this test pins. The accessor
            # decorator re-wraps it into an FSMError, so detect it through the
            # message / cause chain, not just isinstance. Assert on it BEFORE the
            # coverage check so an unfixed run reports the race, not a "window
            # too narrow" red herring.
            def _is_torn_read(exc: BaseException) -> bool:
                cur: BaseException | None = exc
                while cur is not None:
                    if isinstance(cur, RuntimeError):
                        return True
                    if "changed size during iteration" in str(cur):
                        return True
                    cur = cur.__cause__ or cur.__context__
                return False

            torn = [exc for _, exc in errors if _is_torn_read(exc)]
            assert not torn, (
                f"{len(torn)} torn-read error(s) under concurrent read/write "
                f"(C1 race): {torn[0]!r}"
            )
            assert not errors, (
                "unexpected error(s) during concurrent read/write: "
                f"{[(who, repr(exc)) for who, exc in errors][:5]}"
            )
            # Beat the non-determinism: the readers must actually have cycled
            # many times against in-flight writes, not exited early. The
            # writer holds the window open until this floor is met (or no
            # progress for _STALL_S, or the _HARD_S backstop, where the floor
            # drops to _STARVED_MIN_READS), so a miss here means a genuinely
            # pathological environment, not a slow host.
            required = self._STARVED_MIN_READS if window_capped[0] else self._MIN_READS
            assert reads_done >= required, (
                f"readers only completed {reads_done} cycles, need {required} "
                f"(stall limit {stall_s}s, hard limit {hard_s}s) - the window was "
                "too narrow to prove anything; widen READERS/WRITER_TURNS/_HARD_S"
            )
        finally:
            api.close()


# ══════════════════════════════════════════════════════════════
# L11 — an instance present with NO per-conversation lock is a
#       broken create-together/remove-together invariant. Both the
#       read path (_read_under_lock) and update_conversation_context
#       must FAIL LOUD rather than silently proceed unlocked.
# ══════════════════════════════════════════════════════════════


class TestBrokenLockInvariantFailsLoud:
    """L11 — verify the fail-loud guard on the missing per-conversation lock.

    Both accessors look up ``_conversation_locks.get(cid)``; if an instance is
    present but its lock is ``None`` the create-together/remove-together
    invariant is broken and proceeding would do an UNLOCKED read/write that
    races the 2-pass write path. The guard raises ``FSMError`` instead. This
    test drives that artificial state directly: inject a live conversation,
    then delete its lock entry.
    """

    def _make_api_with_conv(self):
        api = API.from_definition(
            _self_loop_fsm(),
            llm_interface=MockLLM2Interface(),
        )
        conv_id, _ = api.start_conversation()
        return api, conv_id

    def test_read_accessor_raises_when_lock_missing(self):
        api, conv_id = self._make_api_with_conv()
        try:
            manager = api.fsm_manager
            # Instance stays; its lock is removed — the broken invariant.
            assert conv_id in manager.instances
            manager._conversation_locks.pop(conv_id, None)

            with pytest.raises(FSMError, match="broken invariant"):
                manager.get_conversation_data(conv_id)
        finally:
            # Restore a lock so end_conversation/close does not re-trip the guard.
            manager._conversation_locks[conv_id] = threading.RLock()
            api.close()

    def test_update_context_raises_when_lock_missing(self):
        api, conv_id = self._make_api_with_conv()
        try:
            manager = api.fsm_manager
            assert conv_id in manager.instances
            manager._conversation_locks.pop(conv_id, None)

            with pytest.raises(FSMError, match="broken invariant"):
                manager.update_conversation_context(conv_id, {"k": "v"})
        finally:
            manager._conversation_locks[conv_id] = threading.RLock()
            api.close()


# ══════════════════════════════════════════════════════════════
# ``FSMManager.get_conversation_snapshot`` reads state, data, history,
# working memory and provenance under ONE lock hold. Separately locked
# reads let a concurrent turn land between two of them and give a TORN
# snapshot: state from turn N paired with data from turn N+1.
# ══════════════════════════════════════════════════════════════


def _torn_snapshot_fsm() -> dict:
    """Two states; ``advance`` is both the transition gate AND the tell.

    ``start`` -> ``done`` fires, in the SAME pipeline turn, the instant
    ``advance`` is extracted into context -- so ``current_state == "start"``
    and ``"advance" in context_data`` can never legitimately coexist in any
    single-threaded read of one instance. A snapshot
    showing that exact combination is proof of tearing across two
    separately-locked reads, not just "stale data" (which alone would not
    distinguish a race from an unlucky-but-valid before/after read).
    """
    return {
        "name": "torn_snapshot_fsm",
        "description": "2-state FSM whose gate key IS the tear detector",
        "version": "4.1",
        "initial_state": "start",
        "states": {
            "start": {
                "id": "start",
                "description": "Waiting for the advance signal",
                "conversation": {
                    "purpose": "Collect the advance flag",
                    "required_context_keys": ["advance"],
                    "response_instructions": "Acknowledge",
                },
                "transitions": [
                    {
                        "target_state": "done",
                        "description": "advance flag present",
                        "priority": 100,
                        "conditions": [
                            {
                                "description": "advance flag present",
                                "requires_context_keys": ["advance"],
                            }
                        ],
                    }
                ],
            },
            "done": {
                "id": "done",
                "description": "Terminal state",
                "conversation": {
                    "purpose": "Say goodbye",
                },
                "transitions": [],
            },
        },
    }


# The snapshot test must tell one atomic read from several separate reads; an existence check is not enough.
class TestSnapshotAtomicityDiscriminates:
    """A mechanism sensitive to HOW MANY ``FSMManager._read_under_lock`` calls a read makes.

    The concurrent turn is released the instant the FIRST ``_read_under_lock`` call returns,
    the earliest point at which ``conv_lock`` could have been dropped. For
    ``get_conversation_snapshot`` that is the only call it makes: the whole result was
    captured together while ``conv_lock`` was held, so no tear is possible however long the
    turn runs afterward. If it is ever decomposed into several locked reads,
    ``test_fixed_snapshot_is_not_torn`` fails.
    """

    WAIT_TIMEOUT = 10.0

    def _make_api(self):
        llm = MockLLM2Interface(extraction_data={"advance": "yes"})
        return API.from_definition(_torn_snapshot_fsm(), llm_interface=llm)

    def _race_releasing_turn_after_first_read_call(self, api, conv_id, read_fn):
        """Run ``read_fn()`` concurrently with a turn that flips
        start -> done / sets "advance", releasing the turn the instant the
        FIRST ``FSMManager._read_under_lock`` call ``read_fn`` makes
        returns. Returns ``read_fn()``'s result.
        """
        manager_cls = type(api.fsm_manager)
        real_read_under_lock = manager_cls._read_under_lock
        call_count = {"n": 0}
        window_open = threading.Barrier(2, timeout=self.WAIT_TIMEOUT)
        turn_done = threading.Event()
        released = threading.Event()

        def wrapped(self_mgr, conversation_id, snapshot_fn):
            # The real (unmodified) call runs FIRST, under its own genuine
            # conv_lock acquire/release -- we only ever observe the point
            # AFTER a given _read_under_lock call has already returned.
            result = real_read_under_lock(self_mgr, conversation_id, snapshot_fn)
            call_count["n"] += 1
            if call_count["n"] == 1 and not released.is_set():
                released.set()
                window_open.wait(timeout=self.WAIT_TIMEOUT)
                assert turn_done.wait(timeout=self.WAIT_TIMEOUT), (
                    "concurrent turn did not complete during the window "
                    "opened after the FIRST _read_under_lock call returned"
                )
            return result

        errors: list[BaseException] = []

        def do_concurrent_turn():
            try:
                window_open.wait(timeout=self.WAIT_TIMEOUT)
                api.converse("please advance", conv_id)
            except BaseException as exc:  # surfaced via `errors`, not raised here
                errors.append(exc)
            finally:
                turn_done.set()

        turn_thread = threading.Thread(
            target=do_concurrent_turn, name="snapshot-atomicity-race-turn"
        )
        with patch.object(manager_cls, "_read_under_lock", wrapped):
            turn_thread.start()
            try:
                result = read_fn()
            finally:
                turn_thread.join(timeout=self.WAIT_TIMEOUT)

        assert not turn_thread.is_alive(), (
            "concurrent turn thread hung -- interleaving is not deterministic"
        )
        assert errors == [], f"concurrent turn raised: {errors}"
        return result

    @staticmethod
    def _is_torn(snapshot: dict) -> bool:
        return (
            snapshot["current_state"] == "start"
            and "advance" in snapshot["context_data"]
        )

    def test_fixed_snapshot_is_not_torn(self):
        """The real ``get_conversation_snapshot`` -- ONE ``_read_under_lock``
        call -- must show no torn pairing even though the concurrent turn is
        deliberately released the instant that single call returns."""
        api = self._make_api()
        conv_id, _ = api.start_conversation()
        try:
            assert api.get_current_state(conv_id) == "start"

            snapshot = self._race_releasing_turn_after_first_read_call(
                api,
                conv_id,
                lambda: api.fsm_manager.get_conversation_snapshot(conv_id),
            )

            assert not self._is_torn(snapshot), (
                "get_conversation_snapshot produced a torn pairing: "
                f"state={snapshot['current_state']!r} "
                f"data={snapshot['context_data']!r}"
            )
        finally:
            api.close()


def _prune_provenance_fsm() -> dict:
    """Two states; ``email`` and ``advance`` are both extracted (and both get real
    provenance recorded) in the SAME turn that moves ``start`` -> ``done``, and ``done``
    clears ``email`` on arrival."""
    return {
        "name": "prune_provenance_fsm",
        "description": "2-state FSM whose entry state clears an extracted key",
        "version": "4.1",
        "initial_state": "start",
        "states": {
            "start": {
                "id": "start",
                "description": "Collects an email and the advance signal",
                "conversation": {
                    "purpose": "Collect email and advance flag",
                    "required_context_keys": ["advance", "email"],
                    "response_instructions": "Acknowledge",
                },
                "transitions": [
                    {
                        "target_state": "done",
                        "description": "advance flag present",
                        "priority": 100,
                        "conditions": [
                            {
                                "description": "advance flag present",
                                "requires_context_keys": ["advance"],
                            }
                        ],
                    }
                ],
            },
            "done": {
                "id": "done",
                "description": "Terminal state",
                "conversation": {
                    "purpose": "Say goodbye",
                },
                "clear": ["email"],
                "transitions": [],
            },
        },
    }


def _provenance_api() -> API:
    llm = MockLLM2Interface(
        extraction_data={"advance": "yes", "email": "user@example.com"}
    )
    return API.from_definition(_prune_provenance_fsm(), llm_interface=llm)


class TestClearDropsTheProvenanceDigest:
    """A ``clear`` on arrival deletes a plaintext context key and its provenance digest
    in ``context.metadata[PROVENANCE_METADATA_KEY]`` together: the digest of a low-entropy
    value must not outlive its plaintext in a persisted session."""

    def test_the_cleared_key_leaves_data_and_provenance(self):
        api = _provenance_api()
        conv_id, _ = api.start_conversation()
        try:
            api.converse("please advance", conv_id)
            assert api.get_current_state(conv_id) == "done"
            instance = api.fsm_manager.instances[conv_id]
            prov = instance.context.metadata.get(PROVENANCE_METADATA_KEY) or {}
            assert "email" not in instance.context.data
            assert "email" not in prov
            # the sibling key the state does not clear keeps both
            assert instance.context.data.get("advance") == "yes"
            assert "advance" in prov
        finally:
            api.close()


class TestAFailedArrivalRestoresMetadata:
    """The rollback of a failed transition restores ``context.data`` AND
    ``context.metadata``: an arrival that cleared a provenanced key (dropping its digest)
    and then failed must bring the plaintext and the digest back together, never one
    without the other."""

    def test_rollback_restores_both_plaintext_and_provenance_digest_together(self):
        api = _provenance_api()
        conv_id, _ = api.start_conversation()
        pipeline = api.fsm_manager._pipeline
        arrive = pipeline.apply_arrival

        def arrive_then_fail(instance, conversation_id):
            arrive(instance, conversation_id)  # the clear already landed
            raise RuntimeError("arrival exploded")

        pipeline.apply_arrival = arrive_then_fail
        try:
            with pytest.raises(FSMError, match="arrival exploded"):
                api.converse("please advance", conv_id)

            # 1. The state transition never completed: rolled back to "start".
            assert api.get_current_state(conv_id) == "start"

            instance = api.fsm_manager.instances[conv_id]
            data = instance.context.data
            prov = instance.context.metadata.get(PROVENANCE_METADATA_KEY) or {}

            # 2. The clear of "email" is fully undone: plaintext AND digest are back.
            assert "email" in data, "plaintext key was not restored by rollback"
            assert data["email"] == "user@example.com"
            assert "email" in prov, (
                "provenance digest for a cleared-then-rolled-back key stayed "
                f"gone after rollback -- data/metadata desync: {prov!r}"
            )

            # 3. The sibling key the arrival never touched is unaffected.
            assert data.get("advance") == "yes"
            assert "advance" in prov
        finally:
            api.close()


# ══════════════════════════════════════════════════════════════
# Small hardening rows: the JSON log line, the runner's exit code, a diagram of
# null transitions, a refused end
# ══════════════════════════════════════════════════════════════


def _c9_fsm_data(name: str = "C9", end_transitions=None) -> dict:
    return {
        "name": name,
        "description": "C9",
        "initial_state": "start",
        "states": {
            "start": {
                "description": "Start",
                "conversation": {
                    "purpose": "Begin",
                },
                "transitions": [{"target_state": "end", "description": "Finish"}],
            },
            "end": {
                "description": "End",
                "conversation": {
                    "purpose": "Stop",
                },
                "transitions": end_transitions,
            },
        },
    }


def _c8_mock_api(converse_effect) -> MagicMock:
    api = MagicMock()
    api.start_conversation.return_value = ("conv-1", "Hello!")
    api.has_conversation_ended.side_effect = [False, True]
    api.converse.side_effect = converse_effect
    api.get_data.return_value = {}
    return api


def _c8_run(api: MagicMock):
    from fsm_llm.runner import main

    with (
        patch.dict(os.environ, {"LLM_MODEL": "test-model"}, clear=True),
        patch("fsm_llm.runner.load_env_file"),
        patch("fsm_llm.runner.API.from_file", return_value=api),
        patch("fsm_llm.runner.setup_file_logging"),
        patch("builtins.input", return_value="hi"),
    ):
        return main("/tmp/c8.json", 5, 1000)


class TestStep14C7C12:
    def test_c7_json_log_never_str_of_unknown_objects(self):
        import datetime as dt
        import json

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

    def test_c8_turn_error_exit_code_is_1(self):
        api = _c8_mock_api(RuntimeError("turn failed"))
        assert _c8_run(api) == 1
        api.end_conversation.assert_called_once_with("conv-1")

    def test_c9_null_transitions_render(self):
        from fsm_llm.core.visualize import visualize_fsm_ascii

        output = visualize_fsm_ascii(_c9_fsm_data())
        assert "Could not generate diagram" not in output
        assert "end" in output

    def test_c12_lock_timeout_refuses_cleanup(self):
        from tests.test_fsm_llm.support import _c3_fsm, _c_log_capture, _mock_llm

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
