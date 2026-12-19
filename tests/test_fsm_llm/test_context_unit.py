"""Unit tests for fsm_llm.context module."""

from __future__ import annotations

import datetime
import decimal
import math
import pathlib
import re
import sys
import time
import types
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from fsm_llm.constants import has_internal_prefix, is_forbidden_context_entry
from fsm_llm.context import ContextCompactor, clean_context_keys
from fsm_llm.context.layout import BasePromptBuilder
from fsm_llm.core.definitions import (
    FSMDefinition,
    State,
    Transition,
    TransitionCondition,
)
from fsm_llm.engine.api.conversation import API
from fsm_llm.security.names import _token_value_is_credential
from fsm_llm.security.shapes import _looks_like_credential_value
from tests.conftest import cpu_timer
from tests.test_fsm_llm.fixtures.context_key_corpus import (
    CARVE_OUT_CREDENTIAL_ENTRIES,
    CARVE_OUT_KNOWN_FAIL_OPEN,
    CARVE_OUT_SAFE_ENTRIES,
    CRYPTO_KEY_SAFE_KEYS,
    CRYPTO_KEY_SAFE_VALUES,
    CRYPTO_KEY_SECRET_KEYS,
    CRYPTO_KEY_SECRET_VALUES,
    KNOWN_OVER_STRIPPED,
    SAFE_KEYS,
    SECRET_KEYS,
    TOKEN_SAFE_KEYS,
    TOKEN_SAFE_VALUES,
    TOKEN_SECRET_KEYS,
    TOKEN_SECRET_SHORT_VALUE_ENTRIES,
    TOKEN_SECRET_VALUES,
)
from tests.test_fsm_llm.fixtures.holdout_key_corpus import (
    HOLDOUT,
    HOLDOUT_KNOWN_FAIL_OPEN,
    arm_of,
)
from tests.test_fsm_llm.support import (
    _d3_run_in_thread,
    _d3_walkers,
    _mock_llm,
    _PromptSpy,
)

#: Largest per-character time spread (slowest size over fastest) a linear
#: pattern may show over a doubling sweep; a quadratic one shows 64x or more.
#: A RATIO bound: it is never multiplied by ``timing_factor``. A tracer or a
#: loaded machine slows every size alike, so the ratio does not move, and a
#: scaled bound only lets a quadratic pattern through (review gate 1, plan
#: d454fd62 step 58.1). Noise is handled
#: by retrying the sweep, never by widening the bound.
_LINEAR_SPREAD = 2.5


#: Doubling stops here: a CPU clock that never advances must fail, not loop for ever.
_MAX_CALLS_PER_SAMPLE = 1 << 24
#: A sample must span this many ticks of the CPU clock to count as a measurement.
_SAMPLE_TICKS = 10
#: ``_cpu_tick`` gives up on a clock that does not move for this long (wall seconds).
_TICK_PROBE_SECONDS = 2.0


def _match_any(patterns, text):
    return any(p.match(text) for p in patterns)


def _cpu_tick(limit_seconds=_TICK_PROBE_SECONDS):
    """The step of ``time.process_time()``, observed: the largest of three jumps.

    Interface contract (``_cpu_seconds_per_call`` only): spins on the clock until it
    has changed three times and returns the biggest difference between two
    consecutive distinct readings, in seconds; raises ``AssertionError`` when the
    clock does not move for *limit_seconds* of wall time. On Linux the step is
    nanoseconds and the spin ends at once; on Windows it is the 15.625 ms timer
    tick (the spin lasts up to three ticks of CPU time).

    Why not ``time.get_clock_info("process_time").resolution``: on Windows it
    reports 1e-7 (the unit of ``GetProcessTimes``), not the tick that the readings
    advance by, so a floor derived from it let a 15.6 ms reading through (CI run
    44028115098: the sweep still divided by zero on both Windows legs).
    """
    deadline = time.monotonic() + limit_seconds
    steps = []
    last = time.process_time()
    while len(steps) < 3:
        now = time.process_time()
        if now != last:
            steps.append(now - last)
            last = now
        assert time.monotonic() < deadline, "the CPU clock never advanced"
    return max(steps)


def _cpu_seconds_per_call(call, calls=1, samples=3):
    """CPU seconds of one ``call()``: the best of *samples* runs of *calls* calls each.

    Interface contract (the two ratio-based linear-time tests below):
        - *call* is a zero-argument callable, *calls* the number of calls a sample
          starts with. The CPU clock is ``time.process_time`` through ``cpu_timer``.
        - A sample counts only when it spans at least ``_SAMPLE_TICKS`` ticks of that
          clock (``_cpu_tick``, observed): a shorter one is redone with twice the
          calls, whichever sample it is. A coarse clock (Windows: 15.6 ms steps) reads
          a short sample as 0 or as a whole tick, and the best of three then picked
          the 0, so the spread of a sweep divided by zero. On a fine clock (Linux,
          nanoseconds) the first sample already spans the floor, so nothing grows and
          the measurement is the old one. The grown count is kept for the rest.
        - Returns the smallest per-call time; every counted sample took at least
          ``_SAMPLE_TICKS`` ticks, so the result is never zero. Raises
          ``AssertionError`` when the clock never advances (see ``_cpu_tick``) or
          the count would pass ``_MAX_CALLS_PER_SAMPLE``.
    """
    floor = _SAMPLE_TICKS * _cpu_tick()
    best = None
    counted = 0
    while counted < samples:
        with cpu_timer() as timer:
            for _ in range(calls):
                call()
        if timer.elapsed < floor:
            assert calls < _MAX_CALLS_PER_SAMPLE, "the CPU clock never advanced"
            calls *= 2
            continue
        per_call = timer.elapsed / calls
        best = per_call if best is None else min(best, per_call)
        counted += 1
    return best


class _FakeCpuClock:
    """A CPU clock that advances only when ``call`` runs, quantised to *tick* seconds
    (Windows: 0.015625), so the tests need neither real time nor a real CPU.

    ``install`` also makes ``time.get_clock_info`` report 1e-7 s for every clock, as
    CPython does for ``process_time`` on Windows (the unit of ``GetProcessTimes``, not
    the step of the readings), and answers ``_cpu_tick`` with *tick* because the fake
    only moves when a call runs.
    """

    def __init__(self, tick, cost=0.001, start=0.0):
        self.tick, self.cost, self.now, self.calls = tick, cost, start, 0

    def process_time(self):
        return math.floor(self.now / self.tick) * self.tick

    def call(self):
        self.now += self.cost
        self.calls += 1

    def install(self, monkeypatch):
        monkeypatch.setattr(time, "process_time", self.process_time)
        monkeypatch.setattr(
            time,
            "get_clock_info",
            lambda name: types.SimpleNamespace(resolution=1e-7),
        )
        monkeypatch.setattr(sys.modules[__name__], "_cpu_tick", lambda: self.tick)
        return self


class TestCpuSecondsPerCall:
    """The sweep helper of the linear-time tests on a coarse CPU clock (Windows ticks
    every 15.6 ms: a short sample read 0 and the spread divided by zero, CI run
    43959038258)."""

    def test_the_premise_a_short_sample_reads_zero_on_a_coarse_clock(self, monkeypatch):
        clock = _FakeCpuClock(tick=0.015625).install(monkeypatch)

        with cpu_timer() as timer:
            for _ in range(5):
                clock.call()

        assert timer.elapsed == 0.0  # the old fixed count divided 0 by 0 here

    def test_a_coarse_clock_grows_the_sample_until_it_spans_ten_ticks(
        self, monkeypatch
    ):
        clock = _FakeCpuClock(tick=0.015625).install(monkeypatch)

        per_call = _cpu_seconds_per_call(clock.call, 1)

        assert per_call == pytest.approx(0.001, rel=0.05)
        # 1, 2, .. 256 calls to span 0.15625 s, then two more samples of 256
        assert clock.calls == sum(2**i for i in range(9)) + 2 * 256

    def test_a_fine_clock_keeps_the_count_and_takes_three_samples(self, monkeypatch):
        clock = _FakeCpuClock(tick=1e-9).install(monkeypatch)

        per_call = _cpu_seconds_per_call(clock.call, 5)

        assert per_call == pytest.approx(0.001, rel=1e-6)
        assert clock.calls == 3 * 5

    def test_a_clock_that_never_advances_fails_instead_of_looping(self, monkeypatch):
        clock = _FakeCpuClock(tick=0.015625, cost=0.0).install(monkeypatch)
        monkeypatch.setattr(sys.modules[__name__], "_MAX_CALLS_PER_SAMPLE", 64)

        with pytest.raises(AssertionError, match="never advanced"):
            _cpu_seconds_per_call(clock.call, 1)

        assert clock.calls == sum(2**i for i in range(7))  # 1 .. 64


class TestCpuTick:
    """``_cpu_tick`` measures the step of the CPU clock instead of reading a report."""

    def test_it_finds_the_step_of_a_quantised_clock(self, monkeypatch):
        """The fake clock moves a thousandth of a second per read and reports
        multiples of 4 ms: it needs no real clock. It read ``time.monotonic()`` once,
        and on Windows before Python 3.13 that ticks every 15.6 ms, so the steps it
        showed were 16 ms, not 4 ms (CI run 44038473796, 3.11)."""
        quantum, reads = 0.004, iter(range(1, 10_000))
        monkeypatch.setattr(
            time,
            "process_time",
            lambda: math.floor(next(reads) * 0.001 / quantum + 1e-9) * quantum,
        )

        assert _cpu_tick() == pytest.approx(quantum, rel=1e-6)

    def test_the_real_clock_has_a_small_positive_step(self):
        assert 0 < _cpu_tick() < 0.1

    def test_a_clock_that_never_moves_fails_instead_of_spinning(self, monkeypatch):
        monkeypatch.setattr(time, "process_time", lambda: 1.0)

        with pytest.raises(AssertionError, match="never advanced"):
            _cpu_tick(limit_seconds=0.05)


def _settled_spread(sweep, attempts=3):
    """The lowest ``(spread, detail)`` of up to *attempts* runs of *sweep*.

    Interface contract (the two ratio-based linear-time tests below):
        - *sweep* is a zero-argument callable returning ``(spread, detail)``.
        - Stops at the first sweep within ``_LINEAR_SPREAD`` and returns the
          lowest spread seen otherwise. A stall from load or a tracer inflates
          one sweep; a quadratic pattern inflates every one, so the retry hides
          noise and never a defect. The bound is fixed (see ``_LINEAR_SPREAD``).
    """
    best = sweep()
    for _ in range(attempts - 1):
        if best[0] <= _LINEAR_SPREAD:
            break
        best = min(best, sweep(), key=lambda result: result[0])
    return best


class TestCleanContextKeys:
    """Tests for clean_context_keys function."""

    def test_removes_none_values(self):
        """Keys with None values should be removed by default."""
        data = {"name": "Alice", "age": None, "city": "NYC"}
        result = clean_context_keys(data, "test-conv")
        assert result == {"name": "Alice", "city": "NYC"}

    def test_preserves_none_values_when_disabled(self):
        """None values should be preserved when remove_none_values=False."""
        data = {"name": "Alice", "age": None}
        result = clean_context_keys(data, "test-conv", remove_none_values=False)
        assert result == {"name": "Alice", "age": None}

    def test_preserves_empty_lists(self):
        """Empty lists are semantically meaningful and should be preserved."""
        data = {"allergies": [], "name": "Alice"}
        result = clean_context_keys(data, "test-conv")
        assert result == {"allergies": [], "name": "Alice"}

    def test_preserves_empty_strings(self):
        """Empty strings are preserved."""
        data = {"notes": "", "name": "Alice"}
        result = clean_context_keys(data, "test-conv")
        assert result == {"notes": "", "name": "Alice"}

    def test_empty_dict(self):
        """Empty dict input returns empty dict."""
        result = clean_context_keys({}, "test-conv")
        assert result == {}

    def test_warns_on_forbidden_patterns(self):
        """Keys matching forbidden security patterns should trigger a warning."""
        data = {"password": "secret123", "name": "Alice"}
        # Should not raise, just warn
        result = clean_context_keys(data, "test-conv")
        # Forbidden keys are warned but NOT removed
        assert "password" in result
        assert "name" in result


class TestContextCompactorCompact:
    """Tests for ContextCompactor.compact() — transient key cleanup."""

    def test_ignores_missing_transient_keys(self):
        compactor = ContextCompactor(transient_keys={"action", "action_result"})
        context = {"name": "bot"}
        result = compactor.compact(context)
        assert result == {}

    def test_empty_transient_keys(self):
        compactor = ContextCompactor()
        context = {"action": "something"}
        result = compactor.compact(context)
        assert result == {}


class TestContextCompactorPrune:
    """Tests for ContextCompactor.prune() — state-entry pruning."""

    def test_ignores_missing_keys(self):
        compactor = ContextCompactor(prune_on_entry={"review": {"a", "b", "c"}})
        context = {"_current_state": "review", "a": 1}
        result = compactor.prune(context)
        assert result == {"a": None}


# ==============================================================
# Conversation search tests
# ==============================================================


class TestConversationSearch:
    """Tests for Conversation.search()."""

    def _make_conversation(self, exchanges=None):
        from fsm_llm.core.definitions import Conversation

        conv = Conversation(max_history_size=100)
        for ex in exchanges or []:
            for role, msg in ex.items():
                if role == "user":
                    conv.add_user_message(msg)
                else:
                    conv.add_system_message(msg)
        return conv

    def test_search_case_insensitive(self):
        conv = self._make_conversation([{"user": "Hello World"}])
        results = conv.search("hello")
        assert len(results) == 1

    def test_search_empty_query(self):
        conv = self._make_conversation([{"user": "Hello"}])
        assert conv.search("") == []

    def test_search_no_matches(self):
        conv = self._make_conversation([{"user": "Hello"}])
        assert conv.search("xyz") == []

    def test_search_respects_limit(self):
        conv = self._make_conversation([{"user": f"Message {i}"} for i in range(10)])
        results = conv.search("Message", limit=3)
        assert len(results) == 3

    def test_search_empty_conversation(self):
        from fsm_llm.core.definitions import Conversation

        conv = Conversation()
        assert conv.search("anything") == []


# ==============================================================
# Conversation summary tests
# ==============================================================


class TestConversationSummary:
    """Tests for Conversation.summary and _maintain_history_size."""

    def test_summary_none_by_default(self):
        from fsm_llm.core.definitions import Conversation

        conv = Conversation()
        assert conv.summary is None


# ==============================================================
# ContextCompactor.summarize tests
# ==============================================================


class TestContextCompactorSummarize:
    """Tests for ContextCompactor.summarize()."""

    def test_summarize_empty_conversation(self):
        from fsm_llm.core.definitions import Conversation

        compactor = ContextCompactor()
        conv = Conversation()
        assert compactor.summarize(conv) is None

    def test_summarize_with_none_conversation(self):
        compactor = ContextCompactor()
        assert compactor.summarize(None) is None

    def test_summarize_llm_failure_falls_back(self):
        from unittest.mock import MagicMock

        from fsm_llm.core.definitions import Conversation

        compactor = ContextCompactor()
        conv = Conversation(max_history_size=100)
        conv.add_user_message("Hello Alice")
        conv.add_system_message("Hi there!")

        mock_llm = MagicMock()
        mock_llm.generate_response.side_effect = Exception("LLM down")

        result = compactor.summarize(conv, llm_interface=mock_llm)
        assert result is not None
        assert "Alice" in result  # Fallback text extraction


# --------------------------------------------------------------
# F-12 — forbidden-pattern regexes (SC-9)
# --------------------------------------------------------------

# The negative set below is ADVERSARIAL by construction: every negative is
# maximally similar to a positive it must NOT be confused with
# (secretary/secretariat vs secrets, access_tokenizer vs access_tokens,
# private_keystone vs private_keys, passwordless_login vs password).
# A negative set of obviously-safe keys ("username", "email") would validate
# whatever the implementation happens to do. See constants.py D-009 anchor.

# Keys that MUST be stripped under strip_forbidden_keys=True.
FORBIDDEN_POSITIVES = [
    # plurals -- all four were KEPT before this fix (the under-match half)
    "secrets",
    "access_tokens",
    "private_keys",
    "oauth_tokens",
    "refresh_tokens",
    "client_secrets_file",
    # canonical singulars -- must not regress
    "password",
    "user_password",
    "password123",
    # `password_<secret-suffix>` -- the ~200-key class that the step-8
    # terminal-anchored pattern silently KEPT. This list had zero of these,
    # which is why it could only ever detect over-match. See D-016.
    "password_hash",
    "password_plaintext",
    "password_salt",
    "db_password_plaintext",
    "admin_password_encrypted",
    "user_password_salt",
    # a suffix in NO denylist -- pins that unrecognized suffixes fail CLOSED
    "password_pepper",
    "password_hash2",
    # kept by the policy allowlist via `reset`, stripped by the token pattern
    "password_reset_token",
    # The six keys measured reaching the LLM PROMPT under D-016's prefix-shaped
    # lookahead. D-016 found one member of this class (`password_reset_token`)
    # and closed it by naming it in the auth-token pattern; these are the rest.
    # See D-026 -- the allowlist now matches the WHOLE remaining suffix.
    "password_reset_code",
    "password_reset_otp",
    "password_reset_hash",
    "password_last_plaintext",
    "password_retrieval",
    "password_policy_key",
    # the excluded-token half of D-016, previously unpinned
    "password_confirmation",
    "password_hint",
    "auth_token",
    "api_key",
    "api_secret",
    "credentials",
    "private_key",
    "oauth_token",
]

# Keys that MUST survive. Each is a near-miss of a positive above.
FORBIDDEN_NEGATIVES = [
    # near-misses for the plural additions: a naive `secrets?.*` /
    # `tokens?.*` / `keys?.*` fix strips these.
    "secretary",
    "secretariat",
    "secretly",
    "secretsauce",
    "tokenizer",
    "access_tokenizer",
    "keystone",
    "private_keystone",
    # collateral damage of the old vacuous `password(?:.*|$)` -- these were
    # STRIPPED before this fix (the over-match half)
    "passwordless_login",
    "forgot_password_supported",
    "password_reset_flow_enabled",
    # further policy/status suffixes covered by the D-016 allowlist
    "passwordless",
    "password_policy",
    "password_strength_meter",
    "password_expiry_days",
    "password_min_length",
    "password_attempts",
    "reset_tokenizer",
    # plain safe keys
    "username",
    "email",
    "preference",
    "monkey_business",
]


class TestForbiddenPatternMatching:
    """F-12 / SC-9: the forbidden-key patterns over- and under-matched."""

    def test_forbidden_positives_are_stripped(self):
        """Every sensitive key, singular and plural, is removed."""
        for key in FORBIDDEN_POSITIVES:
            result = clean_context_keys(
                {key: "x", "name": "Alice"}, "test-conv", strip_forbidden_keys=True
            )
            assert key not in result, f"{key!r} should have been stripped"
            assert result["name"] == "Alice"

    def test_forbidden_negatives_are_kept(self):
        """Near-miss keys are legitimate user data and must survive."""
        for key in FORBIDDEN_NEGATIVES:
            result = clean_context_keys(
                {key: "x"}, "test-conv", strip_forbidden_keys=True
            )
            assert key in result, f"{key!r} should have been kept"

    def test_plural_secret_stripped_but_secretary_kept(self):
        """The exact discrimination the plural addition must achieve."""
        result = clean_context_keys(
            {"secrets": "s", "secretary": "Bob"},
            "test-conv",
            strip_forbidden_keys=True,
        )
        assert result == {"secretary": "Bob"}


# --------------------------------------------------------------
# F-12 (remediation) — the password class as a SPACE, not a list
# --------------------------------------------------------------

# The step-8 pattern was checked against a hand-written list of key names, so a
# whole SHAPE of key (`password_<non-numeric-suffix>`) flipped STRIPPED->KEPT
# without any test noticing -- ~200 keys, including `password_hash` and
# `db_password_plaintext`, which were measured reaching the LLM prompt.
# This corpus enumerates the space as `prefix x stem x suffix` and classifies
# EVERY cell, so the next pattern edit cannot silently move a class again.
# See constants.py / decisions.md D-016.
_PW_PREFIXES = ["", "user_", "db_", "admin_", "forgot_", "old_", "new_", "root_"]

# Suffixes whose values are (or are derived from) the credential itself.
# Every `prefix + "password" + suffix` built from these MUST be stripped.
_PW_SECRET_SUFFIXES = [
    "",
    "s",
    "123",
    "_1",
    "_hash",
    "_hashes",
    "_digest",
    "_salt",
    "_plaintext",
    "_encrypted",
    "_enc",
    "_bcrypt",
    "_md5",
    "_sha256",
    "_blob",
    "_b64",
    "_ciphertext",
    "_value",
    "_secret",
    # deliberately absent from any denylist: these pin the FAIL-CLOSED default
    "_pepper",
    "_raw",
    "_clear",
    "_scrypt",
    "_argon2",
    "_pbkdf2",
    "_hash2",
    "_wibble",
    # --- COMPOUND `_<policy-token>_<secret>` suffixes (D-026) --------------
    # The list above is entirely SINGLE-token, which is why it could not see the
    # infix bypass: D-016's lookahead only inspected the token immediately after
    # `password`, so ANY allowlisted token inserted in front of a secret one
    # defeated the whole control (`password_plaintext` stripped but
    # `password_last_plaintext` was KEPT). These pin the SHAPE of the suffix, not
    # just its vocabulary — a fix that re-anchors only the tokens it was written
    # from will fail here.
    "_reset_hash",
    "_reset_code",
    "_reset_otp",
    "_reset_secret",
    "_last_plaintext",
    "_manager_dump",
    "_policy_key",
    "_retrieval",
    "_expiry_hash",
    "_login_plaintext",
    "_flow_token",
    "_status_raw",
    "_attempt_hash",
    "_setup_secret",
    "_help_plaintext",
    "_strategy_pepper",
    # depth 3: two policy tokens then a secret one
    "_reset_flow_hash",
    "_last_manager_salt",
    # --- tokens D-016 says it DELIBERATELY excluded from the allowlist -----
    # These are the load-bearing half of that decision and were unpinned: the
    # reviewer re-added them to the allowlist and 5 credential keys flipped
    # STRIP -> KEEP with ZERO test failures. `password_confirmation` is the
    # re-typed password itself.
    "_confirmation",
    "_confirm",
    "_hint",
    "_field",
    "_input",
    "_form",
]

# Suffixes naming a policy/status PROPERTY. These MUST be kept (SC-9).
_PW_POLICY_SUFFIXES = [
    "less_login",
    "less",
    "_reset_flow_enabled",
    "_reset_email_sent",
    "_policy",
    "_strength_meter",
    "_expiry_days",
    "_supported",
    "_min_length",
    "_max_length",
    "_attempts",
    "_last_changed",
    "_complexity_rules",
    "_validation_error",
]


def _password_corpus():
    """Yield (key, must_be_stripped) over the whole prefix x suffix space."""
    for prefix in _PW_PREFIXES:
        for suffix in _PW_SECRET_SUFFIXES:
            yield prefix + "password" + suffix, True
        for suffix in _PW_POLICY_SUFFIXES:
            yield prefix + "password" + suffix, False


class TestPasswordKeySpace:
    """F-12 remediation: assert the full differential over the key SPACE."""

    def test_every_secret_shaped_password_key_is_stripped(self):
        """Fail-CLOSED: an unrecognized suffix must strip, not keep."""
        leaked = [
            key
            for key, must_strip in _password_corpus()
            if must_strip
            and key
            in clean_context_keys({key: "v"}, "test-conv", strip_forbidden_keys=True)
        ]
        assert leaked == [], f"{len(leaked)} secret-shaped keys KEPT: {leaked[:12]}"

    def test_secret_password_keys_do_not_reach_the_llm_prompt(self):
        """The criterion is the PROMPT, not the regex.

        `_filter_context_for_security` always drops (unlike `clean_context_keys`,
        whose `strip_forbidden_keys` defaults to False), so it is the surface
        where the step-8 under-match actually leaked.
        """
        from fsm_llm.context.layout import BasePromptBuilder

        builder = BasePromptBuilder()
        context = {
            "password_hash": "$2b$12$REAL",
            "db_password_plaintext": "hunter2",
            "user_password_salt": "NaCl",
            "admin_password_encrypted": "AAAA",
            "password_policy": "12 chars min",
        }
        filtered = builder._filter_context_for_security(context)
        assert list(filtered) == ["password_policy"]


# --------------------------------------------------------------
# F-13 — case-insensitive internal-prefix matching (SC-10)
# --------------------------------------------------------------

# Mixed/upper-case spellings of every INTERNAL_KEY_PREFIXES entry.
MIXED_CASE_INTERNAL_KEYS = ["SYSTEM_foo", "Internal_x", "__Private", "_Hidden"]


class TestInternalPrefixCaseInsensitivity:
    """F-13 / SC-10: verified separately at each call site (site 3 no longer warns, D-026)."""


class TestNestedContextCleaning:
    """F-11 / SC-11: the key filter must apply at EVERY depth, not just the top."""

    def test_nested_forbidden_key_is_stripped(self):
        """SC-11 headline case: a buried password must not reach the prompt."""
        data = {"user": {"password": "hunter2", "name": "bob"}}
        result = clean_context_keys(data, "test-conv", strip_forbidden_keys=True)
        assert result == {"user": {"name": "bob"}}

    def test_nested_forbidden_key_survives_when_not_stripping(self):
        """Warn-only mode must not start deleting nested keys."""
        data = {"user": {"password": "hunter2", "name": "bob"}}
        result = clean_context_keys(data, "test-conv", strip_forbidden_keys=False)
        assert result == data

    def test_deeply_nested_forbidden_key_is_stripped(self):
        """One level was the finding; the filter must hold all the way down."""
        data = {"a": {"b": {"c": {"api_key": "sk-1", "keep": "yes"}}}}
        result = clean_context_keys(data, "test-conv", strip_forbidden_keys=True)
        assert result == {"a": {"b": {"c": {"keep": "yes"}}}}

    def test_nested_internal_prefix_and_none_are_stripped(self):
        """The other two removal reasons must recurse too, case-insensitively."""
        data = {"outer": {"_hidden": 1, "SYSTEM_x": 2, "gone": None, "kept": 3}}
        result = clean_context_keys(data, "test-conv")
        assert result == {"outer": {"kept": 3}}

    def test_dicts_inside_lists_are_filtered(self):
        """In scope by decision: a list is not a bypass for the same leak."""
        data = {"users": [{"password": "x", "name": "bob"}, {"name": "eve"}]}
        result = clean_context_keys(data, "test-conv", strip_forbidden_keys=True)
        assert result == {"users": [{"name": "bob"}, {"name": "eve"}]}

    # -- [SOFT] falsy-survives contract, at depth --

    def test_falsy_values_survive_at_every_depth(self):
        """Empty list/str/0/False are semantically meaningful at ANY level."""
        leaf = {"lst": [], "s": "", "zero": 0, "flag": False, "d": {}}
        data = {"top": dict(leaf), "nest": {"mid": {"deep": dict(leaf)}}}
        data.update(leaf)
        result = clean_context_keys(data, "test-conv", strip_forbidden_keys=True)
        assert result == data

    def test_nested_dict_emptied_by_filtering_is_kept_as_empty_dict(self):
        """A dict that filters down to {} stays {}; the parent key is not dropped."""
        data = {"user": {"password": "x"}}
        result = clean_context_keys(data, "test-conv", strip_forbidden_keys=True)
        assert result == {"user": {}}

    def test_json_scalars_pass_through_and_other_leaves_are_redacted(self):
        """Re-baselined by plan-2026-09-21T203800-8a03483a/D-010 (audit D2):
        JSON-native scalars still pass through unchanged, but a non-JSON leaf
        (whose ``str()`` would print its fields past every key filter) is
        replaced by a type-name placeholder instead of passed through."""
        obj = object()
        data = {"o": obj, "n": 1.5, "b": b"raw", "l": [1, "", 0, False]}
        result = clean_context_keys(data, "test-conv", strip_forbidden_keys=True)
        assert result == {
            "o": "<redacted:object>",
            "n": 1.5,
            "b": "<redacted:bytes>",
            "l": [1, "", 0, False],
        }

    # -- recursion safety --

    def test_self_referential_dict_does_not_recurse_forever(self):
        """A cycle must terminate (active-path guard, depth bound as backstop),
        not raise RecursionError."""
        data: dict = {"name": "bob"}
        data["self"] = data
        result = clean_context_keys(data, "test-conv", strip_forbidden_keys=True)
        assert result["name"] == "bob"

    def test_container_past_the_depth_bound_is_dropped_not_passed_through(self):
        """Fail-CLOSED at the limit: burying a secret must not bypass the filter."""
        from fsm_llm.constants import MAX_CONTEXT_FILTER_DEPTH

        data: dict = {"password": "leaf-secret"}
        for _ in range(MAX_CONTEXT_FILTER_DEPTH + 2):
            data = {"n": data}
        result = clean_context_keys(data, "test-conv", strip_forbidden_keys=True)
        assert "leaf-secret" not in repr(result)

    def test_payload_just_inside_the_depth_bound_is_still_filtered(self):
        """Vacuity guard for the test above: the bound is not so tight that
        everything is dropped."""
        from fsm_llm.constants import MAX_CONTEXT_FILTER_DEPTH

        data: dict = {"password": "leaf-secret", "keep": "yes"}
        for _ in range(MAX_CONTEXT_FILTER_DEPTH - 2):
            data = {"n": data}
        result = clean_context_keys(data, "test-conv", strip_forbidden_keys=True)
        assert "leaf-secret" not in repr(result)
        assert "yes" in repr(result)

    def test_non_string_keys_do_not_crash_the_filter(self):
        """Non-str keys carry no prefix/pattern and must not raise on startswith."""
        data = {"outer": {1: "a", 2.5: "b", "password": "x"}}
        result = clean_context_keys(data, "test-conv", strip_forbidden_keys=True)
        assert result == {"outer": {1: "a", 2.5: "b"}}

    def test_empty_string_key_is_still_removed(self):
        """Vacuity guard for the test above: reordering the guards must not
        stop `""` being dropped."""
        result = clean_context_keys(
            {"": "orphan", "name": "Alice"}, "test-conv", strip_forbidden_keys=True
        )
        assert result == {"name": "Alice"}


class TestIndependentVocabularyKeyCorpus:
    """D-030. Every previous corpus in this plan was ENUMERATED FROM the token
    list it was testing, so it could not contain a key the list omits, and for
    three consecutive rounds the residual defect hid in exactly that blind spot
    (round 1 an under-match, round 2 an over-match of the same class).

    This corpus is hand-authored in
    `tests/test_fsm_llm/fixtures/context_key_corpus.py` from real-world
    application vocabulary and never imports `fsm_llm.constants`. On its first
    run it caught two credential keys -- `signing_key` and `encryption_key` --
    that every generated corpus had missed, because `private[-_.]?key` covered
    exactly one qualifier (D-031).
    """

    @staticmethod
    def _kept(key):
        return key in clean_context_keys(
            {key: "v"}, "test-conv", strip_forbidden_keys=True
        )

    def test_the_known_over_strip_set_is_pinned_exactly(self):
        """Pinned in BOTH directions on purpose. A key leaving the set is an
        improvement that must be recorded rather than absorbed silently; a key
        joining it is a new usability regression of the class that went
        undisclosed for a whole round. Either way the cost stays visible."""
        actual = frozenset(k for k in SAFE_KEYS if not self._kept(k))
        assert actual == KNOWN_OVER_STRIPPED, (
            "the over-strict class drifted.\n"
            f"  newly stripped (regression): {sorted(actual - KNOWN_OVER_STRIPPED)}\n"
            f"  newly kept (fixed, update the pin): "
            f"{sorted(KNOWN_OVER_STRIPPED - actual)}"
        )


def _shipped_vocabulary_union() -> set[str]:
    """THE anti-tautology denominator: the UNION of every word list that ships.

    ONE definition, read back out of `fsm_llm.constants` at call time, shared by
    both anti-tautology tests. Do NOT inline a second copy: two hand-maintained
    denominators drift, and denominator SELECTION is itself the thing under
    audit at this seam (`plans/plan-2026-07-20T040150-876e7164/findings/
    review-iter-1-pass3.md`, "Adjudication of the 44%", defect 1 -- the prior
    plan reported a per-arm SPLIT figure while its own criterion said "absent
    from EVERY shipped alternation", and the looser of the two available
    denominators was the one reported).

    UNION, not SPLIT, and the difference is real. Measured on the shipped
    corpora at this commit:

        half         SPLIT    UNION
        key/SAFE     87.7%    85.8%
        key/CRED     18.1%    16.7%
        token/SAFE   56.2%    56.2%
        token/CRED   48.3%    41.7%

    The token credential half is the one that moves most (-6.6pp) and it is the
    half nothing used to gate at all.

    Returns: a set of lowercased vocabulary words, drawn from all SEVEN shipped
    lists. Never raises; never mutates `constants`.
    """
    from fsm_llm.security import patterns as c
    from fsm_llm.security import shape_data as v

    words: set[str] = set()
    for blob in (
        c._CRYPTO_KEY_QUALIFIERS,
        c._KEY_MATERIAL_HEADS,
        c._SAFE_TOKEN_QUALIFIERS,
        # D-021 added a vocabulary to the token arm; SC-21 says "absent from
        # EVERY shipped alternation", so it belongs here. Omitting it would
        # inflate the figure by counting `csrf`, `jwt` and `session` as words
        # the author never enumerated.
        c._BEARER_TOKEN_QUALIFIERS,
        c._TOKEN_MATERIAL_HEADS,
    ):
        words |= {w for w in blob.split("|") if w}
    # D-003's identifier nouns gate the UUID/ULID carve-out. A frozenset rather
    # than an alternation blob, but still a list of words this codebase's author
    # enumerated. Omitting it inflates the key arm from 0.858 to 0.925.
    words |= set(v._IDENTIFIER_NOUN_VOCABULARY)
    # D-005's HTTP scheme words are the SEVENTH list and the newest. They are
    # value-side rather than name-side, which is the argument for leaving them
    # out -- and they are included anyway, because the stricter reading of the
    # denominator wins on this seam and this one is free. MEASURED: adding them
    # changes no half's figure by a single word (all 22 that matter, `bearer`,
    # `jwt`, `hmac`, `oauth`, `digest`, `basic`, `signature`, were already in
    # the union via the name lists). Recorded so a future reader does not
    # re-derive it: it is a no-op TODAY, not by construction.
    words |= set(v._AUTH_SCHEME_WORDS)
    return words


def _qualifier_words(names) -> set[str]:
    """The vocabulary a corpus of context-key names actually uses, minus the
    trigger words themselves (which every name in both arms carries by
    construction and which therefore cannot discriminate)."""
    import re as _re

    out: set[str] = set()
    for name in names:
        for word in _re.split(r"[^a-zA-Z0-9]+", name.lower()):
            if word and word not in ("key", "keys", "token", "tokens"):
                out.add(word)
    return out


class TestCryptoKeyAndTokenTriggers:
    """D-015 (correcting D-014). The two triggers now have DIFFERENT polarity,
    because their vocabularies have opposite structure:

      `key`   -- an ENUMERATED CRYPTO DENYLIST. Not a class control; it fails
                 OPEN on crypto vocabulary nobody listed. D-014 shipped a
                 fail-closed allowlist here and it destroyed 42% of an
                 independently-sourced safe corpus (31 names) on the live
                 prompt path.
      `token` -- a fail-CLOSED, START-ANCHORED allowlist for the `<qual>_token`
                 suffix shape, plus a value-head denylist for the `token_<head>`
                 prefix shape.

    Four controls, deliberately inseparable:

    (a) TWO-DIRECTION measurement. The secret half alone is satisfied by
        "strip everything", which is a strictly worse outcome than the leak it
        replaces (LESSONS [I:5]); the safe half alone is satisfied by the
        denylist that was already there. Both halves are asserted, and the
        residual over-strip is pinned two-sided so it cannot drift in either
        direction unannounced.
    (b) ANTI-TAUTOLOGY. D-014 passed (a) with 0/100 over-strip while shipping a
        live bypass, because 36/36 and 21/21 of its safe corpus's qualifiers
        were themselves members of its own allowlist. A corpus grown from the
        vocabulary under test cannot see what that vocabulary omits. The guard
        below measures that OVERLAP mechanically, which is the check the
        "no verbatim constant" guard structurally could not perform.
    (c) ANCHORING. D-014's lookaheads inspected only the qualifier immediately
        before the trigger, so `ssh_cache_key`, `csrf_max_token` and
        `signing_public_key` were all KEPT. The prefix-bypass shape is probed
        by name here.
    (d) ANTI-VACUITY and ReDoS. G-14; and these patterns run on the prompt path
        while the per-conversation lock is held, over context keys that are
        arbitrary consumer input.

    All of it operates on the EXACT SHIPPED PATTERNS read back out of
    `fsm_llm.constants`, never on a copy restated here.
    """

    # -- helpers ---------------------------------------------------------
    @staticmethod
    def _kept(key, value="v"):
        """Does this ENTRY survive the filter?

        D-021: the token arm decides on (name, value), not on the name alone,
        so the value is a real parameter now. It defaults to the inert ``"v"``
        -- short, single-character-class, no possible credential -- so a caller
        passing only a name is asking a well-defined question: *does the NAME
        alone strip this?* Every token-arm caller below passes a real value.
        """
        return key in clean_context_keys(
            {key: value}, "test-conv", strip_forbidden_keys=True
        )

    @staticmethod
    def _universe():
        return (
            tuple(CRYPTO_KEY_SECRET_KEYS)
            + tuple(CRYPTO_KEY_SAFE_KEYS)
            + tuple(TOKEN_SECRET_KEYS)
            + tuple(TOKEN_SAFE_KEYS)
            + tuple(SECRET_KEYS)
            + tuple(SAFE_KEYS)
        )

    @staticmethod
    def _vocabularies():
        """The four shipped vocabulary alternations, by name, each paired with
        the direction its removal must move the result set.

        `deny` groups make keys STRIP, so neutralising one must make keys
        newly KEPT. `allow` groups make keys KEEP, so neutralising one must
        make keys newly STRIPPED. Asserting the direction is what stops a
        future edit from inverting a polarity unnoticed -- the exact defect
        D-015 exists to correct.
        """
        from fsm_llm.security import patterns as c

        return {
            "key/crypto-denylist": (c._CRYPTO_KEY_QUALIFIERS, "deny"),
            "key/material-head-denylist": (c._KEY_MATERIAL_HEADS, "deny"),
            # D-021: the token qualifier ALLOWLIST no longer lives in
            # `FORBIDDEN_CONTEXT_PATTERNS` -- it moved to
            # `_TOKEN_VALUE_SCAN_NAME_RE`, where a name outside it is referred
            # to the value layer instead of being stripped. Its polarity is
            # unchanged (it still makes names KEEP), so the surgery still
            # applies; only its address changed. `_shipped_sources` below is
            # what keeps this honest -- neutralising it must still move the
            # result set, or the allowlist has become decoration.
            "token/qualifier-allowlist": (c._SAFE_TOKEN_QUALIFIERS, "allow"),
            "token/bearer-denylist": (c._BEARER_TOKEN_QUALIFIERS, "deny"),
            "token/material-head-denylist": (c._TOKEN_MATERIAL_HEADS, "deny"),
        }

    @staticmethod
    def _shipped_sources():
        """Every regex source the filter's NAME layer decides on, in order.

        D-021 split this across two homes, so a guard that reads only
        `FORBIDDEN_CONTEXT_PATTERNS` silently stops covering the token
        allowlist. The referral regex is appended last and flagged, because
        neutralising it has the OPPOSITE effect of neutralising a shipped
        pattern: it removes a referral, not a strip.
        """
        from fsm_llm.security import FORBIDDEN_CONTEXT_PATTERNS
        from fsm_llm.security.names import _TOKEN_VALUE_SCAN_NAME_RE

        return [*FORBIDDEN_CONTEXT_PATTERNS, _TOKEN_VALUE_SCAN_NAME_RE.pattern]

    @classmethod
    def _locate(cls, fragment):
        """Index of the single shipped regex source containing `fragment`."""
        sources = cls._shipped_sources()
        hits = [i for i, p in enumerate(sources) if fragment in p]
        assert len(hits) == 1, (
            "the anti-vacuity surgery could not find its target exactly once in "
            f"the SHIPPED patterns (found {len(hits)}). The guard is now testing "
            "nothing -- re-derive it from constants.py."
        )
        return hits[0]

    @classmethod
    def _result_set(cls, sources):
        """Names STRIPPED by this set of sources, under the real two-layer rule.

        The last source is the token referral: a name it matches is not
        stripped outright, it is handed to the value layer. The corpus values
        used here are the ones the corpus itself supplies, so this reflects the
        shipped decision rather than a name-only approximation of it.
        """
        import re

        from fsm_llm.security.names import _token_value_is_credential

        *strip_sources, referral_source = sources
        strip = [re.compile(p, re.IGNORECASE) for p in strip_sources]
        referral = re.compile(referral_source, re.IGNORECASE)

        def stripped(name):
            if any(c.match(name) for c in strip):
                return True
            if referral.match(name):
                return _token_value_is_credential(cls._value_for(name))
            return False

        return frozenset(k for k in cls._universe() if stripped(k))

    @staticmethod
    def _value_for(name):
        """The corpus's own value for `name`, or the inert placeholder.

        Step 1 of plan-2026-07-20-b8a6b855 added the two `key`-arm maps. Until
        then this helper knew only the token arm, so every `key`-arm name in
        `_universe()` was surveyed at the inert `"v"` -- which is a
        well-defined question about the NAME and no question at all about the
        control, since `stripe_key` and `order_key` are the same string to the
        name layer and only the value separates them (LESSONS [I:5]).
        """
        if name in TOKEN_SECRET_VALUES:
            return TOKEN_SECRET_VALUES[name]
        if name in TOKEN_SAFE_VALUES:
            return TOKEN_SAFE_VALUES[name]
        if name in CRYPTO_KEY_SECRET_VALUES:
            return CRYPTO_KEY_SECRET_VALUES[name]
        if name in CRYPTO_KEY_SAFE_VALUES:
            return CRYPTO_KEY_SAFE_VALUES[name]
        return "v"

    @classmethod
    def _mutated(cls, index, old, new):
        sources = cls._shipped_sources()
        original = sources[index]
        sources[index] = original.replace(old, new)
        assert sources[index] != original
        return sources

    # -- corpus integrity ------------------------------------------------

    def test_the_corpus_does_not_paste_the_pattern_it_tests(self):
        """Strengthens the import-based independence guard, whose weakness was
        called out explicitly (`findings/crypto-key-class-control.md` Risk 5):
        pasting a literal copy of a `constants.py` qualifier string satisfies
        the import check while defeating its entire purpose. A corpus built
        from the vocabulary under test is structurally blind to what that
        vocabulary omits, which is the failure LESSONS [I:5] records firing
        three consecutive times on this exact seam."""

        from fsm_llm.security import patterns as c
        from tests.test_fsm_llm.fixtures import context_key_corpus

        source = pathlib.Path(context_key_corpus.__file__).read_text(encoding="utf-8")
        pasted = [
            name
            for name in (
                "_CRYPTO_KEY_QUALIFIERS",
                "_KEY_MATERIAL_HEADS",
                "_SAFE_TOKEN_QUALIFIERS",
                "_TOKEN_MATERIAL_HEADS",
                "_PASSWORD_POLICY_SUFFIXES",
            )
            if getattr(c, name) in source
        ]
        assert pasted == [], (
            f"the corpus contains a verbatim copy of {pasted} from constants.py, "
            "so it can only confirm the pattern against its own vocabulary"
        )

    # -- (a) two-direction measurement -----------------------------------

    def test_the_bearer_name_list_still_carries_short_credentials(self):
        """D-021. The value layer is structurally blind to a credential that is
        short or low-entropy, so `_BEARER_TOKEN_QUALIFIERS` -- the NAME layer --
        has to catch those. This test is what stops a future editor deleting
        that list on the reasonable-looking grounds that "the value layer
        handles tokens now": every entry here has a value the value layer
        cannot see, and every one must still strip."""
        leaked = [
            name
            for name, value in TOKEN_SECRET_SHORT_VALUE_ENTRIES
            if self._kept(name, value)
        ]
        assert leaked == [], (
            f"{len(leaked)} short-valued bearer credentials reached the prompt: "
            f"{leaked}. The name layer is no longer carrying them."
        )

    # -- (a2) carve-out shape coverage and its two-sided verdicts ---------
    def test_every_carve_out_probe_is_decided_by_its_VALUE_not_its_name(self):
        """ANTI-VACUITY GUARD FOR THE SHAPE CORPUS ITSELF.

        A shape probe under a name layer 1 already strikes measures NOTHING
        about the shape -- the value is never consulted. A shape probe under a
        name that carries no trigger measures nothing either, for the opposite
        reason. Both mistakes are silent and both produce a green test.

        So attribution is pinned black-box, from both ends: every credential
        probe's NAME must be KEPT when paired with the inert ``"v"`` (proving
        the name alone does not decide), and every safe probe's NAME must be
        STRIPPED when paired with a real credential (proving the name alone
        does not rescue it). Whatever those probes then report is a statement
        about the VALUE, which is the only thing this layer reads.
        """
        strong = "9dR2pQ7xL4mZ8vN3bK6tY1wJ5hG0sF2aD8cE4rT7uI"
        name_decides = [
            entry_id
            for entry_id, name, _ in CARVE_OUT_CREDENTIAL_ENTRIES
            if not self._kept(name, "v")
        ]
        assert name_decides == [], (
            f"{len(name_decides)} credential shape probes sit under a name the "
            f"NAME layer already strips, so they measure nothing about the "
            f"value shape they claim to cover: {name_decides}"
        )
        name_rescues = [
            entry_id
            for entry_id, name, _ in CARVE_OUT_SAFE_ENTRIES
            if self._kept(name, strong)
        ]
        assert name_rescues == [], (
            f"{len(name_rescues)} safe shape probes sit under a name that is "
            f"kept even holding a real credential, so the filter never reads "
            f"their value: {name_rescues}"
        )

    def test_the_carve_out_fail_open_set_is_pinned_exactly(self):
        """Two-sided pin on the shape probes whose CREDENTIAL side reaches the
        prompt today. Same mechanism as `TOKEN_KNOWN_OVER_STRIPPED`: this set
        is DISCLOSURE, not absolution.

        Measured at aa284b7 as 11 of 15 -- the first time this seam was ever
        probed with values of its own carve-out shapes. An id LEAVING this set
        is a fix (steps 4 and 5 own most of them) and must be recorded; an id
        JOINING it is a new leak that would otherwise go undisclosed for a
        whole round, which is exactly how this seam got to a fifth attempt.
        """
        actual = frozenset(
            entry_id
            for entry_id, name, value in CARVE_OUT_CREDENTIAL_ENTRIES
            if self._kept(name, value)
        )
        assert actual == CARVE_OUT_KNOWN_FAIL_OPEN, (
            "the carve-out fail-open class drifted.\n"
            f"  newly leaking (regression): "
            f"{sorted(actual - CARVE_OUT_KNOWN_FAIL_OPEN)}\n"
            f"  newly caught (fixed, update the pin): "
            f"{sorted(CARVE_OUT_KNOWN_FAIL_OPEN - actual)}"
        )

    # -- (b) anti-tautology ----------------------------------------------
    def test_the_safe_corpus_is_not_a_restatement_of_the_shipped_vocabulary(self):
        """THE GUARD THAT WOULD HAVE CAUGHT D-014.

        D-014's safe corpus reported 0/100 over-strip while the shipped pattern
        carried a live bypass, because every `*_key`/`*_token` qualifier in that
        corpus (36/36 and 21/21) was itself a member of the allowlist being
        tested. A corpus grown from the vocabulary under test is structurally
        blind to what that vocabulary omits, so its green is a restatement of
        the pattern rather than a measurement of it.

        `test_the_corpus_does_not_paste_the_pattern_it_tests` cannot see this:
        no constant is pasted verbatim, the words are merely the same words.
        This test measures the OVERLAP instead, and requires that a substantial
        majority of the safe corpus's vocabulary be words the pattern author
        never enumerated -- i.e. that the corpus can actually disagree with the
        implementation.

        DENOMINATOR: the UNION of all seven shipped lists, not a per-arm SPLIT.
        See `_shipped_vocabulary_union` for why, and for the measured gap
        between the two readings.
        """
        shipped_words = _shipped_vocabulary_union()
        qualifiers = _qualifier_words

        # D-021 raises the token floor from 0.25 to SC-21's stated 0.50. The
        # 0.25 was a concession to a corpus that could not do better: before
        # D-021 every non-allowlisted `*_token` name stripped, so any name that
        # would have raised this number was, by construction, an over-strip.
        # Referring those names to the value layer is what makes the real floor
        # reachable, and holding the guard at 0.25 afterwards would leave the
        # exact blind spot D-019 finding (2) was found in.
        measured = {}
        for label, corpus, floor in (
            ("key", CRYPTO_KEY_SAFE_KEYS, 0.50),
            ("token", TOKEN_SAFE_KEYS, 0.50),
        ):
            words = qualifiers(corpus)
            outside = {w for w in words if w not in shipped_words}
            fraction = len(outside) / len(words)
            measured[label] = (len(outside), len(words), round(fraction, 3))
            assert fraction >= floor, (
                f"{label}: only {len(outside)}/{len(words)} "
                f"({fraction:.0%}) of the safe corpus's qualifier words are "
                "absent from the shipped vocabulary. The corpus is drifting "
                "back into a restatement of the pattern it is supposed to "
                "audit -- re-source it from real tooling (cloud SDKs, DB docs, "
                "framework config) before touching the pattern. See D-015."
            )

        # And a corpus that cannot disagree is useless even if it is
        # independent, so pin that it still measures a real keep-rate.
        for label, corpus, values in (
            ("key", CRYPTO_KEY_SAFE_KEYS, {}),
            ("token", TOKEN_SAFE_KEYS, TOKEN_SAFE_VALUES),
        ):
            kept = sum(1 for k in corpus if self._kept(k, values.get(k, "v")))
            assert kept / len(corpus) >= 0.85, (
                f"{label}: independent corpus keep-rate is {kept}/{len(corpus)}. "
                "The Pre-Mortem stop trigger for this step is >15% over-strip; "
                "STOP and report rather than tuning the vocabulary against the "
                "corpus, which recreates the tautology in reverse."
            )

    # -- (c) anchoring ----------------------------------------------------

    # -- (d) anti-vacuity -------------------------------------------------

    # -- (c) ReDoS --------------------------------------------------------


class TestValueShapeLayer:
    """D-019 / D-021 -- layer 2, the (name, value) half of the filter.

    D-017 recorded that `stripe_key` and `order_key` are inseparable as NAMES,
    and D-019 measured that they are trivially separable as PAIRS: a
    credential's value is high-entropy BY DEFINITION, because a low-entropy
    secret is already a broken secret. No name vocabulary can have that
    property. This class pins the consequences on both arms.
    """

    @staticmethod
    def _kept(key, value):
        return key in clean_context_keys(
            {key: value}, "test-conv", strip_forbidden_keys=True
        )

    @staticmethod
    def _exhibits(prefix):
        """The corpus rows a disclosure test exhibits, selected by id prefix.

        Contract -- `prefix` is an entry-id prefix such as `"g2/"`; returns a
        non-empty list of `(entry_id, name, value)` triples drawn from
        `CARVE_OUT_CREDENTIAL_ENTRIES`. Raises `AssertionError` if the prefix
        selects nothing.

        THE EMPTY-SELECTION ASSERT IS THE WHOLE POINT, not defensive padding.
        This helper exists so a gap can never again be demonstrated by a test
        while being absent from the fail-open denominator (adversarial-review
        concern 2). If the rows were deleted from the corpus to make a rate
        look better, the disclosure test that depends on them must go RED --
        silently iterating an empty tuple would restore the exact accounting
        hole this coupling closes.
        """
        rows = [
            (entry_id, name, value)
            for entry_id, name, value in CARVE_OUT_CREDENTIAL_ENTRIES
            if entry_id.startswith(prefix)
        ]
        assert rows, (
            f"no corpus entry id starts with {prefix!r}. The gap this test "
            "discloses has lost its corpus instances, so it is exhibited by a "
            "test and counted by nothing -- restore the rows rather than "
            "inlining the literals here"
        )
        return rows

    # -- D-019: is the class claim true? ----------------------------------
    def test_the_generic_arm_carries_the_control(self):
        """THE LOAD-BEARING SECURITY CLAIM OF THIS ENTIRE LAYER, PINNED.

        `constants.py`'s D-019 block argues that layer 2 is a CLASS control and
        not an enumerated vendor list, on the grounds that the GENERIC arm
        (charset + character-class mix + length + Shannon entropy) does the work
        while the PREFIX arm (`_CREDENTIAL_VALUE_PREFIXES`: `sk_live_`, `ghp_`,
        `AKIA`, `AIza`, `xoxb-`, ...) is a disclosed denylist that "is NOT the
        arm the class claim rests on".

        That claim shipped UNPINNED for four attempts. A prior round cited a
        test of THIS NAME as pinning it; the test did not exist, and the citation
        was retracted at CLOSE of `plan-2026-07-20T040150-876e7164` (see the
        D-019 block). This is that test, written for real, now that step 1 has
        given the corpus credential VALUES to measure against.

        METHOD. Neutralise `_CREDENTIAL_VALUE_PREFIXES` to the empty tuple --
        `str.startswith(())` is always `False`, so the enumerated arm is
        switched off without touching any other rule -- and re-run every
        credential value in the shipped corpus. The question is what fraction of
        the detections the generic arm still makes on its own.

        MEASURED AT PLAN STEP 8: **99.4% (153/154)**. Every credential the
        filter detects bar one, it detects on shape alone. That is stronger than
        the 73%/27% the retracted citation claimed from a scratchpad.

        TWO CORRECTIONS TO WHAT THIS DOCSTRING SAID AT STEP 7, both found by
        step 8's audit and both recorded rather than quietly overwritten:

        1. Step 7 wrote "100% (148/148)". The share was right; the COUNT was
           wrong -- re-measured on step 7's own commit (`aee9753`) the corpus
           yields 153 head detections, not 148. A hand-transcribed denominator
           in a security anchor is exactly the class of claim
           `LESSONS [I:5]` says to grep before trusting.
        2. Step 7 wrote that 100% was "partly an artifact of WHICH vendor
           credentials this corpus holds", that the prefix arm is load-bearing
           only for a published vendor credential SHORTER than the 24-character
           floor, and that the corpus contained no such instance. All three were
           true. Step 8 CLOSED that gap rather than leaving it disclosed: the
           corpus now carries `vendor_prefix_short/credential`
           (`kiosk_key`, `AKIA...`, 20 chars). It is the single entry in
           `prefix_only` below, and it is why the share is no longer a clean
           100%. The number got worse because the instrument got better.

        So: do NOT read this test as licence to delete
        `_CREDENTIAL_VALUE_PREFIXES`. It buys the short tail, the corpus now
        contains that tail, and the second half of this test pins it besides.

        The floor is 0.50 -- a genuine majority claim, deliberately NOT a
        restatement of the measured 1.00. If it ever drops below half, the class
        argument in the D-019 block has become false and the block must be
        rewritten before the filter is.

        Patches `fsm_llm.security.shapes`, the module whose globals the function
        reads (it binds `_CREDENTIAL_VALUE_PREFIXES` from `shape_data`, so
        assigning on `shape_data` or on the `constants` re-export would not reach
        it).
        """
        from fsm_llm.security import shapes as c

        credentials: list[tuple[str, object]] = []
        credentials += list(CRYPTO_KEY_SECRET_VALUES.items())
        credentials += list(TOKEN_SECRET_VALUES.items())
        credentials += list(TOKEN_SECRET_SHORT_VALUE_ENTRIES)
        credentials += [(n, v) for _, n, v in CARVE_OUT_CREDENTIAL_ENTRIES]

        head_detections = 0
        generic_detections = 0
        prefix_only: list[str] = []

        saved = c._CREDENTIAL_VALUE_PREFIXES
        try:
            for name, value in credentials:
                if type(value) is not str:
                    continue
                c._CREDENTIAL_VALUE_PREFIXES = saved
                at_head = c._looks_like_credential_value(value, name)
                c._CREDENTIAL_VALUE_PREFIXES = ()
                generic = c._looks_like_credential_value(value, name)
                if at_head:
                    head_detections += 1
                    if generic:
                        generic_detections += 1
                    else:
                        prefix_only.append(name)
        finally:
            c._CREDENTIAL_VALUE_PREFIXES = saved

        assert head_detections > 100, (
            "vacuity guard: the corpus must actually produce detections to "
            f"apportion, got {head_detections}"
        )
        share = generic_detections / head_detections
        assert share > 0.50, (
            f"THE CLASS CLAIM IS NOW FALSE. The generic shape arm carries only "
            f"{generic_detections}/{head_detections} ({share:.1%}) of layer 2's "
            "credential detections; the enumerated vendor-prefix denylist "
            f"carries the rest ({sorted(prefix_only)}).\n"
            "The D-019 block in constants.py argues this layer is a CLASS "
            "control because the generic arm does the work. Below 50% that "
            "argument is a vendor list wearing a class control's justification. "
            "Fix the WRITE-UP first -- retract or restate the class claim -- "
            "before touching the filter to make the number come back."
        )

        # The other side: the prefix arm is not dead weight. A published vendor
        # credential under the 24-char length floor is detected by it ALONE.
        # The corpus now carries one such instance itself
        # (`vendor_prefix_short/credential`); these two remain probed inline
        # because they are the PUBLISHED literals, and what a fixture may paste
        # is governed by `test_the_corpus_does_not_paste_the_pattern_it_tests`.
        for name, short_vendor_value in (
            ("aws_key", "AKIAIOSFODNN7EXAMPLE"),
            ("slack_token", "xoxb-1234"),
        ):
            assert c._looks_like_credential_value(short_vendor_value, name), (
                f"{name}: a published vendor credential stopped being detected"
            )
            c._CREDENTIAL_VALUE_PREFIXES = ()
            try:
                assert not c._looks_like_credential_value(short_vendor_value, name), (
                    f"{name}: this probe no longer demonstrates that the prefix "
                    "arm is load-bearing -- the generic arm now catches it too, "
                    "so pick a shorter/lower-entropy vendor format or retire "
                    "the second half of this test."
                )
            finally:
                c._CREDENTIAL_VALUE_PREFIXES = saved

    # -- D-021: the token arm's polarity ---------------------------------

    # -- D-003: the fail-closed UUID/ULID identifier-noun carve-out -------

    def test_the_identifier_noun_carve_out_is_fail_closed_for_unknown_names(self):
        """THE POLARITY, pinned on its own because it IS the design (plan S-2).

        A name that is neither a listed identifier noun nor an enumerated
        credential name gets NO carve-out and strips. That is what makes an
        omission in the vocabulary cost over-strip -- the axis with headroom --
        instead of fail-open. A future editor who flips this to fail-open (keep
        unless denylisted) reintroduces the `LESSONS [I:5]` failure shape that
        this seam has now hit five times.

        Matching is token-wise, not substring: `obatchment_key` must not ride
        `batch` into the carve-out."""
        uuid_value = "7c3f1a92-4be8-4d17-9f60-2ab5c8e10d34"
        for unknown in ("harvest_key", "widget_key", "obatchment_key"):
            assert not self._kept(unknown, uuid_value), (
                f"{unknown} matches no identifier noun and no credential "
                "vocabulary, so the fail-CLOSED default must strip it"
            )
        # And the listed-noun side of the same probe, so this is not vacuous.
        # `batch_key` is used rather than `session_key` because layer 1 strikes
        # `session_key` on the NAME and it never reaches this rule at all.
        assert self._kept("batch_key", uuid_value)

    # -- D-021: colon composites -----------------------------------------

    def test_a_labelled_hex_digest_is_still_kept(self):
        """The other side of the same rule, and an SC-5 named invariant.
        `cache_key` is pinned individually because the first cut of the colon
        rule keyed off the published digest LENGTHS and stripped it -- content
        addressing routinely truncates the digest, so length is not the
        signal and hex-ness is."""
        for value in (
            "sha256:9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822c",  # truncated
            "sha256:9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08",
            "md5:9e107d9d372bb6826bd81d3542a419d6",
            "blake3:af1349b9f5f9a1a6a0404dea36dcc949",
        ):
            assert self._kept("cache_key", value), (
                f"cache_key: {value[:12]}... stripped"
            )
        assert self._kept("rate_limit_key", "ip:203.0.113.7")

    # -- D-005: the ONE charset/shape rule, and its ONE gaps list ---------

    def test_the_length_floor_is_a_measured_refusal_not_an_omission(self):
        """ACCEPTED GAP G1, pinned TWO-SIDED, and the reason it is a gap.

        Credentials under `_MIN_CREDENTIAL_VALUE_LENGTH` are invisible to the
        generic arm; the NAME layer is their only control. D-005 swept the floor
        against both corpora and refused every lower value: the shortest pinned
        credential is 13 characters and any floor reaching it puts holdout
        over-strip at 18-22%, past the 15% bound. The safe side below is what
        that would have destroyed."""
        from fsm_llm.security.shape_data import _MIN_CREDENTIAL_VALUE_LENGTH

        assert _MIN_CREDENTIAL_VALUE_LENGTH == 24, (
            "the length floor moved. Re-run the two-axis floor sweep before "
            "accepting this: floor 22 costs 3 over-strips to catch 1 credential "
            "and floor 13 breaks the 15% bound on the holdout key arm"
        )
        assert self._kept("terminal_key", "aK9dQ2mZ7pL4x"), "G1 closed"
        for name, value in (
            ("field_key", "customer_email_v2"),
            ("natural_key", "SKU-8841-BLK-XL"),
            ("order_key", "ORD-10482"),
        ):
            assert self._kept(name, value), (
                f"{name} is what lowering the floor destroys -- it is the "
                "measured cost D-005 declined to pay"
            )

    # -- D-019 bypasses caught in adversarial review pass 2 ---------------

    # -- security --------------------------------------------------------

    def test_no_secret_value_appears_in_what_the_filter_emits(self):
        """The behavioural half of the prohibition above: drive real secrets
        through the live path and assert they appear in nothing it emits.

        The sink is asserted NON-EMPTY first. A test that captures no output
        passes this trivially, and "the secret was absent because nothing was
        logged" is exactly the false green this control cannot afford.
        """
        import io

        from fsm_llm.logging import logger

        secret = "9dR2pQ7xL4mZ8vN3bK6tY1wJ5hG0sF2aD8cE4rT7uI"
        sink = io.StringIO()
        logger.enable("fsm_llm")
        handler_id = logger.add(sink, format="{message}", level="DEBUG")
        try:
            clean_context_keys(
                {"harvest_token": secret, "stripe_key": secret, "keep_me": "ok"},
                "test-conv",
                strip_forbidden_keys=True,
            )
        finally:
            logger.remove(handler_id)

        emitted = sink.getvalue()
        assert "harvest_token" in emitted and "stripe_key" in emitted, (
            "the filter logged nothing about the keys it stripped, so this "
            f"test cannot see whether it also logged their values: {emitted!r}"
        )
        assert secret not in emitted, "the inspected value was written to a log record"


class TestHostileStrSubclasses:
    """D-006 -- the `str`-SUBCLASS rule, swept across the whole filter.

    `plans/LESSONS.md [I:4]` records that this codebase learned this rule at one
    call site (`memory.py` D-016) and then failed to generalise it, so the SAME
    hostile shape shipped live at three more sites in a security filter. These
    probes are deliberately one-per-DUNDER-or-METHOD rather than one-per-known-
    bug, so a future site that reintroduces any of them is caught here.

    Every assertion is on the VERDICT, not on the absence of an exception.
    `LESSONS [I:5]`: "no exception" is satisfied by silently KEEPING the value,
    which is strictly worse than the raise it replaced.
    """

    # A credential-shaped payload: 32 chars, mixed class, high entropy.
    SECRET = "9dR2pQ7mZ1xW4vB8nK6tL0sF2aD8cE4r"
    # Ordinary application data, kept at HEAD.
    SAFE = "checkout.button.submit"
    UUID = "3f2504e0-4f89-11d3-9a0c-0305e82c3301"

    @staticmethod
    def _hostile_types():
        """One `str` subclass per hookable operation reachable from the filter.

        `__getitem__` and `.lower` are the two sites `plan.md` step 6 named;
        `__len__`/`__bool__` are the latent third site (the `if name`
        short-circuit step 4 added, reachable only under a UUID-shaped value);
        the rest are the sweep the brief asked for -- every operator the layer-2
        chain applies to a caller-supplied value.
        """

        class EvilSlice(str):
            def __getitem__(self, item):
                raise RuntimeError("boom-getitem")

        class EvilLower(str):
            def lower(self):
                raise RuntimeError("boom-lower")

        class EvilLen(str):
            def __len__(self):
                raise RuntimeError("boom-len")

        class EvilBool(str):
            def __bool__(self):
                raise RuntimeError("boom-bool")

        class EvilStrip(str):
            def strip(self, *args):
                raise RuntimeError("boom-strip")

            def lstrip(self, *args):
                raise RuntimeError("boom-lstrip")

        class EvilStartswith(str):
            def startswith(self, *args):
                raise RuntimeError("boom-startswith")

        class EvilContains(str):
            def __contains__(self, item):
                raise RuntimeError("boom-contains")

        class EvilSplit(str):
            def split(self, *args, **kwargs):
                raise RuntimeError("boom-split")

            def rsplit(self, *args, **kwargs):
                raise RuntimeError("boom-rsplit")

        class EvilIter(str):
            def __iter__(self):
                raise RuntimeError("boom-iter")

        class EvilEq(str):
            def __eq__(self, other):
                raise RuntimeError("boom-eq")

            def __hash__(self):
                return 0

        return [
            EvilSlice,
            EvilLower,
            EvilLen,
            EvilBool,
            EvilStrip,
            EvilStartswith,
            EvilContains,
            EvilSplit,
            EvilIter,
            EvilEq,
        ]

    def test_a_hostile_str_subclass_value_fails_closed(self):
        """Every hookable operation, on both arms, STRIPS -- never raises.

        Asserting `is True` and not merely "did not raise": a guard that
        swallowed the exception and returned False would satisfy the weaker
        claim while handing the credential to the prompt.
        """
        for hostile in self._hostile_types():
            for name in ("order_key", "harvest_token", "sk"):
                verdict = is_forbidden_context_entry(name, hostile(self.SECRET))
                assert verdict is True, (
                    f"{hostile.__name__} under {name!r} was not stripped "
                    f"({verdict!r}); a value whose shape cannot be trusted is "
                    "credential material (D-006, S-2)"
                )

    def test_a_benign_str_subclass_value_also_fails_closed(self):
        """The cost of D-006's polarity, pinned explicitly rather than implied.

        A subclass carrying ordinary data is stripped too. That is deliberate:
        the filter cannot tell a lying subclass from an honest one without
        running its code, and over-strip is the axis with headroom (S-1).
        """

        class Benign(str):
            pass

        assert is_forbidden_context_entry("order_key", self.SAFE) is False
        assert is_forbidden_context_entry("order_key", Benign(self.SAFE)) is True

    def test_a_hostile_str_subclass_key_is_still_decided_on_its_name(self):
        """The KEY arm reads the underlying buffer instead of failing closed.

        Failing closed on every subclass KEY would strip unrelated names
        wholesale, so this site is unbound-`str` (D-006). The verdict must
        therefore MATCH the plain-`str` verdict for the same name, not merely
        avoid raising -- otherwise the guard has silently changed the filter.
        """
        for hostile in self._hostile_types():
            for name, value in (
                ("order_key", self.SECRET),
                ("order_key", self.SAFE),
                ("harvest_token", self.SECRET),
                ("billed_tokens", 137),
                ("user_name", "alice"),
                ("api_password", "hunter2"),
            ):
                expected = is_forbidden_context_entry(name, value)
                actual = is_forbidden_context_entry(hostile(name), value)
                assert actual is expected, (
                    f"{hostile.__name__}({name!r}) got {actual!r} but a plain "
                    f"str got {expected!r}: the D-006 key guard changed a verdict"
                )

    def test_the_uuid_carve_out_name_read_is_not_a_latent_raise_site(self):
        """The third site: `if name` truthiness, reachable only under a UUID.

        Step 4 added a `if name else ()` short-circuit that read the subclass's
        `__len__`/`__bool__`. It survived step 5 because no probe supplied a
        UUID-shaped value, which is the only shape that reaches it.
        """
        for hostile in self._hostile_types():
            kept = is_forbidden_context_entry(hostile("idempotency_key"), self.UUID)
            stripped = is_forbidden_context_entry(hostile("merchant_key"), self.UUID)
            assert kept is False, (
                f"{hostile.__name__}('idempotency_key') lost its D-003 carve-out"
            )
            assert stripped is True, (
                f"{hostile.__name__}('merchant_key') leaked a UUID credential"
            )

    def test_the_internal_prefix_helper_survives_a_hostile_key(self):
        """`has_internal_prefix` is the fourth site, found by the D-006 sweep.

        It is outside `plan.md` step 6's stated two sites but inside the same
        file and the same defect class, and its own docstring claimed "Never
        raises". Same verdict-preservation contract as the key arm above.
        """
        for hostile in self._hostile_types():
            for name in ("system_flag", "SYSTEM_flag", "_hidden", "user_name"):
                expected = has_internal_prefix(name)
                actual = has_internal_prefix(hostile(name))
                assert actual is expected, (
                    f"{hostile.__name__}({name!r}) got {actual!r}, plain str got "
                    f"{expected!r}: the D-006 prefix guard changed a verdict"
                )

    # -- D-009: the FIFTH site, and the second full sweep ------------------
    ULID = "01J9ZQ4T7XKD3M8VYB2NHF6CWE"

    def test_a_non_str_name_fails_closed_under_a_uuid_value(self):
        """D-009 -- the FIFTH raise site, and the one step 6's sweep could not
        have caught because step 4 had already introduced it and step 6's census
        looked at `str` SUBCLASS hostility rather than at the *name*'s TYPE.

        `str.lower(name)` is raise-proof for a subclass and raises `TypeError`
        for a non-`str`. Reachable only when the value is UUID/ULID-shaped --
        the same latency that hid site C from step 4, which is why "we swept
        once" is not a defence and this file now sweeps the name TYPE axis too.

        The assertion is the STRIP, not the absence of a `TypeError`
        (`LESSONS [I:5]`): blanking the name to `""` must cost the value its
        D-003 identifier-noun carve-out, so a UUID/ULID value under a nameless
        call STRIPS. A guard that swallowed the error and returned False would
        satisfy "no exception" while handing the credential to the prompt.
        """
        for shaped in (self.UUID, self.ULID):
            for name in (
                123,
                None,
                b"trace_key",
                ("a",),
                ["a"],
                {"a": 1},
                1.5,
                object(),
            ):
                for probe in (_looks_like_credential_value, _token_value_is_credential):
                    verdict = probe(shaped, name)
                    assert verdict is True, (
                        f"{probe.__name__}(<{shaped[:8]}...>, name={name!r}) returned "
                        f"{verdict!r}. A name that cannot be read supplies no "
                        "identifier noun, so the D-003 carve-out must NOT apply and "
                        "the value must STRIP (fail-closed, S-2)."
                    )

    def test_the_public_entry_point_never_raises_for_any_key_or_value(self):
        """The claim `is_forbidden_context_entry`'s docstring actually makes.

        The second full sweep (step 9) drove 9,557 cells -- 13 hostile
        subclasses x 18 value shapes x both parameters x 9 non-`str` types --
        and the public entry point raised on NONE of them. That is the property
        the three call sites (`context.py`, `prompts.py`, `runner.py`) depend
        on, so it is asserted here rather than left to a scratchpad script.

        The five private helpers are NOT covered by this claim and their
        docstrings say so: they are raise-proof for an exact `str`, which is all
        the containment argument buys and all any caller in this package can
        reach.
        """
        shapes = [
            self.SECRET,
            self.SAFE,
            self.UUID,
            self.ULID,
            "",
            "-----BEGIN RSA PRIVATE KEY-----\nMIIEpQ\n-----END-----",
            "Bearer 9dR2pQ7xL4mZ8vN3bK6tY1wJ5hG0sF2aD8cE4rT",
            "Atzr%2FIQEBLjAsAhRAgn8u9dR2pQ7xL4mZ8vN3bK6tY1wJ",
            "sha256:9f86d081884c7d659a2feaa0c55ad015a3bf4f1b",
            "invoices/2024/q3/invoice-10482.pdf",
            "9dR2pQ7xL4mZ8vN3bK6tY1w#J5hG0sF2aD8cE4rT@uI",
        ]
        non_str = [123, None, b"x", ("a",), ["a"], {"a": 1}, 1.5, True, object()]
        names = ["trace_key", "stripe_key", "batch_key", "consul_acl_token", "sk"]

        for hostile in self._hostile_types():
            for shape in shapes:
                for name in names:
                    assert isinstance(
                        is_forbidden_context_entry(hostile(name), shape), bool
                    )
                    assert isinstance(
                        is_forbidden_context_entry(name, hostile(shape)), bool
                    )
        for odd in non_str:
            for shape in shapes:
                assert isinstance(is_forbidden_context_entry(odd, shape), bool)
            for name in names:
                assert isinstance(is_forbidden_context_entry(name, odd), bool)

    def test_the_guard_leaks_nothing_into_a_log_or_a_traceback(self):
        """Invariant 2: no new path logs the value or re-raises carrying it.

        The hostile subclass's own exception message is the vehicle this step
        could most easily have leaked through -- a guard that caught and
        re-raised, or logged `repr(value)`, would put the payload in a
        traceback that reaches a log sink. Driven through the real
        `clean_context_keys` path with the sink asserted NON-EMPTY first.
        """
        import io

        from fsm_llm.logging import logger

        class EvilTalkative(str):
            def __getitem__(self, item):
                raise RuntimeError(f"payload-in-my-message: {str.__str__(self)}")

        sink = io.StringIO()
        logger.enable("fsm_llm")
        handler_id = logger.add(sink, format="{message}", level="DEBUG")
        try:
            cleaned = clean_context_keys(
                {
                    "order_key": EvilTalkative(self.SECRET),
                    "harvest_token": EvilTalkative(self.SECRET),
                    "keep_me": "ok",
                },
                "test-conv",
                strip_forbidden_keys=True,
            )
        finally:
            logger.remove(handler_id)

        emitted = sink.getvalue()
        assert "order_key" in emitted and "harvest_token" in emitted, (
            "the filter logged nothing about the keys it stripped, so this test "
            f"cannot see whether it also logged their values: {emitted!r}"
        )
        assert self.SECRET not in emitted, (
            "the hostile subclass's payload reached a log record"
        )
        assert "payload-in-my-message" not in emitted, (
            "the hostile subclass's own exception message reached a log record; "
            "a guard re-raised or logged with the value attached (invariant 2)"
        )
        assert "order_key" not in cleaned and "harvest_token" not in cleaned
        assert cleaned.get("keep_me") == "ok"


# --------------------------------------------------------------
# The measurement instrument every bounds figure below depends on
# --------------------------------------------------------------
_WILSON_Z_95 = 1.959963985


def wilson_interval(successes: int, n: int) -> tuple[float, float]:
    """95% Wilson SCORE interval for `successes`/`n`, as PERCENTAGES (0-100).

    Every rate this seam has reported across six planning attempts carried a
    hand-computed Wilson interval, or no interval at all. `plans/LESSONS.md`
    [I:4]: *report a Wilson interval with every rate, or a bound is theatre* --
    a discipline that, until this function existed, lived only in prose. It is
    the source of every interval in every scorer in this file; no interval in
    this seam's artifacts is hand-computed any more.

    The Wilson score interval rather than the normal (Wald) approximation
    because the cells here are small and frequently land on 0 or n, where Wald
    collapses to a degenerate zero-width interval and reports certainty it has
    not earned. Wilson stays inside [0, 1] and stays non-degenerate there.

    `n == 0` RAISES rather than returning `(0.0, 0.0)`. An empty cell is a
    vacuity bug -- a bounds test scoring nothing passes every bound -- and both
    scorers below already assert against empty cells. Returning a plausible
    interval for a cell that measured nothing would launder that bug into a
    number. `successes` outside `[0, n]` raises for the same reason: nonsense
    in must not produce a publishable-looking interval out.
    """
    if n <= 0:
        raise ValueError(
            f"wilson_interval: n must be positive, got {n}. An empty cell is a "
            "vacuity bug, not a rate of 0%."
        )
    if successes < 0 or successes > n:
        raise ValueError(
            f"wilson_interval: successes must be in [0, {n}], got {successes}."
        )

    z = _WILSON_Z_95
    p = successes / n
    denom = 1.0 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1.0 - p) / n + z**2 / (4 * n**2)) / denom
    return (100.0 * max(0.0, center - half), 100.0 * min(1.0, center + half))


# DECISION plan-2026-07-20T144233-47e8c662/D-012 [STALE]
# The SHAPE rate is the PRIMARY REPORTED figure; the ROW rate remains the GATE.
# DO NOT "finish the job" by re-denominating the two bounds tests
# (`test_the_shipped_corpus_scores_inside_both_bounds_on_both_arms` and
# `test_the_burned_holdout_scores_inside_both_bounds_on_both_arms`) in shapes.
# It looks like the obvious completion of this change and it is not: those two
# bounds are SHIPPED criteria, and swapping their denominator moves cells across
# their thresholds. Concretely, measured here: the shipped token fail-open arm is
# 1.4% (1/69 rows) but 7.1% (1/14 shapes) -- re-denominating flips it from inside
# the 5% bound to outside it, and the shipped `xfail(strict=True)` would start
# failing for a NEW reason while appearing to fail for the old one. Changing a
# threshold's denominator in the same edit that improves its disclosure is
# threshold tuning under cover of a reporting change (`plans/LESSONS.md` [I:4]).
# If the bounds should be shape-denominated, that is a separate, pre-registered,
# separately-measured change. See decisions.md D-012.
def distinct_shape_count(entries) -> int:
    """Count distinct ``(value, ground_truth)`` SHAPES in an iterable of pairs.

    THE UNIT OF MEASUREMENT, and the reason this exists. The census corpus is
    274 ROWS but only 129 distinct VALUES, 124 of which appear in BOTH the
    ``*_key`` and the ``*_token`` arm. The arm split is therefore **not
    independent evidence**, and iteration 1's "three over-strip cells breached"
    was largely ONE observation counted three times (adversarial review
    Concern 3; D-006 disclosure 1). Counting rows measures how often the corpus
    author typed a value; counting ``(value, ground_truth)`` pairs measures how
    many distinct things were actually observed. Every scorer below reports the
    SHAPE-level rate as its PRIMARY figure for that reason, and a row-level rate
    is never quoted alone.

    Ground truth is part of the shape, not a tag on it: the same 36-character
    UUID is a session IDENTIFIER under one name and a session CREDENTIAL under
    another (F-02), and those are two observations, not one. Two rows sharing a
    value AND a ground truth are one shape however many names carry them.

    Values are keyed by ``(type name, repr)`` rather than by the value itself,
    generalising the ``repr`` idiom
    `test_the_burned_holdout_is_disjoint_from_the_regression_corpus` uses.
    ``True == 1`` and ``hash(True) == hash(1)`` in Python, so keying on the raw
    value silently merges a bool row into an int row; keying on bare ``repr``
    then merges both into the STRING ``"True"``. The holdout carries ``bool``,
    ``int`` and ``float`` values, so both collisions are live rather than
    hypothetical -- the second one was caught by this function's own tests
    during its introduction. Type-tagging also lets unhashable values (a
    ``dict`` context value) key without raising.

    An EMPTY iterable RAISES, matching `wilson_interval`'s treatment of ``n ==
    0`` deliberately: these two functions report on the same cells, side by
    side, and one of them laundering vacuity into a publishable ``0`` while the
    other refuses to would defeat the refusal. ``d == 0`` cannot mean "data with
    no shapes" -- that is impossible -- so it can only mean "no data", which is
    a vacuity bug and is what the anti-vacuity guards in every scorer exist to
    catch. Callers that legitimately expect zero (a cell with no WRONG rows)
    test for the empty collection themselves rather than reading a ``0`` whose
    provenance they cannot see.
    """
    shapes = set()
    for entry in entries:
        if not isinstance(entry, tuple) or len(entry) != 2:
            raise ValueError(
                "distinct_shape_count: every entry must be a (value, "
                f"ground_truth) 2-tuple, got {entry!r}. Pass the pair "
                "explicitly; do not pass whole (name, value, ground_truth) "
                "corpus rows -- the NAME is not part of the shape."
            )
        value, ground_truth = entry
        keyed = (
            ("str", value)
            if isinstance(value, str)
            else (type(value).__name__, repr(value))
        )
        shapes.add((keyed, ground_truth))

    if not shapes:
        raise ValueError(
            "distinct_shape_count: no entries. An empty cell is a vacuity bug, "
            "not a distinct-shape count of 0."
        )
    return len(shapes)


class TestDistinctShapeCount:
    """Pins for the OTHER instrument, held to `TestWilsonInterval`'s standard.

    Every number iteration 2 reports downstream is denominated in what this
    function returns, and an unverified instrument reporting verified-looking
    numbers is precisely the defect iteration 2 exists to fix.
    """

    def test_an_empty_collection_raises_rather_than_returning_zero(self):
        """Matched to `wilson_interval`'s empty-cell policy on purpose; the two
        report on the same cells side by side."""
        with pytest.raises(ValueError):
            distinct_shape_count([])
        with pytest.raises(ValueError):
            distinct_shape_count(iter(()))

    def test_a_whole_corpus_row_is_rejected_rather_than_mis_counted(self):
        """A `(name, value, ground_truth)` triple passed by mistake would
        otherwise key on `(name, value)` and silently make every row distinct --
        i.e. it would report exactly the mirrored-rows-are-independent claim
        this function was written to refute, and it would look right."""
        with pytest.raises(ValueError):
            distinct_shape_count([("some_key", "value", "safe")])
        with pytest.raises(ValueError):
            distinct_shape_count(["value"])


class TestWilsonInterval:
    """Pins for the instrument itself.

    This function is now upstream of every bound quoted anywhere in this seam,
    so it gets its own tests. An unverified instrument reporting verified-looking
    numbers is precisely the defect it was introduced to fix.
    """

    def test_the_boundary_cells_stay_inside_zero_and_one_hundred(self):
        """`successes == 0` and `successes == n` are the two cells a Wald
        interval degenerates on. Neither may escape [0, 100] and neither may
        produce a NaN out of `sqrt` of a rounding-negative variance."""
        for n in (1, 7, 60, 184, 500):
            for successes in (0, n):
                lo, hi = wilson_interval(successes, n)
                assert not math.isnan(lo) and not math.isnan(hi)
                assert 0.0 <= lo <= hi <= 100.0, (
                    f"{successes}/{n} produced [{lo}, {hi}]"
                )

    def test_an_empty_cell_raises_rather_than_reporting_zero_percent(self):
        """The whole reason this is a function and not an inline expression."""
        with pytest.raises(ValueError):
            wilson_interval(0, 0)
        with pytest.raises(ValueError):
            wilson_interval(0, -1)

    def test_nonsense_counts_raise(self):
        """More successes than trials, or a negative count, must not silently
        yield a plausible interval."""
        with pytest.raises(ValueError):
            wilson_interval(5, 4)
        with pytest.raises(ValueError):
            wilson_interval(-1, 10)


class TestBurnedHoldoutCorpus:
    """The independence corpus, after it was spent.

    `holdout_key_corpus.py` was authored in full BEFORE `constants.py` and
    `context_key_corpus.py` were opened in its authoring context, then measured
    against the shipped filter across steps 2-8 of
    `plan-2026-07-20T103203-b8a6b855`. That measurement BURNED it: it is a
    regression artifact now and its figures may never be re-quoted as an
    independence statistic (H-7, H-8; `plans/LESSONS.md` [I:5]).

    What ships here is therefore not an independence claim. It is (a) the
    mechanical guarantee that the two corpus artifacts stay separate, (b) the
    two-sided disclosure of every wrong verdict the corpus found, and (c) the
    bounds it was scored against, so that a future edit moving any of them has
    to say so.
    """

    @staticmethod
    def _stripped(key, value):
        return key not in clean_context_keys(
            {key: value}, "test-conv", strip_forbidden_keys=True
        )

    # -- SC-7: the two artifacts stay separate ----------------------------
    def test_the_burned_holdout_is_disjoint_from_the_regression_corpus(self):
        """SC-7. Collapsing a regression-probe set into an independence
        statistic is the metric category error that invalidated a prior plan's
        headline figure. The two files exist precisely so that cannot happen by
        accident, and this test is what stops it happening on purpose.

        NAME overlap must be EMPTY. VALUE overlap must be EXACTLY the one known,
        structurally-not-re-derivable scalar -- the literal ``True``. Arbitrary
        value overlap is NOT silently permitted: a second collision fails here
        and must be re-derived, not added to the exception.

        Values are compared by ``repr`` for non-``str`` so that ``True`` and
        ``1`` (equal and hash-equal in Python) do not silently merge, which
        would let a real integer collision hide behind the disclosed bool one.
        """
        from tests.test_fsm_llm.fixtures import context_key_corpus

        shipped_names: set[str] = set()
        shipped_values: set[str] = set()
        for attribute in dir(context_key_corpus):
            if attribute.startswith("__"):
                continue
            obj = getattr(context_key_corpus, attribute)
            if isinstance(obj, (tuple, list, frozenset, set)):
                for item in obj:
                    if isinstance(item, str):
                        shipped_names.add(item)
                    elif isinstance(item, tuple):
                        for sub in item:
                            if isinstance(sub, str):
                                shipped_names.add(sub)
                                shipped_values.add(sub)
            elif isinstance(obj, dict):
                for key, value in obj.items():
                    if isinstance(key, str):
                        shipped_names.add(key)
                    shipped_values.add(value if isinstance(value, str) else repr(value))

        holdout_names = {name for name, _value, _truth in HOLDOUT}
        holdout_values = {
            value if isinstance(value, str) else repr(value)
            for _name, value, _truth in HOLDOUT
        }

        assert len(holdout_names) == len(HOLDOUT), (
            "the holdout contains duplicate names, so its denominators are wrong"
        )
        assert (holdout_names & shipped_names) == set(), (
            "the holdout shares names with the regression-probe corpus, so it is "
            "no longer a record of what an UNSIGHTED corpus found: "
            f"{sorted(holdout_names & shipped_names)}"
        )

        # The single disclosed exception, named explicitly rather than tolerated
        # as "a small overlap". `bool` has two inhabitants, so re-deriving this
        # value is impossible -- only the NAME could be (and was) re-derived.
        assert (holdout_values & shipped_values) == {"True"}, (
            "the value intersection is no longer exactly the one disclosed, "
            "not-re-derivable scalar `True`. Re-derive the new collision(s); do "
            "NOT widen this assertion: "
            f"{sorted(holdout_values & shipped_values)}"
        )

    # -- the disclosed residuals, two-sided -------------------------------
    def test_the_burned_holdout_fail_open_set_is_pinned_exactly(self):
        """Two-sided pin, same idiom as `TOKEN_KNOWN_OVER_STRIPPED`.

        A name LEAVING this set is a FIX and must be recorded in the banner. A
        name JOINING it is an undisclosed regression on a corpus that was
        authored without sight of the filter -- which is the only kind of
        regression evidence this seam has ever had.
        """
        actual = {
            name
            for name, value, truth in HOLDOUT
            if truth == "credential" and not self._stripped(name, value)
        }
        assert actual == HOLDOUT_KNOWN_FAIL_OPEN, (
            "the holdout's disclosed fail-open set moved.\n"
            "NEWLY LEAKING (undisclosed regression): "
            f"{sorted(actual - HOLDOUT_KNOWN_FAIL_OPEN)}\n"
            "NO LONGER LEAKING (a fix -- update the banner and the pin): "
            f"{sorted(HOLDOUT_KNOWN_FAIL_OPEN - actual)}"
        )

    # -- SC-3 / SC-4: the bounds, per-arm AND slice-total ------------------
    def test_the_burned_holdout_scores_inside_both_bounds_on_both_arms(self):
        """SC-3 and SC-4, mechanised in one test because they are one claim.

        Pre-Mortem 2 of the plan: *a one-axis improvement gets mistaken for a
        fix*. Every prior design on this seam moved error from one axis to the
        other with every gate green, because a stop trigger existed for one axis
        and not the other. So both axes are computed here, per arm AND
        slice-total -- six cells, all asserted, one failure message.

        The scoring is per-arm as well as total on purpose: at step 2 this
        corpus's token arm was at 12.5% fail-open while its key arm was at 2.4%,
        and a 7.4% slice-total would have masked exactly that.

        THE PRIMARY FIGURE IS THE SHAPE RATE, THE GATE IS THE ROW RATE, AND THAT
        SPLIT IS DELIBERATE. Iteration 2 fixed the unit of measurement: a cell
        is now reported as distinct `(value, ground_truth)` shapes first and
        rows second, because rows over-count mirrored values (see
        `distinct_shape_count`). The BOUND, however, is compared against the
        same ROW-level point estimate it has always been compared against. This
        bound is a shipped criterion; re-denominating a live gate in the same
        edit that improves its disclosure would be tuning a threshold under
        cover of a reporting change, which is the move `plans/LESSONS.md` [I:4]
        names. The pass/fail semantics of this test are BYTE-IDENTICAL to what
        they were before `d` was added. Only the report grew.
        """
        bounds = {"over-strip": 15.0, "fail-open": 5.0}
        cells = [(axis, arm) for axis in bounds for arm in ("key", "token", "total")]
        counts = {cell: [0, 0] for cell in cells}
        cell_shapes: dict = {cell: [] for cell in cells}
        wrong_shapes: dict = {cell: [] for cell in cells}

        for name, value, truth in HOLDOUT:
            axis = "fail-open" if truth == "credential" else "over-strip"
            stripped = self._stripped(name, value)
            wrong = (not stripped) if truth == "credential" else stripped
            for arm in (arm_of(name), "total"):
                counts[(axis, arm)][0] += 1
                counts[(axis, arm)][1] += int(wrong)
                cell_shapes[(axis, arm)].append((value, truth))
                if wrong:
                    wrong_shapes[(axis, arm)].append((value, truth))

        vacuous = [key for key, (total, _) in counts.items() if total == 0]
        assert vacuous == [], f"empty cells make this test vacuous: {vacuous}"

        failures = []
        report = []
        for (axis, arm), (total, wrong) in sorted(counts.items()):
            pct = 100.0 * wrong / total
            lo, hi = wilson_interval(wrong, total)
            shapes = distinct_shape_count(cell_shapes[(axis, arm)])
            bad_shapes = (
                distinct_shape_count(wrong_shapes[(axis, arm)])
                if wrong_shapes[(axis, arm)]
                else 0
            )
            line = (
                f"{axis} / {arm} arm: SHAPES {100.0 * bad_shapes / shapes:.1f}% "
                f"({bad_shapes}/{shapes}) d={shapes} | rows {pct:.1f}% "
                f"({wrong}/{total}) 95% Wilson [{lo:.1f}, {hi:.1f}] n={total}"
            )
            report.append(line)
            if pct > bounds[axis]:
                failures.append(f"{line} -- rows exceed the {bounds[axis]:.0f}% bound")
        assert failures == [], (
            "the BURNED holdout no longer scores inside its bounds:\n  "
            + "\n  ".join(failures)
            + "\n\nAll six cells. SHAPE rate is the PRIMARY figure (distinct "
            "(value, ground_truth) pairs, d); the row rate with its 95% Wilson "
            "interval and n is secondary and must never be quoted alone:\n  "
            + "\n  ".join(report)
            + "\n\nThe bound is compared against the ROW POINT ESTIMATE, deliberately "
            "(assumption A-6: at these n a 5% bound cannot be excluded by an "
            "interval -- 0/60's upper bound is already ~6%). The interval is "
            "mandatory DISCLOSURE, not a second gate; do not re-read it as one."
            "\n\nThis corpus is a regression artifact, so a cell moving out of "
            "bounds is a REGRESSION in the filter, not a new independence "
            "measurement. Do not re-tune a threshold to the specific entries "
            "named above (`plans/LESSONS.md` [I:4]); find what changed."
        )


class TestShippedCorpusBounds:
    """The OTHER twelve cells. Added at step 9 for adversarial-review NOTE 9.

    `decisions.md` D-005/D-006/D-008 all headline **ALL 24 CELLS PASS**. Until
    this class existed, only six of those twenty-four survived in the test
    suite: `test_the_burned_holdout_scores_inside_both_bounds_on_both_arms`
    mechanised the holdout, and the shipped corpus's twelve rested on exact pin
    sets. An exact pin set is a strong guard -- arguably stronger against drift,
    since it names every entry -- but it pins IDENTITY, not a BOUND. It cannot
    answer "is fail-open still under 5%?", because it does not compute a rate.
    A headline nobody can re-derive from the suite is a headline on trust.

    THE COMPARISON IS DELIBERATE AND IS THE SAME ONE THE HOLDOUT TEST USES.
    SC-3 and SC-4 read "fail-open <= 5%" and "over-strip <= 15%", so the bound
    is INCLUSIVE and a cell fails on `pct > bound`. A cell landing EXACTLY on
    its bound therefore PASSES, by construction and not by accident -- and the
    holdout's token arm is exactly there today (2/40 = 5.0%), one leaking entry
    away from red. That is disclosed here rather than left as a property of the
    operator, which is what adversarial-review concern 5 objected to. Do NOT
    "fix" this to `>=`: that would silently tighten a criterion mid-plan, which
    is the same category of move as loosening one.

    THERE IS NO TOLERANCE AND NO SKIP, ON PURPOSE. A bounds test that cannot go
    red is not a control. If a later step adds corpus entries that push a cell
    past its bound, this test must fail LOUDLY and print the measured figure --
    that is the stop trigger firing (plan Pre-Mortem 2), not a test to relax.
    """

    @staticmethod
    def _stripped(key, value):
        return key not in clean_context_keys(
            {key: value}, "test-conv", strip_forbidden_keys=True
        )

    @staticmethod
    def _entries():
        """Every shipped `key`/`token` slice entry as `(name, value, truth)`.

        Mirrors the measurement harness exactly: the four name tuples with
        their value maps, both carve-out shape-coverage tuples, and the token
        arm's short-value entries. The password corpus (`SECRET_KEYS` /
        `SAFE_KEYS`) is a DIFFERENT slice with different bounds and is not
        counted here -- mixing it in would silently change every denominator.
        """
        out = []
        for names, values, truth in (
            (CRYPTO_KEY_SECRET_KEYS, CRYPTO_KEY_SECRET_VALUES, "credential"),
            (CRYPTO_KEY_SAFE_KEYS, CRYPTO_KEY_SAFE_VALUES, "safe"),
            (TOKEN_SECRET_KEYS, TOKEN_SECRET_VALUES, "credential"),
            (TOKEN_SAFE_KEYS, TOKEN_SAFE_VALUES, "safe"),
        ):
            for name in names:
                out.append((name, values[name], truth))
        for _shape, name, value in CARVE_OUT_CREDENTIAL_ENTRIES:
            out.append((name, value, "credential"))
        for _shape, name, value in CARVE_OUT_SAFE_ENTRIES:
            out.append((name, value, "safe"))
        for name, value in TOKEN_SECRET_SHORT_VALUE_ENTRIES:
            out.append((name, value, "credential"))
        return out

    @staticmethod
    def _arm(name):
        return "token" if "token" in name.lower() else "key"

    @pytest.mark.xfail(
        strict=True,
        reason=(
            "KNOWN FAILING, DELIBERATELY, AND TRACKED. The seam is NOT closed. "
            "Measured at a73de36: fail-open key arm 14.8% (17/115), slice-total "
            "9.8% (18/184), against a <=5% bound. See "
            "plans/plan-2026-07-20T103203-b8a6b855/summary.md and D-010. "
            "strict=True IS THE POINT: if this test ever PASSES, the suite goes "
            "RED and demands an explanation. There are two ways it can pass -- "
            "the filter was genuinely fixed (delete this marker and celebrate), "
            "or the corpus was weakened to clear the bound. The second is this "
            "seam's documented five-time failure mode (plans/LESSONS.md [I:4], "
            "[I:5]). DO NOT clear this by extending _AUTH_SCHEME_WORDS or "
            "_IDENTIFIER_NOUN_VOCABULARY -- those lists ARE the open defect: "
            "measured 47.5% scheme-word coverage and 89.7% over-strip on "
            "unlisted identifier names. The fix is a PIVOT to shape tests, "
            "against a corpus built from a shape census held independently of "
            "this filter."
        ),
    )
    def test_the_shipped_corpus_scores_inside_both_bounds_on_both_arms(self):
        """The shipped mirror of the holdout's six-cell bounds check.

        Six cells here plus six there is the whole of the "24 cells" claim
        (two axes x three scopes x two corpora), so after this test the claim
        is mechanised end to end rather than half-mechanised and half-asserted.

        SHAPE RATE PRIMARY, ROW RATE GATING -- see the holdout scorer's
        docstring for why the split is deliberate. This test is under
        `xfail(strict=True)`. Adding `d` to its report did NOT change which rows
        are counted, which threshold applies, or which side of the bound any
        cell lands on; if this test ever XPASSes after a REPORTING change, the
        measurement was altered and the change must be reverted, not celebrated.
        """
        bounds = {"over-strip": 15.0, "fail-open": 5.0}
        cells = [(axis, arm) for axis in bounds for arm in ("key", "token", "total")]
        counts = {cell: [0, 0] for cell in cells}
        offenders: dict = {cell: [] for cell in cells}
        cell_shapes: dict = {cell: [] for cell in cells}
        wrong_shapes: dict = {cell: [] for cell in cells}

        for name, value, truth in self._entries():
            axis = "fail-open" if truth == "credential" else "over-strip"
            stripped = self._stripped(name, value)
            wrong = (not stripped) if truth == "credential" else stripped
            for arm in (self._arm(name), "total"):
                counts[(axis, arm)][0] += 1
                counts[(axis, arm)][1] += int(wrong)
                cell_shapes[(axis, arm)].append((value, truth))
                if wrong:
                    offenders[(axis, arm)].append(name)
                    wrong_shapes[(axis, arm)].append((value, truth))

        vacuous = [key for key, (total, _) in counts.items() if total == 0]
        assert vacuous == [], f"empty cells make this test vacuous: {vacuous}"

        failures = []
        report = []
        for (axis, arm), (total, wrong) in sorted(counts.items()):
            pct = 100.0 * wrong / total
            lo, hi = wilson_interval(wrong, total)
            shapes = distinct_shape_count(cell_shapes[(axis, arm)])
            bad_shapes = (
                distinct_shape_count(wrong_shapes[(axis, arm)])
                if wrong_shapes[(axis, arm)]
                else 0
            )
            line = (
                f"{axis} / {arm} arm: SHAPES {100.0 * bad_shapes / shapes:.1f}% "
                f"({bad_shapes}/{shapes}) d={shapes} | rows {pct:.1f}% "
                f"({wrong}/{total}) 95% Wilson [{lo:.1f}, {hi:.1f}] n={total}"
            )
            report.append(line)
            if pct > bounds[axis]:
                failures.append(
                    f"{line} -- rows exceed the {bounds[axis]:.0f}% bound. "
                    f"Offending entries: {sorted(offenders[(axis, arm)])}"
                )
        assert failures == [], (
            "the SHIPPED corpus no longer scores inside its bounds:\n  "
            + "\n  ".join(failures)
            + "\n\nAll six cells. SHAPE rate is the PRIMARY figure (distinct "
            "(value, ground_truth) pairs, d); the row rate with its 95% Wilson "
            "interval and n is secondary and must never be quoted alone:\n  "
            + "\n  ".join(report)
            + "\n\nThe bound is compared against the ROW POINT ESTIMATE, deliberately "
            "(assumption A-6: at these n a 5% bound cannot be excluded by an "
            "interval). The interval is mandatory DISCLOSURE, not a second gate."
            "\n\nThis is a measured statistic, not a test to relax. If entries "
            "were just ADDED that exhibit a known gap, the bound has genuinely "
            "been exceeded and that is the plan's stop trigger firing -- report "
            "it as a FAILED bound, not as a denominator problem. If nothing was "
            "added, the filter regressed; find what changed. Either way, do NOT "
            "re-tune a threshold to the entries named above "
            "(`plans/LESSONS.md` [I:4])."
        )


# ---------------------------------------------------------------------------
# DIAGNOSTIC LABELS FOR THE CENSUS GUARDS -- adversarial review Concern 11.
#
# These three tuples name scheme heads and identifier nouns that the SHIPPED
# filter does or does not enumerate. That labelling IS derived from knowledge of
# `constants.py`, and it is a DIAGNOSTIC label only: it is used to check that the
# census COVERS both sides of the class this plan exists to measure, and to slice
# already-authored rows into cells. **No `ground_truth` value in
# `census_key_corpus.py` was decided by any of these tuples**, and the corpus file
# itself never imports `fsm_llm.constants` (mechanically guarded above).
#
# Defined at module level rather than inside one test because two guards now need
# them -- the population guard and the decisive-cell non-vacuity guard. Two copies
# that must be kept in lockstep by hand is a defect, not a pattern.
# ---------------------------------------------------------------------------
_DIAGNOSTIC_LISTED_HEADS = ("Bearer ", "Basic ", "token ", "apikey ", "digest ")
_DIAGNOSTIC_UNLISTED_HEADS = (
    "OAuth2 ",
    "AWS4-HMAC-SHA256 ",
    "SharedKey ",
    "ntrip ",
    "secret ",
    "Sigv4Custom ",
    "GSSAPI ",
    "Kerberos5 ",
    "X-Api-Key ",
    "SASL ",
    "PLAIN ",
    "OCPP16 ",
)
# The RESOURCE/PRINCIPAL half of the shipped identifier-noun vocabulary plus its
# OBSERVABILITY half -- the nouns that make a bare UUID reachable by the carve-out.
# Held as two halves and unioned rather than as one flat literal, because step 5b
# needs the resource half on its own and two hand-maintained copies of the same
# vocabulary is the duplication smell, not the pattern.
_DIAGNOSTIC_LISTED_RESOURCE_NOUNS = frozenset(
    {"session", "job", "run", "lease", "tenant", "batch"}
)
_DIAGNOSTIC_OBSERVABILITY_NOUNS = frozenset(
    {
        "trace",
        "correlation",
        "span",
        "request",
        "idempotency",
        "dedup",
        "dedupe",
        "replay",
        "cursor",
        "partition",
        "shard",
    }
)
_DIAGNOSTIC_LISTED_NOUNS = (
    _DIAGNOSTIC_LISTED_RESOURCE_NOUNS | _DIAGNOSTIC_OBSERVABILITY_NOUNS
)
# The wider RESOURCE/PRINCIPAL name FAMILY. This is NOT an approximation of any
# shipped vocabulary -- `worker`, `pool`, `queue`, `task`, `stage`, `project` and
# `account` are ordinary English resource/principal nouns that a context key can
# be built from, listed or not. It exists to SLICE already-authored rows into the
# step-5b population; it decided no ground truth.
_DIAGNOSTIC_RESOURCE_NOUN_FAMILY = _DIAGNOSTIC_LISTED_RESOURCE_NOUNS | frozenset(
    {"worker", "pool", "queue", "task", "stage", "project", "account"}
)

_CANONICAL_UUID_RE = re.compile(
    r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\Z"
)
_CROCKFORD_ULID_RE = re.compile(r"[0-9A-HJKMNP-TV-Z]{26}\Z")


def _looks_like_bare_identifier(value: str) -> bool:
    """Canonical UUID or Crockford ULID, with nothing around it."""
    return bool(_CANONICAL_UUID_RE.match(value) or _CROCKFORD_ULID_RE.match(value))


def _wrapped_identifier(value: str) -> bool:
    """A two-field value whose SECOND field is a bare UUID/ULID -- the
    `<head> <uuid>` shape. Hoisted to module level at step 5b because a second
    guard needs it; a copy kept in lockstep by hand is the defect."""
    return (
        " " in value
        and value.count(" ") == 1
        and _looks_like_bare_identifier(value.split(" ", 1)[1])
    )


def _name_tokens(name: str) -> set:
    """DIAGNOSTIC. Approximates the production name-token split with a local
    regex rather than importing `constants.py` -- these guards must keep working
    on a tree where the vocabulary has been redesigned or deleted."""
    return {t for t in re.split(r"[^a-z0-9]+", name.lower()) if t}


def _name_carries_a_listed_noun(name: str) -> bool:
    """DIAGNOSTIC. See `_name_tokens`."""
    return bool(_name_tokens(name) & _DIAGNOSTIC_LISTED_NOUNS)


def _name_carries_a_resource_noun(name: str) -> bool:
    """DIAGNOSTIC. Membership of the wider RESOURCE/PRINCIPAL name family, which
    is a family of English nouns and not a shipped vocabulary."""
    return bool(_name_tokens(name) & _DIAGNOSTIC_RESOURCE_NOUN_FAMILY)


# Vendor secret-token prefixes that GitHub push protection blocks on. ONE
# definition, two readers: the census zero-hit guard and the three-corpus
# inventory pin below. Each is split so THIS file never carries a scannable
# literal of its own.
_VENDOR_SECRET_PREFIXES: tuple[str, ...] = (
    "AIza",
    "AKIA",
    "CFP" + "AT-",
    "gh" + "o_",
    "gh" + "p_",
    "gh" + "s_",
    "glp" + "at-",
    "pat-" + "eu1-",
    "pat-" + "na1-",
    "rk" + "_live_",
    "shp" + "at_",
    "sk" + "-ant-",
    "sk" + "_live_",
    "xox" + "b-",
    "xox" + "p-",
)

# The D-009 allowlisted inventory, pinned. Keys are fixture module basenames
# under `tests/test_fsm_llm/fixtures/`; values are `{prefix: occurrences in the
# module's SOURCE TEXT}`. `census_key_corpus.py` is `{}` by rule -- it is this
# plan's own artifact and was authored under a no-vendor-prefix constraint.
# Re-pin ONLY alongside a deliberate, explained corpus change.
_KNOWN_VENDOR_PREFIX_INVENTORY: dict[str, dict[str, int]] = {
    "census_key_corpus.py": {},
    "context_key_corpus.py": {
        "AKIA": 4,
        "gh" + "p_": 3,
        "glp" + "at-": 1,
        "shp" + "at_": 1,
        "sk" + "_live_": 4,
        "xox" + "b-": 1,
    },
    "holdout_key_corpus.py": {
        "CFP" + "AT-": 2,
        "gh" + "s_": 1,
        "pat-" + "eu1-": 2,
        "shp" + "at_": 2,
        "sk" + "_live_": 2,
    },
}


class TestCensusCorpusAdequacy:
    """SC-1. Guards on the census corpus ITSELF, not on the filter.

    Every assertion in this class holds regardless of what
    `is_forbidden_context_entry` does. That is deliberate: these guards must
    keep failing loudly across the `constants.py` change in plan step 5, so a
    corpus weakened to flatter a rate is caught by the corpus's own tests
    rather than by whoever reads the rate months later.
    """

    @staticmethod
    def _corpus_names(module) -> set:
        """Every context-key NAME a corpus module exposes, whatever holds it.

        The three corpora do not agree on container shape -- `context_key_corpus`
        keeps names in bare tuples, dict keys and frozensets; the holdout and the
        census keep `(name, value, ground_truth)` tuples. Harvesting per-shape
        rather than per-file is what makes the disjointness guard total instead of
        accidentally scoped to whichever container the author happened to use.
        """
        names = set()
        for attribute in dir(module):
            if attribute.startswith("__"):
                continue
            obj = getattr(module, attribute)
            if isinstance(obj, dict):
                names.update(key for key in obj if isinstance(key, str))
            elif isinstance(obj, (list, tuple, set, frozenset)):
                for entry in obj:
                    if isinstance(entry, str):
                        names.add(entry)
                    elif (
                        isinstance(entry, tuple) and entry and isinstance(entry[0], str)
                    ):
                        names.add(entry[0])
        return names

    def test_the_census_mirror_is_measured_and_pinned(self):
        """THE MIRROR GUARD. Adversarial review Concern 3, mechanised.

        At iteration 2 step 2 the census was 274 ROWS but only 129 distinct
        VALUES, and 124 of those appeared in BOTH the `*_key` and the `*_token`
        arm. So the two arms were near-perfect mirrors of each other, the
        slice-total was the same rows a third time, and iteration 1's "three
        over-strip cells breached, either clause alone would have fired it" was
        largely ONE observation counted three times. That fact was measurable
        from the corpus at any point in iteration 1 and nothing in the suite
        measured it, so nobody reading the 18-cell tables could see it. This test
        makes it impossible for that to recur: the mirror is a number the suite
        prints.

        **STEP 3 RE-PINNED THESE NUMBERS AND THE RATCHET IMPROVED.** 47
        decisive-cell rows were added, every one a NEW value in exactly ONE arm,
        so the both-arms count did NOT move:

            274 rows / 129 values / 124 both / d=135   ratio 0.471  (step 2)
            321 rows / 176 values / 124 both / d=182   ratio 0.548  (step 3)
            341 rows / 196 values / 124 both / d=202   ratio 0.575  (step 5b)

        **STEP 5b RE-PINNED THEM AGAIN AND THE RATCHET IMPROVED AGAIN.** 20 rows
        of ordinary values under RESOURCE/PRINCIPAL-noun names -- a population
        the census carried ZERO of -- each a NEW value in exactly ONE arm.

        THE FOUR COUNTS ARE PINNED EXACTLY, ON PURPOSE, so any later addition has
        to state its effect on the mirror rather than absorb it silently. The two
        ratchet clauses below are what make the DIRECTION binding: the
        distinct/row ratio must stay strictly better than step 2's, and it may
        never fall below what step 3 achieved. Adding a mirrored row (a value
        already present in the other arm) lowers the ratio and fails here.

        `d` (202) exceeds the distinct-VALUE count (196) because six values are
        ground-truthed BOTH ways across the corpus -- the F-02 class, where the
        same string is an identifier under one name and a credential under
        another. That gap is a feature of the corpus, not an inconsistency. All
        six are original rows: a value confined to one arm under one truth cannot
        be one, so neither step 3's nor step 5b's additions could widen that gap.
        """
        from tests.test_fsm_llm.fixtures.census_key_corpus import CENSUS, arm_of

        def _key(value):
            return value if isinstance(value, str) else repr(value)

        rows = len(CENSUS)
        arms_by_value: dict = {}
        for name, value, _truth in CENSUS:
            arms_by_value.setdefault(_key(value), set()).add(arm_of(name))
        distinct_values = len(arms_by_value)
        both_arms = sum(1 for arms in arms_by_value.values() if len(arms) > 1)
        shapes = distinct_shape_count([(value, truth) for _n, value, truth in CENSUS])

        assert (rows, distinct_values, both_arms, shapes) == (341, 196, 124, 202), (
            "the census's mirror moved. Measured: "
            f"{rows} rows / {distinct_values} distinct values / {both_arms} "
            f"values in BOTH arms / d={shapes} distinct (value, truth) shapes. "
            "Expected 341 / 196 / 124 / 202.\n"
            "If rows were ADDED, update these four numbers here and record the "
            "new distinct/row ratio -- that is the point of pinning them. If "
            "the ratio FELL, the added rows were mirrored across both arms and "
            "must be re-authored as single-arm distinct values instead.\n"
            "READ THIS BEFORE QUOTING ANY CENSUS CELL: the key/token arm split "
            "is NOT independent evidence. A per-arm rate and the slice-total "
            "are largely the same observations recounted."
        )

        # RATCHET clause 1: strictly better than the step-2 baseline. This is the
        # mechanism that stops a future step re-mirroring the corpus back.
        assert distinct_values / rows > 129 / 274, (
            f"the census's distinct/row ratio is {distinct_values}/{rows} "
            f"= {distinct_values / rows:.3f}, not strictly better than the "
            f"129/274 = {129 / 274:.3f} it started iteration 2 at. Rows were "
            "added that duplicate values already in the corpus, which inflates "
            "every denominator without adding evidence. Author distinct values "
            "in exactly one arm instead."
        )
        # RATCHET clause 2: never worse than the best ratio yet achieved --
        # re-pinned at step 5b from step 3's 176/321 = 0.548 to 196/341 = 0.575.
        assert distinct_values / rows >= 196 / 341, (
            f"the census's distinct/row ratio fell to {distinct_values}/{rows} "
            f"= {distinct_values / rows:.3f}, below the 196/341 = "
            f"{196 / 341:.3f} step 5b achieved. The ratchet only turns one way."
        )

    def test_the_resource_noun_ordinary_value_population_is_not_vacuous(self):
        """SC-2, step 5b. The population the census carried ZERO rows of.

        Every RESOURCE/PRINCIPAL-noun row in the census was a credential, while
        the comparable OBSERVABILITY-noun family had 16 ordinary-value rows. One
        family of names was represented only by its credential-bearing side, so
        no measurement could see what an ORDINARY value under such a name costs
        -- structurally the same defect D-006 found as the empty decisive cell,
        one axis over.

        The floor is COMPUTED off the corpus and counts DISTINCT SHAPES, like
        every other floor in this class. The `<head> <uuid>` wrapped shapes are
        excluded because they are already measured by the grid above; this
        population is ORDINARY values -- bare identifiers, slugs, enum words,
        labels, semvers, timestamps, dotted paths, small numerics.
        """
        from tests.test_fsm_llm.fixtures.census_key_corpus import CENSUS

        population = {
            (value, truth)
            for name, value, truth in CENSUS
            if truth == "safe"
            and _name_carries_a_resource_noun(name)
            and value.strip()
            and not _wrapped_identifier(value)
        }
        assert len(population) >= 10, (
            "ordinary non-credential values under RESOURCE/PRINCIPAL-noun names: "
            f"{len(population)} distinct shapes. This population was EMPTY before "
            "step 5b. Do not satisfy this floor by mirroring a value across both "
            "arms -- the mirror ratchet fails instead."
        )

        # Canonical UUIDs specifically. A UUID is the shape where 'ordinary
        # identifier' and 'credential' are least separable (F-02), so a
        # population of slugs and enum words would look full while carrying
        # none of the information this cell exists for.
        uuid_shapes = {v for v, _t in population if _CANONICAL_UUID_RE.match(v)}
        assert len(uuid_shapes) >= 4, (
            f"only {len(uuid_shapes)} canonical-UUID shapes in the population. "
            "The easy values do not price the hard class."
        )

    def test_the_census_contains_every_population_it_was_built_for(self):
        """SC-1's fifth clause. Each of these populations is the reason a
        specific finding exists; a corpus missing one leaves that finding's risk
        unmeasured BY CONSTRUCTION, which is worse than measuring it badly
        because the resulting table looks complete.
        """
        from tests.test_fsm_llm.fixtures.census_key_corpus import CENSUS

        values = {name: value for name, value, _truth in CENSUS}
        credentials = {name for name, _v, t in CENSUS if t == "credential"}
        safes = {name for name, _v, t in CENSUS if t == "safe"}

        def _count(predicate) -> int:
            return sum(1 for value in values.values() if predicate(value))

        # Scheme-word class, listed-style heads and unlisted heads (the class the
        # whole plan exists to fix). Heads are named, not imported -- see the
        # module-level DIAGNOSTIC LABELS block for why that is sound.
        assert _count(lambda v: v.startswith(_DIAGNOSTIC_LISTED_HEADS)) >= 10
        assert _count(lambda v: v.startswith(_DIAGNOSTIC_UNLISTED_HEADS)) >= 24

        # F-05's over-strip casualties: two-field metadata under *_key / *_token
        # names, ground-truthed safe. Without these the over-strip cost of the
        # shape test is unmeasured by construction.
        casualties = (
            "scope readonly",
            "grant_type refresh",
            "realm production",
            "token_type Bearer",
            "Zone eu-central-1",
            "Region us-east-1",
            "Type Standard",
            "Tier Gold",
            "Order 12345",
        )
        for casualty in casualties:
            holders = {name for name, value in values.items() if value == casualty}
            assert holders, f"F-05 casualty {casualty!r} is not in the census"
            assert holders <= safes, f"{casualty!r} must be ground-truthed safe"

        # Identifier-noun class, BOTH directions -- UUID/ULID under an
        # identifier-ish name (safe) and under a secret-ish name (credential).
        uuid_ish = "3fa85f64-5717-4562-b3fc-2c963f66afa6"
        ulid = "01ARZ3NDEKTSV4RRFFQ69G5FAV"
        bare_identifier_shaped = {
            name
            for name, value in values.items()
            if value in {uuid_ish, ulid, uuid_ish.upper()}
        }
        assert bare_identifier_shaped & safes, "no identifier-ish UUID rows"
        assert bare_identifier_shaped & credentials, "no secret-ish UUID rows"

        # F-09: the `Bearer <uuid>` interaction, tested nowhere else in the suite.
        wrapped_uuid = {
            name
            for name, value in values.items()
            if " " in value and value.split(" ", 1)[1] in {uuid_ish, ulid}
        }
        assert len(wrapped_uuid) >= 8, f"F-09 population is thin: {wrapped_uuid}"
        assert wrapped_uuid & credentials, "no credential-side wrapped UUID"
        assert wrapped_uuid & safes, "no safe-side wrapped UUID"

        # The broad S01-S50 spread, including the census's named hard
        # false-positive class: PEM PUBLIC (safe) against PEM PRIVATE (credential).
        assert {n for n, v in values.items() if "BEGIN PUBLIC KEY" in v} <= safes
        assert {n for n, v in values.items() if "BEGIN PRIVATE KEY" in v} <= credentials
        for probe in (
            "eyJ",  # JWT
            "sha256:",  # algorithm-prefixed content hash
            "${",  # unresolved template
            "%C3%A9",  # percent-encoded
            "10.0.0.12:8080",  # host:port colon composite
            "svcuser:",  # user:pass colon composite
            "https://svc:",  # URL with embedded userinfo
            "app.settings.theme",  # dotted config path
            "1.4.2",  # semver
            "/etc/app/certs",  # filesystem path
            "xk_live_",  # invented (NOT real) vendor prefix
        ):
            assert _count(lambda v, p=probe: p in v), (
                f"no census row exercises {probe!r}"
            )
        assert "" in values.values(), "no empty-string row"
        assert " " in values.values(), "no whitespace-only row"

    def test_the_census_carries_no_real_vendor_secret_prefix(self):
        """F-15. The repo is currently blocked by GitHub push protection on
        exactly this class of literal. A new fixture that re-blocks the push
        would cost the plan its final step.

        This is a cheap belt, not GitHub's scanner -- only a push attempt gets
        the authoritative answer. It exists so an obvious mistake fails in 50ms
        rather than at step 10.
        """
        from tests.test_fsm_llm.fixtures.census_key_corpus import CENSUS

        offenders = sorted(
            name
            for name, value, _truth in CENSUS
            if any(prefix in value for prefix in _VENDOR_SECRET_PREFIXES)
        )
        assert not offenders, f"vendor-real secret prefixes in the census: {offenders}"


# ---------------------------------------------------------------------------
# Audit 2026-11-05 (F-SU-01, F-SU-02): digit-suffixed credential names and
# containers held under an ambiguous `*_key` name.
# ---------------------------------------------------------------------------
_AUDIT_PEM = (
    "-----BEGIN PRIVATE KEY-----\nMIIEvQIBADANBgkqhkiG9w0BAQEFAASC\n-----END-----"
)
_AUDIT_STRIPE = "sk_live_9mK3aX7yB1nV5rD4jH2kM7"
_AUDIT_JWT = (
    "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.dBjftJeZ4CVPmB92K27uhbUJU1p1"
)
_DIGIT_SUFFIXED_CREDENTIAL_NAMES = [
    "private_key2",
    "ssh_key1",
    "signing_key1",
    "key1",
    "stripe_key2",
    "secret1",
    "client_secret2",
    "credential1",
    "credentials2",
    "token2",
    "access_token2",
    "oauth_token2",
    "secrets3",
    "keys2",
    "tokens2",
    "ssh_key1_backup",
    "CLIENT_SECRET2",
    "clientSecret2",
    "Key1",
]


class TestDigitSuffixedCredentialNames:
    """F-SU-01: a digit run right after key/token/secret/credential is the same
    name as without it."""


_DIFF_ATOMS = ("", "a", "ssh", "order", "max", "csrf", "api", "x_", "A", "_", "1")
_DIFF_TRIGGERS = ("key", "keys", "token", "tokens", "secret", "secrets", "credential")
_DIFF_VALUES = (_AUDIT_PEM, _AUDIT_STRIPE, "ORD-1", None, 4096)


class TestDigitSuffixDifferential:
    """Bounded in-repo form of the step-3 differential (the exhaustive run against
    the parent file lived in the plan scratchpad): appending a digit run to a
    trigger word never changes the verdict of the name it ends or continues."""


class TestContainerValuesUnderAmbiguousKeyNames:
    """F-SU-02: the key arm judges the string leaves of a container or bytes."""

    def test_the_budget_depth_and_cycles_fail_closed_in_bounded_time(
        self, timing_factor
    ):
        deep: list = ["ordinary"]
        for _ in range(40):
            deep = [deep]
        cyclic: list = ["ordinary"]
        cyclic.append(cyclic)
        shared = ["ordinary"]
        with cpu_timer() as timer:
            results = {
                "wide": is_forbidden_context_entry("order_key", ["w"] * 10_000),
                "deep": is_forbidden_context_entry("order_key", deep),
                "cycle": is_forbidden_context_entry("order_key", cyclic),
                "shared": is_forbidden_context_entry("order_key", [shared, shared]),
                "big_bytes": is_forbidden_context_entry("order_key", b"x" * 5_000_000),
            }
        assert timer.elapsed < 1.0 * timing_factor
        assert results == {
            "wide": True,
            "deep": True,
            "cycle": True,
            "shared": False,
            "big_bytes": False,
        }

    def test_a_raising_container_subclass_fails_closed(self):
        class Boom(list):
            def __iter__(self):
                raise RuntimeError("hostile")

        class BoomDict(dict):
            def values(self):
                raise RuntimeError("hostile")

        assert is_forbidden_context_entry("order_key", Boom(["a"])) is True
        assert is_forbidden_context_entry("order_key", BoomDict(a="b")) is True


class TestUserVisibleData:
    """D-003 (plan 0068b055): key policy is `security/` only.

    A user key named ``system`` is an ordinary key; ``_``/``system_``/
    ``internal_`` keys stay hidden.
    """


class TestCamelCaseSecretKeys:
    def test_hostile_str_subclass_key_is_not_camel_split(self):
        from fsm_llm.constants import is_forbidden_context_entry

        class Hostile(str):
            def __getitem__(self, i):
                raise RuntimeError("boom")

        assert is_forbidden_context_entry(Hostile("userName"), "x") is False

    def test_camel_case_secret_never_reaches_the_pass2_prompt(self):
        spy = _PromptSpy("hi", initial_context={"newPassword": "S3CRETVALUE-42x"})
        assert "S3CRETVALUE-42x" not in spy.prompt


def _d3_1_large_context() -> dict[str, Any]:
    """Far more than MAX_CONTEXT_FILTER_NODES values, plus a key after them."""
    return {
        "doc_embeddings": [[0.1] * 1536 for _ in range(70)],
        "agent_trace": list(range(150_000)),
        "z_last": 1,
        "_internal": "hidden",
    }


def _d3_1_expected() -> dict[str, Any]:
    return {k: v for k, v in _d3_1_large_context().items() if k != "_internal"}


class TestStep08_1:
    """D3 completion: the node budget is a PROMPT bound only. ``get_data``,
    ``save_session`` and ``clean_context_keys`` (which commits extracted data)
    return the whole value; aliasing is bounded by memoising each container per
    depth instead. D5 completion: ``cvc``, digit-suffixed terms, acronym
    camelCase, and credential-shaped values under a policy-suffix name
    (plan-2026-09-21T203800-8a03483a/D-045, D-046)."""

    # -- D3 --------------------------------------------------------------

    def test_d3_cyclic_aliasing_fails_loudly_not_partially(self, timing_factor):
        """Aliasing that also contains a cycle cannot be memoised: the data
        walkers raise ``ContextFilterError`` instead of returning a
        truncated value, and they do it fast."""
        from fsm_llm.context.filtering import ContextFilterError
        from fsm_llm.logging import logger

        cur: dict[str, Any] = {"leaf": 1}
        for _ in range(14):
            cur = {"a": cur, "b": cur, "c": cur}
            cur["me"] = cur
        data = {"root": cur}
        walkers = _d3_walkers()
        walkers.pop("prompt")
        # The compactor logs one warning per dropped cyclic node. Earlier tests
        # of a long single-process run leave the library logger enabled
        # (logger.enable above), and writing those lines used 10.9 s of CPU
        # against the 10 s budget in the push gate: the budget is for the
        # walk, so the library logger is off for the measurement (its
        # default state).
        logger.disable("fsm_llm")
        for name, walker in walkers.items():
            run = _d3_run_in_thread(walker, data)
            assert run.finished, f"{name}: did not finish (hung)"
            assert run.cpu_seconds < 10.0 * timing_factor, (
                f"{name}: used {run.cpu_seconds:.2f}s of CPU"
            )
            assert isinstance(run.error, ContextFilterError), (
                f"{name}: returned {type(run.result)}, raised {run.error!r}"
            )

    def test_d3_work_refusal_is_an_fsm_error_and_a_value_error(self):
        """The refusal joins the ``FSMError`` tree like ``BuildError`` and
        stays a ``ValueError``, so an ``except ValueError`` keeps catching it;
        the old name ``ContextFilterWorkError`` no longer exists."""
        import fsm_llm.context.filtering as filtering
        from fsm_llm.core.definitions import FSMError
        from fsm_llm.engine.fsm.helpers import _strip_internal_mapping

        cur: dict[str, Any] = {"leaf": 1}
        for _ in range(14):
            cur = {"a": cur, "b": cur, "c": cur}
            cur["me"] = cur
        with pytest.raises(filtering.ContextFilterError) as caught:
            _strip_internal_mapping({"root": cur})
        assert isinstance(caught.value, FSMError)
        assert isinstance(caught.value, ValueError)
        assert not hasattr(filtering, "ContextFilterWorkError")

    # -- D5 --------------------------------------------------------------


def _d3_2_cycle_elsewhere() -> tuple[dict[str, Any], dict[str, Any]]:
    """Review pass 2 shape: 1,000 aliases of one 200-key row next to an
    unrelated self-referential dict. Returns ``(data, row)``."""
    row = {f"k{i}": i for i in range(200)}
    node: dict[str, Any] = {"v": 1}
    node["self"] = node
    return {"rows": [row] * 1000, "node": node, "z_last": 1}, row


class TestStep08_2:
    """D3: one cycle no longer disables memoisation for the whole graph; a
    container that can reach no cycle is memoised wherever it sits. D5: under
    a policy-suffix credential name a container is recursed into, a number is
    kept only under a count/duration suffix, a string only from a closed set
    of state words or an ISO date (plan-2026-09-21T203800-8a03483a/D-052)."""

    # -- D3 --------------------------------------------------------------

    # -- D5 --------------------------------------------------------------


def _snapshot_fsm(context_keys: list[str]) -> FSMDefinition:
    """``triage`` owns one classification field whose record snapshots
    ``context_keys``; ``browse`` is the fallback, so the turn stays put."""
    from fsm_llm.core.definitions import (
        ClassificationExtractionConfig,
        IntentDefinition,
    )

    triage = State(
        id="triage",
        description="Triage",
        purpose="Route the shopper",
        response_instructions="Respond",
        classification_extractions=[
            ClassificationExtractionConfig(
                field_name="intent",
                intents=[
                    IntentDefinition(name="buy", description="wants to buy"),
                    IntentDefinition(name="browse", description="just looking"),
                ],
                fallback_intent="browse",
                confidence_threshold=0.5,
                context_keys=context_keys,
            )
        ],
        transitions=[
            Transition(
                target_state="done",
                description="Buy",
                conditions=[
                    TransitionCondition(
                        description="buy", logic={"==": [{"var": "intent"}, "buy"]}
                    )
                ],
            )
        ],
    )
    done = State(id="done", description="Done", purpose="End", transitions=[])
    return FSMDefinition(
        name="snapshot_fsm",
        description="Snapshot FSM",
        initial_state="triage",
        states={"triage": triage, "done": done},
    )


def _classify_browse() -> Any:
    """Patch the classifier's litellm boundary to answer ``browse``."""
    import json

    resp = MagicMock()
    resp.choices = [MagicMock()]
    resp.choices[0].message.content = json.dumps(
        {"reasoning": "r", "intent": "browse", "confidence": 0.95, "entities": {}}
    )
    return (
        patch("fsm_llm.llm.providers.litellm.completion", return_value=resp),
        patch(
            "fsm_llm.llm.providers.litellm.get_supported_openai_params", return_value=[]
        ),
    )


_TOP_SECRET = "sk-live-TOPSECRET123456"


_NESTED_SECRET = "sk-proj-NESTEDSECRET987"


_LIST_SECRET = "rt-LISTSECRET-9f8e7d6c5b4a"


_DEEP_SECRET = "hunter2-DEEPSECRET"


class TestStep5ContextSnapshotFilter:
    """Security (D-007): ``classification_results[f]["context_snapshot"]`` is
    built from security-filtered values: a forbidden entry is dropped at every
    depth (top level, nested dict, dict inside a list), allowed values are kept
    exactly. Driven through ``API.converse`` and
    ``FSMManager.get_complete_conversation`` (the monitor's read path)."""

    def _run(self, context: dict[str, Any], keys: list[str]) -> tuple[API, str]:
        api = API.from_definition(_snapshot_fsm(keys), llm_interface=_mock_llm())
        conv_id, _ = api.start_conversation(initial_context=context)
        completion, params = _classify_browse()
        with completion, params:
            api.converse("just looking", conv_id)
        return api, conv_id

    def _context(self) -> dict[str, Any]:
        return {
            "api_key": _TOP_SECRET,
            "topic": "running shoes",
            "profile": {
                "session_token": _NESTED_SECRET,
                "tier": "gold",
                "history": [{"refresh_token": _LIST_SECRET, "label": "a"}, 7],
                "deep": {"password": _DEEP_SECRET, "ok": 1},
            },
        }

    def test_secret_absent_from_snapshot_at_every_depth(self):
        import json

        api, conv_id = self._run(
            self._context(), ["api_key", "profile", "topic", "missing"]
        )
        # The fixture reaches the branch: the secrets are really in context.
        raw = api.fsm_manager.instances[conv_id].context.data
        assert raw["api_key"] == _TOP_SECRET
        assert raw["profile"]["session_token"] == _NESTED_SECRET

        metadata = api.fsm_manager.get_complete_conversation(conv_id)["metadata"]
        snapshot = metadata["classification_results"]["intent"]["context_snapshot"]
        assert snapshot == {
            "topic": "running shoes",
            "profile": {
                "tier": "gold",
                "history": [{"label": "a"}, 7],
                "deep": {"ok": 1},
            },
        }
        dumped = json.dumps(metadata)
        for secret in (_TOP_SECRET, _NESTED_SECRET, _LIST_SECRET, _DEEP_SECRET):
            assert secret not in dumped
        for name in ("api_key", "session_token", "refresh_token", "password"):
            assert name not in dumped


class TestStep5NamedConstants:
    """The two cross-module context/metadata keys are named constants."""


class _Step14Opaque:
    """A leaf the walker must pass to ``leaf`` untouched (never walked)."""

    def __repr__(self) -> str:
        return "<opaque>"


class _Step14DictSubclass(dict):
    """A dict subclass: the fast path must NOT take it (full path instead)."""


_STEP14_LEAVES: list[Any] = [
    None,
    0,
    7,
    -1.5,
    True,
    False,
    "",
    "text",
    "_internal",
    b"bytes",
    {1, 2},
    frozenset({"x"}),
    types.MappingProxyType({"inner": [1, 2]}),
    datetime.date(2026, 9, 22),
    decimal.Decimal("1.5"),
    _Step14Opaque(),
]


_STEP14_KEYS: list[Any] = [
    "a",
    "_hidden",
    "password",
    "b.c",
    1,
    2.5,
    None,
    True,
    ("t", 1),
    frozenset({"k"}),
]


def _step14_flat_inputs() -> list[dict[Any, Any]]:
    """Deterministic flat roots: every value is a leaf, keys of mixed types."""
    import random

    rng = random.Random(143)
    inputs: list[dict[Any, Any]] = [{}]
    for size in (1, 2, 3, 5, 10):
        for _ in range(12):
            keys = rng.sample(_STEP14_KEYS, k=min(size, len(_STEP14_KEYS)))
            inputs.append({key: rng.choice(_STEP14_LEAVES) for key in keys})
    return inputs


def _step14_run(
    source: dict[Any, Any], max_depth: int, *, raise_at: int = -1
) -> tuple[Any, list[tuple[str, Any]]]:
    """Run the walker with recording hooks; return (result-or-exc, events)."""
    from fsm_llm.context.filtering import filter_context_tree

    events: list[tuple[str, Any]] = []

    def _should_drop(key: Any, value: Any, full_key: str) -> str | None:
        events.append(("should_drop", (repr(key), full_key)))
        if len([e for e in events if e[0] == "should_drop"]) - 1 == raise_at:
            raise ValueError(f"boom at {full_key}")
        if not isinstance(key, str):
            return "non_str"
        if key.startswith("_") or value is None:
            return "policy"
        return None

    def _on_drop(full_key: str, reason: str) -> None:
        events.append(("on_drop", (full_key, reason)))

    def _leaf(value: Any) -> Any:
        events.append(("leaf", repr(value)))
        return ("leafed", repr(value))

    try:
        result: Any = filter_context_tree(
            source, max_depth, _should_drop, _on_drop, _leaf
        )
    except Exception as exc:  # compared by type and message
        result = (type(exc), str(exc))
    return result, events


class TestStep14FastPath:
    """The flat-root fast path skips the Tarjan pre-scan with identical output."""


# name -> value. Every entry's class is re-checked against the single oracle
# (`is_forbidden_context_entry`, `has_internal_prefix`) so the list cannot drift.
_FORBIDDEN = {
    "password": "hunter2",
    "api_key": "sk-live-4f9a8b7c6d5e4f3a2b1c",
    "session_token": "eyJhbGciOiJIUzI1NiJ9.abc.def",
    "pinCode": "4821",
    "user_password": "x",
    "client_secret": "x",
    "accessToken": "abcdef123456",
    "otp": "123456",
    "cvv": "123",
    "cookie": "a=b",
}


_INTERNAL = {
    "system_prompt": "x",
    "internal_flag": 1,
    "__dunder": 1,
    "SYSTEM_mode": "x",
}


_INTERNAL_AND_FORBIDDEN = {"_secret": "x"}


_ALLOWED: dict[Any, Any] = {
    "username": "alice",
    "pin_attempts": 3,
    "passenger": "Bob",
    "order_key": "ORD-1",
    "token_count": 5,
    "passport_country": "GR",
    "secretary": "Jane",
    "email": "a@b.co",
    1: "non-str key",
}


KEPT, DROPPED, REDACTED = "kept", "dropped", "redacted"


KEPT, DROPPED, REDACTED = "kept", "dropped", "redacted"


KEPT, DROPPED, REDACTED = "kept", "dropped", "redacted"


# filter -> verdict per class. The differences are the documented contracts
# (engine/fsm/helpers.py D-010, context.py strip_forbidden_keys, runner.py D-014/D-015).
_EXPECTED = {
    "strip_internal": {
        "forbidden": KEPT,
        "internal": DROPPED,
        "internal_and_forbidden": DROPPED,
        "allowed": KEPT,
    },
    "clean_default": {
        "forbidden": KEPT,  # warned, not dropped, unless strip_forbidden_keys
        "internal": DROPPED,
        "internal_and_forbidden": DROPPED,
        "allowed": KEPT,
    },
    "clean_strict": {
        "forbidden": DROPPED,
        "internal": DROPPED,
        "internal_and_forbidden": DROPPED,
        "allowed": KEPT,
    },
    "prompt": {
        "forbidden": DROPPED,
        "internal": DROPPED,
        "internal_and_forbidden": DROPPED,
        "allowed": KEPT,
    },
    "runner": {
        "forbidden": REDACTED,
        "internal": KEPT,  # log redaction matches secrets only, not prefixes
        "internal_and_forbidden": REDACTED,
        "allowed": KEPT,
    },
}


def _run_filter(name: str, ctx: dict) -> dict:
    if name == "strip_internal":
        from fsm_llm.engine.fsm.helpers import _strip_internal_mapping

        return _strip_internal_mapping(ctx)
    if name in ("clean_default", "clean_strict"):
        from fsm_llm.context import clean_context_keys

        return clean_context_keys(
            ctx, "sweep", strip_forbidden_keys=name == "clean_strict"
        )
    if name == "prompt":
        return BasePromptBuilder()._filter_context_for_security(ctx)
    from fsm_llm.core.redaction import redact_context

    return redact_context(ctx)


# position -> (wrap(entry) -> context, unwrap(filtered) -> entry mapping)
_POSITIONS = {
    "top": (lambda e: dict(e), lambda out: out),
    "nested_dict": (lambda e: {"profile": dict(e)}, lambda out: out["profile"]),
    "list_of_dicts": (lambda e: {"users": [dict(e)]}, lambda out: out["users"][0]),
    "tuple_of_dicts": (
        lambda e: {"items": (dict(e),)},
        lambda out: out["items"][0],
    ),
}


def _cases() -> list[tuple[str, Any, Any]]:
    return [
        (cls, key, value)
        for cls, table in (
            ("forbidden", _FORBIDDEN),
            ("internal", _INTERNAL),
            ("internal_and_forbidden", _INTERNAL_AND_FORBIDDEN),
            ("allowed", _ALLOWED),
        )
        for key, value in table.items()
    ]


def _verdict(out: dict, key: Any, value: Any) -> str:
    if key not in out:
        return DROPPED
    if out[key] == value:
        return KEPT
    if out[key] == "<redacted>":
        return REDACTED
    return f"rewritten to {out[key]!r}"


class TestContextCompactorUsesClearKeysDelta:
    """F-AF-02: same validation and same clear rule as ``clear_keys_delta``."""

    def test_none_arguments_still_mean_nothing_to_clear(self):
        compactor = ContextCompactor(transient_keys=None, prune_on_entry=None)
        assert compactor.compact({"a": 1}) == {}
        assert compactor.prune({"_current_state": "s", "a": 1}) == {}

    def test_a_key_holding_none_is_not_cleared(self):
        compactor = ContextCompactor(
            transient_keys={"x", "y"}, prune_on_entry={"s": {"x", "y"}}
        )
        context = {"x": None, "y": 1, "_current_state": "s"}
        assert compactor.compact(context) == {"y": None}
        assert compactor.prune(context) == {"y": None}
