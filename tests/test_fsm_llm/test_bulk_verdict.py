"""The overwrite decision of the additive bulk pass: ``_bulk_verdict`` as a pure function."""

import pytest

from fsm_llm.engine.kinds.conversation.extraction import _bulk_verdict
from fsm_llm.engine.kinds.records import _value_digest


def _verdict(
    value,
    current,
    message="make it green",
    *,
    agent=False,
    configured=True,
    digest=None,
):
    return _bulk_verdict(
        value,
        current,
        user_message=message,
        agent_managed=agent,
        configured=configured,
        recorded_digest=digest,
    )


class TestAdd:
    @pytest.mark.parametrize("configured", [True, False])
    @pytest.mark.parametrize("agent", [True, False])
    @pytest.mark.parametrize("message", ["make it green", "", None])
    def test_an_unset_key_is_always_filled(self, configured, agent, message):
        assert (
            _verdict("green", None, message, agent=agent, configured=configured)
            == "add"
        )

    @pytest.mark.parametrize("current", ["", 0, False, [], {}])
    def test_a_falsy_value_is_set_and_not_unset(self, current):
        assert _verdict("green", current, message=None) == "skip"


class TestSkip:
    def test_no_user_message_neither_corrects_nor_reports(self):
        assert _verdict("green", "red", None, digest=_value_digest("red")) == "skip"

    def test_an_agent_fsm_never_overwrites(self):
        assert (
            _verdict("green", "red", agent=True, digest=_value_digest("red")) == "skip"
        )

    @pytest.mark.parametrize("value", ["green", "  GREEN ", "Green"])
    def test_the_same_value_up_to_case_and_spaces(self, value):
        assert _verdict(value, "green", digest=_value_digest("green")) == "skip"

    def test_a_number_equal_as_text(self):
        assert _verdict("240", 240, "240 please", digest=_value_digest(240)) == "skip"


class TestCorrect:
    def test_a_value_the_pipeline_extracted(self):
        assert _verdict("green", "red", digest=_value_digest("red")) == "correct"

    def test_it_does_not_need_the_value_in_the_message(self):
        assert (
            _verdict("green", "red", "thanks", digest=_value_digest("red")) == "correct"
        )

    def test_a_short_value_is_still_corrected(self):
        assert _verdict("42", "41", "ok", digest=_value_digest("41")) == "correct"


class TestReject:
    @pytest.mark.parametrize("digest", [None, _value_digest("blue")])
    def test_a_value_the_pipeline_did_not_extract(self, digest):
        assert _verdict("green", "red", digest=digest) == "reject"

    def test_the_digest_is_of_the_exact_stored_value(self):
        assert _verdict("green", "Red", digest=_value_digest("red")) == "reject"

    def test_an_instruction_only_key_is_never_corrected(self):
        assert (
            _verdict("green", "red", configured=False, digest=_value_digest("red"))
            == "reject"
        )

    def test_the_match_ignores_case(self):
        assert _verdict("Green", "red", "MAKE IT GREEN") == "reject"

    @pytest.mark.parametrize("message", ["use c++", "c++, please", "c++"])
    def test_a_value_ending_in_a_non_word_character(self, message):
        assert _verdict("c++", "java", message) == "reject"


class TestUngrounded:
    def test_a_value_the_message_does_not_name(self):
        assert _verdict("navy", "red", "thanks") == "skip"

    @pytest.mark.parametrize(
        ("value", "message"), [("red", "bored now"), ("500", "1500 items")]
    )
    def test_a_substring_of_a_longer_token(self, value, message):
        assert _verdict(value, "other", message) == "skip"

    @pytest.mark.parametrize(("value", "message"), [("US", "the US"), ("42", "42")])
    def test_a_value_under_three_characters(self, value, message):
        assert _verdict(value, "other", message) == "skip"

    def test_an_empty_message(self):
        assert _verdict("green", "red", "") == "skip"

    def test_the_value_is_not_read_as_a_pattern(self):
        assert _verdict("g..en", "red", "make it green") == "skip"
