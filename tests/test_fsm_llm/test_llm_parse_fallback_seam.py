"""Robustness tests for the LLM response-parsing degradation ladder (T4 / D-016).

The documented ladder is: **structured JSON -> embedded-JSON fallback -> raw text**.
The contract is that a ``_parse_*`` method NEVER raises for a well-formed but
oversized / oddly-typed model response — it degrades down the ladder instead.

These tests drive the REAL parse methods
(``LiteLLMInterface._parse_response_generation_response`` and
``._parse_field_extraction_response``); nothing here re-implements the ladder.
The only thing faked is the litellm response envelope
(``response.choices[0].message.content``), which is the actual seam the parsers
read from.
"""

from __future__ import annotations

import json
from contextlib import ExitStack
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from litellm.types.utils import Message

from fsm_llm.core.definitions import (
    RESPONSE_TEXT_MAX_LENGTH,
    BulkExtractionRequest,
    ClassificationResponseError,
    ClassificationSchema,
    FieldExtractionRequest,
    FieldExtractionResponse,
    IntentDefinition,
    LLMResponseError,
    ResponseGenerationRequest,
    ResponseGenerationResponse,
    TransitionCondition,
)
from fsm_llm.core.transition_evaluator import TransitionEvaluator
from fsm_llm.engine.api.conversation import API
from fsm_llm.engine.classification import Classifier
from fsm_llm.llm import LiteLLMInterface
from fsm_llm.llm.json_extraction import extract_json_from_text
from fsm_llm.llm.text import strip_think_and_fences
from tests.conftest import cpu_timer
from tests.test_fsm_llm.support import (
    OLLAMA_MODEL,
    _a6_last_prompt,
    _a7_fsm,
    _api,
    _classifier,
    _d3_walkers,
    _fake_response,
    _stream_chunks,
)


class _FakeMessage:
    def __init__(self, content):
        self.content = content


class _FakeChoice:
    def __init__(self, content):
        self.message = _FakeMessage(content)


class _FakeResponse:
    """Minimal stand-in for a litellm completion envelope."""

    def __init__(self, content):
        self.choices = [_FakeChoice(content)]


@pytest.fixture
def llm() -> LiteLLMInterface:
    return LiteLLMInterface(model="test", api_key="test")


@pytest.fixture
def field_request() -> FieldExtractionRequest:
    return FieldExtractionRequest(
        system_prompt="extract the field",
        user_message="some user text",
        field_name="destination",
        field_type="str",
    )


class TestCapDriftGuard:
    """The shared cap is what the response model declares (one definition)."""


class TestResponseGenerationLadderNeverRaises:
    """SC-7: no ValidationError escapes ``_parse_response_generation_response``."""

    def test_oversized_message_via_embedded_json_fallback(self, llm):
        """The reported defect: >5000-char message in the fallback branch."""
        oversized = "A" * 6000
        # Prose prefix => not `_looks_like_json`, so the PRIMARY rung is skipped
        # and the embedded-JSON fallback is the branch under test.
        content = "Here is my answer: " + json.dumps({"message": oversized})

        result = llm._parse_response_generation_response(_FakeResponse(content))

        assert isinstance(result, ResponseGenerationResponse)
        assert len(result.message) <= RESPONSE_TEXT_MAX_LENGTH
        assert result.message  # usable, not empty

    def test_oversized_reasoning_does_not_raise(self, llm):
        """`reasoning` carries the same 5000 cap as `message`."""
        content = "Answer: " + json.dumps({"message": "hi", "reasoning": "R" * 7000})

        result = llm._parse_response_generation_response(_FakeResponse(content))

        assert isinstance(result, ResponseGenerationResponse)

    @pytest.mark.parametrize(
        "content",
        [
            "",
            "   ",
            "```",
            "```json\n```",
            "```json\n{\n```",
            '{"message": "he said \\"hi {nested} there\\" and left"}',
            'prose {"message": "brace } inside \\"a {string}\\" value"} tail',
            "{not json at all",
            "[1, 2, 3]",
            '{"message": null}',
            '{"message": 42}',
            '{"message_type": "response"}',
            "null",
        ],
        ids=[
            "empty",
            "whitespace",
            "bare-fence",
            "empty-json-fence",
            "truncated-fence",
            "escaped-quotes-and-braces",
            "nested-braces-in-string-value",
            "malformed-object",
            "top-level-array",
            "null-message",
            "int-message",
            "message-key-absent",
            "literal-null",
        ],
    )
    def test_degenerate_inputs_return_rather_than_raise(self, llm, content):
        result = llm._parse_response_generation_response(_FakeResponse(content))
        assert isinstance(result, ResponseGenerationResponse)

    def test_non_string_content_types_return_rather_than_raise(self, llm):
        for content in (None, 123, ["a", "b"], {"other": "key"}):
            result = llm._parse_response_generation_response(_FakeResponse(content))
            assert isinstance(result, ResponseGenerationResponse)


class TestFieldExtractionLadderNeverRaises:
    """SC-7: no ValidationError/TypeError escapes ``_parse_field_extraction_response``."""

    def test_oversized_reasoning_via_embedded_json_fallback(self, llm, field_request):
        content = "Result: " + json.dumps(
            {"value": "Paris", "reasoning": "R" * 7000, "confidence": 0.9}
        )

        result = llm._parse_field_extraction_response(
            _FakeResponse(content), field_request
        )

        assert isinstance(result, FieldExtractionResponse)

    def test_non_numeric_confidence_in_fallback_does_not_raise(
        self, llm, field_request
    ):
        """`float({...})` raises TypeError, which is NOT a ValueError."""
        content = "Result: " + json.dumps({"value": "Paris", "confidence": {"a": 1}})

        result = llm._parse_field_extraction_response(
            _FakeResponse(content), field_request
        )

        assert isinstance(result, FieldExtractionResponse)

    def test_non_numeric_confidence_in_primary_rung_does_not_raise(
        self, llm, field_request
    ):
        """Sibling found by the step-4 sweep: the PRIMARY rung escaped too."""
        content = json.dumps({"value": "Paris", "confidence": {"a": 1}})

        result = llm._parse_field_extraction_response(
            _FakeResponse(content), field_request
        )

        assert isinstance(result, FieldExtractionResponse)

    def test_null_confidence_in_primary_rung_does_not_raise(self, llm, field_request):
        content = json.dumps({"value": "Paris", "confidence": None})

        result = llm._parse_field_extraction_response(
            _FakeResponse(content), field_request
        )

        assert isinstance(result, FieldExtractionResponse)

    @pytest.mark.parametrize(
        "content",
        [
            "",
            "   ",
            "```",
            "```json\n```",
            '{"value": "he said \\"hi {nested} there\\""}',
            'prose {"value": "brace } in \\"a {string}\\""} tail',
            "{not json at all",
            "[1, 2, 3]",
            '{"value": null}',
            '{"confidence": "not-a-number"}',
            "null",
        ],
        ids=[
            "empty",
            "whitespace",
            "bare-fence",
            "empty-json-fence",
            "escaped-quotes-and-braces",
            "nested-braces-in-string-value",
            "malformed-object",
            "top-level-array",
            "null-value",
            "non-numeric-confidence-string",
            "literal-null",
        ],
    )
    def test_degenerate_inputs_return_rather_than_raise(
        self, llm, field_request, content
    ):
        result = llm._parse_field_extraction_response(
            _FakeResponse(content), field_request
        )
        assert isinstance(result, FieldExtractionResponse)

    def test_terminal_rung_reports_failure_rather_than_raising(
        self, llm, field_request
    ):
        """The bottom rung is the last line of defence: it returns, flagged."""
        result = llm._parse_field_extraction_response(
            _FakeResponse(None), field_request
        )

        assert isinstance(result, FieldExtractionResponse)
        assert result.is_valid is False
        assert result.value is None
        assert result.validation_error


class TestTerminalRungNeverEmitsARawEnvelope:
    """SC-14 (D-020): the user must never READ the serialized payload.

    ``TestResponseGenerationLadderNeverRaises`` above asserts only that the
    ladder RETURNS.  A raw-JSON dump satisfies that while being strictly worse
    than the exception it replaced, which is exactly how the D-016 regression
    shipped.  These tests assert the *user-visible string*.
    """

    # Each case pairs a payload with the human text that MUST survive it.
    # ``None`` means "no human text is recoverable, so a generic apology is the
    # only acceptable answer".


class TestEndToEndUserVisibleString:
    """W5: at least one assertion driven through the REAL response path.

    Every other test in this file calls a private ``_parse_*`` method directly.
    That is precisely why the D-016 raw-JSON regression went unnoticed: 40 tests
    asserted "did not raise" and none asserted what the end user reads.  These
    drive ``API.converse`` / ``API.start_conversation`` end-to-end, with only
    ``LiteLLMInterface._make_llm_call`` (the litellm network boundary) faked.
    """

    @staticmethod
    def _fsm_dict() -> dict:
        return {
            "name": "parse_seam_e2e",
            "description": "FSM for end-to-end parse-ladder assertions",
            "initial_state": "start",
            "persona": "Test bot",
            "states": {
                "start": {
                    "id": "start",
                    "description": "Start state",
                    "conversation": {
                        "purpose": "Begin conversation",
                        "response_instructions": "Say something",
                    },
                    "transitions": [
                        {
                            "target_state": "end",
                            "description": "Move to end",
                            "conditions": [
                                {"description": "Never fires", "logic": {"==": [1, 2]}}
                            ],
                        }
                    ],
                },
                "end": {
                    "id": "end",
                    "description": "End state",
                    "conversation": {
                        "purpose": "Finish",
                        "response_instructions": "Say goodbye",
                    },
                    "transitions": [],
                },
            },
        }

    def _api_returning(self, payload: str) -> tuple[API, str]:
        llm = LiteLLMInterface(model="test", api_key="test")
        # Fake ONLY the network boundary; the real parse ladder still runs.
        llm._make_llm_call = lambda *a, **kw: _FakeResponse(payload)  # type: ignore[method-assign]
        api = API(fsm_definition=self._fsm_dict(), llm_interface=llm)
        conv_id, _ = api.start_conversation()
        return api, conv_id

    # ---------------------------------------------------------------
    # C2: the field-extraction half of the ladder, end to end.
    #
    # Everything above drives ``_parse_response_generation_response``.
    # ``_parse_field_extraction_response`` had NO end-to-end anchor at all: its
    # failures land in the conversation CONTEXT rather than in the reply string,
    # so a rung-level unit test cannot show what the next turn's prompt (or a
    # transition condition reading that key) actually sees.
    # ---------------------------------------------------------------

    @staticmethod
    def _extracting_fsm_dict() -> dict:
        """Same shape as ``_fsm_dict`` plus an explicit ``field_extractions``
        entry, which the pipeline turns into an ``extract_field`` call.

        ``field_type`` must be declared ``str`` explicitly: auto-generating the
        config from ``required_context_keys`` yields ``field_type='any'``, and
        the D-016 envelope guard is scoped to ``str`` on purpose (for
        ``dict``/``list``/``any`` a JSON payload is the legitimately expected
        value). A test built on the auto-generated config silently misses the
        rung entirely — this was caught by the guard-removal probe, not by
        reading.
        """
        fsm = TestEndToEndUserVisibleString._fsm_dict()
        fsm["name"] = "extract_seam_e2e"
        fsm["states"]["start"]["conversation"]["extraction_instructions"] = (
            "Extract the destination"
        )
        fsm["states"]["start"]["conversation"]["field_extractions"] = [
            {
                "field_name": "destination",
                "field_type": "str",
                "extraction_instructions": "The city the user wants to travel to",
            }
        ]
        return fsm

    def _api_extracting(self, field_payload: str) -> tuple[API, str]:
        """As ``_api_returning``, but only the FIELD-EXTRACTION call gets the
        payload under test; every other call gets a clean envelope, so an
        assertion failure can only be about the field-extraction rung."""
        clean = json.dumps({"message": "Noted.", "reasoning": "ok"})
        llm = LiteLLMInterface(model="test", api_key="test")
        llm._make_llm_call = (  # type: ignore[method-assign]
            lambda messages, call_type, *a, **kw: _FakeResponse(
                field_payload if call_type == "field_extraction" else clean
            )
        )
        api = API(fsm_definition=self._extracting_fsm_dict(), llm_interface=llm)
        conv_id, _ = api.start_conversation()
        return api, conv_id


class TestNormalResponsesUnchanged:
    """Non-regression: short/well-formed responses behave exactly as before."""

    def test_embedded_json_fallback_still_wins_over_raw_text(self, llm):
        content = '<think>musing</think> {"message": "Extracted!"}'

        result = llm._parse_response_generation_response(_FakeResponse(content))

        assert result.message == "Extracted!"

    def test_field_extraction_fallback_still_extracts(self, llm, field_request):
        content = "Sure! " + json.dumps({"value": "Paris", "confidence": 0.7})

        result = llm._parse_field_extraction_response(
            _FakeResponse(content), field_request
        )

        assert result.value == "Paris"


# Deliberate reuse: the end-to-end FSM dict + `_make_llm_call` fake below are the
# ones `TestEndToEndUserVisibleString` already owns. Copying a second 40-line FSM
# dict into this file would be a second source of truth for the same fixture.
_e2e = TestEndToEndUserVisibleString()

# A schema-MISMATCHED envelope: carries neither `message` nor `reasoning`, which
# is the only way the terminal raw-text rung is reached with the envelope still
# intact (`extract_json_from_text` recovers those two keys even from malformed
# JSON). See findings/a-class-decisions.md § A5.
_MISMATCHED = '{"note": "Your booking is confirmed.", "status": "ok"}'

_LEAK_SHAPES = {
    "prose-prefixed": f"Here you go: {_MISMATCHED}",
    "prose-suffixed": f"{_MISMATCHED} Let me know if anything else is needed!",
    "markdown-fenced": f"```json\n{_MISMATCHED}\n```",
}

# Prose a real assistant emits that CONTAINS a valid, non-empty JSON object.
# This list is the whole point of D-022. Every entry is a reply that a user is
# entitled to read verbatim, and every entry was DESTROYED (replaced by
# `_GENERIC_FALLBACK_MESSAGE`) by the D-016 `is_envelope` widening, which fired
# on "any parseable non-empty JSON object appears anywhere in the text".
#
# Note the first entry against `_MISMATCHED` above: they are the same string
# shape. That is the structural reason no text-shape discriminator can work
# here, and the reason the widening was reverted rather than narrowed.
_PROSE_CONTAINING_VALID_JSON = [
    'The server returned {"error": "not_found"} which means the record does not exist.',
    "Sure! To create a user, POST to /api/users with a body like "
    '{"name": "Alice", "role": "admin"}.',
    'In Python you would write d = {"key": "value"} and then access d["key"].',
    'Here is the JSON you asked me to write: ```json\n{"order_id": 123}\n```',
]

# The four adversarial negatives from findings/a-class-decisions.md § A5. Kept,
# but they are NOT sufficient on their own: not one of them contains a valid
# non-empty JSON object (`{1, 2, 3}` is a set literal, `config = {}` is empty,
# `{a: 1}` has an unquoted key, the fourth has no braces), so they were green
# throughout the D-016 regression. `_PROSE_CONTAINING_VALID_JSON` above is the
# list that actually probes the boundary. Do not delete either list.
_LEGITIMATE_PROSE = [
    "The variance is minimal: {1, 2, 3} are all valid outcomes here.",
    "You can define it like this: config = {} and then populate it later.",
    "If x = {a: 1}, then increment a by one to get the next state.",
    "Your booking is confirmed for tomorrow at 3pm. See you then!",
]


class TestLegitimateProseIsNeverEatenByTheEnvelopeGuard:
    """D-022: the terminal rung must not destroy replies that contain JSON.

    The guard here is `_looks_like_json`, which requires the text to BOTH start
    and end with a brace. Any widening of it that keys on "is there JSON in
    here" over-fires on ordinary assistant prose, and an over-firing guard is
    strictly worse than the leak it closes: it silently replaces correct replies
    with a generic apology, where the leak merely shows something obviously
    wrong.

    These tests are the regression pin. If a future change makes them fail,
    that change is destroying real user-visible answers -- read D-022 before
    touching them.
    """


class TestFieldExtractionRungAcceptsProseContainingJson:
    """The twin rung, same trade-off, worse blast radius.

    ``_parse_field_extraction_response``'s ``str`` branch returns the raw text.
    D-016 nulled it whenever the text contained JSON; that is reverted, because
    a ``None`` field value never lands in context, so a state naming the key in
    ``required_context_keys`` never satisfies and the conversation silently
    loops re-asking. A free-text ``complaint`` / ``error_message`` field -- the
    shape of the repo's own ``tech_support_intake`` example -- is the canonical
    victim.
    """

    @staticmethod
    def _extract(llm, payload: str):
        llm._make_llm_call = lambda *a, **kw: _FakeResponse(payload)  # type: ignore[method-assign]
        return llm.extract_field(
            FieldExtractionRequest(
                system_prompt="extract the field",
                user_message="some user text",
                field_name="complaint",
                field_type="str",
            )
        )

    # The markdown-fenced entry is excluded on purpose. This rung strips code
    # fences up front (`_parse_field_extraction_response`, the two `re.sub`
    # calls), so a fenced value never survives byte-for-byte here -- and that is
    # PRE-EXISTING behavior, older than D-016 and unrelated to it. Asserting
    # byte-equality on it would pin the fence stripper, not the envelope guard.


# ``reasoning`` text in which the model drafts an answer, reconsiders, and then
# emits its real answer.  Both recovery helpers are reachable on this shape --
# which one you hit depends only on whether the provider split the trace into a
# separate ``thinking`` field, and they return DIFFERENT objects.  See D-023.
_DRAFT_THEN_FINAL = (
    "Let me think about this.\n"
    '{"message": "DRAFT - ignore this", "reasoning": "still thinking"}\n'
    "Hmm, that is not right. Let me redo it.\n"
    '{"message": "FINAL ANSWER", "reasoning": "done"}\n'
)


class _FakeThinkingMessage:
    """A message whose answer arrived in the provider's ``thinking`` field."""

    def __init__(self, thinking: str):
        self.content = ""
        self.thinking = thinking


class TestMultiJsonTieBreakDivergence:
    """D-023: the two embedded-JSON recovery helpers DISAGREE on multi-JSON text.

    ``llm.json_extraction.extract_json_from_text`` Strategy 3 returns the FIRST parsed
    object; ``LiteLLMInterface._extract_content_from_thinking`` prefers the LAST
    (and so does Strategy 4, which makes Strategy 3 the outlier inside its own
    module). Which helper you hit depends only on whether the provider split the
    reasoning trace into a separate ``thinking`` field.

    This divergence is REAL and still OPEN. It is pinned here rather than fixed,
    because flipping Strategy 3 to last-wins was tried (D-021) and reverted: it
    left the fenced case untouched (Strategy 2 runs first and is also
    first-match) while breaking the answer-then-example shape below. These tests
    document the status quo -- if a future change resolves the divergence, they
    are the tests to REWRITE deliberately, not to delete.
    """

    def test_the_two_recovery_helpers_still_disagree(self):
        from fsm_llm.llm.json_extraction import extract_json_from_text

        via_utilities = extract_json_from_text(_DRAFT_THEN_FINAL)
        via_thinking = LiteLLMInterface._extract_content_from_thinking(
            _FakeThinkingMessage(_DRAFT_THEN_FINAL)
        )

        assert via_utilities is not None
        assert via_thinking is not None
        assert via_utilities["message"] == "DRAFT - ignore this", (
            "Strategy 3 is first-wins; see D-023 before changing this"
        )
        assert json.loads(via_thinking)["message"] == "FINAL ANSWER", (
            "the thinking helper is last-wins; see D-023 before changing this"
        )


class TestCutOffFieldEnvelopeIsUnwrapped:
    """D-050 (plan 06a5ec0a): a single-field envelope the JSON rungs cannot
    parse (``max_tokens`` cut it off) yields its ``value``, never the envelope.

    Before the fix the unstructured ``str`` rung stored the whole
    ``{"field_name": ..., "value": ...`` text as the field value, and agents
    shipped it as their answer. D-022 still binds: prose that merely contains
    JSON is kept verbatim.
    """

    @staticmethod
    def _parse(llm, content: str, field_type: str = "str"):
        return llm._parse_field_extraction_response(
            _FakeResponse(content),
            FieldExtractionRequest(
                system_prompt="write the draft",
                user_message="Write the report.",
                field_name="draft_output",
                field_type=field_type,
            ),
        )

    def test_escape_cut_in_half_is_dropped(self, llm):
        result = self._parse(
            llm, '{"field_name": "draft_output", "value": "caf\\u00e9 ok\\u00'
        )

        assert result.value == "café ok"

    def test_envelope_cut_before_any_value_is_invalid(self, llm):
        result = self._parse(llm, '{"field_name": "draft_output", "value": "')

        assert result.value is None
        assert result.is_valid is False


class TestEnvelopeSalvageIsLosslessAndVisible:
    """D-056 (plan 06a5ec0a, fix 20.2): the D-050 salvage never loses a
    complete reply and never passes a cut-off value off as whole.

    At the parent commit a complete envelope whose string value held an escape
    JSON does not define (``\\d`` in a regex, ``C:\\Users``) returned ``None``
    (the key never lands, D-022's class); a cut between the halves of a
    surrogate pair returned a lone surrogate that no UTF-8 writer can encode;
    and a cut-off value came back at the same confidence 0.5 as a whole one.
    """

    @staticmethod
    def _parse(llm, content: str, field_type: str = "str"):
        return TestCutOffFieldEnvelopeIsUnwrapped._parse(llm, content, field_type)


# The corpora below were captured from the ORIGINAL regex implementations, so
# they pin behavior equality across the rewrite, EXCEPT the six `_STRIP_CORPUS`
# rows annotated `D-030` and the one annotated `D-048`: those pin the D-030 semantics (only a fence at the
# START of the reply is stripped; a fence inside prose is kept). The `[1, 2]`
# fenced-list row is deliberately absent: step 11 changes that contract (dict-only) on purpose.
_STRIP_CORPUS: list[tuple[str, str]] = [
    ('```json\n{"a": 1}\n```', '{"a": 1}'),
    ('```\n{"a": 1}\n```', '{"a": 1}'),
    ('```json{"a": 1}```', '{"a": 1}'),
    ('  ```json  \n\n {"a": 1}  \n```  \n', '{"a": 1}'),
    # D-048 trade-off: was '{"a": 1}' (a stray closing fence without a leading
    # fence is now kept; extract_json_from_text still recovers the object)
    ('{"a": 1}\n```', '{"a": 1}\n```'),
    ('```json\n{"a": 1}', '{"a": 1}'),
    ('<think>reason {"x":2}</think>{"a": 1}', '{"a": 1}'),
    ('<think>a</think>b<think>c</think>{"a": 1}', 'b{"a": 1}'),
    ('<think>a<think>b</think>c</think>{"a": 1}', 'c</think>{"a": 1}'),
    ('<think>unterminated {"a": 1}', '<think>unterminated {"a": 1}'),
    ('{"a": 1}<think>unterminated', '{"a": 1}<think>unterminated'),
    ('<think>a</think>\n```json\n{"a": 1}\n```', '{"a": 1}'),
    # D-030: was '{"a": 1}'
    ('```\n```json\n{"a": 1}\n```\n```', '```json\n{"a": 1}\n```'),
    # D-030: was 'text\n{"a": 1}\nmore'
    ('text\n```json\n{"a": 1}\n```\nmore', 'text\n```json\n{"a": 1}\n```\nmore'),
    ('```json\r\n{"a": 1}\r\n```\r\n', '{"a": 1}'),
    ("````\nx\n````", "`\nx\n`"),
    ("```jsonx\ny```", "x\ny"),
    # D-030: was '{}'
    ("```json\n\n\n```json\n{}\n```", "```json\n{}"),
    ("<think></think>```json```", ""),
    ("", ""),
    ("```", ""),
    ("\n```\n", ""),
    # D-030: was 'a\nb'
    ("a\n```\n\n```\nb", "a\n```\n\n```\nb"),
    # D-030: was '{"z":1}'
    ('```json\n```\n```json\n{"z":1}\n```', '```\n```json\n{"z":1}'),
    ('<think>a</think></think>{"a": 1}', '</think>{"a": 1}'),
    ('<THINK>a</THINK>{"a":1}', '<THINK>a</THINK>{"a":1}'),
    ("```json ```", ""),
    # D-030: was 'x```json\n{"a":1}\ny'
    ('x```json\n{"a":1}\n```y', 'x```json\n{"a":1}\n```y'),
    ('  \n```json\n{"a":1}\n```\n\n\n', '{"a":1}'),
    ('``` \xa0 \n{"a":1}\u2003```', '{"a":1}'),
]


_EXTRACT_CORPUS: list[tuple[str, dict[str, Any] | None]] = [
    ('```json\n{"a": 1}\n```', {"a": 1}),
    ('Here:\n```json\n{"a": 1}\n```\nThanks', {"a": 1}),
    ('```{"a": 1}```', {"a": 1}),
    ('```json{"a":1}```', {"a": 1}),
    ('```jsonx{"a":1}```', {"a": 1}),
    ('```json\n{"a": 1}', {"a": 1}),
    ('```\nnot json\n``` then {"b": 2}', {"b": 2}),
    ('```json\n{"a": 1}\n``` and ```json\n{"b": 2}\n```', {"a": 1}),
    ('```json\n{bad}\n``` {"c": 3}', {"c": 3}),
    ('````\n{"a":1}\n````', {"a": 1}),
    ('```\n```{"a":1}', {"a": 1}),
    ('no fence {"a": 1} here', {"a": 1}),
    ('```json   \n  \n {"a": 1} \n  \n```', {"a": 1}),
    ('``` {"k": "v"} ```', {"k": "v"}),
]


_LINEAR_N = 50_000


_LINEAR_BUDGET_S = 1.0


def _elapsed(fn, arg: str) -> float:
    with cpu_timer() as timer:
        fn(arg)
    return timer.elapsed


class TestLinearFenceAndThink:
    def test_strip_think_many_closed_blocks_is_linear(self, timing_factor):
        text = "<think>a</think>b" * _LINEAR_N
        with cpu_timer() as timer:
            assert strip_think_and_fences(text) == "b" * _LINEAR_N
        assert timer.elapsed < _LINEAR_BUDGET_S * timing_factor

    def test_extract_bulk_data_hostile_think_reply_is_bounded(self, timing_factor):
        """The shared stripper is reached from extract_bulk_data on the real seam."""
        llm = LiteLLMInterface(model=OLLAMA_MODEL)
        hostile = "<think>a" * _LINEAR_N
        request = BulkExtractionRequest(system_prompt="extract", user_message="hi")
        with patch(
            "fsm_llm.llm.providers.litellm.completion",
            return_value=_fake_response(hostile),
        ):
            with cpu_timer() as timer:
                with pytest.raises(LLMResponseError):
                    llm.extract_bulk_data(request)
            assert timer.elapsed < _LINEAR_BUDGET_S * timing_factor


class TestDictOnlyJsonContract:
    def test_non_dict_json_returns_none(self, subtests):
        for case_id, text in zip(
            ["int", "list", "bool", "string", "fenced-list", "float", "empty-list"],
            ["42", "[1,2]", "true", '"hi"', "```json\n[1,2]\n```", "3.5", "[]"],
            strict=True,
        ):
            with subtests.test(msg=case_id, text=text):
                assert extract_json_from_text(text) is None

    def test_fenced_non_dict_falls_through_to_brace_scan(self):
        text = '```json\n[1,2]\n``` then {"a": 1}'
        assert extract_json_from_text(text) == {"a": 1}

    def test_classify_non_dict_json_raises_classification_error(self, subtests):
        for content in ["42", "[1,2]", "true"]:
            with subtests.test(content=content):
                clf = _classifier()
                with (
                    patch(
                        "fsm_llm.llm.providers.litellm.completion",
                        return_value=_fake_response(content),
                    ),
                    patch(
                        "fsm_llm.llm.providers.litellm.get_supported_openai_params",
                        return_value=[],
                    ),
                    pytest.raises(ClassificationResponseError),
                ):
                    clf.classify("I want a phone")

    def test_extract_bulk_data_non_dict_json_returns_empty(self, subtests):
        for content in ["[1,2]", "null", "42", "true", '"hi"']:
            with subtests.test(content=content):
                llm = LiteLLMInterface(model=OLLAMA_MODEL)
                request = BulkExtractionRequest(
                    system_prompt="extract", user_message="hi"
                )
                with patch(
                    "fsm_llm.llm.providers.litellm.completion",
                    return_value=_fake_response(content),
                ):
                    result = llm.extract_bulk_data(request)
                assert result.extracted_data == {}


_ANIMAL_SCHEMA = {
    "type": "json_schema",
    "json_schema": {
        "name": "Answer",
        "schema": {
            "type": "object",
            "properties": {
                "animal": {"type": "string"},
                "fun_fact": {"type": "string"},
            },
            "required": ["animal", "fun_fact"],
        },
    },
}


_MESSAGE_SCHEMA = {
    "type": "json_schema",
    "json_schema": {
        "name": "Answer",
        "schema": {
            "type": "object",
            "properties": {"message": {"type": "string"}, "mood": {"type": "string"}},
            "required": ["message"],
        },
    },
}


_APOLOGY = "I'm sorry, I couldn't generate a proper response. Please try again."


def _terminal_fsm() -> dict:
    return {
        "name": "Fmt",
        "description": "terminal format",
        "version": "4.1",
        "initial_state": "ask",
        "persona": "Concise.",
        "states": {
            "ask": {
                "id": "ask",
                "description": "ask topic",
                "conversation": {
                    "purpose": "Learn the favorite animal",
                    "required_context_keys": ["animal"],
                    "extraction_instructions": "Extract animal (string).",
                    "response_instructions": "Ask for their favorite animal.",
                    "field_extractions": [
                        {
                            "field_name": "animal",
                            "field_type": "str",
                            "extraction_instructions": "the animal",
                            "required": True,
                        }
                    ],
                },
                "transitions": [
                    {
                        "target_state": "done",
                        "description": "animal known",
                        "priority": 0,
                        "conditions": [
                            {
                                "description": "animal",
                                "requires_context_keys": ["animal"],
                            }
                        ],
                    }
                ],
            },
            "done": {
                "id": "done",
                "description": "end",
                "conversation": {
                    "purpose": "Summarise",
                    "response_instructions": "State the animal and one fun fact.",
                },
                "transitions": [],
            },
        },
    }


class _ReplyProv:
    """Scripted provider: field extraction gets ``otters``; a Pass-2 call
    consumes the next item of ``replies`` (the last one repeats). Records the
    number of non-extraction calls in ``pass2_calls``."""

    def __init__(self, replies, stream_parts=None):
        self.replies = list(replies)
        self.stream_parts = stream_parts
        self.pass2_calls = 0
        self._stack = ExitStack()

    def _completion(self, **kwargs):
        rf = kwargs.get("response_format")
        if kwargs.get("stream"):
            return iter(_stream_chunks(self.stream_parts or ["x"]))
        system = kwargs["messages"][0]["content"]
        if "Extract the field 'animal'" in system:
            return _fake_response(
                json.dumps(
                    {"field_name": "animal", "value": "otters", "confidence": 0.9}
                )
            )
        if '"extracted_data"' in system:
            return _fake_response(json.dumps({"extracted_data": {}, "confidence": 0.9}))
        del rf
        self.pass2_calls += 1
        i = min(self.pass2_calls - 1, len(self.replies) - 1)
        return _fake_response(self.replies[i])

    def __enter__(self):
        self._stack.enter_context(
            patch(
                "fsm_llm.llm.providers.litellm.completion", side_effect=self._completion
            )
        )
        self._stack.enter_context(
            patch(
                "fsm_llm.llm.providers.litellm.get_supported_openai_params",
                return_value=["response_format"],
            )
        )
        self.api = API.from_definition(_terminal_fsm(), model="gpt-4o", api_key="test")
        return self

    def __exit__(self, *exc):
        self._stack.close()

    def to_done(self, schema):
        self.cid, greeting = self.api.start_conversation(
            {"_output_response_format": schema} if schema else None
        )
        self.greeting = greeting
        self.calls_after_start = self.pass2_calls
        reply = self.api.converse("I love otters.", self.cid)
        assert self.api.get_current_state(self.cid) == "done"
        return reply


_ANIMAL_JSON = {"animal": "otters", "fun_fact": "Otters hold hands when they sleep."}


_EMPTY = json.dumps({"message": "", "reasoning": ""})


_GOOD = json.dumps({"message": "Welcome! What is your favorite animal?"})


class TestEmptyReplyIsRetriedOnce:
    def test_empty_greeting_then_good_reply_returns_the_good_reply(self):
        with _ReplyProv([_EMPTY, _GOOD]) as p:
            cid, greeting = p.api.start_conversation()
            history = p.api.get_conversation_history(cid)
        assert greeting == "Welcome! What is your favorite animal?"
        assert p.pass2_calls == 2
        assert all(_APOLOGY not in m.get("system", "") for m in history)

    def test_empty_reply_on_a_later_turn_is_retried_through_converse(self):
        with _ReplyProv([_GOOD, _EMPTY, "Otters it is."]) as p:
            cid, _ = p.api.start_conversation()
            before = p.pass2_calls
            reply = p.api.converse("I love otters.", cid)
            history = p.api.get_conversation_history(cid)
        assert reply == "Otters it is."
        assert p.pass2_calls - before == 2
        assert all(_APOLOGY not in m.get("system", "") for m in history)

    def test_provider_error_on_the_retry_keeps_the_first_apology(self):
        """The retry must not turn a shown apology into a failed turn."""
        with _ReplyProv([_EMPTY]) as p:
            real = p._completion
            state = {"n": 0}

            def flaky(**kwargs):
                if kwargs["messages"][0]["content"].startswith("Extract"):
                    return real(**kwargs)
                state["n"] += 1
                if state["n"] == 2:
                    raise RuntimeError("provider down")
                return real(**kwargs)

            with patch("fsm_llm.llm.providers.litellm.completion", side_effect=flaky):
                _, greeting = p.api.start_conversation()
        assert greeting == _APOLOGY


_STRUCTURED_FORMAT = {
    "type": "json_schema",
    "json_schema": {"name": "reply", "schema": {"type": "object"}},
}


def _generate(content: str, response_format=None):
    req = ResponseGenerationRequest(
        system_prompt="s",
        user_message="u",
        transition_occurred=False,
        response_format=response_format,
    )
    with (
        patch("fsm_llm.llm.providers.litellm.completion") as mock_comp,
        patch(
            "fsm_llm.llm.providers.litellm.get_supported_openai_params",
            return_value=["response_format"],
        ),
    ):
        mock_comp.return_value = _fake_response(content)
        out = LiteLLMInterface(model="gpt-4o", api_key="k").generate_response(req)
    return out.message


_PROSE_WITH_FENCE = "Use:\n```python\nprint(1)\n```\nok"


def _generate_counted(content: str):
    """Return ``(provider_call_count, message)`` for an unstructured reply."""
    req = ResponseGenerationRequest(
        system_prompt="s",
        user_message="u",
        transition_occurred=False,
    )
    with (
        patch("fsm_llm.llm.providers.litellm.completion") as mock_comp,
        patch(
            "fsm_llm.llm.providers.litellm.get_supported_openai_params",
            return_value=["response_format"],
        ),
    ):
        mock_comp.return_value = _fake_response(content)
        out = LiteLLMInterface(model="gpt-4o", api_key="k").generate_response(req)
    return mock_comp.call_count, out.message


class TestPlainTextRungParsesBeforeReplacing:
    def test_think_block_only_reply_is_not_emptied(self):
        # `... or content`: a reply that is only a think block stays as it was
        _, message = _generate_counted("<think>only</think>")
        assert message == "<think>only</think>"

    def test_a_malformed_brace_envelope_is_shown_as_text(self):
        # D-030 trade-off (a), documented: brace-shaped but unparseable, so it is
        # prose now, not the generic apology
        text = '{"message": hi}'
        assert _generate_counted(text) == (1, text)


class TestClosingFenceNeedsALeadingFence:
    def test_prose_ending_in_a_code_block_keeps_both_fences(self):
        from fsm_llm.llm.text import strip_think_and_fences

        text = "Here is the code:\n```python\nprint(1)\n```"
        assert strip_think_and_fences(text) == text
        assert strip_think_and_fences(text).count("```") == 2

    def test_two_fenced_blocks_in_prose_keep_all_four_markers(self):
        from fsm_llm.llm.text import strip_think_and_fences

        text = "Two blocks:\n```py\na\n```\nand\n```py\nb\n```"
        assert strip_think_and_fences(text).count("```") == 4


class _D1Message:
    def __init__(self, content: Any) -> None:
        self.content = content


class _D1Choice:
    def __init__(self, content: Any) -> None:
        self.message = _D1Message(content)


class _D1Response:
    """Minimal litellm completion envelope (``choices[0].message.content``)."""

    def __init__(self, content: Any) -> None:
        self.choices = [_D1Choice(content)]


# Credential-shaped values per D5 name (numeric where real systems store one).
_D5_CREDENTIALS: dict[str, Any] = {
    "passwd": "Tr0ub4dor&3xq",
    "pwd": "Tr0ub4dor&3xq",
    "pass": "Tr0ub4dor&3xq",
    "passcode": 482913,
    "passphrase": "correct horse battery staple",
    "pin": 4821,
    "otp": "492817",
    "mfa_code": "731904",
    "cvv": "123",
    "ssn": "123-45-6789",
    "credit_card": "4111 1111 1111 1111",
    "card_number": "4111111111111111",
    "cookie": "sessionid=9f8e7d6c5b4a39281706f5e4d3c2b1a0",
    "jwt": "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxIn0.c2lnbmF0dXJlLXZhbHVl",
    "bearer": "9dR2pQ7xL4mZ8vN3bK6tY1wJ5hG0sF2a",
    "authorization": "Bearer 9dR2pQ7xL4mZ8vN3bK6tY1wJ5hG0sF2a",
    "auth_header": "Basic dXNlcjpodW50ZXIy",
    "recovery_codes": ["8f3k-2m9q", "7x1p-4n6r"],
}


class TestStep08D1D5:
    """D1-D5: a ``<think>`` draft never becomes the reply; non-JSON leaves are
    redacted on the prompt paths; cycles and aliasing are bounded; a flat bulk
    reply's envelope keys are dropped; 18 credential names are stripped."""

    # -- D1 --------------------------------------------------------------

    # -- D2 --------------------------------------------------------------

    def test_d2_pydantic_model_redacted_in_prompt(self):
        from pydantic import BaseModel

        from fsm_llm.context.layout import BasePromptBuilder

        class Account(BaseModel):
            password: str = "zzsecretzz"
            name: str = "Ada"

        filtered = BasePromptBuilder()._filter_context_for_security(
            {"account": Account(), "n": [Account()], "city": "Oslo"}
        )
        assert filtered == {
            "account": "<redacted:Account>",
            "n": ["<redacted:Account>"],
            "city": "Oslo",
        }

        api, conv_id, llm = _api(_a7_fsm())
        api.update_context(conv_id, {"account": Account(), "city": "Oslo"})
        api.converse("hello", conv_id)
        prompt = _a6_last_prompt(llm.generate_response)
        assert "zzsecretzz" not in prompt
        assert "<redacted:Account>" in prompt
        assert "Oslo" in prompt

    def test_d2_dataclass_and_mappingproxy_redacted(self):
        import dataclasses
        import datetime
        import decimal
        from types import MappingProxyType

        from fsm_llm.context import clean_context_keys
        from fsm_llm.context.layout import BasePromptBuilder

        @dataclasses.dataclass
        class Creds:
            password: str = "zzsecretzz"

        data = {
            "creds": Creds(),
            "proxy": MappingProxyType({"password": "zzsecretzz"}),
            "nested": {"deep": (Creds(), 3, None, True, 1.5, "s")},
            "when": datetime.datetime(2026, 1, 2, 3, 4, 5),
            "amount": decimal.Decimal("9.99"),
        }
        prompt_view = BasePromptBuilder()._filter_context_for_security(data)
        clean_view = clean_context_keys(data, "conv-d2", remove_none_values=False)
        for view in (prompt_view, clean_view):
            assert "zzsecretzz" not in repr(view)
            assert view["creds"] == "<redacted:Creds>"
            assert view["proxy"] == "<redacted:mappingproxy>"
            # stdlib value scalars are data, not objects (D-032)
            assert view["when"] == data["when"]
            assert view["amount"] == data["amount"]
            assert view["nested"]["deep"] == (
                "<redacted:Creds>",
                3,
                None,
                True,
                1.5,
                "s",
            )

    # -- D3 --------------------------------------------------------------

    def test_d3_node_budget_truncates_fail_closed(self):
        """The node budget is a PROMPT bound only (D-045): the data walkers
        (``get_data``, ``clean_context_keys``) never truncate, see
        ``TestStep08_1``."""
        from fsm_llm.constants import MAX_CONTEXT_FILTER_NODES

        big = {"first": "kept", "items": list(range(MAX_CONTEXT_FILTER_NODES + 50))}
        result = _d3_walkers()["prompt"](big)
        assert result["first"] == "kept"
        assert len(result.get("items", [])) < MAX_CONTEXT_FILTER_NODES

    # -- D4 --------------------------------------------------------------

    # -- D5 --------------------------------------------------------------


def _d_response(content: Any) -> MagicMock:
    resp = MagicMock()
    resp.choices = [MagicMock()]
    resp.choices[0].message.content = content
    return resp


def _d_llm() -> Any:
    from fsm_llm.llm import LiteLLMInterface

    return LiteLLMInterface(model="gpt-4o")


def _d_field_request(name: str = "email") -> Any:
    from fsm_llm.core.definitions import FieldExtractionRequest

    return FieldExtractionRequest(
        system_prompt="extract", user_message="mail me", field_name=name
    )


def _d8_classifier(*names: str) -> Classifier:
    schema = ClassificationSchema(
        intents=[IntentDefinition(name=n, description=n) for n in names],
        fallback_intent=names[-1],
    )
    return Classifier(schema, model="gpt-4o")


def _d9_sanitize(text: str) -> str:
    from fsm_llm.context.layout import BasePromptBuilder

    return BasePromptBuilder()._sanitize_text_for_prompt(text)


class TestStep15D6D12B8:
    # -- D6 ---------------------------------------------------------------

    # -- D8 ---------------------------------------------------------------
    def test_d8_non_str_reasoning_does_not_raise_single(self, subtests):
        for reasoning in [None, ["a", "b"], 7, {"x": 1}]:
            with subtests.test(reasoning=reasoning):
                result = _d8_classifier("buy", "browse")._parse_single(
                    {"intent": "buy", "confidence": 0.9, "reasoning": reasoning}
                )
                assert result.intent == "buy"
                assert result.reasoning == ""

    def test_d8_non_str_reasoning_does_not_raise_multi(self):
        result = _d8_classifier("buy", "browse")._parse_multi(
            {"intents": [{"intent": "buy", "confidence": 0.8}], "reasoning": None}
        )
        assert result.reasoning == ""
        assert [s.intent for s in result.intents] == ["buy"]

    # -- D9 ---------------------------------------------------------------

    # -- D10 --------------------------------------------------------------

    def test_d10_data_extraction_builder_still_sanitizes(self):
        from fsm_llm.context.layout import DataExtractionPromptBuilder

        out = DataExtractionPromptBuilder()._sanitize_text_for_prompt("</task>")
        assert out == "&lt;/task&gt;"

    # -- D11 --------------------------------------------------------------

    def test_d11_non_null_value_still_wins(self):
        content = json.dumps({"value": "x@y.co", "email": "a@b.co"})
        result = _d_llm()._parse_field_extraction_response(
            _d_response(content), _d_field_request()
        )
        assert result.value == "x@y.co"

    # -- D12 --------------------------------------------------------------

    # -- B8 ---------------------------------------------------------------
    def test_b8_missing_some_non_int_min_is_a_clean_error(self, subtests):
        for bad in ["not-an-int", None, True, 1.5, [1]]:
            with subtests.test(bad=bad):
                from fsm_llm.core.definitions import TransitionEvaluationError
                from fsm_llm.core.expressions import evaluate_logic

                with pytest.raises(TransitionEvaluationError, match="missing_some"):
                    evaluate_logic({"missing_some": [bad, ["a"]]}, {"a": 1})

    def test_b8_missing_some_integral_float_min_accepted(self):
        from fsm_llm.core.expressions import evaluate_logic

        assert evaluate_logic({"missing_some": [2.0, ["a", "b"]]}, {"a": 1}) == ["b"]
        assert evaluate_logic({"missing_some": [1, ["a", "b"]]}, {"a": 1}) == []

    def test_b8_missing_some_bad_min_fails_the_condition(self):
        cond = TransitionCondition(
            description="c", logic={"!": {"missing_some": ["x", ["a"]]}}
        )
        ev = TransitionEvaluator()
        assert ev._evaluate_single_condition(cond, {"a": 1}) is False


_PRETTY = json.dumps(
    {"intent": "buy", "items": [{"a": 1}], "note": "use } and { here"}, indent=2
)


def _recover(trace: str) -> str | None:
    """The content ``_extract_content_from_thinking`` takes from a trace."""
    return LiteLLMInterface._extract_content_from_thinking(
        Message(content="", reasoning_content=trace)
    )


class TestTraceRecoveryReadsTheLastWholeObject:
    """F-LL-01: the pretty-printed outer object, not an inner fragment."""

    def test_a_brace_inside_a_string_does_not_end_the_object(self):
        recovered = _recover("x\n" + _PRETTY + "\n")
        assert json.loads(recovered or "")["note"] == "use } and { here"


class TestBalancedJsonObjects:
    """The scanner behind the trace recovery (F-LL-01)."""

    def test_a_non_str_gives_an_empty_list(self, subtests):
        for value in [None, 5, b"{}", ["{}"]]:
            with subtests.test(value=value):
                from fsm_llm.llm.json_extraction import balanced_json_objects

                assert balanced_json_objects(value) == []


class TestEnvelopeSalvageIsEscapeAware:
    """B3: a reply whose JSON is broken by a raw newline is read by envelope salvage,
    which must not end a string value at an escaped quote."""

    _REPLY = '{"message": "He said \\"hello\\" and then left.\nSee you tomorrow."}'
    _TEXT = 'He said "hello" and then left.\nSee you tomorrow.'

    def test_every_string_key_of_the_salvage_is_escape_aware(self, subtests):
        for key in ("message", "selected_transition", "reasoning"):
            with subtests.test(key=key):
                text = f'garbled "{key}": "say \\"hi\\" now", oops'
                assert extract_json_from_text(text) == {key: 'say "hi" now'}
        text = 'garbled "intent": "say \\"hi\\" now", "confidence": 0.5, oops'
        assert extract_json_from_text(text) == {
            "intent": 'say "hi" now',
            "confidence": 0.5,
        }

    def test_an_escaped_backslash_before_the_closing_quote_ends_the_value(self):
        text = 'garbled "message": "C:\\\\", "reasoning": "r" oops'
        assert extract_json_from_text(text) == {"message": "C:\\", "reasoning": "r"}

    def test_an_unclosed_value_of_escapes_is_scanned_in_linear_time(
        self, timing_factor
    ):
        text = '"message": "' + '\\"' * _LINEAR_N
        with cpu_timer() as timer:
            assert extract_json_from_text(text) is None
        assert timer.elapsed < _LINEAR_BUDGET_S * timing_factor


class TestBulkExtractionTakesNoEnvelopeSalvage:
    """B4: bulk extraction keys are free, so keys read out of an unparseable reply
    by the chat envelope salvage are not an extraction. The call raises."""

    @staticmethod
    def _extract(content: str):
        llm = LiteLLMInterface(model=OLLAMA_MODEL)
        request = BulkExtractionRequest(system_prompt="extract", user_message="hi")
        with patch(
            "fsm_llm.llm.providers.litellm.completion",
            return_value=_fake_response(content),
        ):
            return llm.extract_bulk_data(request)


def _stream_out(parts: list[str]) -> list[str]:
    llm = LiteLLMInterface(model="gpt-4o", api_key="k")
    request = ResponseGenerationRequest(system_prompt="s", user_message="u")
    with patch(
        "fsm_llm.llm.providers.litellm.completion",
        return_value=iter(_stream_chunks(parts)),
    ):
        return list(llm.generate_response_stream(request))


class TestStreamStripsLeadingThinkBlocks:
    """B2: a streamed reply strips the inline ``<think>`` blocks in front of it, as the
    non-stream reply does; the tags may be split across chunks anywhere."""

    _TEXTS = (
        "<think>plan it</think>Hello there",
        "<think>plan\nit</think>\n\nHello there",
        "  <think>a</think> <think>b</think>Hello",
        "<think></think>Hi",
        "<think>only</think>",
        "<think>a</think>  ",
        "<think>unterminated plan",
        "<think>a</think><think>unterminated",
        "<thi",
        "<thinking is hard> yes",
    )
