"""Reply parsing: the shared reading helpers (finish reason, cut-off flag, envelope salvage)
and ``ParseMixin``, the reply parsers of ``LiteLLMInterface``.
"""

from __future__ import annotations

import json
import re
from typing import TYPE_CHECKING, Any, TypeVar

from fsm_llm.constants import TRUNCATED_SALVAGE_CONFIDENCE
from fsm_llm.core.coerce import (
    coerce_confidence,
    coerce_float,
    coerce_int,
    parse_bool_word,
)
from fsm_llm.core.definitions import (
    FINISH_REASON_LENGTH,
    RESPONSE_TEXT_MAX_LENGTH,
    FieldExtractionRequest,
    FieldExtractionResponse,
    ResponseGenerationResponse,
)
from fsm_llm.logging import logger

from .json_extraction import (
    _decode_json_string_prefix,
    balanced_json_objects,
    extract_json_from_text,
)
from .text import remove_think_blocks, strip_think_and_fences

# Shown to the END USER when no human-readable text can be recovered from a
# model response.  Referenced from two places in
# _parse_response_generation_response (the non-text-content branch and the
# terminal rung's envelope guard) — one string, one place to change it.
_GENERIC_FALLBACK_MESSAGE = (
    "I'm sorry, I couldn't generate a proper response. Please try again."
)


# Shown to the END USER when a reply that opened as a JSON envelope was cut off
# by max_tokens (provider finish_reason "length") and so cannot be parsed. A
# different text from the generic fallback on purpose: the apology retry of
# generate_response fires on the generic message only, and a retry at the same
# max_tokens would be cut at the same place (D-024).
_CUT_OFF_FALLBACK_MESSAGE = (
    "I'm sorry, my answer was cut off before it was finished. "
    "Please try again or ask for a shorter answer."
)


# Top-level keys of the single-field extraction envelope
# (`{"field_name": ..., "value": ..., "confidence": ..., "reasoning": ...}`)
# besides `value`. In an envelope-shaped reply (one carrying `value` or
# `field_name`) a field with one of these names never reads that key as its
# value in `_field_value` (plan-2026-09-29T103145-06a5ec0a D-035).
_FIELD_ENVELOPE_KEYS = frozenset({"field_name", "confidence", "reasoning"})


def _field_value(data: dict[str, Any], field_name: str) -> Any:
    """Read a single-field extraction value from a parsed reply.

    Returns ``data["value"]`` unless it is absent or ``None``, else ``data[field_name]``
    (``None`` when neither is set), so ``{"value": null, "<field>": "a@b"}`` reads ``"a@b"``.
    Never raises for a ``dict``.

    A field named after a single-field envelope key (``_FIELD_ENVELOPE_KEYS``)
    reads ``data["value"]`` only when the reply is envelope-shaped (it carries
    ``value`` or ``field_name``); a flat ``{"confidence": 0.8}`` for a field
    named ``confidence`` still returns ``0.8``.
    """
    value = data.get("value")
    if value is not None:
        return value
    # Never fall back to data[field_name] for an envelope key of an envelope-shaped reply (it is the model's own explanation); a flat reply keeps the fallback.
    enveloped = "value" in data or "field_name" in data
    if enveloped and field_name in _FIELD_ENVELOPE_KEYS:
        return None
    return data.get(field_name)


# The opening of a single-field extraction envelope, `{"field_name": "<name>",
# "value": ` (whitespace-tolerant), anchored at the start of the reply.
_FIELD_ENVELOPE_PREFIX = re.compile(
    r'\{\s*"field_name"\s*:\s*"((?:[^"\\]|\\.)*)"\s*,\s*"value"\s*:\s*', re.DOTALL
)


def _salvage_envelope_value(raw: str, field_name: str) -> tuple[bool, Any, bool]:
    """Read the value out of raw text that is this field's extraction envelope.

    Args:
        raw: stripped reply text that the JSON rungs could not parse.
        field_name: the field being extracted.

    Returns:
        ``(False, None, False)`` when ``raw`` does not open with
        ``{"field_name": "<field_name>", "value": ``. Otherwise ``(True,
        value, truncated)``: the fully decoded value when it is complete
        (a complete string with escapes JSON does not define keeps them
        literally), else the decoded prefix of a cut-off string value, else
        the raw text of a cut-off object/array/literal; ``None`` when nothing
        usable is left. ``truncated`` is True when the value itself was cut
        off (a number that runs to the end of the reply counts as cut).

    Failure mode: none, never raises.
    """
    match = _FIELD_ENVELOPE_PREFIX.match(raw)
    if match is None or _decode_json_string_prefix(match.group(1))[0] != field_name:
        return False, None, False
    rest = raw[match.end() :]
    truncated = False
    try:
        value, end = json.JSONDecoder(strict=False).raw_decode(rest)
        if isinstance(value, int | float) and not rest[end:].strip():
            truncated = True
    except json.JSONDecodeError:
        if rest.startswith('"'):
            value, complete = _decode_json_string_prefix(rest[1:])
            truncated = not complete
        else:
            value = rest.rstrip()
            truncated = True
    if isinstance(value, str) and not value.strip():
        value = None
    return True, value, truncated


def _finish_reason(response: Any) -> str | None:
    """The provider's ``finish_reason`` of a reply: ``choices[0].finish_reason``.

    Contract: ``response`` is a raw provider reply (any shape). Returns the
    reason as a non-empty ``str``, or ``None`` when the reply has no choices,
    no such attribute, or a value that is not a ``str``. Never raises. This is
    the one reader; every ``finish_reason`` of this module comes from here.
    """
    try:
        reason = response.choices[0].finish_reason
    except (AttributeError, IndexError, KeyError, TypeError):
        return None
    return reason if isinstance(reason, str) and reason else None


def cut_off_note(max_tokens: int | None) -> str:
    """The sentence that names a reply cut off at ``max_tokens``.

    Contract: ``max_tokens`` is the limit that was in force (``None`` when
    unknown). Returns one sentence, with advice, for an error message or a
    ``validation_error``. Never raises.
    """
    limit = f"max_tokens={max_tokens}" if max_tokens is not None else "max_tokens"
    return (
        f"the reply was cut off at {limit} (finish_reason=length); raise "
        "max_tokens (LLM_MAX_TOKENS) or ask for a shorter answer"
    )


_CutOffResponse = TypeVar(
    "_CutOffResponse", ResponseGenerationResponse, FieldExtractionResponse
)


def _flag_cut_off(parsed: _CutOffResponse, response: Any) -> _CutOffResponse:
    """``parsed`` with ``truncated=True`` when the provider cut ``response`` off.

    Contract: ``parsed`` is the ``ResponseGenerationResponse`` or
    ``FieldExtractionResponse`` read from the raw provider ``response``. Returns
    ``parsed`` itself when ``_finish_reason(response)`` is not ``length`` (or it
    is flagged already), else a copy with ``truncated=True``. Never raises. The
    one place the flag is set on either response; the pipeline reads it.
    """
    if _finish_reason(response) == FINISH_REASON_LENGTH and not parsed.truncated:
        return parsed.model_copy(update={"truncated": True})
    return parsed


def _safe_str(value: Any) -> str | None:
    """Coerce a MODEL-SUPPLIED value into a value the capped models will accept.

    Args:
        value: any value read off a parsed LLM JSON payload.

    Returns:
        ``value`` truncated to ``RESPONSE_TEXT_MAX_LENGTH`` when it is a ``str``;
        ``None`` for every other type.

    Failure mode: none — total function, never raises.  It exists so that an
    optional ``str | None`` field carrying ``max_length=5000``
    (``ResponseGenerationResponse.reasoning``, ``FieldExtractionResponse.reasoning``)
    or an unannotated-but-typed field (``message_type``) cannot fail model
    construction just because the model padded it.  Callers that need a
    REQUIRED ``str`` field slice directly instead, so mypy keeps the non-optional
    type.
    """
    return value[:RESPONSE_TEXT_MAX_LENGTH] if isinstance(value, str) else None


def _reply_from_mapping(data: dict[str, Any]) -> ResponseGenerationResponse | None:
    """The reply a parsed envelope holds; ``None`` without a non-blank ``str`` message."""
    message = data.get("message")
    if not isinstance(message, str) or not message.strip():
        return None
    return ResponseGenerationResponse(
        message=message[:RESPONSE_TEXT_MAX_LENGTH],
        message_type=_safe_str(data.get("message_type")) or "response",
        reasoning=_safe_str(data.get("reasoning")),
    )


def _structured_reply(
    content: Any, structured: bool
) -> ResponseGenerationResponse | None:
    """The reply of JSON content, else ``None``. ``structured``: a schema was sent."""
    try:
        data = json.loads(content) if isinstance(content, str) else content
        if not isinstance(data, dict):
            raise ValueError("Expected JSON object, got array or primitive")

        # `reasoning` is never the user-facing reply: an empty `message` degrades to the apology, never to the model's chain of thought.
        reply = _reply_from_mapping(data)
        if reply is not None:
            return reply
        # A caller-requested schema without a `message` key makes the JSON text the reply; never apply this when no schema was sent.
        as_text = json.dumps(data, ensure_ascii=False, default=str)
        if (
            structured
            and data
            and "message" not in data
            and len(as_text) <= RESPONSE_TEXT_MAX_LENGTH
        ):
            return ResponseGenerationResponse(message=as_text, message_type="response")
        raise ValueError("No usable message in response")
    except (json.JSONDecodeError, ValueError) as e:
        logger.warning(f"Failed to parse structured response generation response: {e}")
        return None


def _embedded_reply(content: str) -> ResponseGenerationResponse | None:
    """The reply of a JSON envelope embedded in text, else ``None``."""
    # Strip <think> blocks before the first-wins scan, so a JSON draft inside a reasoning trace cannot beat the real answer.
    data = extract_json_from_text(remove_think_blocks(content))
    if not isinstance(data, dict):
        return None
    try:
        reply = _reply_from_mapping(data)
    except (ValueError, TypeError) as e:
        # Fall THROUGH to the terminal raw-text rung: do not swallow into a
        # success. A legitimately oversized message (>5000 chars) or a non-str
        # `reasoning` must degrade, not fail the turn.
        logger.warning(f"Embedded-JSON response fallback failed validation: {e}")
        return None
    if reply is not None:
        logger.debug("Extracted response JSON via fallback")
    return reply


def _field_from_mapping(
    data: dict[str, Any], field_name: str, value: Any, default_confidence: float
) -> FieldExtractionResponse:
    """The response for a ``value`` already read off ``data``.

    ``default_confidence`` scores a reply with no usable-as-finite ``confidence``:
    1.0 for a whole-JSON reply, 0.95 for JSON found in text (D-001, core/coerce.py).
    """
    try:
        confidence = coerce_confidence(
            data.get("confidence", default_confidence), default_confidence
        )
    except (TypeError, ValueError):
        # An unreadable score keeps the value at 0.5: never raise (the whole JSON text would be stored), never 1.0 (bypasses a threshold) or 0.0 (dropped).
        confidence = 0.5
    return FieldExtractionResponse(
        field_name=field_name,
        value=value,
        confidence=confidence,
        # D-020: `reasoning` carries max_length=5000 here too
        # (core/definitions/pass_models.py): same trapdoor class as
        # ResponseGenerationResponse.reasoning.
        reasoning=_safe_str(data.get("reasoning")),
    )


def _structured_field(
    content: Any, request: FieldExtractionRequest
) -> FieldExtractionResponse | None:
    """The field of content that is a JSON object (or looks like one), else ``None``."""
    try:
        data = json.loads(content) if isinstance(content, str) else content
        if not isinstance(data, dict):
            raise ValueError("Expected JSON object")

        value = _field_value(data, request.field_name)
        # Some models nest the value in an `extracted_data` wrapper. This rung
        # looks there only; the embedded-JSON rung searches nested dicts.
        if value is None and isinstance(data.get("extracted_data"), dict):
            value = data["extracted_data"].get(request.field_name)
        return _field_from_mapping(data, request.field_name, value, 1.0)
    # D-016: TypeError is caught here as well as ValueError, so no
    # model-supplied shape breaches the ladder from this PRIMARY rung.
    except (json.JSONDecodeError, ValueError, TypeError) as e:
        logger.warning(
            f"Failed to parse field extraction response: {e}. "
            f"Reply not logged ({len(str(content))} chars)"
        )
        return None


def _salvaged_field(
    request: FieldExtractionRequest, salvaged: Any, truncated: bool
) -> FieldExtractionResponse | None:
    """The field of a value salvaged from its unparseable envelope; ``None`` if none."""
    if request.field_type == "str":
        if isinstance(salvaged, dict | list):
            salvaged = json.dumps(salvaged, ensure_ascii=False)
        elif salvaged is not None:
            salvaged = str(salvaged)
    if truncated and salvaged is not None:
        confidence = TRUNCATED_SALVAGE_CONFIDENCE
        reasoning = "Value TRUNCATED: salvaged prefix of a cut-off extraction envelope"
        logger.warning(
            f"Field '{request.field_name}': the value was cut off "
            "(likely by max_tokens); kept a truncated prefix of "
            f"{len(str(salvaged))} chars at confidence "
            f"{TRUNCATED_SALVAGE_CONFIDENCE}"
        )
    else:
        confidence = 0.5
        reasoning = "Value salvaged from an unparseable extraction envelope"
        logger.warning(
            f"Field '{request.field_name}': the reply was an "
            "unparseable extraction envelope; kept its value only"
        )
    if salvaged is None:
        return None
    return FieldExtractionResponse(
        field_name=request.field_name,
        value=salvaged,
        confidence=confidence,
        reasoning=reasoning,
    )


def _coerce_raw_value(raw: str, field_type: str) -> Any:
    """Stripped, non-empty reply text as a value of ``field_type``; ``None`` if it is none."""
    if field_type == "str":
        # Return the raw text even when it wraps an envelope: `None` keeps the key out of context and a state that requires it loops forever.
        return raw
    if field_type in ("int", "float"):
        # The pipeline's number rules (core.coerce.coerce_int/_float):
        # no bool, no 3.7 as 3, no inf or nan.
        number = coerce_int if field_type == "int" else coerce_float
        try:
            return number(raw)
        except ValueError:
            return None
    if field_type == "bool":
        # Same closed vocabulary as `engine.kinds.conversation.fields._coerce_bool`
        # (core.coerce.parse_bool_word).
        return parse_bool_word(raw)
    if field_type in ("dict", "list"):
        # Strict: only accept JSON-parsed values of the correct type
        try:
            parsed = json.loads(raw)
        except (json.JSONDecodeError, ValueError):
            return None
        expected = dict if field_type == "dict" else list
        return parsed if isinstance(parsed, expected) else None
    if field_type == "any":
        try:
            return json.loads(raw)
        except (json.JSONDecodeError, ValueError):
            # A quoted value first, else the text itself
            quoted = re.search(r'"([^"]+)"', raw)
            return quoted.group(1) if quoted else raw
    return None


def _coerce_raw_field(
    raw: str, request: FieldExtractionRequest
) -> FieldExtractionResponse | None:
    """The field read from reply text no JSON rung could use, else ``None``."""
    # A reply that STARTS with this field's own envelope yields the salvaged value, never the envelope text; a cut-off value comes back at the truncated confidence.
    if request.field_type in ("str", "any"):
        is_envelope, salvaged, truncated = _salvage_envelope_value(
            raw, request.field_name
        )
        if is_envelope:
            return _salvaged_field(request, salvaged, truncated)
    value = _coerce_raw_value(raw, request.field_type)
    if value is None:
        return None
    return FieldExtractionResponse(
        field_name=request.field_name,
        value=value,
        confidence=0.5,
        reasoning="Unstructured response coerced to expected type",
    )


class ParseMixin:
    """The reply parsers of ``LiteLLMInterface``.

    Mixed into ``LiteLLMInterface``; ``self`` is that interface.
    """

    if TYPE_CHECKING:
        # Provided by ``LiteLLMInterface`` (declared for mypy only).
        max_tokens: int

        @staticmethod
        def _find_nested_key(data: dict, key: str, max_depth: int = 3) -> Any: ...

    @staticmethod
    def _recover_content_from_trace(trace: str) -> str | None:
        """Recover the answer string from an already-resolved reasoning trace.

        Shared JSON-scan body of ``_extract_content_from_thinking``. Kept as a
        separate static helper so BOTH the non-streaming reader (which resolves a
        full ``Message``) and the streaming tail guard (which joins per-chunk
        ``reasoning_content`` fragments accumulated across the stream) recover
        content through one identical code path.

        Contract:
            - Parameter: ``trace`` — the raw reasoning-trace string (already
              resolved via ``resolve_reasoning_trace``; a non-empty ``str``).
            - Returns the last balanced JSON object found in ``trace`` (preferred,
              as the final answer), else the last non-empty line, else ``None``.
            - Never raises; a span that is not JSON is skipped.
        """
        # The objects come from the one string-aware scanner
        # (`llm.json_extraction.balanced_json_objects`), outermost spans only: a line
        # scan plus a string-blind brace count returned an inner one-line
        # fragment or a lone `}` for a pretty-printed object. The last object
        # wins here (the first-wins split with `extract_json_from_text` is
        # the open D-023 and stays as it is).
        objects = balanced_json_objects(trace)
        if objects:
            return objects[-1]
        # Fallback: use the last substantial line
        lines = [line.strip() for line in trace.strip().split("\n") if line.strip()]
        return lines[-1] if lines else None

    def _parse_response_generation_response(
        self, response, structured: bool = False
    ) -> ResponseGenerationResponse:
        """Parse LLM response for response generation.

        First hit wins: a JSON envelope, an envelope embedded in text, the text.
        ``structured`` is True when the caller sent a ``response_format``.
        """
        content = response.choices[0].message.content
        reply = None
        if isinstance(content, dict) or self._looks_like_json(content):
            reply = _structured_reply(content, structured)
        if reply is None and isinstance(content, str):
            reply = _embedded_reply(content)
        if reply is not None:
            return reply
        return self._raw_text_reply(content, response)

    def _raw_text_reply(
        self, content: Any, response: Any
    ) -> ResponseGenerationResponse:
        """The terminal rung: the reply of content that held no usable envelope."""
        # Extract message from dict content if possible
        if isinstance(content, dict) and "message" in content:
            content = str(content["message"])
        elif isinstance(content, dict) or isinstance(content, list):
            # Don't expose raw JSON structures as user-facing messages
            logger.error(
                f"Response generation returned non-text content "
                f"(type={type(content).__name__}, {len(content)} items); "
                f"using generic fallback message"
            )
            content = _GENERIC_FALLBACK_MESSAGE
        elif not isinstance(content, str):
            content = str(content)

        # Handle unstructured response (plain text)
        # In this case, use the entire content as the message
        # The terminal rung must stay construct-safe: keep the 5000-char slice, nothing below it catches a raise.
        # Never emit a serialized envelope as user-facing text: recover its `message` or say something generic.
        # Prose that merely contains JSON passes through on purpose: no text shape separates it from a leaked envelope, so never widen the guard.
        # Reuses this class's own `_looks_like_json` and the module's
        # `extract_json_from_text`; core must not import the equivalent
        # `is_extraction_envelope` from fsm_llm/agents/pattern_judges.py.
        # Brace-shaped text is replaced only when it PARSES as JSON; drop <think> blocks first and never strip code fences here.
        content = remove_think_blocks(content).strip() or content
        parsed: Any = None
        if self._looks_like_json(content):
            parsed = extract_json_from_text(content)
            if parsed is None:
                try:
                    parsed = json.loads(content)  # a valid array envelope
                except (ValueError, RecursionError):
                    pass
            if parsed is not None:
                recovered = (
                    _safe_str(parsed.get("message"))
                    if isinstance(parsed, dict)
                    else None
                )
                content = (recovered or "").strip() or _GENERIC_FALLBACK_MESSAGE
        # A reply cut at max_tokens that opens as JSON and does not parse becomes the cut-off message; never salvage its prefix or reuse the generic message.
        if (
            parsed is None
            and _finish_reason(response) == FINISH_REASON_LENGTH
            and content.startswith(("{", "["))
        ):
            logger.warning(
                "Response generation was cut off at "
                f"max_tokens={self.max_tokens} inside a JSON envelope; "
                "not shown as the reply"
            )
            content = _CUT_OFF_FALLBACK_MESSAGE
        return ResponseGenerationResponse(
            message=content[:RESPONSE_TEXT_MAX_LENGTH],
            message_type="response",
            reasoning="Unstructured response - used entire content as message",
        )

    def _parse_field_extraction_response(
        self, response, request: FieldExtractionRequest
    ) -> FieldExtractionResponse:
        """Parse LLM response for single-field extraction.

        First hit wins: a JSON object, one embedded in text, the text coerced.
        """
        content = response.choices[0].message.content

        # Shared with extract_bulk_data, so the two readers cannot re-diverge.
        if isinstance(content, str):
            content = strip_think_and_fences(content)

        parsed = None
        if isinstance(content, dict) or self._looks_like_json(content):
            parsed = _structured_field(content, request)
        if parsed is None and isinstance(content, str):
            parsed = self._embedded_field(content, request)
        if parsed is None and isinstance(content, str) and content.strip():
            parsed = _coerce_raw_field(content.strip(), request)
        if parsed is not None:
            return parsed

        return FieldExtractionResponse(
            field_name=request.field_name,
            value=None,
            confidence=0.0,
            reasoning="Failed to extract field from LLM response",
            is_valid=False,
            validation_error=(
                "Extraction produced no usable value: " + cut_off_note(self.max_tokens)
                if _finish_reason(response) == FINISH_REASON_LENGTH
                else "Extraction produced no usable value"
            ),
        )

    def _embedded_field(
        self, content: str, request: FieldExtractionRequest
    ) -> FieldExtractionResponse | None:
        """The field of a JSON object embedded in text, else ``None``."""
        data = extract_json_from_text(content)
        if not isinstance(data, dict):
            return None
        value = _field_value(data, request.field_name)
        if value is None:
            value = self._find_nested_key(data, request.field_name, max_depth=3)
        if value is None:
            return None
        try:
            # Same rule as the primary rung: keep the value, 0.5 for an unreadable score.
            parsed = _field_from_mapping(data, request.field_name, value, 0.95)
        except (ValueError, TypeError) as e:
            # Fall THROUGH to the unstructured-coercion and terminal rungs.
            logger.warning(f"Field extraction fallback failed validation: {e}")
            return None
        logger.debug("Extracted field JSON via fallback")
        return parsed

    def _looks_like_json(self, text: str) -> bool:
        """Check if text appears to be JSON format."""
        if not isinstance(text, str):
            return False

        text = text.strip()
        return (text.startswith("{") and text.endswith("}")) or (
            text.startswith("[") and text.endswith("]")
        )
