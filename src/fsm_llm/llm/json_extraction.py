"""JSON extraction from model replies: balanced-brace spans and the fallback strategies."""

from __future__ import annotations

import json
import re
from typing import Any

from fsm_llm.logging import logger

# --------------------------------------------------------------
# JSON Processing Utilities
# --------------------------------------------------------------


def _match_brace_partners(text: str, brace_positions: list[int]) -> dict[int, int]:
    r"""Map each ``{`` position in *text* to the index of the ``}`` balancing it.

    ``brace_positions`` must be the ascending list of every ``{`` index in ``text``. A
    start that never balances is ABSENT from the mapping (use ``.get()``).

    Each span is the one a string- and escape-aware scan begun *at that start with a
    fresh in-string state* finds, not the one a single global scan finds: an earlier
    lone ``"`` shifts the global in-string parity (``'he said " {"a": 1}'``). Linear:
    spans resolve innermost-first, so an outer scan jumps over a resolved nested span.
    """
    partner: dict[int, int] = {}
    text_len = len(text)

    # Innermost-first: every nested span an outer scan can meet is already known.
    for start_pos in reversed(brace_positions):
        i = start_pos + 1
        in_string = False
        escape_next = False

        while i < text_len:
            char = text[i]

            if escape_next:
                escape_next = False
                i += 1
                continue

            if char == "\\":
                escape_next = True
                i += 1
                continue

            if char == '"':
                in_string = not in_string
                i += 1
                continue

            if not in_string:
                if char == "{":
                    nested_end = partner.get(i)
                    if nested_end is None:
                        # The nested span never balances, so neither can this one.
                        break
                    # Resume just past the nested span. Its closing `}` is
                    # outside a string, so the string/escape state is clean.
                    i = nested_end + 1
                    continue
                if char == "}":
                    partner[start_pos] = i
                    break

            i += 1

    return partner


def balanced_json_objects(text: str) -> list[str]:
    """The outermost balanced ``{...}`` spans of *text* that parse as JSON.

    Returns the source text of each span, in order of appearance; the objects
    inside a span that does not parse are skipped with it. String and escape
    aware. ``[]`` for a non-``str``. Never raises.
    """
    if not isinstance(text, str):
        return []
    positions = [m.start() for m in re.finditer(r"\{", text)]
    partner = _match_brace_partners(text, positions)
    spans: list[str] = []
    skip_until = -1
    for start in positions:
        end = partner.get(start)
        if start <= skip_until or end is None:
            continue
        span = text[start : end + 1]
        skip_until = end
        try:
            json.loads(span)
        except (json.JSONDecodeError, RecursionError):
            continue
        spans.append(span)
    return spans


# One backslash escape, scanned left to right so `\\` is consumed as a pair:
# group 1 is set for an escape JSON defines, unset for one it does not (`\d` in a
# regex, `\U` in `C:\Users`, `\u` without four hex digits).
_JSON_ESCAPE = re.compile(r'\\(["\\/bfnrt]|u[0-9a-fA-F]{4})?')


def _keep_undefined_escapes(text: str) -> str:
    """Double every backslash that starts an escape JSON does not define."""
    return _JSON_ESCAPE.sub(lambda m: m.group(0) if m.group(1) else "\\\\", text)


def _decode_json_string_prefix(body: str) -> tuple[str, bool]:
    """Decode the body of a JSON string literal that may be cut off.

    ``body`` is the text after the opening quote. Returns ``(text, complete)``:
    the unescaped text up to the closing quote, or up to the cut (a dangling
    backslash, a partial unicode escape and a trailing unpaired high surrogate
    are dropped). An escape JSON does not define is kept literally, and text
    that still cannot be decoded is returned raw. ``complete`` is True when the
    closing quote was found. Never raises.
    """
    end = len(body)
    complete = False
    i = 0
    while i < len(body):
        ch = body[i]
        if ch == "\\":
            step = 6 if body[i + 1 : i + 2] == "u" else 2
            if i + step > len(body):
                end = i  # escape cut in half
                break
            i += step
            continue
        if ch == '"':
            end = i
            complete = True
            break
        i += 1
    kept = body[:end]
    decoder = json.JSONDecoder(strict=False)
    decoded: Any = None
    for candidate in (kept, _keep_undefined_escapes(kept)):
        try:
            decoded = decoder.decode(f'"{candidate}"')
            break
        except json.JSONDecodeError:
            continue
    text = decoded if isinstance(decoded, str) else kept
    if not complete and text and "\ud800" <= text[-1] <= "\udbff":
        # The cut fell between the two halves of a surrogate pair; a lone
        # surrogate cannot be UTF-8 encoded by any writer downstream.
        text = text[:-1]
    return text, complete


def extract_json_from_text(text: str) -> dict[str, Any] | None:
    """Extract a JSON object from model text, with fallback strategies.

    It is ``recover_json_object`` (a real JSON object found in the text) and,
    when that finds none, ``salvage_envelope`` (known reply keys read out of
    text that does not parse).

    Returns a ``dict`` or ``None``. A JSON value that is not an object (``42``,
    ``[1, 2]``, ``null``) is not an extraction result and yields ``None``.
    """
    result, unparsed = _recover(text)
    if unparsed is None:
        return result
    salvaged = salvage_envelope(unparsed)
    if salvaged is None:
        logger.warning("All JSON extraction strategies failed")
    return salvaged


def recover_json_object(text: str) -> dict[str, Any] | None:
    """The JSON object *text* holds: the whole text, a fenced block or a balanced span.

    Returns a ``dict`` that ``json.loads`` produced from *text* or a part of it,
    else ``None``. No key is ever read out of text that does not parse (use it
    where envelope salvage must not be accepted). Never raises.
    """
    return _recover(text)[0]


def _recover(text: str) -> tuple[dict[str, Any] | None, str | None]:
    """Strategies 1 to 3: ``(object, None)``, or ``(None, text for salvage)``.

    ``(None, None)`` when there is nothing to salvage (empty text, or text that
    parses cleanly to a non-object). The second item otherwise is *text* with a
    fenced non-object blanked: the one string salvage may read.
    """
    if not isinstance(text, str) or not text.strip():
        return None, None

    logger.debug("Attempting enhanced JSON extraction from text")

    # Strategy 1: Direct JSON parsing
    # Text that parses cleanly to a non-object returns None at once: no fall through to the brace scan, and never return the list or scalar.
    try:
        parsed = json.loads(text.strip())
        return (parsed if isinstance(parsed, dict) else None), None
    except (json.JSONDecodeError, RecursionError):
        # RecursionError: a deeply nested payload is undecodable, not fatal
        pass

    # Strategy 2: Extract from code blocks
    # Find the first fenced block with two `str.find` calls, never the lazy regex: it is O(n^2) on an unclosed fence followed by whitespace.
    scan_text = text
    fence_open = text.find("```")
    if fence_open != -1:
        body_start = fence_open + 3
        if text.startswith("json", body_start):
            body_start += 4
        fence_close = text.find("```", body_start)
        if fence_close != -1:
            try:
                json_str = text[body_start:fence_close].strip()
                logger.debug("Found JSON in code block")
                result = json.loads(json_str)
                # A fenced non-object (`[1,2]`) is treated exactly like
                # an undecodable fence and falls through to Strategy 3.
                if isinstance(result, dict):
                    return result, None
                # The fenced span is skipped, otherwise the brace scan
                # would return the object inside a fenced array (`[{"a":1}]`).
                # Blank the fenced span in place (positions kept), never cut the text there: an object before the fence was lost, and Strategy 4 reads this same string.
                scan_text = (
                    text[:fence_open]
                    + " " * (fence_close + 3 - fence_open)
                    + text[fence_close + 3 :]
                )
            except (json.JSONDecodeError, RecursionError):
                logger.debug("Code block JSON parsing failed")

    # Strategy 3: Find balanced JSON objects
    try:
        # Find all potential JSON start positions
        brace_positions = [m.start() for m in re.finditer(r"\{", scan_text)]

        # Brace partners are precomputed once (the rescan was O(n^2)); each span is still scanned from its own start, never in one global stack pass.
        closing_index = _match_brace_partners(scan_text, brace_positions)

        skip_until = -1
        # First-wins on purpose, unlike Strategy 4: last-wins returns a restated schema example instead of the answer.
        for start_pos in brace_positions:
            if start_pos <= skip_until:
                continue  # Skip positions inside a previously scanned span

            end_pos = closing_index.get(start_pos)
            if end_pos is None:
                continue  # Never balances before end of text: try next start

            # Found complete JSON object
            json_str = scan_text[start_pos : end_pos + 1]
            try:
                brace_result: dict[str, Any] = json.loads(json_str)
                logger.debug(
                    "Successfully extracted JSON using balanced brace matching"
                )
                return brace_result, None
            except json.JSONDecodeError:
                # Skip nested positions inside this failed span
                skip_until = end_pos

    except Exception as e:
        logger.debug(f"Error during balanced brace JSON extraction: {e}")

    return None, scan_text


def salvage_envelope(text: str) -> dict[str, Any] | None:
    """Strategy 4: read the known reply keys out of text that holds no parseable object.

    *text* is the unparsed text ``_recover`` hands on, never the raw reply. Returns the
    envelope keys found (``message``, ``intent``, ``confidence``, ``reasoning``,
    ``selected_transition``, ``extracted_data``), the last occurrence of each, or ``None``
    when no meaningful key is left. It is a regex read, not an object the model wrote:
    a caller whose keys are free must use ``recover_json_object``. Never raises.
    """
    try:
        closing_index = _match_brace_partners(
            text, [m.start() for m in re.finditer(r"\{", text)]
        )
        # Simple string values. `intent` rides the same last-match-wins loop:
        # without it a recoverable classification intent in garbled text
        # degrades to `fallback_intent`.
        string_keys = ("message", "selected_transition", "reasoning", "intent")

        extracted: dict[str, Any] = {}

        for key in string_keys:
            # Prefer the LAST match: a <think> trace often quotes these keys
            # before the real JSON, and the trailing occurrence is the
            # authoritative value. The value pattern is escape-aware (an `\"`
            # does not end it) and unrolled, so an unclosed value stays linear.
            matches = re.findall(
                rf'"{key}"\s*:\s*"([^"\\]*(?:\\.[^"\\]*)*)"', text, re.DOTALL
            )
            if matches:
                extracted[key] = _decode_json_string_prefix(matches[-1] + '"')[0]

        # `confidence` is an UNQUOTED number, read separately, last match wins.
        # The pattern consumes a FULL numeric token (sign, fraction AND
        # exponent), so `1e-3` is 0.001 and never cut to "1" -> 1.0. The
        # negative lookahead `(?![0-9.eE])` rejects a malformed token ("1.2.3",
        # "1e") outright instead of capturing a prefix of it.
        confidence_matches = re.findall(
            r'"confidence"\s*:\s*(-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)(?![0-9.eE])',
            text,
        )
        if confidence_matches:
            try:
                extracted["confidence"] = float(confidence_matches[-1])
            except ValueError:
                pass

        # For extracted_data, find the key and then use balanced braces
        ed_match = re.search(r'"extracted_data"\s*:\s*\{', text)
        if ed_match:
            # The object's closing brace is the one Strategy 3 matches
            # (`closing_index`, string/escape aware, over the same text).
            brace_start = text.index("{", ed_match.start())
            end_pos = closing_index.get(brace_start)
            if end_pos is not None:
                try:
                    extracted["extracted_data"] = json.loads(
                        text[brace_start : end_pos + 1]
                    )
                except json.JSONDecodeError:
                    extracted["extracted_data"] = {}

        # `intent` and `confidence` are AUXILIARY keys: free text that merely
        # mentions one must not become a dict (a lenient all-optional schema
        # would build a partial model from a stray `"confidence": 0.8`).
        # Keep a lone auxiliary key ONLY when a PRIMARY payload key is present
        # IN THE TEXT (message, selected_transition, value, extracted_data) or
        # the OTHER member of the intent/confidence pair is. A counterpart key
        # that is present but malformed (`"confidence": 1.2.3`) still counts,
        # so a recoverable intent survives.
        def _key_present_in_text(key: str) -> bool:
            return re.search(rf'"{key}"\s*:', text) is not None

        _primary_present = any(
            _key_present_in_text(k)
            for k in ("message", "selected_transition", "value", "extracted_data")
        )
        if not _primary_present:
            if "intent" in extracted and not _key_present_in_text("confidence"):
                extracted.pop("intent", None)
            if "confidence" in extracted and not _key_present_in_text("intent"):
                extracted.pop("confidence", None)

        # Return only structurally meaningful keys: those of data extraction,
        # classification (intent, confidence) and response generation.
        meaningful_keys = {
            "selected_transition",
            "extracted_data",
            "message",
            "reasoning",
            "intent",
            "confidence",
        }
        if extracted and (meaningful_keys & extracted.keys()):
            logger.debug(
                f"Extracted JSON using regex fallback: {list(extracted.keys())}"
            )
            return extracted
        elif extracted:
            logger.debug(
                f"Regex fallback found only auxiliary keys {list(extracted.keys())}, treating as failed"
            )

    except Exception as e:
        logger.debug(f"Regex fallback extraction failed: {e}")

    return None
