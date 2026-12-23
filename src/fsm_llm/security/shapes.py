"""Layer 2 detectors of the forbidden-context-entry filter: value shapes.

`_looks_like_credential_value` and the helpers it calls. The tables they read
are in `shape_data.py`."""

from __future__ import annotations

import math
import re
from urllib.parse import unquote

from .shape_data import (
    _AUTH_SCHEME_WORDS,
    _CREDENTIAL_VALUE_CHARSET_RE,
    _CREDENTIAL_VALUE_PREFIXES,
    _IDENTIFIER_NOUN_VOCABULARY,
    _MIN_CREDENTIAL_VALUE_ENTROPY,
    _MIN_CREDENTIAL_VALUE_LENGTH,
    _NAME_TOKEN_SPLIT_RE,
    _PATH_SEGMENT_TRIGGER,
    _PATH_VALUE_RE,
    _PEM_PREFIX,
    _PUBLISHED_CREDENTIAL_PREFIXES,
    _SHORT_PREFIX_FORBIDDEN_RE,
    _SHORT_PREFIX_MAX_CHARS,
    _SHORT_PREFIX_MIN_VALUE_CHARS,
    _ULID_VALUE_RE,
    _UUID_VALUE_RE,
    _VALUE_SCAN_LIMIT,
)

# A colon-bearing value is split on the LAST colon and its tail judged; only `<label>:<pure hex>` is kept. Do NOT use a digest-length set (truncated digests exist) or add `:` to the charset (strips `cache_key: "sha256:..."`).
_PURE_HEX_RE = re.compile(r"^[0-9a-f]+$", re.IGNORECASE)


def _colon_composite_tail(stripped: str) -> str | None:
    """The credential-bearing tail of a ``<prefix>:<tail>`` value, or ``None``.

    Returns ``None`` when *stripped* carries no colon, and when the value is
    the ``<label>:<hex digest>`` integrity shape. NEVER logs *stripped*.
    Never raises for any EXACT ``str`` *stripped*, which is all it is ever
    given: the one type check is in :func:`_looks_like_credential_value`. Do
    not widen the claim or repeat the guard here.
    """
    if ":" not in stripped:
        return None
    tail = stripped.rsplit(":", 1)[1]
    if _PURE_HEX_RE.match(tail):
        return None
    return tail


def _shannon_entropy(text: str) -> float:
    """Bits of Shannon entropy per character of *text*.

    Never raises for any EXACT ``str`` *text* (see :func:`_looks_like_credential_value`).
    """
    if not text:
        return 0.0
    counts: dict[str, int] = {}
    for character in text:
        counts[character] = counts.get(character, 0) + 1
    total = len(text)
    entropy = 0.0
    for count in counts.values():
        probability = count / total
        entropy -= probability * math.log2(probability)
    return entropy


# One charset/shape rule, do NOT re-split it: unwrap transport syntax once before judging, require positive path evidence (never a bare `count("/") >= 3`), and keep the 24-character floor (22 to 13 measured 4 to 22% over-strip).
# Accepted gaps are disclosed, not fixed: do NOT widen the UUID/ULID carve-out to dotted identifiers (fail-open class) or add digest names (`sha256`, `md5`) to `_CRYPTO_KEY_QUALIFIERS` (zero gain, pure over-strip).
def _normalise_credential_value(stripped: str) -> str:
    """Unwrap transport syntax from *stripped*, returning the payload to judge.

    Two normalisations, applied in this order and at most once each:
    percent-decoding, then `<auth-scheme> <credential>` unwrapping. A value
    carrying neither is returned unchanged. The result is never longer than the
    input, so the ``_VALUE_SCAN_LIMIT`` bound still holds. NEVER logs
    *stripped*. Never raises for any EXACT ``str`` *stripped* (see
    :func:`_looks_like_credential_value`).
    """
    if "%" in stripped:
        # `errors="ignore"` DROPS undecodable bytes rather than substituting
        # U+FFFD, which keeps the result inside the credential charset. That is
        # the fail-CLOSED direction (S-2): a mangled escape must not buy a KEEP.
        stripped = unquote(stripped, errors="ignore")
    fields = str.split(stripped)
    if len(fields) == 2 and str.lower(fields[0]) in _AUTH_SCHEME_WORDS:
        stripped = fields[1]
    return stripped


def _generic_shape_is_credential(text: str) -> bool:
    """The generic shape arm: length, charset, character-class mix, entropy.

    Vocabulary-free by construction: it reads only the shape of *text*. It is
    separate from :func:`_looks_like_credential_value` because ``_is_path_shaped``
    asks the same question of a path's individual segments, and two copies of a
    security threshold would be a defect. NEVER logs *text*. Never raises for any
    EXACT ``str`` *text* (see :func:`_looks_like_credential_value`).
    """
    if len(text) < _MIN_CREDENTIAL_VALUE_LENGTH:
        return False
    if not _CREDENTIAL_VALUE_CHARSET_RE.match(text):
        return False
    # A credential mixes character classes; human-readable identifiers
    # (`checkout.button.submit`, `idx_users_email`, `region-eu-central-1`) are
    # overwhelmingly single-case. Require at least two of lower/upper/digit.
    classes = 0
    if any(character.islower() for character in text):
        classes += 1
    if any(character.isupper() for character in text):
        classes += 1
    if any(character.isdigit() for character in text):
        classes += 1
    if classes < 2:
        return False
    return _shannon_entropy(text) >= _MIN_CREDENTIAL_VALUE_ENTROPY


def _is_path_shaped(stripped: str) -> bool:
    """True if *stripped* is an object-storage / filesystem path.

    A trigger (file extension, or four-plus `/`-separated fields) is necessary
    but NOT sufficient: the carve-out applies only when no individual segment is
    itself credential material. NEVER logs *stripped*. Never raises for any
    EXACT ``str`` *stripped* (see :func:`_looks_like_credential_value`).
    """
    if "/" not in stripped:
        return False
    segments = stripped.split("/")
    # Segment count first, THEN the regex: `_PATH_VALUE_RE` backtracks on slash-and-dot-heavy input (~490us against ~46us); do NOT swap these back.
    triggered = (
        len(segments) >= _PATH_SEGMENT_TRIGGER
        or _PATH_VALUE_RE.match(stripped) is not None
    )
    if not triggered:
        return False
    return not any(_generic_shape_is_credential(segment) for segment in segments)


# Run outputs have their own prefix judge: do NOT use the prompt-side prefix test for them (it dropped `Asia/Tokyo` and `sk-SK`) and do NOT tighten that test to this rule (it stays fail-closed).
def _is_output_credential(value: str) -> bool:
    """True if *value* is PEM armour or a credential under a published vendor prefix.

    The judge of ``names.has_credential_prefix``. The prefix matches in its published case;
    a prefix of at most ``_SHORT_PREFIX_MAX_CHARS`` characters also needs a value of at least
    ``_SHORT_PREFIX_MIN_VALUE_CHARS`` characters with no whitespace or ``/`` after it. NEVER
    logs *value*. Never raises for any EXACT ``str`` *value*.
    """
    sample = value[:_VALUE_SCAN_LIMIT]
    if sample.lstrip().lower().startswith(_PEM_PREFIX):
        return True
    unwrapped = _normalise_credential_value(sample.strip())
    for prefix in _PUBLISHED_CREDENTIAL_PREFIXES:
        if not unwrapped.startswith(prefix):
            continue
        if len(prefix) > _SHORT_PREFIX_MAX_CHARS or (
            len(unwrapped) >= _SHORT_PREFIX_MIN_VALUE_CHARS
            and not _SHORT_PREFIX_FORBIDDEN_RE.search(unwrapped, len(prefix))
        ):
            return True
    return False


def _looks_like_credential_value(value: object, name: str = "") -> bool:
    """Return True if *value* has the SHAPE of credential material.

    This is layer 2 of the context-key security filter and it is only ever
    consulted for a key whose NAME layer 1 left ambiguous (see
    :func:`is_forbidden_context_entry`). It reads the value's shape (charset,
    character-class mix, length and Shannon entropy, plus published vendor
    prefixes and PEM armour), never its meaning.

    Non-``str`` values are never credentials by this test: an ``int``, ``bool``
    or ``float`` cannot carry key material, and containers are recursed into by
    the callers rather than inspected here. A ``str`` SUBCLASS is credential
    material fail-CLOSED and is never inspected (see the comment at the
    type check).

    *name* is the context key the value was stored under, and is read by ONE
    rule only: the fail-closed UUID/ULID identifier-noun carve-out. It defaults
    to ``""``, which is the fail-closed direction: a caller that supplies no name
    gets no carve-out. It is read through the unbound ``str.lower``, so a hostile
    ``str`` subclass cannot hook it; a non-``str`` *name* is blanked to ``""``
    first, the same fail-closed direction.

    NEVER logs *value* and never re-raises with it attached. Never raises, for
    ANY *value* and ANY *name* of ANY type, including hostile ``str``
    subclasses of either. Inspects at most ``_VALUE_SCAN_LIMIT`` leading
    characters, so cost is bounded regardless of how large the context value is.
    """
    if not isinstance(value, str):
        return False

    # EXACT `str` only, and fail CLOSED on a subclass (its methods run arbitrary code): do NOT use unbound slicing instead, it would keep a subclass that hides its payload from `str`.
    # This one guard makes the helpers below raise-proof for an exact `str` only: do NOT repeat it in each helper or widen their "never raises" claims.
    if type(value) is not str:
        return True

    sample = value[:_VALUE_SCAN_LIMIT]
    lowered = sample.lstrip().lower()

    # PEM armour first: it is the one credential shape that legitimately
    # contains whitespace, so the whitespace rejection below would lose it.
    if lowered.startswith(_PEM_PREFIX):
        return True

    # Unwrapping runs BEFORE the vendor-prefix test so `Bearer sk_live_...` reaches the enumerated arm.
    stripped = _normalise_credential_value(sample.strip())

    # Published vendor prefixes (enumerated arm). This is tested BEFORE the
    # length floor on purpose: a self-identifying vendor prefix is conclusive
    # regardless of how short the credential is, and several real formats sit
    # under the floor -- an AWS access key id (`AKIA...`) is exactly 20
    # characters. Ordering these the other way round leaked all three.
    if stripped.lower().startswith(_CREDENTIAL_VALUE_PREFIXES):
        return True

    # Colon composites: AFTER the vendor-prefix test (a prefixed credential is conclusive whole) and BEFORE the length floor (the tail is shorter than the whole).
    composite_tail = _colon_composite_tail(stripped)
    if composite_tail is not None:
        stripped = composite_tail

    # Generic arm. Everything below here is shape, not vocabulary.
    if not _generic_shape_is_credential(stripped):
        return False
    # The UUID/ULID carve-out is name-conditioned and fail-closed: do NOT drop the vocabulary test to make it unconditional (measured to leak).
    if _UUID_VALUE_RE.match(stripped) or _ULID_VALUE_RE.match(stripped):
        # No `if name` short-circuit here: `bool(name)` runs a subclass's `__len__`/`__bool__` (a latent raise site); do NOT restore it as an optimisation.
        # `isinstance`, not `type(name) is str`: a non-`str` name is blanked (fail closed, a UUID value strips) while a subclass name keeps its carve-out through unbound `str.lower`.
        if not isinstance(name, str):
            name = ""
        tokens = _NAME_TOKEN_SPLIT_RE.split(str.lower(name))
        if any(token in _IDENTIFIER_NOUN_VOCABULARY for token in tokens):
            return False
    # Positive path evidence: do NOT restore the bare `stripped.count("/") >= 3` (base64 emits slash runs, and that test handed `mailer_key` to the prompt).
    if _is_path_shaped(stripped):
        return False

    return True
