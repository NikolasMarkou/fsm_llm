"""Key-name decisions: the internal-prefix test and `is_forbidden_context_entry`.

`has_internal_prefix` is the one internal-key test; `is_forbidden_context_entry`
is the one secret-looking-entry decision, with the name-scan data of layer 2,
the policy-suffix value judge and the container walk it needs."""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable
from functools import partial

from .patterns import (
    _KEY_TRIGGER,
    _PASSWORD_POLICY_SUFFIXES,
    _PLAIN_WORD_END,
    _SAFE_TOKEN_QUALIFIERS,
    _SEP_RUN,
    _TOKEN_TRIGGER,
    _WORD_END,
    COMPILED_FORBIDDEN_CONTEXT_PATTERNS,
)
from .shape_data import _VALUE_SCAN_LIMIT
from .shapes import _is_output_credential, _looks_like_credential_value

# --------------------------------------------------------------
# Internal Context Key Prefixes
# --------------------------------------------------------------

INTERNAL_KEY_PREFIXES = ["_", "system_", "internal_", "__"]


# The one internal-prefix test: never re-inline `key.startswith(...)` or copy the prefix list (five uncased copies let `SYSTEM_foo` through).
def has_internal_prefix(key: str, prefixes: Iterable[str] | None = None) -> bool:
    """Return True if ``key`` carries an internal context-key prefix.

    Matching is CASE-INSENSITIVE: ``SYSTEM_foo`` and ``Internal_x`` are
    internal keys just as ``system_foo`` and ``internal_x`` are.

    Args:
        key: The context key to test.
        prefixes: Prefixes to test against. Defaults to
            :data:`INTERNAL_KEY_PREFIXES`. Callers with a configurable
            prefix list (e.g. ``PromptConfig.internal_key_prefixes``) pass
            their own; the case-folding rule is applied either way.

    Returns:
        True if the key should be treated as internal (and therefore hidden
        from user-visible data and from LLM prompts). Never raises for any
        ``str`` *key*, including a hostile subclass.
    """
    if prefixes is None:
        prefixes = INTERNAL_KEY_PREFIXES
    # Unbound `str.lower`, never `key.lower()`: a `str` subclass overriding `.lower` ran arbitrary code here; do NOT re-bind either call.
    lowered = str.lower(key)
    return any(lowered.startswith(str.lower(prefix)) for prefix in prefixes)


# Names for which layer 2 is consulted: a `key`/`keys` trigger that layer 1 did
# not already resolve. The concatenated form is INCLUDED on purpose -- `passkey`
# is a credential and `monkey_species` is not, and it is the VALUE that separates
# them, which is the whole point of this layer.
_VALUE_SCAN_NAME_RE = re.compile(
    rf"(?:^|.*[\W_])[a-z0-9]*{_SEP_RUN}{_KEY_TRIGGER}{_WORD_END}", re.IGNORECASE
)

# Genuinely ambiguous credential abbreviations that contain no `key` substring at
# all, so no `key`-shaped pattern can structurally reach them. These are NOT
# stripped on the name -- `pk`/`sk` are DynamoDB partition/sort keys as often as
# they are secret/public keys -- they are merely referred to layer 2, which
# decides on the value. This is the clearest single case of the value separating
# what the name cannot.
_AMBIGUOUS_CREDENTIAL_ABBREVIATIONS = frozenset(
    {"sk", "pk", "mk", "dk", "ek", "psk", "skey", "ckey", "privkey", "seckey"}
)

# Names whose TOKEN arm the value decides instead of an unconditional strip (`billed_tokens` is kept); the set of names is the old layer-1 one, unchanged.
_TOKEN_VALUE_SCAN_NAME_RE = re.compile(
    rf"(?!(?:(?:{_SAFE_TOKEN_QUALIFIERS}){_SEP_RUN})+{_TOKEN_TRIGGER}{_PLAIN_WORD_END})"
    rf"(?:^|.*[\W_])[a-z0-9]+{_SEP_RUN}{_TOKEN_TRIGGER}{_WORD_END}",
    re.IGNORECASE,
)


# Credential terms match only as whole `[\W_]`-delimited segments: do NOT drop the anchors to catch `dbpass`/`userpin` (re-opens `shipping`, `passenger`); numbers are not exempt (a PIN is an int).
# A policy-suffix name keeps only a value that cannot be credential material: do NOT make the tail name-only again or apply the acronym split to layer 1 (unmeasured there).
_CREDENTIAL_NAME_TERMS = (
    r"passwd|pwd|pass|passcode|passphrase|pin|otp|mfa[\W_]?code|cvv|cvc|ssn"
    r"|credit[\W_]?card|card[\W_]?number|cookie|jwt|bearer|authorization"
    r"|auth[\W_]?header|recovery[\W_]?code"
)
_CREDENTIAL_NAME_HEAD = rf"(?:^|.*[\W_])(?:{_CREDENTIAL_NAME_TERMS})(?:s|\d+)?"
# Matches a credential name whose tail is NOT only policy suffixes.
_CREDENTIAL_NAME_RE = re.compile(
    rf"{_CREDENTIAL_NAME_HEAD}"
    rf"(?!(?:[-_.]?(?:{_PASSWORD_POLICY_SUFFIXES}))+$){_PLAIN_WORD_END}",
    re.IGNORECASE,
)
# Matches every credential name, policy-suffix tails included.
_CREDENTIAL_NAME_ANY_RE = re.compile(
    rf"{_CREDENTIAL_NAME_HEAD}{_PLAIN_WORD_END}", re.IGNORECASE
)
# Upper-case run followed by a capitalised word: `PINCode` -> `PIN_Code`.
_ACRONYM_BOUNDARY = re.compile(r"(?<=[A-Z])(?=[A-Z][a-z])")
# What a policy-suffix credential name may hold: do NOT reopen "any number below 1,000" (kept `cvv_status: 737`) or "any plain letter words" (kept `pin_status: "hunter"`).
_POLICY_TAIL_RE = re.compile(
    rf"{_CREDENTIAL_NAME_HEAD}(?P<tail>(?:[-_.]?(?:{_PASSWORD_POLICY_SUFFIXES}))+)$",
    re.IGNORECASE,
)
# Tail endings that make a number a count (small) or a duration (any size).
_POLICY_TAIL_COUNT_END_RE = re.compile(
    r"(?:^|[-_.])(?:attempts?|retry|retries|count|length|len|min|max|minimum"
    r"|maximum|limit|days?|score|version)$",
    re.IGNORECASE,
)
_POLICY_TAIL_DURATION_END_RE = re.compile(
    r"(?:^|[-_.])(?:age|ttl|timeout|expires[-_.]?in)$", re.IGNORECASE
)
_POLICY_TAIL_MAX_COUNT = 1000
# Closed vocabulary of state/outcome words a policy-suffix value may use.
_POLICY_TAIL_STATE_WORDS = frozenset(
    {
        "enabled", "disabled", "active", "inactive", "on", "off", "true",
        "false", "yes", "no", "set", "unset", "required", "optional",
        "pending", "verified", "expired", "locked", "unlocked", "none",
        # Outcome and consent words already pinned by the step-8 guards
        # (`pass_status: "ok"`, `authorization_status: "approved"`,
        # `cookie_banner: "shown"`, `cookie_settings: "accept all"`).
        "ok", "approved", "denied", "rejected", "accepted", "declined",
        "shown", "hidden", "sent", "failed", "passed", "complete",
        "completed", "blocked", "allowed", "valid", "invalid", "accept",
        "reject", "all", "only", "necessary", "essential",
        # Delivery channels (`mfa_code_sent: "sms"`).
        "sms", "email", "voice", "push",
    }
)  # fmt: skip
_POLICY_TAIL_WORD_SPLIT = re.compile(r"[ _-]")
_POLICY_TAIL_WORD_VALUE_MAX_CHARS = 40
_ISO_DATE_RE = re.compile(
    r"\d{4}-\d{2}-\d{2}"
    r"(?:[T ]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:?\d{2})?)?",
    re.ASCII,
)


def _token_value_is_credential(value: object, name: str = "") -> bool:
    """Layer-2 verdict for the TOKEN arm: is *value* credential material?

    Differs from :func:`_looks_like_credential_value` in its DEFAULT, and only
    in that. The token arm's safe space is dominated by metering counts, so a
    numeric value is decisive evidence AGAINST a credential; everything that is
    not a number and not a string is decided fail-CLOSED, so a name-only caller
    (``value=None``) strips.

    The value cannot separate every case: a pagination cursor can look exactly like
    a bearer token, so such names are exempted by NAME in
    ``_SAFE_TOKEN_QUALIFIERS``.

    NEVER logs *value*. Never raises, for ANY *value* and ANY *name* of ANY
    type: it delegates to :func:`_looks_like_credential_value`, so it
    inherits that function's guards and nothing else.
    """
    # A number cannot carry key material. `bool` is an `int` subclass and is
    # covered here on purpose: `True` carries no material either.
    if isinstance(value, (bool, int, float)):
        return False
    # `None`, `bytes`, dicts, lists and every other type: fail CLOSED. This is
    # what preserves the pre-layer posture for a name-only caller, which gets
    # `value=None` and therefore the old unconditional strip.
    if not isinstance(value, str):
        return True
    return _looks_like_credential_value(value, name)


def _policy_tail_scalar_is_credential(value: object, tail: str) -> bool:
    """Scalar half of :func:`_policy_tail_value_is_credential` (no containers)."""
    if value is None or isinstance(value, bool):
        return False
    if isinstance(value, (int, float)):
        if _POLICY_TAIL_DURATION_END_RE.search(tail):
            return False
        if _POLICY_TAIL_COUNT_END_RE.search(tail):
            return not abs(value) < _POLICY_TAIL_MAX_COUNT
        return True
    if type(value) is not str or len(value) > _POLICY_TAIL_WORD_VALUE_MAX_CHARS:
        return True
    if _ISO_DATE_RE.fullmatch(value):
        return False
    words = _POLICY_TAIL_WORD_SPLIT.split(str.lower(value))
    return not all(word in _POLICY_TAIL_STATE_WORDS for word in words)


def _policy_tail_value_is_credential(value: object, tail: str) -> bool:
    """Is *value* credential material under a policy-suffix credential name
    whose policy tail is *tail* (``"_status"`` for ``pin_status``)?

    Contract:
        - KEEP (False): ``None``; a ``bool``; a number when *tail* ends in a
          duration suffix (``age``, ``ttl``, ``timeout``, ``expires_in``) or
          ends in a count suffix and is below ``_POLICY_TAIL_MAX_COUNT`` in
          magnitude; an exact ``str`` of at most 40 chars that is an ISO date
          or whose every word is in ``_POLICY_TAIL_STATE_WORDS``; a ``dict``
          (the walker then filters its keys by their own names); a
          ``list``/``tuple`` whose every element is a ``dict`` or a scalar
          this rule keeps.
        - Everything else is True (strip): other numbers, digit or letter
          strings outside the word set, ``str`` subclasses, nested lists,
          other types.
        - Never raises; never calls anything on a ``str`` subclass value.
    """
    if isinstance(value, dict):
        return False
    if isinstance(value, (list, tuple)):
        return not all(
            isinstance(item, dict)
            or (
                not isinstance(item, (list, tuple))
                and not _policy_tail_scalar_is_credential(item, tail)
            )
            for item in value
        )
    return _policy_tail_scalar_is_credential(value, tail)


_CAMEL_BOUNDARY = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")

# Bounds of the key-arm container judge below. A context value can be arbitrarily
# large and this runs on every prompt build with the per-conversation lock held.
_CONTAINER_NODE_BUDGET = 256
_CONTAINER_MAX_DEPTH = 16


# Judge the string leaves of a container and fail closed: do NOT strip every container under an ambiguous key (over-strips `order_key: [...]`), loosen the exact-`str` leaf rule or apply this to the token arm.
def _key_value_is_credential(value: object, name: str) -> bool:
    """Layer-2 verdict for the key arm: does *value* hold credential material?

    Interface contract:
        - ``value``: any object. An exact or subclassed ``str`` is judged by
          :func:`_looks_like_credential_value`. A ``bytes``/
          ``bytearray`` is judged on its first ``_VALUE_SCAN_LIMIT`` bytes decoded
          as latin-1, read through ``memoryview`` so a subclass cannot hook it.
          A ``list``/``tuple``/``set``/``frozenset``/``dict`` (dict VALUES; its
          keys are filtered by the walkers) is walked for string and bytes
          leaves. Every other type is KEPT (False).
        - ``name``: the context key, forwarded to the leaf judge.
        - Returns True when any leaf is credential-shaped, or when the walk
          cannot finish: more than ``_CONTAINER_NODE_BUDGET`` nodes, deeper than
          ``_CONTAINER_MAX_DEPTH``, a reference cycle, or any exception.
        - Never raises; never logs or returns *value*.
    """
    return _any_leaf(value, partial(_looks_like_credential_value, name=name))


def has_credential_prefix(value: object) -> bool:
    """True if a string or bytes leaf of *value* is PEM armour or has a published vendor prefix.

    Interface contract (callers: ``runtime.filtering.visible_outputs``):
        - ``value``: any object, walked as in :func:`_key_value_is_credential` (same
          leaves, same bounds). Only PEM armour and the enumerated prefixes count, by
          ``shapes._is_output_credential`` (published case, short prefixes need a
          credential-sized value): a UUID, a hex digest, a base64 run or ``Asia/Tokyo``
          is False.
        - A ``str`` subclass leaf (a ``str`` Enum) is judged by its ``str`` value.
          Fails closed (True) when the walk cannot finish. Never raises; never logs
          or returns *value*.
    """
    return _any_leaf(value, lambda leaf: _is_output_credential(str.__str__(leaf)))


def _any_leaf(value: object, judge: Callable[[str], bool]) -> bool:
    """True if *judge* holds for a string leaf of *value*, or the walk cannot finish."""
    try:
        budget = [_CONTAINER_NODE_BUDGET]
        return _walk_for_credential(value, judge, 0, set(), budget)
    except Exception:
        return True


def _walk_for_credential(
    value: object,
    judge: Callable[[str], bool],
    depth: int,
    active: set[int],
    budget: list[int],
) -> bool:
    """Recursive half of :func:`_any_leaf` (raises are caught there)."""
    budget[0] -= 1
    if budget[0] < 0:
        return True
    if isinstance(value, str):
        return judge(value)
    if isinstance(value, (bytes, bytearray)):
        raw = bytes(memoryview(value)[:_VALUE_SCAN_LIMIT])
        return judge(raw.decode("latin-1"))
    if isinstance(value, (list, tuple, set, frozenset, dict)):
        if depth >= _CONTAINER_MAX_DEPTH or id(value) in active:
            return True
        active.add(id(value))
        try:
            items = value.values() if isinstance(value, dict) else value
            for item in items:
                if _walk_for_credential(item, judge, depth + 1, active, budget):
                    return True
        finally:
            active.discard(id(value))
    return False


def is_forbidden_context_entry(key: object, value: object = None) -> bool:
    """Return True if this context ENTRY must never reach an LLM prompt.

    The single decision point of the context security filter (prompts, context
    cleaning, redacted logs and events): never re-inline a check. It combines:

    * **Layer 1 (name)** -- ``COMPILED_FORBIDDEN_CONTEXT_PATTERNS``. Decides on
      the name alone and is authoritative in the STRIP direction.
    * **Layer 2 (value)** -- consulted for the two shapes layer 1 leaves open,
      with OPPOSITE defaults because their safe spaces differ:

      - the ambiguous ``<qualifier>_key`` shape plus
        ``_AMBIGUOUS_CREDENTIAL_ABBREVIATIONS`` go to
        :func:`_looks_like_credential_value` and default to KEEP;
      - the non-allowlisted ``<qualifier>_token`` shape goes to
        :func:`_token_value_is_credential` and defaults to STRIP.

      The key arm also judges the string leaves of a list, tuple, set, dict or
      ``bytes`` value (:func:`_key_value_is_credential`, bounded, fail-closed).
      A digit run directly after ``key``/``token``/``secret``/``credential``
      is part of the same name (``key1``, ``private_key2``).

    Args:
        key: The context key. A non-``str`` key carries no name to match; the
            caller is responsible for logging that, since only the caller knows
            whether it is about to build a prompt or write a log line.
        value: The value stored under *key*. Optional so that name-only callers
            keep working, but omitting it makes the ``key`` arm KEEP and the
            ``token`` arm STRIP: ``is_forbidden_context_entry("billed_tokens")``
            is True while ``is_forbidden_context_entry("billed_tokens", 137)``
            is False.

    Returns:
        True if the entry must be stripped or redacted. Never raises, for ANY
        *key* and *value* including hostile ``str`` subclasses of either, and
        never re-raises with the value attached.
    """
    if not isinstance(key, str):
        return False

    if any(pattern.match(key) for pattern in COMPILED_FORBIDDEN_CONTEXT_PATTERNS):
        return True

    # camelCase names are re-tested in snake_case: do NOT widen the patterns to substrings instead (strips `tokenizer`, `secretary`); exact `str` only, `.sub` on a subclass runs its overrides.
    snake_key = _CAMEL_BOUNDARY.sub("_", key) if type(key) is str else key
    if snake_key != key and any(
        pattern.match(snake_key) for pattern in COMPILED_FORBIDDEN_CONTEXT_PATTERNS
    ):
        return True

    # Tested BEFORE the token referral so a name matching both (`pin_token`) gets the stricter verdict; a `bool` keeps a matched name, a policy tail only a non-credential value.
    # A tuple, not a set: hashing a hostile `str` subclass key would dispatch to its `__hash__`; the acronym split is exact-`str` only.
    name_forms: tuple[str, ...] = (key, snake_key)
    if type(key) is str:
        name_forms += (_ACRONYM_BOUNDARY.sub("_", snake_key),)
    if any(_CREDENTIAL_NAME_RE.match(form) for form in name_forms):
        return not isinstance(value, bool)
    if any(_CREDENTIAL_NAME_ANY_RE.match(form) for form in name_forms):
        # The value is kept if it clears the rule under some form's tail
        # (`pinMaxAge` parses only in its snake form); no parseable policy
        # tail fails closed.
        for form in name_forms:
            tail_match = _POLICY_TAIL_RE.match(form)
            if tail_match is None:
                continue
            if not _policy_tail_value_is_credential(value, tail_match["tail"]):
                return False
        return True

    # The TOKEN referral comes before the key arm: a name matching both (`foo_key_token`) must get the stricter, fail-closed default; do not reorder.
    if _TOKEN_VALUE_SCAN_NAME_RE.match(key):
        return _token_value_is_credential(value, key)

    if value is None:
        return False

    # Unbound `str.lower`, not `key.lower()`: read a subclass key's buffer here; failing closed on every `str` subclass KEY would strip unrelated names wholesale.
    lowered_key = str.lower(key)
    if not (
        lowered_key in _AMBIGUOUS_CREDENTIAL_ABBREVIATIONS
        or _VALUE_SCAN_NAME_RE.match(key)
    ):
        return False

    # Containers and bytes are judged by their string leaves (`_key_value_is_credential`).
    return _key_value_is_credential(value, key)
