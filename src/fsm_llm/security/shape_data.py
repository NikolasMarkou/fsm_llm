"""Layer 2 data of the forbidden-context-entry filter: value-shape tables.

Limits, known credential prefixes, identifier vocabulary and the regexes the
detectors in `shapes.py` read, with the reasoning that shaped them."""

from __future__ import annotations

import re

# ==============================================================
# LAYER 2 -- VALUE SHAPE
# ==============================================================
# `*_key` names are not separable by name, so the value decides: do NOT run this layer for every context key (large over-strip), delete the prefix list (it alone catches credentials under the 24-character floor) or log a value.

# Only this many leading characters of a value are inspected. A context value can
# be arbitrarily large (a pasted document, a base64 image) and this runs on every
# prompt build with the per-conversation lock held; entropy over a megabyte is a
# DoS, and a credential is never longer than this.
_VALUE_SCAN_LIMIT = 512

# Below this length a string cannot carry enough entropy to be key material, and
# above it the false-positive risk from ordinary identifiers collapses.
_MIN_CREDENTIAL_VALUE_LENGTH = 24

# Shannon entropy floor in bits per character. Random base64 measures ~5.0,
# random hex ~4.0; dotted human identifiers (`checkout.button.submit`) and
# snake_case names measure well below 3.0.
_MIN_CREDENTIAL_VALUE_ENTROPY = 3.0

# Published, vendor-fixed credential prefixes. Sourced from each vendor's own key
# format documentation. ENUMERATED AND INCOMPLETE BY CONSTRUCTION -- see the
# block above; the class claim rests on the generic arm, not on this list.
_CREDENTIAL_VALUE_PREFIXES = (
    "sk_live_",
    "sk_test_",
    "pk_live_",
    "rk_live_",
    "rk_test_",
    "whsec_",
    "sk-ant-",
    "sk-proj-",
    "sk-",
    "shpat_",
    "shpss_",
    "ghp_",
    "gho_",
    "ghu_",
    "ghs_",
    "ghr_",
    "github_pat_",
    "glpat-",
    "xoxb-",
    "xoxp-",
    "xoxa-",
    "xoxs-",
    "xapp-",
    "akia",
    "asia",
    "aiza",
    "ya29.",
    "sg.",
    "nrak-",
    "rzp_live_",
    "rzp_test_",
    "dop_v1_",
    "doo_v1_",
    "dor_v1_",
    "eyj",
    "1//0",
    "eaaa",
    "pat-na",
    "key-",
    "npm_",
    "figd_",
    "sl.u.",
    "hf_",
    "r8_",
    "gsk_",
)

# The same prefixes in the case their vendors publish, for the judge of run outputs
# (`shapes._is_output_credential`): only the listed ones are not lowercase. A short prefix
# is also the start of ordinary text (`sk-SK`), so it needs a credential-sized value.
_PUBLISHED_PREFIX_CASE = {
    "akia": "AKIA",
    "asia": "ASIA",
    "aiza": "AIza",
    "sg.": "SG.",
    "nrak-": "NRAK-",
    "eyj": "eyJ",
    "eaaa": "EAAA",
}
_PUBLISHED_CREDENTIAL_PREFIXES = tuple(
    _PUBLISHED_PREFIX_CASE.get(prefix, prefix) for prefix in _CREDENTIAL_VALUE_PREFIXES
)
_SHORT_PREFIX_MAX_CHARS = 4
_SHORT_PREFIX_MIN_VALUE_CHARS = 20
_SHORT_PREFIX_FORBIDDEN_RE = re.compile(r"[\s/]")

# PEM / PKCS armour. Multi-line and space-bearing, so it must be tested BEFORE
# the whitespace rejection in `shapes.py`.
_PEM_PREFIX = "-----begin"

# The UUID/ULID carve-out is name-conditioned and fail-closed (an unlisted name strips): do NOT make it unconditional (leaked the holdout's UUID credentials), add vendor denylists or split UUID from ULID.

# Canonical UUID.
_UUID_VALUE_RE = re.compile(
    r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$", re.IGNORECASE
)

# ULID (Crockford base32, 26 chars) -- the other standard opaque request id.
_ULID_VALUE_RE = re.compile(r"^[0-9A-HJKMNP-TV-Z]{26}$")

# The identifier nouns that earn the carve-out above. Authored before any
# disposition was measured.
# Do NOT split these nouns by polarity (measured: 4 new over-strips, and the read site is a disjunction), extend, shrink, delete the carve-out or make it unconditional: the predicate is wrong, not the list.
_IDENTIFIER_NOUN_VOCABULARY = frozenset(
    {
        "idempotency",
        "dedup",
        "dedupe",
        "partition",
        "trace",
        "correlation",
        "request",
        "tenant",
        "shard",
        "lease",
        "span",
        "replay",
        "cursor",
        "batch",
        "job",
        "run",
        "session",
    }
)

# Names are matched token-wise, not by substring: `session_key` matches and
# `obsession_key` does not.
_NAME_TOKEN_SPLIT_RE = re.compile(r"[^a-z0-9]+")

# Object-storage / filesystem paths. `/` cannot simply be dropped from the
# credential charset below, because standard (non-url-safe) base64 uses it, so
# paths need an explicit carve-out instead. `s3_key`, `blob_key`, `object_key`
# and `upload_key` hold paths and are ordinary application data.
# This regex is only the TRIGGER for the path carve-out, never the whole of it:
# see `_is_path_shaped` in `shapes.py` for why an extension is not
# sufficient evidence on its own.
_PATH_VALUE_RE = re.compile(r"^[^\s]*/[^\s]*\.[A-Za-z0-9]{1,6}$")

# `<n>` or more `/`-separated fields is the other path trigger. Pulled out of
# the expression it used to be inlined in so the two triggers read as one rule.
_PATH_SEGMENT_TRIGGER = 4

# The charset a credential value is drawn from: base64 / base64url / base32 / hex
# plus the separators vendors use. Anything outside it (a space, `#`, `:`, `@`)
# means the value is structured application data, not a secret. Values that
# merely WRAP a credential in transport syntax are normalised into this charset
# by `_normalise_credential_value` before the test, rather than being dismissed.
_CREDENTIAL_VALUE_CHARSET_RE = re.compile(r"^[A-Za-z0-9+/=_.\-]+$")

# HTTP authentication scheme words (RFC 7235 / the IANA registry, plus the
# non-registered spellings that appear in the wild). A value of the form
# `<scheme> <credential>` is a credential wearing an `Authorization` header's
# wire syntax, not a sentence. DATA, not control flow: one word per line.
# Do NOT replace this set with a head-shape test (over-strip breached its bound), delete it alone (it also keeps `<Noun> <UUID>` away from `_IDENTIFIER_NOUN_VOCABULARY`), add scheme words or skip the unwrap for a UUID tail (4 security regressions).
_AUTH_SCHEME_WORDS = frozenset(
    {
        "apikey",
        "basic",
        "bearer",
        "concealed",
        "digest",
        "dpop",
        "gnap",
        "hmac",
        "hoba",
        "jwt",
        "mac",
        "mutual",
        "negotiate",
        "ntlm",
        "oauth",
        "privatetoken",
        "scram-sha-1",
        "scram-sha-256",
        "signature",
        "ssws",
        "token",
        "vapid",
    }
)
