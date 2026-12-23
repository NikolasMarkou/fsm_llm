"""Layer 1 of the forbidden-context-entry filter: the key-NAME regexes, as data.

`FORBIDDEN_CONTEXT_PATTERNS` and the fragments it is built from, with the
reasoning that shaped them. The decisions are made in `names.py`."""

from __future__ import annotations

import re

# --------------------------------------------------------------
# Forbidden Context Entry Filter
# --------------------------------------------------------------

# Every term ends in an explicit boundary, NEVER a bare `.*`: over-match strips user data (`passwordless_login`), under-match leaks plurals (`secrets`); re-check the adversarial negatives on any change.
# The password suffix list is an ALLOWLIST, so an unrecognized suffix strips: do NOT invert it into a denylist of secret suffixes (fails open on `password_pepper`, `password_raw`).
# The lookahead covers the WHOLE remainder: tokens are complete words, never prefixes (`retr` kept `password_retrieval`), and the `+$` anchor stays (without it one infix token keeps `password_reset_hash`).
# Add a suffix token only if it cannot name a credential as the WHOLE suffix: `url`, `text`, `code`, `value`, `link`, `hint` and `confirmation` were probed and refused; re-run the probe first.
_PASSWORD_POLICY_SUFFIXES = (
    "less|reset|policy|policies|strength|expiry|expires|expiration|expired"
    "|require|required|requirement|requirements|rule|rules|support|supported"
    "|enable|enabled|disable|disabled|change|changed|update|updated|last"
    "|attempt|attempts|retry|retries|length|min|max|minimum|maximum"
    "|complexity|valid|validation|mismatch|manager|strategy|age|status|count"
    "|error|errors|help|instruction|instructions|setup|setting|settings"
    "|flow|login|day|days|meter|screen|page|banner|notice|reminder"
    # Notification-status tokens (`password_reset_email_sent`). `email` here
    # means an email ADDRESS or a sent-notification flag, never a credential.
    # `link` is deliberately NOT in this group: a `password_reset_link` embeds
    # the reset token, so it is a credential-bearing value and must strip.
    "|email|mail|sent|notification|notified|warning|enforced"
    # Temporal/ordinal/numeric METADATA group. Every word here is safe as a
    # WHOLE suffix on its own (`password_at`, `password_score` cannot name a
    # credential), which is the test each candidate had to pass. This group is what
    # keeps `password_updated_at`, `password_expires_at`, `password_last_rotated`,
    # `password_strength_score` and `password_policy_version` reaching the prompt.
    "|at|on|in|date|time|today|after|since|until|rotated|rotation"
    "|score|version|len"
    # Duration/limit group: a cookie or PIN TTL, timeout or limit is a
    # number of seconds or tries, never a credential, even as a whole suffix.
    "|ttl|timeout|limit"
    # Status group, added by the SAME rule that already admits
    # `enabled`/`disabled`/`status`/`changed`: these words denote an outcome or a
    # lifecycle event, never a value. `recovery` was probed and REFUSED --
    # `password_recovery` plausibly names a recovery code or security answer.
    "|fail|failed|failure|failures|complete|completed|create|created"
)

# `key` is an enumerated crypto DENYLIST that fails open: do NOT make it an allowlist again (measured 42% over-strip), relax `[a-z0-9]+` to `*` in the token suffix arm, or unbound `_CRYPTO_GAP` (quadratic).

# Consume a trailing plural `s` when -- and only when -- it is a plural. The
# alternation is NOT a stylistic `s?`: `s?` would let the engine backtrack to the
# no-`s` parse and re-match, so `tokens_used` would decompose as `token` + `s`
# + `_used` and strip. The second branch asserts there is no consumable `s`,
# which forecloses that parse while still letting `keystone` decompose as
# `key` + `stone` (the `s` there is followed by an alphanumeric, so it is part
# of the next word rather than a plural). A DIGIT after the `s` still makes it
# a plural (`keys2`, `tokens2`), hence `[a-z]` and not `[a-z0-9]`.
_TRIGGER_PLURAL = r"(?:s(?![a-z])|(?!s(?![a-z])))"
_KEY_TRIGGER = rf"key{_TRIGGER_PLURAL}"
_TOKEN_TRIGGER = rf"token{_TRIGGER_PLURAL}"

# Word boundary. Deliberately `(?:[\W_]|$)` and NOT `(?:[\W_].*|$)`:
# these patterns are applied with `.match()`, which never requires reaching the
# end of the string, so the trailing `.*` is pure backtracking surface. Dropping
# it removes an O(n) scan from inside two negative lookaheads that are themselves
# retried at every separator position.
# `_WORD_END` lets a digit run follow a TRIGGER word (`secret1`, `token2` reached the prompt); `_PLAIN_WORD_END` stays where a digit must not count. Do NOT let a digit follow a separator (`key_2`) or fold `\d*` into `_TRIGGER_PLURAL`.
_PLAIN_WORD_END = r"(?:[\W_]|$)"
_WORD_END = rf"(?:\d*{_PLAIN_WORD_END})"

# A bounded separator RUN, never `[-_.]?`: with one optional separator the token arm kept `csrf__token`; the bound keeps backtracking out.
_SEP_RUN = r"[-_.]{0,4}"

# STRIP-list (DENYLIST -- see the polarity comment above) of crypto
# vocabulary. A `*key*` name strips when ANY of these words appears at a word
# boundary anywhere before the trigger, so `ssh_key`, `ssh_cache_key` and
# `ssh_public_key` all strip while `s3_key`, `cache_key` and `public_key` are
# kept. Grouped by source vocabulary so that additions land in the right group
# and the coverage gaps are visible.
_CRYPTO_KEY_QUALIFIERS = (
    # asymmetric algorithms and their file-name spellings
    "rsa|dsa|ecdsa|eddsa|ed25519|x25519|curve25519|ecc|elliptic"
    # symmetric primitives, MACs and password-hashing KDFs
    "|aes|des|3des|blowfish|chacha|chacha20|salsa20|rc4|idea|cipher|ciphers"
    "|hmac|mac|cmac|poly1305|kdf|hkdf|pbkdf2|scrypt|bcrypt|argon2"
    # transport security and PKI container formats
    "|tls|ssl|dtls|mtls|x509|pem|der|pkcs[0-9]*|pfx|p12|jks|csr"
    "|cert|certs|certificate|certificates|ca|cacert|truststore"
    # SSH, PGP and host identity
    "|ssh|sshd|openssh|gpg|pgp|openpgp|host|hosts|known"
    # the ROLE a key plays -- this group, not the algorithm group, is what
    # catches the majority of real names
    "|private|priv|secret|master|signing|sign|signature|verification"
    "|encryption|encrypt|encrypted|decryption|decrypt|symmetric|asymmetric"
    "|shared|derive|derived|derivation|wrap|wrapping|unwrap|unwrapping"
    "|kek|dek|envelope|seal|unseal|sealing"
    # credential-adjacent roles (these also have independent strong triggers,
    # which is deliberate -- defence in depth, not redundancy)
    "|api|access|auth|oauth|jwt|jwk|jwks|session|bearer|credential"
    "|deploy|deployment|authorized|authorised|root|admin|server|client"
    # secret-management platforms and key stores
    "|kms|hsm|vault|keystore|keyvault|managed|cmk|byok"
    # seeds, salts and account-recovery material
    "|seed|salt|entropy|nonce|mnemonic|passphrase|recovery|restore|backup"
    "|unlock|activation|license|licence|serial|subscription"
    # framework config spellings whose VALUE is key material
    "|rails|django|secretkeybase|webhook"
)

# STRIP-list of heads sitting immediately AFTER a leading `key`. Position is
# load-bearing and the asymmetry is intentional: `key_blob` is a blob OF a key
# (strip) while `blob_key` is a key OF a blob (keep); `keyfile` is a file
# holding key material (strip) while `file_key` identifies a file (keep).
# Anything not on this list keeps, so `keyword`, `keyboard_layout`,
# `keystone_species`, `key_value_pair` and `key_performance_indicator` need no
# allowlist of their own -- which is why the older `_SAFE_KEY_WORDS` and
# `_SAFE_KEY_HEADS` are gone rather than moved.
# Keep the key and token head lists at PARITY: a head added to one goes in both, or its asymmetry is recorded (`token_raw` and `token_pem` once reached the prompt).
_CREDENTIAL_MATERIAL_HEADS_SHARED = (
    "raw|plaintext|cleartext|material|content|contents|body|payload|data"
    "|blob|blobs|bytes|byte|b64|base64|hex|digest|str|string|strings|text"
    "|secret|secrets|hash|hashes|pem|der|cipher|encrypted"
    "|access|refresh|auth|session|response|jwt|bearer|credential|credentials"
)

# The ONE recorded asymmetry the parity note above demands. `value|values` is a
# token head but NOT a key head: `token_value` names the bearer string itself,
# while `key_value_pair`, `key_value_store` and `key_value_map` are the
# pervasive ordinary data-structure idiom and `key_value_pair` is pinned as
# KEPT. There is no `token_value_pair` idiom to protect on the other side.
_TOKEN_ONLY_MATERIAL_HEADS = "value|values"

# The container/handle heads are `key`-specific (a `key_file` holds key material;
# there is no `token_file` idiom worth the over-strip); the material heads are
# SHARED with `_TOKEN_MATERIAL_HEADS` -- see the parity note there.
_KEY_MATERIAL_HEADS = (
    "pair|pairs|file|files|store|stores|storage|ring|rings|chain|chains"
    "|seed|salt|phrase|passphrase|fingerprint|thumbprint|vault|vaults"
    "|holder|slot|private|rsa|ssh|" + _CREDENTIAL_MATERIAL_HEADS_SHARED
)

# The gap bound is a ReDoS control AND the limit of reach (a crypto word more than 192 characters before the trigger is not seen): do NOT replace it with `*?` (quadratic on `"ssh_"*n`).
_CRYPTO_GAP_REACH = 192
_CRYPTO_GAP = rf"[a-z0-9_.\-]{{0,{_CRYPTO_GAP_REACH}}}?"

# The crypto word must end at a word boundary or abut `key` (else `secretary_monkey` matches); do NOT remove `[0-9]*`, without it `aes256_key` and `rsa2048_key` were kept.
_CRYPTO_AT_WORD = rf"(?:{_CRYPTO_KEY_QUALIFIERS})[0-9]*(?:(?![a-z0-9])|(?=key))"

# KEEP-list for the qualifiers before `token`. THIS ONE IS AN ALLOWLIST and it
# is START-ANCHORED in the pattern below: every qualifier between the start of
# the name and the trigger must be on this list, so `csrf_max_token` strips even
# though `max` is allowlisted. Three crisply-ruled groups and no others:
# (1) METERING DIMENSIONS -- this is an LLM framework, so `max_tokens`/
# `prompt_tokens`/`completion_tokens`/`cached_tokens` are pervasive, ordinary
# and non-secret, and stripping them is the tightest collateral constraint in
# this control; (2) NLP SPECIAL TOKENS (`bos_token`, `eos_token`, `pad_token`,
# `mask_token` -- HuggingFace tokenizer vocabulary, a token here is a symbol,
# not a credential); (3) PAGINATION CURSORS (`nextPageToken`, `NextToken`,
# `continuationToken`, `syncToken`), opaque list-API offsets. Every bearer-style
# qualifier -- `csrf`, `session`, `jwt`, `id`, `device`, `magic`, `invite`,
# `activation`, `recovery`, `access`, `refresh`, `bearer`, `auth`, `api`,
# `reset` -- is absent and therefore strips.
_SAFE_TOKEN_QUALIFIERS = (
    "max|min|prompt|completion|input|output|total|count|usage|used|limit"
    "|budget|remaining|average|avg|estimated|estimate|cached|reasoning"
    "|audio|text|image|per|page|next|continuation|pagination|sync"
    "|bos|eos|eot|sos|pad|unk|mask|sep|cls|special|delimiter|stop"
    # The cursor group stays in this allowlist: a cursor value is indistinguishable from a bearer token by shape (4 of 6 measured credential-shaped), so do NOT delete it expecting layer 2 to cover it.
    "|cursor|scroll|resume|marker|watermark|checkpoint"
)

# A DENYLIST of bearer qualifiers ADJACENT to the trigger, for short or low-entropy values the value layer cannot see: do NOT scan unbounded (strips `session_max_tokens`) or call it a class control.
_BEARER_TOKEN_QUALIFIERS = (
    "csrf|xsrf|antiforgery|authenticity|jwt|jwe|jws|oauth|oidc|saml|sso"
    "|access|refresh|bearer|auth|authorization|authentication|api|id|identity"
    "|session|magic|login|signin|signup|registration|activation|confirmation"
    "|verification|reset|recovery|invite|invitation|impersonation|consent"
    "|device|push|fcm|apns|sas|nonce|challenge|otp|totp|hotp|mfa"
    "|secret|private|credential"
)

# STRIP-list of heads immediately AFTER a leading `token`, mirroring
# `_KEY_MATERIAL_HEADS` and for the same reason: `token_<head>` has an unbounded
# ordinary tail (`token_count`, `token_max_length`, `token_per_second`,
# `token_ids`, `tokenizer_config`) and a small dangerous one. Only the heads
# that name the VALUE strip.
#
_TOKEN_MATERIAL_HEADS = (
    _CREDENTIAL_MATERIAL_HEADS_SHARED + "|" + _TOKEN_ONLY_MATERIAL_HEADS
)

FORBIDDEN_CONTEXT_PATTERNS = [
    # Password keys. Strips password/passwords/password123/user_password AND
    # every `password_<suffix>` whose suffix does not decompose ENTIRELY into
    # policy/status tokens. See the password suffix comments above before editing.
    rf"(?:^|.*[\W_])passwords?(?!(?:[-_.]?(?:{_PASSWORD_POLICY_SUFFIXES}))+$)",
    # Secret-related keys (not "secretary"); a digit run may follow (`secret1`).
    rf"(?:^|.*[\W_])secret(?:s)?{_WORD_END}",
    r".*(?:api[-_.]?key|key[-_.]?api)",  # API key patterns (both orderings, with dash/underscore/dot)
    rf"(?:^|.*[\W_])credential(?:s)?{_WORD_END}",  # Credential-related keys
    # Cryptographic key material, an enumerated denylist that fails open (never a class control): bare `key`, a crypto qualifier anywhere before the trigger, or key-then-material-head.
    rf"(?:{_KEY_TRIGGER}\d*$)"
    rf"|(?:^|.*[\W_]){_CRYPTO_AT_WORD}{_CRYPTO_GAP}{_KEY_TRIGGER}{_WORD_END}"
    rf"|(?:^|.*[\W_]){_KEY_TRIGGER}\d*[-_.]?"
    rf"(?:{_KEY_MATERIAL_HEADS})s?{_PLAIN_WORD_END}",
    # The enumerated residual: names of key material with no "key" substring, a denylist incomplete by construction.
    r"(?:^|.*[\W_])(?:kek|dek|id[-_.]?rsa|id[-_.]?dsa|id[-_.]?ecdsa"
    r"|id[-_.]?ed25519)(?:[\W_]|$)",
    # Auth tokens, a name-authoritative denylist: bare `token`, a bearer qualifier adjacent to the trigger, or token-then-material-head; other `*_token` names go to the value layer (an allowlist over-stripped 20 of 20 safe names).
    rf"(?:{_TOKEN_TRIGGER}\d*$)"
    rf"|(?:^|.*[\W_])(?:{_BEARER_TOKEN_QUALIFIERS}){_SEP_RUN}"
    rf"{_TOKEN_TRIGGER}{_WORD_END}"
    rf"|(?:^|.*[\W_]){_TOKEN_TRIGGER}\d*[-_.]?"
    rf"(?:{_TOKEN_MATERIAL_HEADS})s?{_PLAIN_WORD_END}",
    rf"(?:^|.*[\W_])oauth[-_.]?token(?:s)?{_PLAIN_WORD_END}",  # OAuth token patterns
]

# Pre-compiled versions for performance (avoid recompiling in loops)
COMPILED_FORBIDDEN_CONTEXT_PATTERNS = [
    re.compile(pattern, re.IGNORECASE) for pattern in FORBIDDEN_CONTEXT_PATTERNS
]
