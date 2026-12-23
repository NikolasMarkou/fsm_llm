# security

Path: `src/fsm_llm/security`
Purpose: The single decision point for internal context keys and secret-looking context entries, the shared path confinement check and the API-key compare of the HTTP servers.

## Scope

- In: the internal-prefix test, the secret-looking entry filter (a name layer and a value-shape layer), `resolve_within`, the API-key helpers.
- Out: walking and cleaning a whole context tree, redaction placeholders, prompt building, event-log filtering. Callers do those and call into here.
- A kernel package: standard library only. `fsm_llm.constants` re-exports the filter names, and most callers reach them there.

## Layout

| Path | Holds |
| --- | --- |
| `__init__.py` | The static `__all__` of the public names; a private helper is imported from its defining module |
| `names.py` | `INTERNAL_KEY_PREFIXES`, `has_internal_prefix`, `is_forbidden_context_entry`, `has_credential_prefix` (the judge of run outputs), the credential-name terms, the policy-suffix rule, the bounded container walk |
| `patterns.py` | Layer 1: `FORBIDDEN_CONTEXT_PATTERNS`, `COMPILED_FORBIDDEN_CONTEXT_PATTERNS` and the regex fragments, one rule comment above each |
| `shapes.py` | Layer 2 detectors: `_looks_like_credential_value` and its helpers (unwrap, vendor prefix, generic shape, path carve-out) |
| `shape_data.py` | Layer 2 tables and limits (scan limit, length and entropy floors, vendor prefixes, identifier nouns) |
| `paths.py` | `resolve_within(root, relative) -> Path | None` |
| `api_keys.py` | `checked_api_key`, `presented_api_key`, `api_key_matches` |

## Rules

- Standard library only: the `.importlinter` contract `security-is-a-leaf` forbids every other `fsm_llm` import, `fsm_llm.constants` included.
- One decision point: callers use `has_internal_prefix` and `is_forbidden_context_entry`; never re-inline `startswith("_")`, copy the prefix list or write a second secret-name check.
- Never log, return or attach to an exception a value that is being judged. This package never logs.
- `is_forbidden_context_entry` answers True for strip. It must not raise for any key or value: a walk that cannot finish (depth, node budget, cycle, an exception) answers True.
- The order of its checks is load-bearing: layer 1 names, the credential-name rule, the policy-suffix rule, the token referral, then the key arm. A name matching two arms gets the stricter one.
- Opposite defaults on purpose: the key arm keeps what it cannot classify (`value=None` keeps), the token arm strips what is neither a number nor a safe-shaped string, a credential-term name strips everything but a `bool`.
- Keys are lowered with the unbound `str.lower`, never `key.lower()`: a `str` subclass could run code there. A `str` subclass value is credential material without inspection in the prompt-side filter.
- The value layer runs only for `*_key` and `*_token` shaped names and the listed ambiguous abbreviations. Do not extend it to every context key.
- `has_credential_prefix` (run outputs: case-sensitive, with a length rule) and the prefix test of `_looks_like_credential_value` (prompts: case-insensitive, fail closed) differ on purpose. Do not merge them.
- The regexes run on the prompt path: keep the quantifier bounds and the count-before-regex order of `_is_path_shaped`; an unbounded form is a ReDoS risk.
- The thresholds and vocabularies in `shape_data.py` were measured; read the comment beside one before changing it.
- `resolve_within`: `root` must already be resolved (an unresolved root yields `None` for every input). Resolve first, compare second, compare path components; never a lexical pre-check in its place. It does not cover a symlink swapped in after the call.
- `checked_api_key` rejects a blank key; never accept it and never map it to `None` (that opens the server).
- `api_key_matches` keeps `hmac.compare_digest` over bytes: `==` leaks timing and the `str` overload raises on non-ASCII.
- A new regex term needs adversarial negatives (names as close as possible to the positive) beside its positives.

## Failure modes

- `resolve_within` raises `ValueError` for an embedded NUL byte and `RuntimeError` or `OSError` for a symlink loop; other `Path.resolve()` errors propagate.
- `checked_api_key` raises `ValueError` for an empty or whitespace-only key.
- Known over-strip: hex digests and UUIDs under unlisted `*_key` names.
- Known fail-open: short or low-entropy values under ambiguous names, values outside the credential charset, names such as `dbpassword` that hold no separator.

## Testing

- `pytest tests/test_fsm_llm/test_context_unit.py` (the filter), `tests/test_fsm_llm/test_api_key_compare_sites.py` (the compare), `tests/test_fsm_llm_regression/test_bugs.py` (pinned names).
- The name corpora are `tests/test_fsm_llm/fixtures/context_key_corpus.py`, `holdout_key_corpus.py` and `census_key_corpus.py`.
- `make lint-imports` holds the leaf contract.
