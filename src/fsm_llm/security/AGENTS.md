# fsm_llm.security

Path: `src/fsm_llm/security`
Purpose: Single decision point for internal context keys and secret-looking context entries, plus shared path confinement and the HTTP API-key check of the FSM-LLM framework.

## Scope

In: the internal-prefix test, the secret-looking entry filter (name layer and value layer), `resolve_within`, the API-key helpers.

Out: walking and cleaning a whole context tree, logging of stripped keys, prompt building, redaction placeholders, event-log filtering. Callers in other packages do those and call into here. This package never logs.

## Architecture

```mermaid
flowchart TD
    A["is_forbidden_context_entry(key, value)"] --> B{key is str?}
    B -- no --> K[False: keep]
    B -- yes --> C{layer 1 regex on key, or on camelCase-split key}
    C -- match --> S[True: strip]
    C -- no --> D{_CREDENTIAL_NAME_RE on any name form}
    D -- match --> D1[strip unless value is a bool]
    D -- no --> E{_CREDENTIAL_NAME_ANY_RE: policy-suffix name}
    E -- match --> E1["keep only if _policy_tail_value_is_credential is False for some form's tail; else strip"]
    E -- no --> F{_TOKEN_VALUE_SCAN_NAME_RE}
    F -- match --> F1["_token_value_is_credential: number keep, str by shape, else strip"]
    F -- no --> G{value is None?}
    G -- yes --> K
    G -- no --> H{ambiguous abbreviation or _VALUE_SCAN_NAME_RE}
    H -- no --> K
    H -- yes --> I["_key_value_is_credential: bounded walk of str and bytes leaves"]
    I --> J["_looks_like_credential_value: PEM, unwrap, vendor prefix, colon tail, generic shape, UUID/ULID carve-out, path carve-out"]
```

Internal import graph: `names` imports `patterns`, `shapes`, `shape_data`; `shapes` imports `shape_data`; `patterns`, `shape_data`, `paths`, `api_keys` import no sibling.

## Key files

| File | Role | Notes |
| --- | --- | --- |
| `__init__.py` | Static `__all__` of the public names | Private helpers are imported from their defining module, not re-exported |
| `names.py` | `INTERNAL_KEY_PREFIXES`, `has_internal_prefix`, `is_forbidden_context_entry`, `has_credential_prefix` | Holds credential-name terms (`pin`, `otp`, `cvv`, `cookie`, `jwt`, ...), policy-tail value rule, container walker |
| `patterns.py` | Layer 1: `FORBIDDEN_CONTEXT_PATTERNS`, `COMPILED_FORBIDDEN_CONTEXT_PATTERNS` and regex fragments | Compiled with `re.IGNORECASE`, applied with `.match()`; heavy `# DECISION` commentary |
| `shapes.py` | Layer 2 detectors: `_looks_like_credential_value`, `_generic_shape_is_credential`, `_is_path_shaped`, `_is_output_credential` | Accepted gaps G1 to G9 are listed in the comment block above `_normalise_credential_value` |
| `shape_data.py` | Layer 2 tables and limits | Also read by `fsm_llm/core/verify/role_file.py` (`_CREDENTIAL_VALUE_PREFIXES`) |
| `paths.py` | `resolve_within` | Resolve first, then compare path components |
| `api_keys.py` | `checked_api_key`, `presented_api_key`, `api_key_matches` | Used by `fsm_llm/monitor/server/application.py` and `fsm_llm/agents/remote.py` |

## Public interface

Exported from `fsm_llm.security`:

- `INTERNAL_KEY_PREFIXES: list[str]` = `["_", "system_", "internal_", "__"]`
- `has_internal_prefix(key: str, prefixes: Iterable[str] | None = None) -> bool`: case-insensitive on both key and prefixes. `None` means the default list.
- `is_forbidden_context_entry(key: object, value: object = None) -> bool`: True means strip or redact. Non-`str` key returns False. Documented as never raising for any key and value.
- `FORBIDDEN_CONTEXT_PATTERNS: list[str]`, `COMPILED_FORBIDDEN_CONTEXT_PATTERNS: list[re.Pattern]`: layer 1 only; they are not the full decision.
- `resolve_within(root: Path, relative: str | os.PathLike[str]) -> Path | None`: resolved path if it equals or lies below `root`, else `None`. `root` must already be resolved. Target need not exist.
- `checked_api_key(api_key: str | None) -> str | None`: `None` passes (no auth); empty or whitespace-only raises `ValueError`.
- `presented_api_key(headers: Mapping[str, str]) -> str | None`: `Authorization: Bearer <key>` (stripped), else `x-api-key`. Needs a case-insensitive mapping or lower-case header names.
- `api_key_matches(token: str | None, expected: str) -> bool`: `hmac.compare_digest` over UTF-8 with `surrogateescape`; a non-`str` token is False.

Not in `__all__` but imported by module path from outside:

- `fsm_llm.security.names.has_credential_prefix(value: object) -> bool`: used by `fsm_llm/runtime/filtering.py` for run outputs. Only PEM armour and vendor prefixes in their published case count (prefixes of 4 characters or fewer also need a value of at least 20 characters with no whitespace or `/` after the prefix). No entropy test.
- `fsm_llm.security.shape_data._CREDENTIAL_VALUE_PREFIXES`: used by `fsm_llm/core/verify/role_file.py`.

`fsm_llm.constants` re-exports `FORBIDDEN_CONTEXT_PATTERNS`, `COMPILED_FORBIDDEN_CONTEXT_PATTERNS`, `INTERNAL_KEY_PREFIXES`, `has_internal_prefix`, `is_forbidden_context_entry`.

## Data shapes

Limits and thresholds:

| Name | Value | File | Meaning |
| --- | --- | --- | --- |
| `_VALUE_SCAN_LIMIT` | 512 | `shape_data.py` | Leading characters (or bytes) of a leaf that are inspected |
| `_MIN_CREDENTIAL_VALUE_LENGTH` | 24 | `shape_data.py` | Length floor of the generic shape arm |
| `_MIN_CREDENTIAL_VALUE_ENTROPY` | 3.0 | `shape_data.py` | Shannon bits per character floor |
| `_PATH_SEGMENT_TRIGGER` | 4 | `shape_data.py` | `/`-separated fields that trigger the path check |
| `_CONTAINER_NODE_BUDGET` | 256 | `names.py` | Nodes walked in one value; exceeding it is True |
| `_CONTAINER_MAX_DEPTH` | 16 | `names.py` | Container depth; exceeding it or a cycle is True |
| `_POLICY_TAIL_MAX_COUNT` | 1000 | `names.py` | A number under a count suffix is kept below this magnitude |
| `_POLICY_TAIL_WORD_VALUE_MAX_CHARS` | 40 | `names.py` | Max length of a kept string under a policy-suffix name |
| `_CRYPTO_GAP_REACH` | 192 | `patterns.py` | Max characters between a crypto word and the `key` trigger |
| `_WIN_LOOP_ERRORS` | `(1921,)` | `paths.py` | Windows `winerror` values treated as a symlink loop |

## Invariants and constraints

- Standard library imports only. `.importlinter` contract `security-is-a-leaf` forbids importing any other `fsm_llm` module, `fsm_llm.constants` included.
- One decision point. Callers import `has_internal_prefix` and `is_forbidden_context_entry`; never re-inline `startswith("_")` or a secret-name check.
- Never log, return or attach to an exception a judged value.
- Order of checks in `is_forbidden_context_entry` is load-bearing: credential-name rule before the token referral, token referral before the key arm (a name matching both gets the stricter default).
- Opposite defaults: the key arm keeps what it cannot classify as credential-shaped (`value=None` keeps); the token arm strips what is neither a number nor a safe-shaped string (`value=None` strips); a credential-term name with no policy suffix strips everything except a `bool`.
- `str` subclass handling differs per site on purpose:
  - Keys and the `name` argument are read with unbound `str.lower`.
  - In the prompt-side filter (`is_forbidden_context_entry`), a `str` subclass value or leaf that reaches `_looks_like_credential_value` is credential material without inspection (`type(value) is not str` returns True). The policy-suffix scalar judge also answers True for one.
  - `has_credential_prefix` (run outputs) is different: it judges a `str` subclass leaf, such as a `str` Enum, by its `str` value through `str.__str__`, and can return False for it.
  - `_looks_like_credential_value` never raises for any `value` or `name` of any type, `str` subclasses included. Its sub-helpers `_colon_composite_tail`, `_shannon_entropy`, `_normalise_credential_value`, `_generic_shape_is_credential` and `_is_path_shaped`, and the output judge `_is_output_credential`, claim to be raise-proof only for an exact `str`.
- The value layer runs only for `*_key`/`*_token` shapes and the abbreviations in `_AMBIGUOUS_CREDENTIAL_ABBREVIATIONS`. Do not extend it to every context key.
- Regexes run on the prompt path. Keep quantifier bounds (`_CRYPTO_GAP`, `_SEP_RUN`) and the count-before-regex order in `_is_path_shaped`; unbounded forms are a ReDoS risk.
- `resolve_within`: resolve first, compare second, compare path components. No lexical pre-check in its place. It does not read or write the target. TOCTOU after the call is not covered.
- `checked_api_key`: an empty key is rejected, never accepted and never mapped to `None`.
- `api_key_matches`: keep `hmac.compare_digest` over bytes; `==` leaks timing and the `str` overload raises on non-ASCII.
- `has_credential_prefix` (outputs) and the prefix test in `_looks_like_credential_value` (prompts) are deliberately different: the output judge is case-sensitive with a length rule, the prompt one is case-insensitive and stays fail-closed. Do not merge them.

## Dependencies

- External: none. Standard library `re`, `math`, `hmac`, `errno`, `os`, `sys`, `pathlib`, `functools`, `collections.abc`, `urllib.parse`.
- Internal: none outside this package.
- Dependents by direct import: `fsm_llm/constants.py` (re-exports the five public names listed above), `engine/okf_bridge.py` and `okf/memory_export.py` (key filters), `engine/executables/reading.py`, `core/fsm_library.py`, `okf/{loader,writer,editing}.py`, `skills/{catalog,editing}.py` and `monitor/instance_manager/examples.py` (`resolve_within`), `monitor/server/application.py` and `agents/remote.py` (API-key helpers), `runtime/filtering.py` (`has_credential_prefix`), `core/verify/role_file.py` (`_CREDENTIAL_VALUE_PREFIXES`). Most context filtering reaches the package through the `constants` re-export.

## Failure modes

- `resolve_within` raises `ValueError` for an embedded NUL byte, and `RuntimeError` or `OSError` for a symlink loop (on 3.13+ a second strict resolve restores the raise). Other `Path.resolve()` errors propagate. An unresolved `root` yields `None` for every input.
- `checked_api_key` raises `ValueError` on a blank key.
- The container walk catches any exception and answers True (strip).
- Known over-strip: hex digests and UUIDs under unlisted `*_key` names, dotted identifiers under `*_key` (gap G8), `password_url`-style names.
- Known fail-open: short or low-entropy values under ambiguous names, values outside the credential charset, deeper transport wrapping, `<label>:<hex>` values, UUID credentials under listed identifier nouns, crypto words more than 192 characters before `key`, names like `dbpassword` and `mysecret`.

## Working here

- Read the `# DECISION` comment blocks next to the code you touch. Several changes that look like simplifications were measured and rejected (the 24-character floor, `_AUTH_SCHEME_WORDS`, `_IDENTIFIER_NOUN_VOCABULARY`, a digest qualifier for `*_key`). `[STALE]` means the plan directory is retired; the rule may still bind.
- Anchor tokens `plan-<id>/D-NNN` in `src/` are pinned as a multiset by `tests/fixtures/anchor_multiset.json`; do not drop or add one silently.
- A new regex term needs adversarial negatives (names maximally similar to the positive) as well as positives, in `tests/test_fsm_llm/test_context_unit.py`. Corpora are in `tests/test_fsm_llm/fixtures/` (`context_key_corpus.py`, `holdout_key_corpus.py`, `census_key_corpus.py`).
- A new public name goes in `__init__.py` `__all__`; the public API snapshot is regenerated with `make api-snapshot`.
- A private helper is imported (and patched in tests) from its defining module.
- Modules under `src/fsm_llm` are capped at 800 physical lines.
- Test, from the repo root:
  - `.venv/bin/python -m pytest tests/test_fsm_llm/test_context_unit.py` (filter behavior)
  - `.venv/bin/python -m pytest tests/test_fsm_llm/test_api_key_compare_sites.py` (API-key compare)
  - `.venv/bin/python -m pytest tests/test_fsm_llm_regression/test_regression_core_bugs.py` (pinned name cases)
  - `make lint-imports` (leaf contract), `make lint`, `make type-check`
