# fsm_llm.security

A small package inside FSM-LLM (a Python framework for LLM conversations driven by finite state machines), at `src/fsm_llm/security/`. It decides which context entries are internal or look like secrets, checks that a file path stays inside a directory, and compares HTTP API keys safely.

## What it is for

FSM-LLM keeps conversation data in a "context", a dict of keys and values, and shows parts of it to a language model. Passwords, tokens and keys stored there must not reach a prompt, a log or an event. Framework bookkeeping keys such as `_visits` must not reach the user or the model either. Separately, file readers and writers get paths from models or from untrusted files, so they need one correct "is this still inside my folder" check. The monitor web server and the agent HTTP server need one correct API-key comparison. This package is the single place for all of those decisions.

## How it works

The main function is `is_forbidden_context_entry(key, value)`. It looks at the key name first, and at the value only when the name is ambiguous.

```text
              context entry (key: str, value: any)
                              │
                              ▼
                 ┌─────────────────────────┐
                 │ Layer 1: name regexes   │── match ────▶ strip
                 │ password, secret, ...   │
                 └─────────────────────────┘
                              │ no match
                              ▼
                 ┌─────────────────────────┐
                 │ Credential names        │── match ────▶ strip, unless
                 │ pin, otp, cookie, ...   │               the value is safe
                 └─────────────────────────┘
                              │ no match
                              ▼
                 ┌─────────────────────────┐
                 │ <word>_token names      │── match ────▶ number: keep
                 │ value decides           │               text: judge shape
                 └─────────────────────────┘               other: strip
                              │ no match
                              ▼
                 ┌─────────────────────────┐
                 │ <word>_key names        │── match ────▶ strip if a value
                 │ plus sk, pk, psk, ...   │               leaf looks like
                 └─────────────────────────┘               a credential
                              │ no match
                              ▼
                            keep
```

"Looks like a credential" means: PEM armour (`-----BEGIN ...`), a known vendor prefix (`sk_live_`, `ghp_`, ...), or a string of at least 24 characters from the base64-style character set that mixes character classes and has enough randomness (Shannon entropy of 3.0 bits per character or more). UUIDs under identifier-like names (`trace_key`) and path-like values (`invoices/2024/a.pdf`) have exceptions.

## Files

- `__init__.py` - re-exports the public names.
- `names.py` - `has_internal_prefix`, `is_forbidden_context_entry`, `has_credential_prefix` and the name and value rules they combine.
- `patterns.py` - the layer 1 key-name regexes and the word lists they are built from.
- `shapes.py` - the value detectors: does this string look like a credential.
- `shape_data.py` - the tables the detectors read: vendor prefixes, thresholds, auth scheme words, identifier nouns.
- `paths.py` - `resolve_within`, the path containment check.
- `api_keys.py` - `checked_api_key`, `presented_api_key`, `api_key_matches`.

## How to use it

```python
from pathlib import Path

from fsm_llm.security import (
    api_key_matches,
    has_internal_prefix,
    is_forbidden_context_entry,
    resolve_within,
)

is_forbidden_context_entry("api_key", "x")           # True, by name
is_forbidden_context_entry("order_key", "ORD-12345") # False, ordinary value
is_forbidden_context_entry("db_password", "example") # True, by name
is_forbidden_context_entry("billed_tokens", 137)     # False, a count

has_internal_prefix("SYSTEM_foo")                    # True, case-insensitive

root = Path("/srv/data").resolve()
resolve_within(root, "notes/a.md")                   # Path inside root
resolve_within(root, "../etc/passwd")                # None

api_key_matches("abc", "abc")                        # True, constant time
```

## Things to know

- Only the standard library is imported. No other `fsm_llm` module may be imported here; the `.importlinter` contract `security-is-a-leaf` enforces it.
- Pass the value when you have it. `is_forbidden_context_entry("billed_tokens")` is True, while the same name with value `137` is False.
- The filter is heuristic. It can strip harmless data (a git SHA under `commit_key`) and it can miss secrets (a short or low-entropy value under an unknown `*_key` name). The known gaps are written as comments in `shapes.py`, `shape_data.py` and `patterns.py`.
- `resolve_within` needs a root that is already resolved. It does not protect against a symlink swapped in after the check and before the caller opens the file.
- `resolve_within` returns `None` for an escape but raises for a NUL byte or a symlink loop.
- Never log a value that these functions judge. Nothing in this package does.
- Many comments hold `# DECISION plan-.../D-NNN` anchors with measurements and "do not" rules. Read them before changing a regex or a threshold.
