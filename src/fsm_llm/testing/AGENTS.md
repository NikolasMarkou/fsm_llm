# fsm_llm.testing

Path: `src/fsm_llm/testing`
Purpose: Public test doubles, a scripted user and assertions for code built on the `fsm_llm` package (JSON-defined FSMs driven by an LLM: Pass 1 extracts and transitions, Pass 2 writes the reply).

## Scope

- In: offline `LLMInterface` implementations, `CompletionResponse` builders, a fake embedder, a scripted user with its run record, assertion functions and an opt-in path-recording handler.
- Out: anything that reaches a model or a network; `unittest.mock` helpers and network-blocking fixtures (those live in `tests/conftest.py`); a role double (a real `fsm_llm.RoleCatalog` whose connections are `ScriptedLLM` objects serves as one).
- Imported by name (`from fsm_llm.testing import ...`). `import fsm_llm` never loads it and no library module imports it. The `testing` extra in `pyproject.toml` is `[]`.

## Architecture

```mermaid
flowchart TD
    init[__init__.py] --> doubles[doubles.py]
    init --> builders[builders.py]
    init --> user[user.py]
    init --> assertions[assertions.py]
    doubles --> builders
    assertions --> user
    doubles --> llm[fsm_llm.llm, llm.call_types, llm.usage, constants]
    builders --> core[fsm_llm.core.codes, core.definitions]
    doubles --> core
    user --> api[fsm_llm.engine.api.conversation.API]
    user --> core
    assertions --> api
    assertions --> handlers[fsm_llm.handlers]
    assertions --> core
```

## Key files

| File | Role | Notes |
| --- | --- | --- |
| `__init__.py` | Docstring and one static `__all__` | A new public name goes into `__all__` and into `tests/fixtures/api_snapshot.txt` |
| `doubles.py` | `MockLLM2Interface`, `PromptGroundedLLM`, `ScriptedLLM`, `UnscriptedCallError`, `state_in_prompt`, `hash_embed` | Private `_AsyncMirror` base gives all three doubles their `a*` twins; `_CURRENT_STATE_TAG` is the one tag regex |
| `builders.py` | `final_reply`, `tool_call_reply`, `malformed_reply` | `kind` values come from `core.codes.CompletionKind` |
| `user.py` | `ScriptedUser`, `ConversationRun`, `advance_until_terminal` | Sync API only; the path is sampled with `api.get_current_state` |
| `assertions.py` | `assert_state`, `assert_context`, `assert_path`, `assert_result`, `PathRecorder` | No `assert` statements, no `pytest` import |
| `__version__.py` | Re-export of `fsm_llm.__version__` | |

## Public interface

Doubles (`doubles.py`):

- `MockLLM2Interface(extraction_data: dict | None = None, response_text: str = "Hello! How can I help you?", cut_reply: bool = False, cut_fields=())`. Implements `generate_response` and `extract_field` only; records both in `call_history` as `(method_name, request)`. No `extract_bulk_data`, no `complete` (base raises `NotImplementedError`), no `usage()`, no `model`.
- `PromptGroundedLLM(facts: dict[str, tuple[object, str]] | None = None, responses: dict[str, str] | None = None, default_response: str = "ok")`. `model = "prompt-grounded-fake"`. `extract_field` searches `system_prompt`, `user_message` and the JSON-dumped `context` for the evidence; `extract_bulk_data` searches `system_prompt` and `user_message` and returns only facts whose name appears quoted in `system_prompt`; `generate_response` answers by the prompt's state tag. `complete` raises `LLMResponseError` and is not recorded. Records in `requests`; `calls(kind)` filters by method name.
- `ScriptedLLM(replies: Iterable[str | CompletionResponse | BaseException] = (), *, extraction_data: dict | None = None, responses: dict[str, str] | None = None, default_response: str | None = None, stream_chunks: Iterable[str] = (), model: str | None = None)`.
  - `complete` pops `replies` in order: a `str` becomes `final_reply`, an exception instance is raised.
  - `extraction_data=None`: any field or bulk extraction is unscripted. A dict (also `{}`) answers both; a missing field name comes back `value=None, is_valid=False`; bulk returns a copy of the whole dict.
  - `generate_response`: `responses[state]`, else `default_response`, else unscripted.
  - `generate_response_stream`: yields `stream_chunks` if set, else the scripted reply as one chunk.
  - State: `replies`, `requests` (`CompletionRequest`s only), `call_history`, `unexpected`; methods `calls(method_name)`, `assert_exhausted()`, `usage()`, `reset_usage()`.
  - Raises `TypeError` for a bare string as `replies` or a reply of another type (including an exception class).
- `UnscriptedCallError(AssertionError)`.
- `state_in_prompt(prompt: str) -> str | None`: id inside the first `<current_state>` tag. Never raises.
- `hash_embed(dim: int = 8) -> Callable[[str], list[float]]`: unit-length hashed bag of lowercase words. `ValueError` for a `dim` that is not a positive int.

Builders (`builders.py`):

- `final_reply(text: str | None, finish_reason: str | None = None) -> CompletionResponse`
- `tool_call_reply(*calls: tuple[str, dict], text=None, finish_reason=None) -> CompletionResponse`: call ids `call_1`, `call_2`, ...; `ValueError` with no calls.
- `malformed_reply(text: str | None = None) -> CompletionResponse`

User (`user.py`):

- `ScriptedUser(messages: Sequence[str] = (), *, rules=(), fallback: str | None = None, max_turns: int = 25)`. A rule is `(matcher, utterance)`; matcher is a regex string, compiled pattern or `Callable[[str], bool]` tried on the last reply; a string utterance repeats, a sequence is consumed once per run. Order per turn: `messages`, first firing rule, `fallback`, stop.
- `ScriptedUser.run(api: API, *, initial_context: Mapping | None = None, close: bool = False) -> ConversationRun`. Each `converse` runs under `message_source(MessageSource.SIMULATOR)`.
- `advance_until_terminal(api: API, *, max_steps: int, initial_context=None, max_seconds: float | None = None, close: bool = False) -> ConversationRun`: wraps `API.run_until_terminal`. A dwell stop returns with `ended=False`; `RunBudgetExceededError` propagates.

Assertions (`assertions.py`); `source` is a `ConversationRun` or an `(api, conversation_id)` tuple:

- `assert_state(source, /, state_id: str) -> None`
- `assert_context(source, /, **expected) -> None`: subset check with `==`; `ValueError` with no keys.
- `assert_path(source, expected: Sequence[str], /, *, exact: bool = True) -> None`: here `source` is a `ConversationRun`, a sequence of state ids or a sequence of `AdvanceResult` (not the tuple pair). `exact=False` is an ordered-subsequence check.
- `assert_result(result, *, kind=None, status=None, reason=<unset>) -> None`: `result` is a mapping or a `CompletionResponse` (kind only). `reason=None` asserts no reason; omitted means unchecked. Expected values go through `from_string`, so a typo is a `ValueError`; naming nothing is a `ValueError`.
- `PathRecorder(*, name: str = "PathRecorder", priority: int = 10_000)`: a `BaseHandler`. `path(conversation_id) -> tuple[str, ...]`, `frames` property, `clear()`.

## Data shapes

- `ConversationRun` (frozen dataclass): `api` (excluded from `repr` and `==`), `conversation_id: str`, `greeting: str`, `messages: tuple[str, ...]`, `replies: tuple[str, ...]`, `states: tuple[str, ...]`, `ended: bool`; property `final_state`.
- `len(states) == len(replies) + 1`. `ScriptedUser` samples the state after the start and after each reply (a stay repeats the id). `advance_until_terminal` uses the initial state plus each step's `state_after`.
- `ended` is read before `close` ends the conversation.

## Invariants and constraints

- No `pytest`, no `litellm`, no import of another subpackage (`agents`, `eval`, ...). No library module imports `fsm_llm.testing`. Held by `tests/test_fsm_llm_testing/test_layering.py` and the `.importlinter` contract `testing-is-never-imported`.
- The only private names imported from outside the package are `_Metered` and `_meter_of` from `fsm_llm.llm.usage` (in `doubles.py`); `test_layering.py` pins this. A rename there must update `doubles.py`; do not add a third.
- Importing the package has no side effect: no clock, no randomness, no socket.
- Assertions and `ScriptedLLM` raise `AssertionError` explicitly, never through an `assert` statement (`python -O` strips those). Tests scan for `ast.Assert` and run a `-O` child process.
- `__tracebackhide__` is set by `assert_state`, `assert_context`, `assert_path`, `assert_result` and the private `_read_live` in `assertions.py`, and in `doubles.py` only by `ScriptedLLM.assert_exhausted`. `ScriptedLLM._unscripted` (raises `UnscriptedCallError`) and `ScriptedLLM.complete` (re-raises a scripted exception) do not set it.
- `ScriptedLLM` never invents a reply for an unscripted call: it appends to `unexpected`, records an error on the meter, then raises.
- The doubles' `a*` methods call the sync method inline on the calling thread (no `to_thread`), so records, meter counts, errors and subclass overrides of the sync method are identical in async code.
- `state_in_prompt` is the one reader of the `<current_state>` tag written by `fsm_llm.context.layout.response`. Do not add a second regex.
- `PathRecorder.should_execute` always returns `False`: it records `START_CONVERSATION` and `POST_TRANSITION` targets keyed by the context's `_conversation_id` and never changes a conversation. It records nothing for a stay, records no initial state for a restored conversation, and keeps a hop whose turn was later rolled back. Its table is under a `threading.Lock`.
- The default of `assert_result(reason=)` is the private `_UNSET`, whose repr `<unset>` keeps the API snapshot deterministic. Do not replace it with `None` (`None` means "no reason") or a bare `object()`.
- `ScriptedUser` holds no state between runs: rule cursors are per-run locals in `run`.
- Every public name has a docstring with an interface contract (parameters, return shape, failure modes).

## Dependencies

- `fsm_llm.core.definitions`: request/response models, `ModelToolCall`, `AdvanceResult`, `FSMError`, `LLMResponseError`.
- `fsm_llm.core.codes`: `CompletionKind`, `Status`, `Reason`, `MessageSource`, `message_source`.
- `fsm_llm.llm` (`LLMInterface`), `fsm_llm.llm.call_types` (`profile_of`), `fsm_llm.llm.usage` (the meter), `fsm_llm.constants` (`USAGE_KIND_STREAM`).
- `fsm_llm.engine.api.conversation` (`API`), `fsm_llm.handlers` (`BaseHandler`, `HandlerTiming`).
- No third-party packages beyond what core already needs.

## Failure modes

- The pipeline swallows an exception raised inside field or bulk extraction, so an `UnscriptedCallError` there does not reach the test. `ScriptedLLM.assert_exhausted()` is what fails it, and it also fails on unused replies.
- `ScriptedUser.run` and `advance_until_terminal` propagate API, LLM and matcher exceptions; with `close=True` the conversation is still ended in a `finally`.
- `assert_state` and `assert_context` turn a `ValueError` or `FSMError` from reading the conversation into an `AssertionError`. A closed conversation is read from the API's snapshot at the close; one the API never started or dropped from its ended cache (10,000 entries) cannot be read.
- Registering any handler, `PathRecorder` included, makes the pipeline deep-copy the context at handler timings, so a context value that cannot be deep-copied raises on a turn that passed without a handler.
- A classification entry of an FSM that names a `model` different from `ScriptedLLM.model` builds a real interface; leave `model=None` unless the test needs it.

## Working here

- Run `.venv/bin/python -m pytest tests/test_fsm_llm_testing/` from the repo root. Files: `test_assertions.py`, `test_builders.py`, `test_doubles.py`, `test_guide.py`, `test_layering.py`, `test_scripted_llm.py`, `test_user.py`, and the shared helper `support.py` (builders of small FSM definition dicts, not collected).
- After changing a public name or signature run `make api-snapshot` and review the diff of `tests/fixtures/api_snapshot.txt`; do not edit that file by hand.
- Run `make lint-imports` after adding an import.
- A new `LLMInterface` double inherits `_AsyncMirror` so its async twins stay in sync mode on the calling thread.
- The repo's own tests subclass the doubles and override sync methods; keep public attribute names and the `super()` path stable.
- `test_guide.py` runs the examples of `docs/testing.md`; keep that guide in step with behavior changes.
