# testing

Path: `src/fsm_llm/testing`
Purpose: Public test doubles, a scripted user and assertions for code built on `fsm_llm`: fake LLM interfaces that need no network and helpers that name a state, a context value, a path or a result in one line.

## Scope

- In: offline `LLMInterface` implementations, `CompletionResponse` builders, a fake embedder, a scripted user with its run record, assertion functions, a path recorder that reads the event log.
- Out: anything that reaches a model or a network; `unittest.mock` helpers and the network-blocking fixtures (`tests/conftest.py`).
- Imported by name (`from fsm_llm.testing import ...`): `import fsm_llm` never loads it and no library module imports it.

## Layout

| Path | Holds |
| --- | --- |
| `__init__.py` | The import surface (static `__all__`) |
| `doubles.py` | `MockLLM2Interface` (fixed answers), `PromptGroundedLLM` (a fact comes back only when the prompt shows its evidence), `ScriptedLLM` (a queue of replies, metered), `UnscriptedCallError`, `state_in_prompt`, `hash_embed`, the private `_AsyncMirror` base |
| `builders.py` | `final_reply`, `tool_call_reply`, `malformed_reply` |
| `user.py` | `ScriptedUser`, `ConversationRun`, `advance_until_terminal` |
| `assertions.py` | `assert_state`, `assert_context`, `assert_path`, `assert_result`, `PathRecorder` |
| `__version__.py` | Re-exports the package version |

## Rules

- It imports the core install only (`core`, `llm`, `runtime`, `engine`, the kernel): never `pytest`, `litellm` or another subpackage. No library module imports it (`.importlinter` contract `testing-is-never-imported`, `tests/test_fsm_llm_testing/test_layering.py`).
- The only private names taken from outside the package are `_Metered` and `_meter_of` of `fsm_llm.llm.usage`, so `ScriptedLLM.usage()` is the real meter. Do not add another.
- Importing the package has no side effect: no clock, no randomness, no socket.
- The `a*` twins of the doubles call the sync method inline on the calling thread, never through `to_thread`: records, meter counts, errors and a subclass override of the sync method are the same in async code. A new double inherits `_AsyncMirror`.
- The assertions and `ScriptedLLM` raise `AssertionError` explicitly, never through an `assert` statement: `python -O` strips those. They import no pytest and set `__tracebackhide__`.
- `ScriptedLLM` never invents a reply for an unscripted call: it records the call in `unexpected`, then raises `UnscriptedCallError`.
- The pipeline swallows an exception raised inside a field or bulk extraction, so an unscripted extraction does not reach the test by itself: `ScriptedLLM.assert_exhausted()` is what fails it, and it also fails on unused replies.
- `state_in_prompt` is the one reader of the `<current_state>` tag of a response prompt. Do not add a second regex.
- `PathRecorder` only reads the `EventLog` given to the `API` (`event_log=recorder.event_log`): the `start` record, `stack/push`, `stack/pop` and every executed `transition`. It records nothing for a stay and keeps a hop whose turn was rolled back later. Its `frames` order the trees by the `ts` of their first line, the one place a timestamp orders anything.
- The default of `assert_result(reason=)` is the private `_UNSET`. Do not replace it with `None`, which asserts "no reason".
- `ScriptedUser` holds no state between runs, and each of its turns runs under the message source `simulator`.
- `ScriptedLLM(model=...)` that differs from the `model` a classification entry names makes the engine build a real interface: leave `model=None` unless a test needs it.
- The tests of this repository subclass the doubles and override sync methods: keep the public attribute names and the `super()` path stable.

## Failure modes

- `UnscriptedCallError` (an `AssertionError`): `ScriptedLLM` got a call its script does not cover.
- `AssertionError`: a failed assertion; `assert_state` and `assert_context` also turn a `ValueError` or `FSMError` from reading the conversation into one.
- `ValueError`: an assertion that names nothing to check, a value `from_string` does not know, `tool_call_reply` with no calls, a `hash_embed` dimension that is not a positive int.
- `TypeError`: a bare string or a reply of another type as `ScriptedLLM(replies=)`.
- `LLMResponseError`: `PromptGroundedLLM.complete`. `MockLLM2Interface` implements `generate_response` and `extract_field` only.
- `ScriptedUser.run` and `advance_until_terminal` propagate API, model and matcher exceptions; with `close=True` the conversation is still ended.

## Testing

- `pytest tests/test_fsm_llm_testing/`; `support.py` there builds small FSM definitions and is not collected.
- A changed public name or signature needs `make api-snapshot` and a review of the diff of `tests/fixtures/api_snapshot.txt`.
