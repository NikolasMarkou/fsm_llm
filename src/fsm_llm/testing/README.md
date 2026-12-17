# fsm_llm.testing

Test helpers for code built on FSM-LLM, at `src/fsm_llm/testing` in the repository. It gives you fake LLM interfaces that need no network, a scripted user that drives a conversation, and assertion functions for the result.

## What it is for

FSM-LLM runs JSON-defined finite state machines (FSMs) with an LLM. Each turn has two passes: Pass 1 extracts data from the user message and picks the next state, Pass 2 writes the reply. A test should not call a real model for either, because that is slow, costs money and answers differently each run. This package replaces the model with a scripted object, replaces the human with a scripted user, and gives short assertions for the state, the context and the path taken.

## How it works

```text
      your FSM definition + a double (ScriptedLLM, ...)
                           │
                           ▼
                 ┌───────────────────┐
                 │ API               │
                 │ llm_interface=    │
                 │ the double        │
                 └───────────────────┘
                           │
              ┌────────────┴─────────────┐
              ▼                          ▼
    ┌──────────────────┐       ┌──────────────────────┐
    │ ScriptedUser     │       │ advance_until_       │
    │ sends messages   │       │ terminal             │
    │ and rule answers │       │ no user messages     │
    └──────────────────┘       └──────────────────────┘
              │                          │
              └────────────┬─────────────┘
                           ▼
                 ┌───────────────────┐
                 │ ConversationRun   │
                 │ replies, states,  │
                 │ ended             │
                 └───────────────────┘
                           │
                           ▼
          assert_state, assert_context, assert_path
          llm.assert_exhausted()
```

## Files

- `__init__.py` - the public names (`__all__`).
- `doubles.py` - the fake models `MockLLM2Interface`, `PromptGroundedLLM` and `ScriptedLLM`, plus `UnscriptedCallError`, `state_in_prompt` and the fake embedder `hash_embed`.
- `builders.py` - `final_reply`, `tool_call_reply`, `malformed_reply`: ready-made model replies for `complete` calls.
- `user.py` - `ScriptedUser`, `ConversationRun`, `advance_until_terminal`.
- `assertions.py` - `assert_state`, `assert_context`, `assert_path`, `assert_result` and the `PathRecorder` handler.
- `__version__.py` - re-exports the version of `fsm_llm`.

## How to use it

Run from the repository root:

```python
from fsm_llm import API
from fsm_llm.testing import (
    ScriptedLLM,
    ScriptedUser,
    assert_context,
    assert_path,
    assert_state,
)

llm = ScriptedLLM(
    extraction_data={"mood": "happy"},
    responses={"greeting": "Hi!"},
    default_response="Ok.",
)
api = API.from_file("examples/basic/simple_greeting/fsm.json", llm_interface=llm)
run = ScriptedUser(["hello", "good, thanks"]).run(api)

assert_state(run, "farewell")
assert_context(run, mood="happy")
assert_path(run, ["greeting", "conversation", "farewell"])
llm.assert_exhausted()
```

Which double to pick:

- `ScriptedLLM` for most tests. You script the replies, and a call you did not script fails the test.
- `MockLLM2Interface(extraction_data=..., response_text=...)` when every field and every reply can be fixed and you do not care what was asked.
- `PromptGroundedLLM(facts={field: (value, evidence)})` when the test is about prompts: a value comes back only if the evidence text is in the request.
- `hash_embed(dim=8)` when code needs an embedding function: same text, same vector.

To script tool calls, put replies in the queue:

```python
from fsm_llm.testing import ScriptedLLM, tool_call_reply

llm = ScriptedLLM([tool_call_reply(("lookup", {"q": "rome"})), "It is sunny."])
```

## Things to know

- Import it by name. `import fsm_llm` does not load it. The `testing` extra adds no third-party package, and `pytest` is not required.
- End a `ScriptedLLM` test with `llm.assert_exhausted()`. The engine swallows errors raised during extraction, so without that call an unscripted extraction call can pass unnoticed.
- `ScriptedLLM(extraction_data=None)` (the default) treats any extraction call as unscripted. Pass `{}` to allow extraction calls that find nothing.
- `MockLLM2Interface` implements neither bulk extraction nor `complete`, so it does not fit FSMs that need those (for example ones that classify with the model).
- `assert_state` and `assert_context` read the conversation live, at the time of the call. `assert_context` checks only the keys you name, and cannot see internal keys such as `_name`.
- `ConversationRun.states` repeats a state id when a turn stays in place. `PathRecorder.path(...)` does not.
- Registering `PathRecorder`, like any handler, makes the engine deep-copy the context at handler timings. A context value that cannot be deep-copied can then fail a turn.
- `ScriptedUser` stops after `max_turns` messages (default 25), when the conversation ends, or when it has nothing left to say. It does not catch exceptions.
- The assertions raise `AssertionError` explicitly, so they still work under `python -O`.
- Tests of this package: `.venv/bin/python -m pytest tests/test_fsm_llm_testing/`.
