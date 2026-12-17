# fsm_llm.meta.builder

The meta-builder agent of FSM-LLM (`src/fsm_llm/meta/builder/`). You describe what you want in words, a language model writes a short JSON spec, and the code in this package turns that spec into a checked artifact: an FSM definition, a workflow or an agent.

## What it is for

An FSM (finite state machine) here is a JSON file of conversation states and the rules for moving between them. Writing one by hand is slow, and a small model writing one freely makes mistakes. This package narrows what the model may write and lets code do the rest: code assembles the document, compiles transition conditions, and runs the checks. A workflow or an agent is built the same way, as an "executable document" (a JSON file that `fsm_llm` can run by id). The caller picks the type: `fsm` (default), `workflow` or `agent`.

## How it works

The agent is itself a five-state FSM (`start`, `collect`, `build`, `build_failed`, `done`) run on the normal `fsm_llm` `API`. Every model call goes through that API.

```text
       User message ("a support bot with 3 states", "build it")
                               │
                               ▼
                    ┌────────────────────┐
                    │ hints              │
                    │ is it a build      │
                    │ request?           │
                    └────────────────────┘
                               │
               ┌───────────────┴───────────────┐
               ▼ no                            ▼ yes
     ┌──────────────────┐            ┌──────────────────┐
     │ collect          │            │ build            │
     │ model asks for   │            │ one model call,  │
     │ more details     │            │ JSON spec back   │◄──┐
     └──────────────────┘            └──────────────────┘   │
                                               │            │
                                               ▼            │
                                     ┌──────────────────┐   │
                                     │ assembly + judge │   │
                                     │ build document,  │   │
                                     │ run the checks   │   │
                                     └──────────────────┘   │
                                               │            │
                               ┌───────────────┴──────┐     │
                               ▼ valid                ▼     │
                             done               build_failed│
                                                      │     │
                                                      └─────┘
                                             repair round, any type,
                                             bounded by rounds and time
```

1. In a chat, each message is checked for a build trigger such as "build it". Without one, the agent stays in `collect` and the model asks for more detail.
2. With one, the `build` state makes one structured model call that returns the whole spec as JSON.
3. The spec is parsed into typed shapes, assembled into a document and checked. An FSM is checked with `check_fsm`. A workflow or agent is checked as an executable document.
4. If the check fails, the findings go back to the model as a repair message and the build runs again, at most `max_repair_rounds` more times and within `max_repair_seconds`.
5. A valid build ends in `done`. An invalid one leaves the chat open so you can add detail and say "build it" again.

## Files

- `agent.py` - `MetaBuilderAgent`, the class you use. Constructor and session attributes.
- `session.py` - the chat: `start`, `send`, and the replies shown to the user.
- `runs.py` - `run` and `arun` (one-shot builds) and the bounded repair loop.
- `results.py` - `is_complete`, `get_result`, `get_draft`, `get_internal_state`, `run_interactive`.
- `handlers.py` - creates the `API` and registers the two handlers: one writes the build request, one judges the build reply.
- `hints.py` - decides from the words of a message whether it asks for a build.
- `assembly.py` - turns one model reply into an assembled draft and a list of errors.
- `judge.py` - the verdict on a reply (`judge_reply`) and the text of a repair message (`repair_text`).
- `conditions.py` - compiles a model-written `{key, op, value}` into a transition condition.
- `roles.py` - validates model-proposed roles; used only when the operator enabled roles.
- `specs.py` - pydantic shapes of the model's JSON reply.
- `names.py` - short aliases for state names and context keys.
- `surface.py` - type-checker-only declarations shared by the mixin classes.
- `__init__.py` - exports `MetaBuilderAgent` and `MetaBuilderConfig`.

## How to use it

A model is required: set `LLM_MODEL` or pass `MetaBuilderConfig(model=...)`. There is no built-in default.

```python
from fsm_llm.meta.builder import MetaBuilderAgent, MetaBuilderConfig

config = MetaBuilderConfig(model="ollama_chat/qwen3.5:4b")

# One shot
agent = MetaBuilderAgent(config)
result = agent.run("A support bot that asks for an order number, then answers")
print(result.is_valid, result.validation_errors)
print(result.artifact_json)

# Chat
agent = MetaBuilderAgent(config)
print(agent.start(artifact_type="fsm"))
while not agent.is_complete():
    print(agent.send(input("> ")))
result = agent.get_result()
```

Tests, from the repository root:

```bash
.venv/bin/python -m pytest tests/test_fsm_llm_meta/
```

## Things to know

- `start()` never builds, even if its message says "build it". Only `send()` and `run()` can.
- The artifact type is fixed by the caller. Nothing in the conversation changes it.
- "don't build it" does not trigger a build; "don't forget to build it" does.
- `is_valid` means the document passed the checks (an FSM with only warnings left counts as valid). It does not mean the artifact gives good answers.
- `run` raises `BuilderError` when the first model call fails. It raises `MetaValidationError` when the final outcome is `malformed`: the reply was a JSON schema echoed back, or a field of it had the wrong type.
- An empty reply, or one with no JSON that can be parsed, is `invalid` and not `malformed`. If that is the final outcome, `run` does not raise: it returns a result with `is_valid` False and the errors in `validation_errors`.
- `arun` runs `run` on a worker thread. Cancelling the await does not stop the build.
- `model`, `temperature`, `max_tokens` and `timeout_seconds` belong on `MetaBuilderConfig`. Passing any of them as a keyword argument to `MetaBuilderAgent` raises `TypeError`. A `timeout=` keyword is not refused: it is passed on to the `API`, where it replaces the config's `timeout_seconds`.
- Roles are written only when you pass `roles=` with operator-supplied `RoleFacts`. Without it, any roles in the model's reply are ignored.
- A finished build is not edited by this agent. Edits are made by the separate design session in `fsm_llm.meta.design`.
