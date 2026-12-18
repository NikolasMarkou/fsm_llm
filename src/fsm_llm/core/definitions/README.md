# core/definitions

The data model of FSM-LLM (`src/fsm_llm/core/definitions/`). It defines what a finite state machine (FSM: a set of states joined by conditional transitions) looks like as JSON or Python, and which documents are valid.

## What it is for

FSM-LLM runs conversations and agent workflows from a JSON description. Something has to say what that JSON may contain and refuse a broken one before any model is called. This package does that with Pydantic models (Python classes that check their own data) and pure validation rules. It also holds the core exception classes, the request and response models sent to and from the LLM layer, and the format of an "executable" (a JSON document that wraps a runnable FSM with a header and, optionally, options a caller can fill in). It runs nothing itself: the engine elsewhere in the package does that.

## How it works

Building an `FSMDefinition` from a dict validates the whole machine:

```text
        FSM definition (dict or JSON)
                    │
                    ▼
        ┌───────────────────────┐
        │ Rewrite older forms   │  completion -> llm (4.x files),
        │ and derived forms     │  synthesize -> four states
        └───────────────────────┘
                    │
                    ▼
        ┌───────────────────────┐
        │ Check each State      │  extraction fields, kind config,
        │ and its transitions   │  JsonLogic operators, set/clear
        └───────────────────────┘
                    │
                    ▼
        ┌───────────────────────┐
        │ Check the whole graph │  targets exist, no orphans,
        │                       │  a terminal state is reachable
        └───────────────────────┘
                    │
                    ▼
        ┌───────────────────────┐
        │ Check across states   │  edges of call, parallel and wait
        │                       │  states, result keys, roles
        └───────────────────────┘
                    │
                    ▼
             FSMDefinition
```

A state has one of five kinds, decided by which field it sets:

- no kind field: `conversation`, the model extracts data and writes a reply.
- `llm`: one model completion (tool calling, structured output or plain text).
- `call`: run a tool or another FSM and route on the outcome.
- `parallel`: run several calls at once and join the results.
- `wait`: stop until a named notice arrives from outside.

A state with no transitions is terminal. A transition can carry a JsonLogic condition (a JSON format for boolean expressions); among the transitions whose conditions pass, the lowest `priority` number wins.

The definition also has a fingerprint: `fsm_id_of` hashes every field that differs from its default, so adding a new optional field to the models does not change the id of an existing FSM.

An executable is a second kind of document in this package: a header (id, contract, requirements, lifecycle) around an FSM body. `executable_instance` fills its options and variables in and returns an `FSMDefinition` plus a record of what was chosen.

## Files

- `__init__.py` - the public names of the package.
- `fsm.py` - `FSMDefinition`, conversation history, context and instance models, the `fsm_id` hash.
- `state.py` - the `State` model.
- `transition.py` - transitions, conditions, and helpers that walk JsonLogic.
- `kinds.py` - config models for `llm` and `call` states and the `synthesize` form, context scoping, shared key-name rules.
- `parallel.py` - config models for `parallel` states.
- `wait.py` - config model for `wait` states.
- `call_eval.py` - the `call.eval` option: call an FSM that is held as a value in the context.
- `call_chain.py` - helpers that write a linear graph of `call` states as a dict.
- `arrival.py` - fields applied when a state is entered (`set`, `clear`, `say`, `result`) and the visit counter.
- `role.py` - `Role`: a named persona, model connection, tool list, approval and time budget a state can use.
- `synthesize_form.py` - expands a `synthesize` state into four ordinary states: three `call` states (compile, run, count) and a last `conversation` state that clears the helper keys and carries the author's transitions.
- `classification.py` - intent classification schemas and results.
- `extraction.py` - per-field extraction config and `typed_field_extraction`.
- `pass_models.py` - requests and responses for data extraction and reply generation.
- `completion.py` - wire models for one LLM completion, plus usage counters.
- `results.py` - transition evaluation results, `AdvanceResult`, the shared result-record shape.
- `errors.py` - `FSMError` and its subclasses.
- `limits.py` - identifier pattern, size caps, default result keys.
- `schema.py` - which definition version introduced each field.
- `legacy.py` - reads the old state field name `completion` as `llm`.
- `expand.py` - the template expander (`$` expressions and `$each` loops in a JSON document).
- `patch.py` - a bounded JSON Patch applier (`add`, `remove`, `replace`, `test`).
- `executable.py` - the executable envelope model and its parser.
- `executable_pattern.py` - the executable body: FSM, options, variants, agent settings.
- `executable_instance.py` - turns an envelope plus options and variables into an `FSMDefinition`, and computes its identity hashes.
- `executable_preset.py` - resolves an executable that `extends` another one.
- `schemas/executable.schema.json` - generated JSON Schema of the executable envelope.

## How to use it

No model or API key is needed to define and validate an FSM. From the repository root:

```bash
.venv/bin/python -c "
from fsm_llm.core.definitions import FSMDefinition, fsm_id_of

d = FSMDefinition(
    name='Greeter',
    description='Say hello, then stop',
    initial_state='hello',
    states={
        'hello': {
            'id': 'hello',
            'description': 'Greet',
            'purpose': 'Greet the user',
            'response_instructions': 'Say hello',
            'transitions': [
                {'target_state': 'bye', 'description': 'after the greeting'}
            ],
        },
        'bye': {
            'id': 'bye',
            'description': 'End',
            'purpose': 'End',
            'say': 'Goodbye.',
        },
    },
)
print(d.version, d.states['bye'].kind, fsm_id_of(d))
"
```

It prints the definition version (`5.0`), the kind of the `bye` state (`conversation`) and an id of the form `fsm_Greeter_<8 hex characters>`. A broken definition, for example a transition to a state that does not exist, raises a pydantic `ValidationError` (a `ValueError`) whose text names the problem.

## Things to know

- Import common names from `fsm_llm.core.definitions`. The executable modules, `expand.py` and `call_chain.py` are not re-exported; import them by module, for example `from fsm_llm.core.definitions.executable import parse_executable`.
- A template document (one with a top-level `template` key) is expanded by the loader in `core/loaders.py`, not by the `FSMDefinition` constructor.
- `fsm_id` is a hash of the fields that differ from their defaults. Setting an explicit non-default `version` changes it; omitting `version` does not.
- A definition that declares an older `version` than the fields it uses still loads; a warning is logged.
- Context keys that start with `_`, `system_`, `internal_` or `__` are internal. Most key names a definition declares (results, returns, `set`, `clear`) must be public, not secret-looking and not reserved (`visits` is reserved).
- System prompts in a request are capped at 30000 characters and user messages at 10000. `checked()` on a request model raises `PromptTooLargeError` above that.
- A document with the old `completion` state field loads only when it declares an explicit `version` below 5.0; at 5.0 or with no version it is refused. `fsm-llm-validate --fsm FILE --upgrade` rewrites the file.
- `schemas/executable.schema.json` is generated. Regenerate it with `.venv/bin/python -m tests.executables_corpus --write` after changing the envelope models.
