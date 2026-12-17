# fsm_llm.meta.builders

The code that turns what a model proposes into an actual document for FSM-LLM. It is part of the meta-builder (`fsm_llm.meta`, in `src/fsm_llm/meta/`), which lets a model design a chatbot, a workflow or an agent.

## What it is for

FSM-LLM runs JSON documents. An FSM (finite state machine) is a set of named states with transitions between them. A workflow is a document that runs other executables (runnable documents with an id) one after another. An agent here is a preset: an existing agent pattern plus a task template and options.

Models are unreliable at writing whole JSON documents, so they are not asked to. A model names states, steps or a base pattern, and this package writes the rest: keys, ids, extraction entries, contracts and requirements. The result is then checked, and each problem comes back as a readable message that a repair round can act on.

## How it works

```text
              names and texts written by a model
                              │
               ┌──────────────┴──────────────┐
               ▼                             ▼
    ┌─────────────────────┐       ┌─────────────────────┐
    │ fsm.py              │       │ executables.py      │
    │ FSMArtifactBuilder  │       │ assemble_workflow   │
    │ add states, edges   │       │ assemble_agent      │
    └─────────────────────┘       └─────────────────────┘
               │                             │
               ▼                             ▼
    ┌─────────────────────┐       ┌─────────────────────┐
    │ validate_complete() │       │ check_executable()  │
    │ FSMDefinition loads │       │ with an allow-list  │
    └─────────────────────┘       └─────────────────────┘
               │                             │
               ▼                             ▼
      dict from build(),            Draft(document, errors,
      or BuildError                 progress, summary, review)
```

For an FSM you call methods on a builder object, one change at a time, and then `build()`. For a workflow or an agent you pass the whole compact reply to one function and get back a list of refused items plus a `Draft`.

## Files

- `__init__.py` - re-exports `FSMArtifactBuilder`, the only name in `__all__`.
- `fsm.py` - `FSMArtifactBuilder`, plus the checks for a model-written context key (`check_context_key`) and role name (`check_role_name`).
- `executables.py` - the workflow and agent side: which executables may be used, how a compact spec is compiled into a document, how it is checked, and the `Draft` record.

## How to use it

Build an FSM, from the repository root with `.venv/bin/python`:

```python
from fsm_llm.meta.builders import FSMArtifactBuilder

b = FSMArtifactBuilder()
b.set_overview("greeter", "Asks for a name")
b.add_state(
    "ask", "Ask", "Get the name",
    extraction_instructions="The user name",
    response_instructions="Ask for the name",
    required_context_keys=["user_name"],
)
b.add_state("bye", "End", "Say goodbye", response_instructions="Say goodbye")
b.add_transition(
    "ask", "bye", "Name known",
    conditions=[{"description": "name set", "requires_context_keys": ["user_name"]}],
)
fsm = b.build()  # a dict; raises BuildError if it is incomplete
```

Build a workflow from the built-in executables:

```python
from fsm_llm.meta.builders.executables import (
    assemble_workflow, default_registry, workflow_targets,
)

targets = workflow_targets(default_registry(), only=["adapt"])
errors, draft = assemble_workflow(
    "two step", "Draft, then check the draft",
    [("draft", "adapt", "input"), ("check", "adapt", ["input", "draft"])],
    targets,
)
print(errors, draft.errors)  # [] []
print(draft.review)
```

No model and no network are needed for either example.

## Things to know

- In an FSM state that has `required_context_keys`, the extraction text you give is not stored as `extraction_instructions`. It becomes one `field_extractions` entry per key, with two fixed sentences added that tell the model to leave the value unset unless this message states it.
- A state with no required keys takes its extraction keys from the `requires_context_keys` of its outgoing edges. With no keys at all, the text stays as `extraction_instructions`.
- Mutators return the builder, so calls chain. Soft problems are collected as warnings: read them with `take_warnings()`.
- A workflow step id must be a simple identifier. `input`, `done` and `failed` are reserved. A step may read only `input` and the ids of earlier steps.
- A refused workflow step is left out of the document and named in the returned errors. Always read both `errors` and `draft.errors`.
- An agent task template must contain `{{request}}`, where the user's text goes.
- A document that passes the check is valid. That does not mean it gives good answers when run.
