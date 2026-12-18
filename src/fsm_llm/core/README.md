# core

`fsm_llm.core` (in `src/fsm_llm/core/`) is the bottom layer of the FSM-LLM package. FSM-LLM is a Python framework that runs chatbots and agents from JSON files describing finite state machines (FSMs: named states joined by transitions that fire on conditions). `core` says what such a definition is, whether one is valid, which transition fires for a given set of data, and how to draw it. It never calls a model.

## What it is for

A bot is described in a JSON file: states, and transitions between them guarded by conditions. Everything that can be decided from that file and a dict of data, without an LLM, lives here. That covers the data model, the loader, the validator, the condition language and the rule that picks the next state. It also holds the plain-file libraries where named FSMs and executables are saved, and the small shared vocabularies (run statuses, reason codes) that the rest of the package uses. The layers above (the LLM layer, the engine, tools, agents) import `core`; `core` does not import them.

## How it works

```text
              FSM definition (JSON file or dict)
                              │
                              ▼
                 ┌──────────────────────────┐
                 │ loaders.py               │
                 │ read JSON, expand        │
                 │ templates and synthesize │
                 └──────────────────────────┘
                              │
                              ▼
                 ┌──────────────────────────┐
                 │ definitions/             │
                 │ FSMDefinition validates  │◄── state_kinds.py
                 │ states, edges, the graph │    rules per state kind
                 └──────────────────────────┘
                              │
          ┌───────────────────┼───────────────────┐
          ▼                   ▼                   ▼
 ┌────────────────┐  ┌────────────────┐  ┌────────────────┐
 │ verify/        │  │ transition_    │  │ visualize/     │
 │ find defects   │  │ evaluator.py   │  │ draw as ASCII, │
 │ before a run   │  │ pick the next  │  │ Mermaid or DOT │
 └────────────────┘  │ state          │  └────────────────┘
          │          └────────────────┘
          ▼                   │
 ┌────────────────┐           ▼
 │ *_library.py   │  ┌────────────────┐
 │ save checked   │  │ expressions/   │
 │ files by name  │  │ run JsonLogic  │
 └────────────────┘  │ conditions     │
                     └────────────────┘
```

The transition rule is short. Of the transitions whose conditions pass, the one with the lowest `priority` number wins (deterministic). If two or more targets tie at that number, the result is ambiguous and the engine asks a classifier model to choose. If none passes, the result is blocked and the conversation stays where it is. Transitions to the same target that tie count as one candidate.

A state has one of five kinds, decided by which config field it sets: `conversation` (the default), `llm`, `call`, `parallel` and `wait`. The rules each kind owns are registered once in `state_kinds.py`, and the loader, validator and analyses all read that registry.

## Subdirectories

- `definitions/` - Pydantic models (classes that check their own data) of states, transitions, roles and extraction, the core exceptions, the template expander and the executable document format. Building an `FSMDefinition` validates it.
- `expressions/` - `evaluate_logic`, a bounded evaluator of JsonLogic (conditions written as JSON, such as `{">=": [{"var": "age"}, 18]}`). Used by the transition evaluator and the template expander.
- `verify/` - `FSMValidator`, the stricter `check_fsm` and `check_executable`, the rules for documents a model wrote, and the `fsm-llm-validate` command.
- `visualize/` - `build_fsm_graph`, `to_mermaid`, `to_dot`, ASCII diagrams and the `fsm-llm-visualize` command.

## Files

- `loaders.py` - reads an FSM JSON file, expands a `template` header or a `synthesize` state, returns an `FSMDefinition`.
- `transition_evaluator.py` - `TransitionEvaluator`: deterministic, ambiguous or blocked.
- `state_kinds.py` - the registry of the five state kinds and the rules each owns (`KindSpec`, `KINDS`, `kind_of`).
- `state_kinds_forms.py` - `RawLintServices`, a small helper type for the kind lints.
- `kind_hooks.py` - default and shared hook functions for the kind registry.
- `kind_llm.py` - hooks of the `llm` kind (one model completion as a state).
- `kind_call.py` - hooks of the `call`, `parallel` and `wait` kinds, including the load-time check of their outgoing edges. A failed or aborted result must route to the state's `on_failure` edge. The one exception is a `wait` with a timeout: its timeout result (`failed` with reason `budget_spent`) must route to the state's `on_timeout` edge instead.
- `codes.py` - closed vocabularies: `Status`, `Reason`, `Lifecycle`, `MessageSource`, `Purpose`, `CompletionKind` and failure codes.
- `results.py` - `RunResult` and `Identity`, what a finished run reports.
- `coerce.py` - reads model-supplied numbers, confidences and yes/no words safely.
- `names.py` - `NameRegistry`, a mapping from names to Python objects, optionally filled from package entry points.
- `redaction.py` - `redact_context`, replaces secret-looking values before data is logged.
- `tool_observer.py` - the hook through which tool calls and approval requests reach the event log.
- `fsm_library.py` - named FSMs stored as `<root>/fsms/<name>.json`.
- `executable_library.py` - named executables stored as `<root>/executables/<name>.json`.
- `design_library.py` - saved design sessions stored as `<root>/design/<name>.json`.
- `__init__.py` - empty. Import from the module or subpackage by name.

## How to use it

No model or API key is needed. From the repository root:

```bash
.venv/bin/python -c "
from fsm_llm.core.definitions import FSMContext, FSMDefinition
from fsm_llm.core.transition_evaluator import TransitionEvaluator

fsm = FSMDefinition(
    name='Door',
    description='Open only for an adult',
    initial_state='ask',
    states={
        'ask': {
            'id': 'ask',
            'description': 'Ask the age',
            'purpose': 'Learn the age',
            'response_instructions': 'Ask for the age',
            'transitions': [{
                'target_state': 'inside',
                'description': 'adult',
                'conditions': [{'description': 'age is 18 or more',
                                'logic': {'>=': [{'var': 'age'}, 18]}}],
            }],
        },
        'inside': {'id': 'inside', 'description': 'Done',
                   'purpose': 'Done', 'say': 'Come in.'},
    },
)
ev = TransitionEvaluator()
for age in (30, 12):
    r = ev.evaluate_transitions(fsm.states['ask'], FSMContext(data={'age': age}))
    print(age, r.result_type.value, r.deterministic_transition)
"
```

It prints:

```text
30 deterministic inside
12 blocked None
```

For a definition in a file:

```bash
fsm-llm-validate --fsm my_bot.json
fsm-llm-visualize --fsm my_bot.json --format mermaid
```

## Things to know

- `FSMValidator` never refuses what the loader accepts. `check_fsm` is stricter and also flags things like traps, so a definition can load and still have `check_fsm` errors.
- Saving an FSM to a library is refused for load and validator errors (and role errors when a catalog is given), but not for flow defects, which come back as warnings. Saving an executable runs the full check for model-written documents before the file exists.
- A library name is 1 to 64 characters of `a-z`, `0-9`, `-` and `_`, starting with a letter or digit. Input is lowercased and whitespace runs become `-`. Symlinks are refused.
- Design session files are created with mode 0600, because they hold what the user typed.
- `redact_context` keeps a matched key and replaces its value with `<redacted>`.
- Members of the enums in `codes.py` compare equal to their strings. Use `.value` when putting one into text.
- `codes.py`, `results.py` and `names.py` are meant to be imported by module name (for example `from fsm_llm.core.codes import Status`).
