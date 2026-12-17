# core/verify

This directory (`src/fsm_llm/core/verify/` in the FSM-LLM repository) checks definitions before they run. It checks FSM definitions (JSON files that describe a conversation as states and transitions) and executable documents (a JSON envelope with a header, a contract and an FSM body). It calls no LLM.

## What it is for

A broken FSM usually fails late, in the middle of a conversation. This package finds the problems from the JSON alone. Some are hard errors that the loader would also raise, such as a missing initial state. Others are design defects the loader accepts, such as a loop with no way out or a transition that reads a key nothing ever writes. It also decides what a document written by a model is allowed to contain, and it rewrites older files to the current format when a user asks for that.

## How it works

There are four levels of checking. Each is stricter or more specific than the one before.

```text
          FSM definition (dict)         executable document (dict)
                   │                               │
                   ▼                               ▼
        ┌─────────────────────┐         ┌─────────────────────┐
        │ FSMValidator        │◄────────│ load_executable     │
        │ schema, structure,  │  checks │ envelope, contract, │
        │ cycles, paths       │  body   │ names, model rules  │
        └─────────────────────┘         └─────────────────────┘
                   │                               │
                   ▼                               ▼
        ┌─────────────────────┐         ┌─────────────────────┐
        │ check_fsm           │         │ check_executable    │
        │ + flow analyses     │         │ same report shape   │
        │ + lint, role, team  │         │ + role, team rules  │
        └─────────────────────┘         └─────────────────────┘
                   │                               │
                   └───────────────┬───────────────┘
                                   ▼
                         CheckReport (findings:
                         errors and warnings)
```

1. `FSMValidator` answers "will this load, and what does the graph look like". It is never stricter than the loader (`FSMDefinition`).
2. `check_fsm` adds data-flow and liveness analysis, lint rules, role rules and team rules. It returns a `CheckReport`.
3. `load_executable` checks an executable envelope and its body, and, when the document came from a model, what the model is not allowed to write. `check_executable` returns the same check as a `CheckReport`.
4. `judge_eval_graph` is a separate gate for a graph that arrives as a runtime value (the `call.eval` form of a state). It applies the model rules, a closed allow-list of names, and then `check_fsm`.

## Files

- `__init__.py` - re-exports `FSMValidator`, `FSMValidationResult`, `validate_fsm_from_file`, `upgrade_fsm_file`, `UpgradeResult`.
- `validator.py` - `FSMValidator` and `validate_fsm_from_file`.
- `structure.py` - structure, context-key, kind, unknown-key and version checks used by the validator.
- `graph.py` - complexity, cycle, trap and shortest-path analysis used by the validator.
- `result.py` - `FSMValidationResult`: errors, warnings and info lines.
- `flow.py` - static data-flow and liveness analysis over a loaded definition.
- `check.py` - `check_fsm`, `check_executable`, `CheckReport`, `CheckFinding` and the lint rules.
- `roles.py` - rules for the `roles` table of a definition, and `RoleFacts` (the names a host catalog offers).
- `role_file.py` - reader of the data-only JSON role file used by `fsm-llm-monitor --roles` and `fsm-llm-meta --role-catalog`.
- `team.py` - rules for spawned runs, member names and waits for `call_done`.
- `executable.py` - `load_executable`: the load sequence of an executable envelope.
- `executable_model.py` - what a model-written document may not claim or set; shared with the synthesis policy gate.
- `executable_pattern.py` - extra rules for pattern documents (templates, variants, options, human approval).
- `key_positions.py` - finds every place a raw state names a context key.
- `eval_gate.py` - the gate for a graph value evaluated by a `call` state.
- `upgrade.py` - in-place rewrite of old FSM files and 1.x executable files.
- `cli.py` - the `fsm-llm-validate` command.

## How to use it

From the command line:

```bash
fsm-llm-validate --fsm my_bot.json
fsm-llm-validate --fsm my_bot.json --upgrade
```

The report is printed as JSON on stdout. Exit code 0 means valid, 1 means invalid or a refused upgrade.

From Python:

```python
from fsm_llm.core.verify import FSMValidator
from fsm_llm.core.verify.check import check_fsm

fsm = {
    "name": "Demo",
    "description": "Asks for a name, then says goodbye",
    "initial_state": "ask",
    "states": {
        "ask": {
            "id": "ask",
            "description": "Ask",
            "purpose": "Get the name",
            "required_context_keys": ["user_name"],
            "response_instructions": "Ask for the name",
            "transitions": [{"target_state": "bye", "description": "Always"}],
        },
        "bye": {"id": "bye", "description": "End", "purpose": "Say goodbye",
                "response_instructions": "Say goodbye"},
    },
}

print(FSMValidator(fsm).validate().is_valid)  # True
for f in check_fsm(fsm).findings:
    print(f.severity, f.code, f.state)         # warning hollow-state ask
```

## Things to know

- "Valid" has two meanings here. `CheckReport.is_valid` is false for flow defects such as `trap`. `CheckReport.load_errors` (and `as_verdict()`) count only what stops the definition from being stored, so a flow defect does not.
- A model-written document can be refused for what it claims about itself (a `lifecycle` other than `draft`, a required tool that is not on the allow-list) as well as for what its body contains. No claim excuses something refused in the body.
- Do not add new hard errors to `FSMValidator.validate()`. It must accept everything the loader accepts. Put stricter rules in `check.py`.
- The flow analysis treats every value test in a condition as satisfiable. It is coarse: it can flag a correct FSM and it cannot prove an FSM correct.
- `--upgrade` rewrites the file in place (indent 2, LF line endings). A file it refuses is left byte-identical.
- A role file names the environment variable that holds an API key and the host to send requests to. Treat it as trusted configuration and never load one from someone else.
- `read_role_file` reports most bad files as a `ValueError` starting `role file:`, but not all. A path with a NUL byte gives Python's own `ValueError`, and a `temperature` written as an integer too large for a float gives an `OverflowError`.
- `check.py`, `flow.py`, `executable.py` and most other modules are imported by name; they are not re-exported from `fsm_llm.core.verify`.
