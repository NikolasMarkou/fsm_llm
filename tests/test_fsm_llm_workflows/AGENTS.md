# test_fsm_llm_workflows

Path: `tests/test_fsm_llm_workflows`
Purpose: pytest suite for `fsm_llm.workflows`, the builder that writes an FSM and its tool registry.

## Scope

`test_builder.py` builds flows and runs them on `API` with no real model. Nothing here tests the call, parallel or wait forms themselves: those rows are in `tests/test_fsm_llm/`.
