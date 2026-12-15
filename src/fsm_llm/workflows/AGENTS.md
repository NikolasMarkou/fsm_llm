# fsm_llm.workflows

Path: `src/fsm_llm/workflows`
Purpose: a builder that writes a workflow as an FSM plus the tools its states apply. No engine.

## Scope

`builder.py` (`Workflow`, `END`, `FAILED`; its module docstring is the contract), `exceptions.py` (`WorkflowError`, `WorkflowDefinitionError`), `__init__.py`. The `workflows` extra of `pyproject.toml` is empty.

## Rules

- One evaluator: this package never loops over states, holds a stack or starts a run of its own. A new workflow feature is a shape the builder writes with `call`, `parallel`, `wait`, transitions and `set`; if the kernel cannot say it, that is a kernel change, not a second runner here.
- A step function is a primitive tool: declared `takes` in, declared `gives` out. Do not hand a step the whole context. It is registered as `step_<id>`, never under the bare id (D-009 of plan f5f132be: a `call` resolves a frame before a tool, so a step named `debate` ran the registry's `debate`).
- A name the builder writes (`<id>_merged`, `<id>_retry`, `wave_<ids>`) that a step of the same name would replace is a build error; a step that a wave would silently change (`retries`, `on_error`, `next`, `when`, `requires_approval`) is refused, not dropped.
- Every state the builder writes is silent (`response_instructions` empty) unless the host passed it through `state`.
- Transitions carry distinct priorities, so no edge is ambiguous and no classifier call is made.
- Tests: `tests/test_fsm_llm_workflows/`. Examples under `examples/workflows/` are scored by `fsm-llm-eval`.
