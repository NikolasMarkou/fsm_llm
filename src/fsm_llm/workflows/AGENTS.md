# workflows

Path: `src/fsm_llm/workflows`
Purpose: A builder that writes a workflow as an FSM definition plus the tools its states apply. It has no engine of its own: `fsm_llm.API` runs the result.

## Scope

- In: graph writing for steps, branches, waits and dependency waves; a thin `api()` and `run()` over `API`; the workflow exceptions.
- Out: state evaluation, the `call`, `parallel` and `wait` forms, notices, tool execution, approval. Those are core, `engine`, `tools` and `policy`.
- A subpackage: imported by name (`from fsm_llm.workflows import Workflow`), never by `import fsm_llm`. It imports none of `agents`, `reasoning` or `synthesis`.

## Layout

| Path | Holds |
| --- | --- |
| `__init__.py` | The import surface: `Workflow`, `END`, `FAILED`, the two exceptions, `__version__` |
| `builder.py` | `Workflow` (`step`, `call`, `parallel`, `branch`, `switch`, `assign`, `wait`, `state`, `build`, `as_executable`, `api`, `run`), the edge priorities, `STEP_TOOL_PREFIX`, `_NoModel`. Its module docstring is the interface contract |
| `exceptions.py` | `WorkflowError(FSMError)`, `WorkflowDefinitionError(WorkflowError)` |
| `__version__.py` | Re-exports the package version |

## Rules

- One evaluator: this package never loops over states, holds a stack or runs a step itself. A new feature is a shape written with `call`, `parallel`, `wait`, transitions and `set`; when the kernel cannot express it, change the kernel.
- A step function is registered as the tool `step_<id>` (`STEP_TOOL_PREFIX`), never under its bare id: a `call` resolves a frame before a tool, so a step named like a host target would run that target. Parallel part ids get the same prefix.
- A step function gets only its declared `takes` and contributes only its declared `gives`. A call that returns no declared key fails the step.
- A generated state name (`<id>_merged`, `<id>_retry`, `wave_<ids>`, `end`, `failed`) that collides with another state is a build error, never a replacement.
- A wave (steps made ready together by `after=`, written as one `parallel` state) refuses what that form would drop: `next`, `when`, `on_error`, `retries`, `requires_approval`, a step that is no call, and a `call` output other than `value` or `value.<field>`. Refuse, do not drop.
- A method that raises adds no step and no tool: tools are staged and registered last.
- The states the builder writes hold no `conversation`, so they are silent. Only a `state(...)` spec with one can make the model speak or extract.
- The builder's edges of one state carry distinct priorities (retry, timeout, `when` cases, onward, error, lowest wins), so they never tie and need no classifier call. Keep it so.
- The correlation key of a `wait` is handler-only, so no step gives it: give another key and `assign` it.
- No default model, ever. `_NoModel` is installed only when the caller named no model or interface, none is configured, and no state of the flow asks a model. A flow that asks one gets the `ModelNotConfiguredError` of `API`.
- `run` always closes its `API`, a run that ends `running` at a `wait` included. To notify such a flow, hold the `API` from `api()` instead.
- `max_seconds` is read between steps and interrupts none: a step that blocks needs its own `timeout_seconds`.
- `as_executable(id, takes=, gives=)` makes the flow a `call` target: the step tools go with it as its private tools (`GraphExecutable(tools=)`), never into the registry of the host. The same object runs alone and under the `Runner`.
- `build` runs nothing; it only writes and validates the definition.
- A `call` to a pattern that holds a tool is asked under the approver of its own agent: a flow with an approver cannot call it.

## Failure modes

- `WorkflowDefinitionError`: no steps, an id that is no ASCII identifier or is reused, a function that is not callable, a `step_<id>` tool already registered, an unknown target or `after=` id, an `after=` cycle, a colliding generated name, a step that cannot join a wave, anything `FSMDefinition` refuses, and (in `api` with `targets=`) a parallel branch whose target is not a tool.
- `NameCollisionError` (core): a host tool in `api(tools=)` that takes a `step_<id>` name.
- `run` returns a `RunResult` and raises for none of these: a step that fails takes its retry or `on_error` edge; a spent budget is `aborted/budget_spent`; a provider failure is `failed` with the reason of the error; a flow that stands still on a gate is `aborted/needs_user_input`; a flow suspended at a `wait` is `running`.

## Testing

- `pytest tests/test_fsm_llm_workflows/` (no real model). The forms themselves are tested under `tests/test_fsm_llm/`.
- `examples/workflows/` use this API and `tests/test_examples/` checks that their calls bind: update them in the commit that changes a signature.
