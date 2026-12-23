# fsm_llm.workflows

Path: `src/fsm_llm/workflows`
Purpose: a builder that writes a workflow as an FSM definition plus the tools its states apply. No engine of its own; `fsm_llm.API` runs the result.

## Scope

In: graph writing for steps, branches, waits and dependency waves; a thin `api()` and `run()` over `API`; the workflow exceptions.
Out: state evaluation, the `call`, `parallel` and `wait` state kinds, notices, tool execution, approval. Those live in core, `engine`, `tools` and `policy` of `src/fsm_llm/`.

## Architecture

```mermaid
flowchart TD
    M["Workflow methods: step, call, parallel, branch, switch, assign, wait, state"] -->|_add| S["_steps: id to step dict"]
    M -->|"_function stages, _add registers: step, parallel parts"| T["ToolRegistry: step_<id>"]
    S --> O["_ordered: declaration order, or waves from after="]
    O --> W["_states per step (+ _merge, _retry)"]
    W --> V["build: add end/failed, FSMDefinition.model_validate"]
    V --> A["api: join host tools, check parallel targets, _NoModel if no model is needed"]
    T --> A
    A --> R["run: start_conversation, run_until_terminal, map to RunResult, close"]
```

States written per step kind:

| Step | States | Edges (lowest priority wins) |
| --- | --- | --- |
| `step`, `call` | `<id>` with a `call` form, result key `<id>_result`; with `retries` also `<id>_retry` | retry 10, `when` cases 100+position (guarded by success), onward 800 (success), error 900 (failed or aborted) |
| `parallel` | `<id>` with a `parallel` form returning `<id>_result_all`; `<id>_merged` when any part has `gives` | success also requires every declared part output present; a missing one takes the error edge |
| `wait` | `<id>` with a `wait` form | as `call`, plus `on_timeout` at 50 gated on failure with reason `budget_spent` |
| `branch`, `switch` | `<id>` | cases at 100+position, default/onward at 800, ungated |
| `assign` | `<id>` with `set` | onward at 800 |
| `state` | `<id>` = `{id, description, purpose, **spec}` | host's `transitions`, else one edge to the following step at 100 |
| wave of 2+ ready steps | `wave_<ids>` (name cut at 60 chars) as a `parallel` step | as `parallel` |

`end` (result `ok`) and `failed` (result `failed`) are added only when some edge reaches them.

## Key files

| File | Role | Notes |
| --- | --- | --- |
| `builder.py` | `Workflow`, `END`, `FAILED`, `_NoModel`, priorities, `STEP_TOOL_PREFIX` | Module docstring is the interface contract; read the comment on `STEP_TOOL_PREFIX` before touching tool naming |
| `exceptions.py` | `WorkflowError(FSMError)`, `WorkflowDefinitionError(WorkflowError)` | Message first, `details` from `FSMError` |
| `__init__.py` | Static `__all__`: `END`, `FAILED`, `Workflow`, `WorkflowDefinitionError`, `WorkflowError`, `__version__` | |
| `__version__.py` | Re-exports `fsm_llm.__version__.__version__` | |

## Public interface

Imported by name: `from fsm_llm.workflows import Workflow`. `END = "end"`, `FAILED = "failed"`.

Every step method returns the `Workflow` (chaining):

```python
Workflow(name: str, description: str = "")
step(id, fn, *, takes=(), gives=(), next=None, when=(), on_error=FAILED,
     retries: int = 0, timeout_seconds: float | None = None,
     requires_approval: bool = False, after=())
call(id, target: str, *, takes: Sequence[str] | Mapping[str, Any] = (),
     gives: Mapping[str, str] | None = None, next=None, when=(),
     on_error=FAILED, retries: int = 0, after=())
parallel(id, parts, *, next=None, on_error=FAILED, after=())
    # part: (id, fn, takes, gives) or (id, fn, takes, gives, timeout_seconds)
branch(id, cases: Sequence[tuple[Any, str]], default: str | None = None, *, after=())
switch(id, key: str, cases: Mapping[Any, str], default: str | None = None, *, after=())
assign(id, values: Mapping[str, Any], *, next=None, after=())
wait(id, notice: str, *, correlation_key: str, gives: Mapping[str, str] | None = None,
     next=None, on_error=FAILED, timeout_seconds: float | None = None,
     on_timeout: str | None = None, after=())
state(id, spec: Mapping[str, Any], *, after=())
build() -> tuple[dict[str, Any], ToolRegistry]
api(**api_kwargs) -> fsm_llm.API
run(context: Mapping | None = None, *, max_steps: int = 1000,
    max_seconds: float | None = None, **api_kwargs) -> fsm_llm.core.results.RunResult
```

- `step` `gives` is a list of keys of the returned dict (`value.<key>`). `call` and `wait` `gives` map a context key to an output path.
- `when` is a list of `(JsonLogic, target)` tried in order before `next`.
- `build` runs nothing. It raises `WorkflowDefinitionError` for no steps, unknown targets, unknown `after=` ids, an `after=` cycle, a generated state name that collides, a step that cannot join a wave, and anything `FSMDefinition.model_validate` refuses.
- `api` merges `tools=` from the caller with the flow's tools; with `targets=` it refuses a `parallel` branch whose target is not a tool.

## Data shapes

- Definition: `{name, description, initial_state, version: "5.0", states}`, plus `handler_only_keys` (sorted `correlation_key`s) when there is a `wait`.
- Context keys the builder writes: `<id>_result` (form record), `<id>_result_all` (list of part values), `<id>_tries` and `<id>_retrying` (retry counter and re-entry flag). They are public and appear in `RunResult.outputs`.
- `RunResult` from `run`:

| End of run | status | reason |
| --- | --- | --- |
| Terminal state with a `result` | that result's status | that result's reason; for failed/aborted with none, `last_failure_reason`, or `return_keys_missing` for an ok parallel record with a missing part key |
| `RunBudgetExceededError` | `aborted` | `budget_spent` |
| `LLMResponseError` | `failed` | `reason_of_llm_error` (`prompt_too_large` or `provider_error`) |
| Suspended, `needs_user_input` | `aborted` | `needs_user_input` |
| Suspended, any other reason | `running` | the suspension reason |

## Invariants and constraints

- One evaluator: this package never loops over states, holds a stack or runs steps itself. A new feature is a shape written with `call`, `parallel`, `wait`, transitions and `set`; if the kernel cannot express it, change the kernel.
- A step function is registered as `step_<id>` (`STEP_TOOL_PREFIX`), never under its bare id: a `call` resolves a frame before a tool, so a bare `debate` would run a registry's `debate` instead of the function. Parallel part ids get the same prefix.
- A step function gets only its declared `takes` (tool schema: each key required, any value) and contributes only its declared `gives`.
- A generated name (`<id>_merged`, `<id>_retry`, `wave_<ids>`, `end`, `failed`) that collides with another state is a build error, never a replacement.
- A wave refuses what a `parallel` state would drop (`_WAVE_DROPS`: `retries`, `on_error`, `next`, `when`, `approval`), non-call steps, and `call` outputs other than `value` or `value.<field>`. Refuse; do not drop.
- States the builder writes are silent (`response_instructions: ""`). Only a `state(...)` spec can make the model speak or extract.
- Builder-written edges of one state carry distinct priorities, so they never tie and need no classifier call. This says nothing about `transitions` a host passes to `state`.
- Priority constants in `builder.py`: `RETRY_PRIORITY = 10`, `TIMEOUT_PRIORITY = 50`, `WHEN_PRIORITY = 100`, `ONWARD_PRIORITY = 800`, `ERROR_PRIORITY = 900`. `DEFAULT_MAX_STEPS = 1000`.
- Retries are per entry: `<id>` resets `<id>_tries` to 0 unless `<id>_retrying` is set, and `<id>_retry` increments and sets the flag.
- `_NoModel` is installed only when no `llm_interface`/`model` kwarg is given, `resolve_model()` raises `ModelNotConfiguredError` and `_asks_a_model` is false. `_asks_a_model` is true for a state whose `response_instructions` is anything but the empty string (`state.get("response_instructions") != ""`, so a `state(...)` spec that omits the key counts as asking) and that has no `say`, or with any of `llm`, `extraction_instructions`, `required_context_keys`, `field_extractions`, `classification_extractions`. A `call` to a non-tool target counts as asking when `targets=` is given. Never add a default model.
- `run` always closes its `API`, including a run that ends `running` at a `wait`.
- `max_seconds` is read between steps and interrupts none.

## Dependencies

- `fsm_llm` (`API`), `fsm_llm.core.definitions` (models, errors), `core.definitions.call_chain` (`edge`, `silent_state`, `status_in`), `core.definitions.results` (`last_failure_reason`), `core.codes`, `core.names`, `core.results`.
- `fsm_llm.engine.api.suspension.run_suspension`, `fsm_llm.llm` (`LLMInterface`, `resolve_model`), `fsm_llm.llm.failures`, `fsm_llm.runtime.filtering.visible_outputs`, `fsm_llm.tools.ToolRegistry`.
- `.importlinter` puts `workflows` on one layer with `agents`, `synthesis` and `reasoning` as independent siblings; do not import those from here.
- No third-party dependency of its own; the `workflows` extra in `pyproject.toml` is empty.

## Failure modes

- `WorkflowDefinitionError`: see `build` and `api` above; also a non-identifier step id, a reused step id, a `step` or parallel part whose `step_<id>` tool is already registered (an earlier step or part, or a repeated part id), and a non-callable `fn`. A `step` or `parallel` call that raises adds no step and no tool: its tools are staged and `_add` registers them last.
- `NameCollisionError` (not `WorkflowDefinitionError`): a host tool in `api(tools=)` that takes a `step_<id>` name.
- A step function that raises, times out or returns without a declared key fails the call and takes the retry or `on_error` edge.
- A flow that stands still on a gate (no edge passes) returns `aborted/needs_user_input`.
- A flow that asks a model with none configured raises the usual `ModelNotConfiguredError` from `API`.

## Working here

- Tests: `.venv/bin/python -m pytest tests/test_fsm_llm_workflows/` (no real model). The form semantics themselves are tested under `tests/test_fsm_llm/`.
- Examples that use this API: `examples/workflows/`; update them in the same commit as a breaking change. `tests/test_examples/` checks that their calls bind.
- A public signature or export change needs `make api-snapshot` (`tests/fixtures/api_snapshot.txt`) and a `CHANGELOG.md` entry, `**BREAKING:**` for a removal or rename.
- Keep the module docstring of `builder.py` in step with behavior; it is the contract.
- A new step kind: add a public method that calls `_add`, handle it in `_states` and `_form`, add its generated names to the collision check in `build`, and decide whether it may join a wave (`_wave_part`).
- `builder.py` is subject to the 800-line cap of `tests/test_fsm_llm_regression/test_module_size_guard.py`; split in a pure-move commit before growing it near the cap.
