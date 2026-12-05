# test_fsm_llm_workflows

The pytest suite for `fsm_llm.workflows`, the async workflow engine that lives in `src/fsm_llm/workflows/` of the FSM-LLM repository. None of the tests call a real LLM or the network.

## What it is for

`fsm_llm.workflows` runs workflows: named graphs of steps (automatic transitions, conditions, API calls, LLM calls, timers, waits for events, parallel groups, retries, switches, agents and FSM conversations). An engine keeps workflow instances in memory and moves them from step to step. This suite checks that each step type behaves correctly on its own, that the engine moves instances through their statuses correctly, and that bugs found in past audits stay fixed.

## How it works

Most tests build a step or a small workflow directly in Python, run it, and check the result:

- Step tests call `await step.execute(context)` on one step and check the returned `WorkflowStepResult` (`success`, `next_step_id`, `data`, `error`).
- Engine tests build a workflow with `create_workflow(...)`, `with_initial_step(...)` and `with_step(...)`, register it on a fresh `WorkflowEngine()`, call `start(...)`, then check the instance status (`PENDING`, `RUNNING`, `WAITING`, `COMPLETED`, `FAILED`, `CANCELLED`) and its context.
- LLMs, agents and the core `fsm_llm.API` are replaced by small fake classes or `unittest.mock.MagicMock`. `ConversationStep` tests patch `fsm_llm.workflows.steps.conversation.API` (the module that reads it).
- Timing tests use real sleeps and tiny timeouts (0.05 s to 0.5 s). Most sleeps are short (0.01 s to 1 s); the `slow` tests in `test_step_timeouts.py` sleep 5.0 s and rely on a 0.1 s step timeout to cut them off.

Async tests need no decorator: the repository's `pyproject.toml` sets `asyncio_mode = "auto"`.

## Files

- `support.py` - helpers that more than one test file uses (a wait-then-done workflow builder, `_settle`, fake LLM responses, `_registry`). Not collected: the name has no `test_` prefix.
- `test_workflows.py` - exceptions, models (`WorkflowStatus`, `WorkflowEvent`, `WorkflowStepResult`, `WorkflowInstance`, `EventListener`, `WaitEventConfig`), definition validation, basic DSL, internal-key filtering, terminal routing on `""`, nested-step serialization, package exports.
- `test_dsl.py` - every DSL factory (`auto_step`, `api_step`, `llm_step`, `timer_step`, ...), the `WorkflowBuilder` fluent builder, and the `create_linear_workflow`, `create_conditional_workflow`, `create_event_driven_workflow` helpers. The builder classes pin that `build()` always validates (an empty builder is refused), that step call order is kept (the last `set_initial_step` is initial but the step keeps its position), that every failure inside `build()` is a `BuildError` chained from its cause, and that each build is isolated (mutating the builder after a build, or the product before the next build, touches neither; steps stay shared by reference).
- `test_steps.py` - execution of `AutoStep`, `ConditionStep`, `APIStep`, `WaitEventStep`, `TimerStep`, `ParallelStep`, `ConversationStep`, the layout of the `steps/` package and the edges of each step module.
- `test_new_steps.py` - `SwitchStep`, `RetryStep`, `AgentStep`, their DSL factories, and engine instance removal and purging.
- `test_step_timeouts.py` - the per-step `timeout_seconds` field and the `_with_timeout` helper. The slow ones are marked `slow`.
- `test_engine_lifecycle.py` - the engine's lifecycle and resources: instance ids, `max_seconds` deadlines, loops and the step budget, release of timers and listeners on cancel and close, definition pinning, hooks and the engine API, silent logging by default (a subprocess), failures raised by steps, async `aggregation_function`, the announced first RUNNING, per-instance locking, terminal-status guards, float timeouts, the package layout of `engine/`.
- `test_wait_events.py` - waits and timers: event isolation between instances, correlation keys and targeted events, wait timeouts, re-waits, timer keys and re-arming, timers on finished instances, completing from a wait, listener cleanup.
- `test_removed_keywords.py` - a removed keyword spelling (`error_state=`, `timeout=`, `default_state=`, `timeout_state=`, `next_state=`, `workflow_timeout=`) raises a `ValidationError` on the pydantic workflow models and the new spelling works.
- `test_workflow_executable.py` - the adapter that runs a `workflow` document as an executable: registration, identities, the result table (sync and async), budgets, cancel, the refusal of pausing steps and the engine closed on every path.
- `test_executable_context.py` - the run context an `ExecutableStep` inherits from the adapter (model, event log, cancel token, registry, narrowed limits) and its reset.
- `test_input_parts.py` - `ExecutableStep.input_parts`: the join of the parts that have a value, labels as `<label>:`, a blank line between, an empty field left out of `serialize()`, the refusals (both maps, an empty list, a line break in a label, an unknown field of a part).
- `test_serialize_golden.py`, `golden_corpus.py` - the bytes of `serialize()` and the loader round trip against a golden written before the workflow kind existed.
- `__init__.py` - empty package marker.

## How to use it

From the repository root, with the project virtualenv:

```bash
.venv/bin/python -m pytest tests/test_fsm_llm_workflows/
.venv/bin/python -m pytest tests/test_fsm_llm_workflows/ -m "not slow"
.venv/bin/python -m pytest tests/test_fsm_llm_workflows/test_steps.py -k ParallelStep
```

The full run takes about 10 to 15 seconds. `-m "not slow"` skips the slow timeout tests.

## Things to know

- Tests import from `fsm_llm.workflows` (a subpackage of `fsm_llm`), not from a separate `fsm_llm_workflows` package.
- The `slow` tests each wait for a 0.1 s timeout on a 5 s sleep.
- `test_engine_lifecycle.py::TestLoggingOffByDefault` starts a Python subprocess to check that workflow logs stay off until `fsm_llm.logging.enable_library_logging()` is called.
- Several concurrency tests repeat a race 5 or 20 times and accept either outcome of the race, but always check that a step body ran at most once and that nothing raised.
