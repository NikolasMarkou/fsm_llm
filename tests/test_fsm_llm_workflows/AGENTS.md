# test_fsm_llm_workflows

Path: `tests/test_fsm_llm_workflows`
Purpose: pytest suite for `fsm_llm.workflows`, the in-memory async workflow engine in `src/fsm_llm/workflows/`.

## Scope

Unit and engine-level regression tests for the workflows subpackage: exceptions, models, definitions, DSL, step types, `WorkflowEngine`, `DependencyResolver`. No real LLM, no network, no filesystem fixtures. LLMs, agents and `fsm_llm.API` are fakes or `MagicMock`. Nothing here tests the core FSM pipeline, agents or monitor packages.

All imports are `fsm_llm.workflows...` (modules `definitions`, `dsl`, `engine`, `exceptions`, `models`, `steps`, plus the package `__init__`). There is no `fsm_llm_workflows` import path.

## Architecture

The test shapes:

```mermaid
flowchart LR
    A[Build step] --> B["await step.execute(ctx)"] --> C[Assert WorkflowStepResult]
    D[create_workflow + with_initial_step/with_step] --> E["WorkflowEngine().register_workflow(wf)"]
    E --> F["await engine.start(id, ctx)"] --> G[process_event / advance / cancel]
    G --> H[Assert instance status, context, timers, listeners]
```

- Async tests rely on `asyncio_mode = "auto"` (repo `pyproject.toml`); some older files still add `@pytest.mark.asyncio`, which is harmless.
- Some engine tests bypass `start` and insert a `WorkflowInstance` straight into `engine.workflow_instances[...]`, then call private methods (`_execute_workflow_step`, `_fail`, `_purge_oldest_terminal_instances`, `_handle_timer_expiration`, `_get_instance_lock`).
- Timing tests use real sleeps: 0.01 s and 0.05 s bodies that finish inside a timeout, 0.3 s and 0.5 s `_SlowStep`/mock delays, a 1 s step against a 0.05 s `max_seconds`, and 5.0 s bodies in the `slow` tests (cut off by `timeout_seconds=0.1`). `_settle(seconds=0.05)` in `support.py` is the wait helper.

## Key files

| File | What it pins |
| --- | --- |
| `support.py` | helpers shared by several test files (`_wait_then_done`, `_settle`, `_FakeLLMResponse`, `_CoreLikeLLM`, `_single`, `_Gen`, `_registry`); not collected (no `test_` prefix) |
| `test_workflows.py` | Exception attributes and hierarchy under `WorkflowError`; `WorkflowStatus` values; `WorkflowEvent` UUID and ISO timestamp dump; `WorkflowStepResult.success_result`/`failure_result`, exception-to-string `error`; `WorkflowInstance` lifecycle and history; `EventListener.is_expired`; `WaitEventConfig` positive timeout; `WorkflowDefinition.validate_structure` errors; step data filter (`TestStepDataInternalKeyFilter`); `""` route completes (`TestSwitchStepTerminalRoute`, `TestWideTerminalPredicateAfterD020Revert`); Timer/Wait reach `WAITING`; `serialize()` of nested `RetryStep.step` and `ParallelStep.steps`; `__all__`, `__version__` equals `fsm_llm.__version__` |
| `test_dsl.py` | Factories `create_workflow`, `auto_step`, `api_step`, `condition_step`, `llm_step`, `wait_event_step`, `timer_step`, `parallel_step`; `create_workflow_builder(...).add_step/set_initial_step/add_metadata/build`; `create_linear_workflow` (empty list raises `ValueError` "at least one step"), `create_conditional_workflow`, `create_event_driven_workflow` |
| `test_steps.py` | `AutoStep` (sync/async action, action error returns a failure result), `ConditionStep`, `APIStep` (exception gives failure to `failure_step_id`), `WaitEventStep` `_waiting_info`, `TimerStep` `_timer_info`, `ParallelStep` (default `step_<i>_<key>` aggregation, custom aggregation, context isolation), `ConversationStep` (needs exactly one of `fsm_file`/`fsm_definition`, mappings, `max_turns`); `TestWorkflowStepsPackageLayout` (step 92: the facade names, the defining module of every class, the forbidding base, `serialize()` tags are class names, the one `_STEP_EXECUTOR`, the `API` patch target, anchors per module, log record names); `TestStepModuleHelpers`, `TestStepKindEdges`, `TestStepKindEdgesWaitsAndConversation`, `TestStepKindEdgesComposite` (step 92: the edges of the routing, call, wait, conversation, agent and composite modules that the mutation proof of the split found unpinned) |
| `test_new_steps.py` | `SwitchStep` (case, default, missing key, numeric value stringified, no default fails); `RetryStep` (retries failures and bare exceptions, re-raises original exception type on exhaustion); `AgentStep`; DSL `agent_step`, `retry_step`, `switch_step`; `remove_instance`, `max_completed_instances` purge |
| `test_step_timeouts.py` | `timeout` default `None`; async actions/conditions over timeout return a failure whose `.error` says "timed out"; sync actions are not wrapped; `APIStep` and `ParallelStep` return failure instead; `_with_timeout` direct calls |
| `test_engine_lifecycle.py` | Engine lifecycle and resources: instance ids (a duplicate `instance_id` raises `WorkflowInstanceError`, cancelling `order` leaves `order_2_timer`), `max_seconds` deadlines, loops and the step budget, release of timers and listeners, definition pinning, the engine API (hooks, `wait=False`, `get_context` copy, `close()`, executor), `TestLoggingOffByDefault` (subprocess), raising steps recording hook, history and cause (F-WE-01), async `aggregation_function` (F-WE-07), the announced first RUNNING (F-WE-13), cancel releasing everything (F-WE-04), per-instance lock concurrency (F4), terminal guards on `_fail` and `cancel` (F5), float `max_seconds` (F7), cancel mid chain, `TestWorkflowEnginePackageLayout` (the `engine/` package of step 91: facade names, shell over its mixins, method owners, anchors, log record names) |
| `test_wait_events.py` | Waits and timers: `process_event` isolation between instances, a re-wait keeps its timeout, wait timeouts and terminal waits, `correlation_key` and targeted events (buffered until the wait is reached), `TestReviewFollowUp`, `schedule_timer` on a terminal instance (F-WE-10), timer keys, re-arm and fired-timer cleanup (F-WE-02), completing from a wait (F-WE-03), the `process_event` `.pop(` source inspection (F-002) |
| `test_removed_keywords.py` | Removed keywords raise instead of being dropped: `AutoStep(error_state=, timeout=)`, `SwitchStep(default_state=)`, `WaitEventConfig(timeout_state=, success_state=)`, `EventListener(success_state=)`, `WorkflowStepResult(next_state=)`, `WorkflowInstance(workflow_timeout=)`; the new spelling works |
| `test_workflow_executable.py` | The adapter of the `workflow` kind (`fsm_llm.workflows.executable`, plan 7d9c0955): kind registration, both identities, every outcome of the result table with a sync and an async row, budgets, cancel before, between and during an `ExecutableStep`, the structure probe and its refusal of pausing steps, the engine closed on every path, composition under one scripted interface, event log and cancel token | Doubles only (`ScriptedLLM`, plain callables); the per-test timeout of the suite bounds every row |
| `test_executable_context.py` | `_RUN_CONTEXT` and `run_context_scope`, and `WorkflowEngine(context=)` (`TestEngineUnderAContext`: one charge per step, a token between steps with no slack, a spent ledger that fails the instance, the scope per step and for a resumed instance): an `ExecutableStep` under a context keeps the parent's model, event log, cancel token, ledger and registry, a limit above the parent's is the step's failure route, the scope is reset after a run, an exception and a cancel, with the variable unset the step is the bare context of before | Blocker rows assert what the double was asked |
| `test_input_parts.py` | the data-only join of `input_parts` (order, labels, no part with a value leaves the input out, a value is never rescanned), the serialize round trip with an empty field omitted, and every refusal; the data-flow rule reading the part keys is in `tests/test_fsm_llm/test_workflow_flow.py` | Run against a recording executable and the real serializer |
| `test_serialize_golden.py`, `golden_corpus.py` | Differential G1 of plan 7d9c0955: the bytes of `serialize()` and `serialize(callables=)` and the `load_workflow` round trip over a corpus of every serializable step class, equal to `tests/fixtures/workflow_serialize_golden.json` (written from the code before the plan); the corpus also reads the two name tables from core | The comparer is shown to fail under planted mutants |
| `__init__.py` | Empty |

## Public interface

This directory exports nothing; its surface is the pytest entry points and the module-level helpers that tests share.

- Run: `.venv/bin/python -m pytest tests/test_fsm_llm_workflows/`; `-m "not slow"` skips the `slow` tests in `test_step_timeouts.py`.
- Helpers in `support.py` and the test files that own them:
  - `_wait_then_done(workflow_id: str, event_type: str = "go", **wait_kwargs) -> WorkflowDefinition`: a `wait_event_step("wait", ...)` routed to a terminal `auto_step("done", ..., next_step_id="")`.
  - `async _settle(seconds: float = 0.05) -> None`: `asyncio.sleep` wrapper used to let background work finish.
  - `_two_waits_workflow(timing_factor=1.0) -> WorkflowDefinition` (in `test_wait_events.py`): `wa` (event `A`, `timeout_seconds=0.1 * timing_factor`, `timeout_step_id="wb"`) -> `slow` (`_SlowStep`, 0.3 s times the factor) -> `wb` (event `B`) -> `got_b` (terminal).
- Class-local helpers: `TestConversationStep._mock_api(collected_data=None, responses=None)` in `test_steps.py` returns a `MagicMock` API (`start_conversation` gives `("conv-1", "Hello!")`, `converse` side effects, `has_conversation_ended` False, `get_data` default `{"name": "Alice"}`); `TestSwitchStep.switch` in `test_new_steps.py` is the only `@pytest.fixture` in the directory. `test_engine_lifecycle.py` builds counting and raising steps inside test classes (`_build_counting_terminal_step`, `_build_counting_waiting_step`, `_make_instance`).
- Library surface exercised: `WorkflowEngine` (`register_workflow`, `start`, `process_event`, `advance`, `cancel`, `remove_instance`, `get_context`, `add_hook`, `close`), step classes in `fsm_llm.workflows.steps`, DSL factories in `fsm_llm.workflows.dsl`, models in `fsm_llm.workflows.models`, exceptions in `fsm_llm.workflows.exceptions`.

## Data shapes

Fakes defined at module level (`support.py` holds `_FakeLLMResponse` and `_CoreLikeLLM`; `_DynamicLoopStep` is in `test_engine_lifecycle.py`, `_SlowStep` in `test_wait_events.py` just above `TestReviewFollowUp`, `_AgentResult` and `_RecordingAgent` in `test_steps.py`):

| Name | Shape |
| --- | --- |
| `_DynamicLoopStep(WorkflowStep)` | `execute` returns `success_result(next_step_id=self.step_id)` (runtime self-loop the static graph cannot see) |
| `_SlowStep(WorkflowStep)` | fields `next_step_id: str = ""`, `delay: float = 0.3`; sleeps `delay` then succeeds to `next_step_id` |
| `_FakeLLMResponse` | `.message: str` |
| `_CoreLikeLLM` | `reply`, `requests: list`; sync `generate_response(request)` records the request and returns `_FakeLLMResponse(reply)` (shape of core `LLMInterface`) |
| `_AgentResult` | `answer`, `success=True`, `final_context` (defaults to `{}`), `structured_output=None` |
| `_RecordingAgent` | `result`, `calls: list[tuple[str, dict]]`; sync `run(task, **kwargs)` records and returns `result` |

Assertions read `WorkflowStepResult` fields `success`, `next_step_id`, `data`, `error`, and `WorkflowInstance` fields `status`, `context`, `history`, `current_step_id`.

## Invariants and constraints

- Internal context keys (prefixes `_`, `system_`, `internal_`, `__`, case-insensitive) are stripped from step results; `_waiting_info` survives via `STEP_INTERNAL_WHITELIST` in `src/fsm_llm/workflows/constants.py`. `TestStepDataInternalKeyFilter` asserts both directions.
- `next_step_id == ""` on any successful result means terminal (D-013, D-020), including when a `RetryStep` returns an inner `SwitchStep` result. `TimerStep`/`WaitEventStep` return `next_step_id=None` and go `WAITING`.
- Concurrency tests loop 5 or 20 times and accept either race winner but require: step body ran at most once, no call raised, final status consistent (`COMPLETED` implies `cancel` returned `False`).
- Cancelling an already `COMPLETED`, `CANCELLED` or `FAILED` instance returns `False` without raising.

Behaviour pinned by the folded 2026-09-27 audit classes (findings in the H, M and L series), spread over the feature files named above:

- Event delivery: one instance's expired deadline or non-`WAITING` status does not stop delivery to others; skipped instances are not mutated. `correlation_key` routes by payload value; `WorkflowEvent(instance_id=...)` targets one instance; an early targeted event is buffered until the wait is reached. An event never moves an instance that has moved to a different wait. Cancelling `process_event` mid-delivery restores undelivered listeners.
- Waits: a follow-up wait on the same event keeps its timeout; timeout without `timeout_step_id` fails the instance and leaves `engine.timers == {}`; `success_step_id=""` completes; `WaitEventConfig` rejects `timeout_step_id` without `timeout_seconds` ("timeout_step_id requires") and empty `event_type`.
- `LLMStep`: accepts an object with sync `generate_response(request)` (core `LLMInterface` shape; request has `user_message` and `system_prompt`) or sync `generate(prompt)` returning `str`; output regex with one group extracts, `""` maps the raw text, a miss leaves the key unset; invalid regex raises `ValueError` "valid regex" at construction; a prompt of 12000 chars keeps `user_message` at or under 10000 and puts the full text in `system_prompt`.
- Fail-closed routing: a failed step with no `error_step_id` has `next_step_id is None` and the instance ends `FAILED` at that step. `AgentStep` with a result `success=False` fails the step.
- `ParallelStep`: a child raising `RuntimeError()` or returning `success=False` with no message still counts as failure; internal-prefix keys (`_secret`, `system_x`) are dropped; `TimerStep` children rejected ("cannot run inside a ParallelStep"); partial data kept on failure; uncopyable context (a `threading.Lock`) falls back to shallow copy.
- Callables returning awaitables (lambda wrapping a coroutine, async `__call__`) are awaited.
- Instance ids: cancelling `order` does not touch `order_2_timer`; a duplicate `instance_id` raises `WorkflowInstanceError` "already in use".
- Deadlines: `max_seconds` fails a `WAITING` instance and clears its listener; a timeout during a step raises `WorkflowTimeoutError` with `.instance_id` set.
- Loops: a 30-step acyclic chain completes; a loop through a `TimerStep` is allowed (`has_cycles()` True, `has_synchronous_cycles()` False); a synchronous cycle fails `validate_structure()` ("synchronous cycle"); a runtime self-loop hits `WorkflowEngine(max_steps=5)` ("Step budget exceeded"). A `RetryStep` wrapping a `TimerStep` counts as pausing.
- `switch_step` DSL with no default fails on an unmatched value; outputs `switch_<step_id>_matched` and `switch_<step_id>_target` reach context.
- `AgentStep`: maps `answer` even with empty `final_context`, also writes `agent_<step_id>_answer` and `agent_answer`; `input_mapping` passes `initial_context=` to `agent.run`; a plain `str` return works; an agent with no `run` is rejected at construction.
- `ConversationStep`: base `timeout` honoured; `require_completion=True` fails when not ended and writes `conversation_<step_id>_ended`; `use_user_input=True` sends `_user_input` via `converse(user_message=..., conversation_id=...)`; accepts an object with `model_dump()`.
- Resources: default `max_completed_instances` is not `None`; `FAILED` instances are purged too; `max_history_entries` caps history (keeps newest).
- Definition pinning: re-registering or mutating a workflow after `register_workflow` does not affect the registered copy or running instances.
- Engine API: `add_hook(fn(name, instance, data))` sees `step_started`, `step_completed`, `status_changed`; a raising hook is ignored. `_user_input` is removed after `advance`. `start(..., wait=False)` runs in the background and skips an instance cancelled before it runs. `get_context` returns a copy; the caller's initial context is not mutated. `close()` clears timers and listeners, then `start` raises `WorkflowResourceError`. `WorkflowEngine(executor=pool)` runs sync callables on that executor.
- Smaller fixes: `error_step_id` on `AutoStep`/`ConditionStep`; non-dict action result gives "must return a dict"; history records the `SwitchStep` error ("No matching case") with a single "Status changed to running" entry; `DependencyResolver` unknown dependency is not a cycle but `resolve()` raises "unknown"; exception `details` dicts are not mutated; empty event type in `register_event_listener` raises `WorkflowEventError`; duplicate step id raises `WorkflowDefinitionError` "Duplicate"; `APIStep` dotted output paths and `""` for whole result (dict or list); float delays; `serialize()` drops custom callable fields.
- Logging: a subprocess checks "Executing step" logs are 0 before and 1 after `fsm_llm.logging.enable_library_logging()`.

## Dependencies

- `pytest`, `pytest-asyncio` (auto mode), `unittest.mock`, `loguru` (subprocess logging test), stdlib `asyncio`, `threading`, `concurrent.futures`, `subprocess`.
- `fsm_llm.workflows` has no extra dependencies, so nothing skips it; the files import it at module top.

## Failure modes

- Timing-sensitive tests (`_settle(0.2)` after 0.05 s timeouts, 0.3 s slow steps) can flake on a heavily loaded machine.
- `TestEventListenerRaceCondition.test_pop_instead_of_del_in_process_event` (in `test_wait_events.py`) inspects `WorkflowEngine.process_event` source text; renaming or restructuring that method can break it without a behaviour change.
- `TestLoggingOffByDefault` (in `test_engine_lifecycle.py`) fails if the subprocess cannot import `fsm_llm` with `sys.executable`.

## Working here

- Run: `.venv/bin/python -m pytest tests/test_fsm_llm_workflows/` (about 10 s); `-m "not slow"` skips the `slow` tests.
- New regressions: add a class per finding to the feature file that owns the behaviour (`test_engine_lifecycle.py`, `test_wait_events.py`, `test_steps.py`, ...), never a new dated audit file; put helpers at module top with a `_` prefix (`_wait_then_done`, `_settle`, `_CoreLikeLLM`, `_RecordingAgent`).
- Mark any test that sleeps near a second or more with `@pytest.mark.slow`.
- Custom steps subclass `WorkflowStep` and implement `async def execute(self, context)`; extra pydantic fields are declared as class attributes (see `_SlowStep`).
- Docstrings and comments cite `# DECISION` ids (D-003, D-005, D-010, D-011, D-013, D-015, D-018, D-020). D-018 is cited only as history: it narrowed the terminal check to `isinstance(step, SwitchStep)` and D-020 reverted it (`TestWideTerminalPredicateAfterD020Revert`). Read the matching anchors in `src/fsm_llm/workflows/` before changing a pinned behaviour.
- No document states this suite's test count; measure it with `.venv/bin/python -m pytest tests/test_fsm_llm_workflows --collect-only -q | tail -1`.
