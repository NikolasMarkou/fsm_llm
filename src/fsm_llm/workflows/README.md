# fsm_llm.workflows

An async workflow engine that ships inside the `llm-fsm` package as the subpackage `fsm_llm.workflows` (folder `src/fsm_llm/workflows`). It runs multi-step processes where each step can be plain Python, an API call, an LLM prompt, a full FSM-LLM conversation, an agent, a timer, or a wait for an outside event.

## What it is for

Some jobs are not one chat but a pipeline: load an order, check it, wait for a manager to approve, then finish. This package lets you describe such a pipeline in Python as named steps, where each step says which step comes next. The engine runs the steps, keeps one shared context dictionary between them, pauses when a step waits for a timer or an event, and records a history of every step. Steps can wrap FSM-LLM conversations (the core `fsm_llm` package, which runs chatbots as finite state machines) and agents from `fsm_llm.agents`. Everything lives in memory; nothing is written to disk, and there is no JSON loader because steps hold Python functions.

## How it works

```mermaid
flowchart TD
    D[WorkflowDefinition: steps + initial step] --> R[register_workflow validates it]
    R --> S[start creates an instance with a context dict]
    S --> X[run current step]
    X -- next_step_id names a step --> X
    X -- event wait --> W[WAITING until process_event]
    X -- timer --> T[WAITING until the timer fires]
    W --> X
    T --> X
    X -- next_step_id is empty string, or step has no exits --> C[COMPLETED]
    X -- failure with no error route --> F[FAILED]
```

Each step returns a result with `success`, some `data` (merged into the context), and `next_step_id`. The engine follows `next_step_id` until a step pauses, ends, or fails. An instance moves through the statuses `pending`, `running`, `waiting`, and ends as `completed`, `failed`, or `cancelled`.

The step types are: automatic (run a function, move on), API call, condition (yes/no branch), switch (branch on a context value), LLM processing, wait for event, timer, FSM conversation, agent, executable (run an executable by id, see below), parallel (run several steps at once), and retry (re-run a step with a growing delay).

## Files

- `engine/` - `WorkflowEngine`: starts and drives instances, delivers events, runs timers and deadlines, cancels, cleans up, calls hooks. Also `Timer`. A package since step 91 of plan d454fd62: `engine.py` (the shell), the mixins `status`, `lifecycle`, `driver`, `events`, `timers`, `resources` and `queries`, `helpers` and `surface`.
- `steps/` - a package: `base.py` (the `WorkflowStep` base class), `helpers.py` (the step executor, the run context an `ExecutableStep` inherits and the user-callable call), and the step classes by group: `routing.py`, `calls.py`, `waits.py`, `conversation.py`, `agent.py`, `executable.py`, `composite.py`.
- `dsl.py` - short factory functions (`create_workflow`, `auto_step`, `condition_step`, ...; `agent_step`, `retry_step` and `switch_step` live in `step_factories.py`), `WorkflowBuilder` (`add_step`, `set_initial_step`, `add_metadata`; `build()` always validates, returns a fresh definition and raises `BuildError` chained from the workflow error), and pattern helpers that register a set of steps without wiring them together.
- `definitions.py` - `WorkflowDefinition` with validation (targets exist, all steps reachable, no loop that never pauses). `serialize(callables=)` writes a definition with its functions and objects as registered names.
- `loader.py` - `load_workflow(document, *, objects, step_classes=None)`: reads such a document back (a step `type` resolves only through the step-class table, a name only through the `callables` registry you pass, nothing is imported).
- `executable.py` - `WorkflowExecutable`, the adapter that runs a `workflow` executable document (imported by name; see below).
- `step_factories.py` - `agent_step`, `retry_step`, `switch_step` and `executable_step`.
- `models.py` - statuses, events, step results, instances, history entries, event listeners, wait settings.
- `dependency_resolver.py` - `DependencyResolver`: sorts steps with declared dependencies into "waves" that could run in parallel. A standalone helper; the engine does not use it.
- `exceptions.py` - the `WorkflowError` family.
- `constants.py` - engine context keys, limits and defaults.
- `__init__.py`, `__version__.py` - public exports and the version (taken from `fsm_llm.__version__`).

## How to use it

```python
import asyncio
from fsm_llm.workflows import (
    WorkflowEngine, WorkflowEvent, auto_step, condition_step,
    create_workflow, wait_event_step,
)

wf = create_workflow("orders", "Order check")
wf.with_initial_step(auto_step("load", "Load order", next_step_id="route",
                               action=lambda ctx: {"amount": 1500}))
wf.with_step(condition_step("route", "Big order?",
                            condition=lambda ctx: ctx["amount"] >= 1000,
                            true_step_id="review", false_step_id="done"))
wf.with_step(wait_event_step("review", "Wait for approval", event_type="approved",
                             success_step_id="done", event_mapping={"approver": "by"}))
wf.with_step(auto_step("done", "Finish", next_step_id=""))

async def main():
    engine = WorkflowEngine()
    engine.register_workflow(wf)
    iid = await engine.start("orders")
    print(engine.get_status(iid))            # WorkflowStatus.WAITING
    await engine.process_event(WorkflowEvent(event_type="approved", payload={"by": "ana"}))
    print(engine.get_status(iid))            # WorkflowStatus.COMPLETED
    print(engine.get_context(iid)["approver"])  # ana

asyncio.run(main())
```

This snippet needs no model and no network. A step that calls an LLM, a conversation or an agent (`llm_step`, `conversation_step`, `agent_step`) needs one, and the `fsm_llm.agents` or core `fsm_llm` objects you pass in bring it.

`create_workflow` returns a definition you add steps to; the engine validates it when you register it. To get a definition that is validated as soon as it is built, use `WorkflowBuilder` (or `create_workflow_builder(...)`). `build()` returns a fresh `WorkflowDefinition`, always validates it, and raises `BuildError` (core `fsm_llm.BuildError`, a `FSMError` and a `ValueError` with `.errors`) chained from the workflow error:

```python
from fsm_llm import BuildError
from fsm_llm.workflows import WorkflowBuilder, auto_step

finish = auto_step("finish", "Finish", next_step_id="")
start = auto_step("start", "Start", next_step_id="finish", action=lambda ctx: {"ok": True})
definition = (
    WorkflowBuilder("demo", "Demo")
    .add_step(finish)
    .set_initial_step(start)      # takes the step itself, not its id
    .add_metadata("owner", "ops")
    .build()
)

try:
    WorkflowBuilder("bad", "Bad").set_initial_step(auto_step("a", "A", next_step_id="nowhere")).build()
except BuildError as err:
    print(err.errors)             # ["Step 'a' references unknown state: 'nowhere'"]
```

### Run an executable, save and load a workflow

`executable_step` runs an executable of an `fsm_llm.engine.executables.ExecutableRegistry` by id: a JSON executable document or a built-in agent pattern or reasoning strategy (see `docs/executables.md`). It maps workflow keys to the executable's inputs, awaits its run under a `RunContext`, and copies the outputs you name back into the context. A `failed` or `aborted` result goes to `error_step_id`, never to the success route. The registry is a field you pass in code and a name in a saved document:

```python
from fsm_llm.core.names import NameRegistry
from fsm_llm.workflows import auto_step, create_workflow, executable_step, load_workflow

wf = create_workflow("greet", "Greet")
wf.with_initial_step(executable_step(
    "run_greeter", "Run the greeter", target="support/greeter", registry=registry,
    inputs={"name": "customer"}, returns={"greeted": "name"},
    success_step_id="done", error_step_id="failed",
))
wf.with_step(auto_step("done", "Done", next_step_id=""))
wf.with_step(auto_step("failed", "Failed", next_step_id=""))

objects = NameRegistry("callables")
objects.register("executables", registry)
document = wf.serialize(callables=objects)          # a plain dict, ready for json.dumps
assert load_workflow(document, objects=objects) == wf
```

`registry` is an `ExecutableRegistry` you built and loaded (see the executables guide). The step has no model of its own: an FSM-body executable takes `LLM_MODEL`, unless the workflow itself runs as an executable (below), where the child shares the run's model, event log, cancel token and registry. `load_workflow` reports every failure of a document in one `WorkflowValidationError`. `ConversationStep`, an `AgentStep` whose agent has its own `async def arun` and an `LLMStep` over a real interface are awaited on the loop.

### Run a workflow as an executable

A workflow can also be a JSON executable document with a workflow body that a registry serves by id, like an agent pattern: `{initial_step_id, steps}` with every function, agent or interface written as a registered name, and the names listed in `requires.callables`. The document never holds code, and it never carries the `registry` and `callables` of an `executable_step` (the host binds them when the document runs). Import `fsm_llm.workflows.executable` to register the kind; `import fsm_llm.workflows` alone does not.

```python
import fsm_llm.workflows.executable  # registers the kind
from fsm_llm.engine.context import RunContext
from fsm_llm.engine.executables import ExecutableRegistry

registry = ExecutableRegistry()
registry.add_document(document)                   # a dict with a workflow body
result = registry.get("route_by_amount").run(
    {"amount": 5000}, context=RunContext(callables=objects),
)
result.status, result.outputs, result.identity
```

`WorkflowEngine(context=RunContext(...))` runs the context's step hook before each step: a set token cancels the instance, a spent shared ledger fails it, and the refused step never runs; an `ExecutableStep` then derives its child run from that context. The step in flight is not interrupted, and `ConversationStep` does not read the context. See `docs/executables.md`.

`run` is `asyncio.run` of `arun` and refuses inside a running event loop (await `arun` there). The result is `ok`, `failed` or `aborted` (`budget_spent` for `max_steps` and `max_seconds` of the context, `cancelled` for its token); `outputs` are the declared `contract.outputs` only. A document with a step that waits (`WaitEventStep`, `TimerStep`) is refused when the registry loads it, because no instance is persisted yet. The format, its checks and the closed list of steps a model may write are in `docs/executables.md`; the dashboard's two presets, `demo_linear` and `demo_branching`, are such documents under `src/fsm_llm/monitor/workflows/`.

Installing the `workflows` extra (`pip install "llm-fsm[workflows]"`) adds no packages beyond core `llm-fsm`.

## Where to go next

- `examples/workflows/`: runnable workflows (order processing, onboarding, agent chains).
- `src/fsm_llm/README.md`: the core engine behind `conversation_step`.
- `src/fsm_llm/agents/README.md`: agents you can run inside an `agent_step`.

## Things to know

- Everything is `async`. Plain (sync) functions such as actions and conditions run in a thread pool; pass `WorkflowEngine(executor=...)` to choose it. `ConversationStep`, an `AgentStep` whose agent has its own `async def arun` and an `LLMStep` over a real `LLMInterface` are awaited on the loop and use no executor: their time limit really cancels the model call in flight (a conversation turn is rolled back and the conversation is still ended). A function that returns a coroutine is awaited. A timeout cannot stop a sync function that is already running in its thread.
- A step returning `next_step_id=""` ends the workflow there.
- A failed step goes to its `error_step_id` (for API steps, `failure_step_id`). With no error route the instance FAILS; it never continues down the success route.
- Loops are allowed when they pass through a timer or event wait (polling, retry-until). A loop made only of steps that run back to back is rejected when the workflow is registered. One engine call runs at most `max_steps` steps (default 1000), then the instance FAILS.
- Events: `process_event` wakes every instance waiting for that event type, or only one instance when `WorkflowEvent.instance_id` is set. A targeted event that arrives early is kept (up to 100 per instance) until that instance waits for it. `correlation_key="order_id"` on a wait accepts only events whose payload `order_id` equals the instance's own context value.
- A wait with `timeout_seconds` and no `timeout_step_id` FAILS the instance when it times out.
- Keys a step returns that look internal (starting with `_`, `system_`, `internal_` or `__`, any case) are dropped from the context, except the engine's own `_waiting_info` and `_timer_info` markers.
- `start(..., max_seconds=30)` limits the whole run, waits included, and raises `WorkflowTimeoutError` when a step runs past it.
- Finished instances stay in memory: by default the 1000 most recent (`max_completed_instances`), each with at most 1000 history entries.
- `engine.add_hook(fn)` calls `fn(event_name, instance, data)` on `step_started`, `step_completed` and `status_changed`.
- Log output is off until `fsm_llm.setup_logging()` or `fsm_llm.enable_debug_logging()` is called.
