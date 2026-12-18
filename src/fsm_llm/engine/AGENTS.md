# engine

Path: `src/fsm_llm/engine`
Purpose: The runtime layer of the `fsm_llm` package: `API`, `FSMManager`, the 2-pass turn pipeline, state-kind executors, executables and `Runner`, plus the classifier, run context, session stores, role catalog and OKF bridge.

## Scope

- In: everything that runs a conversation or an executable on a validated FSM definition.
- Out: definition models, JsonLogic, the static `KindSpec` registry and verification (`fsm_llm.core`); provider calls (`fsm_llm.llm`, the only litellm user); the event log implementation and folds (`fsm_llm.runtime`); prompt text (`fsm_llm.context.layout`); handler system (`fsm_llm.handlers`); `ToolRegistry` and `HumanInTheLoop` classes (`fsm_llm.tools`, `fsm_llm.policy`); agents, reasoning, synthesis, meta, monitor, eval (subpackages above; the engine imports none of them).
- Terms: a *turn* is one step of a conversation (user message or message-free `advance`). A *frame* is one FSM on a conversation's stack. A *state kind* is what a state does in Pass 1 (`conversation`, `llm`, `call`, `parallel`, `wait`). *Settle* is the post-commit step that applies a `call`/`parallel`/`wait` record. An *executable* is something run by id that returns a `RunResult`.

## Architecture

```mermaid
flowchart TD
    subgraph top[above the API]
        EX[executables/: registry, adapters, Runner]
        CTX[context.py: RunContext, RunBudget, CancelToken]
    end
    API[api/: API, stack, run loops, settle, notices, sessions, fork/resume]
    FSM[fsm/: FSMManager, TurnGate, TurnBudget]
    TURN[turn/: MessagePipeline, Pass 1, transitions, Pass 2]
    KINDS[kinds/: StateExecutors, targets, primitives, frames, bindings]
    CLS[classification.py: Classifier]
    ROLES[roles.py: RoleCatalog, AmbientRole]
    SESS[session.py: session stores]
    EVT[events.py: turn boundary of the event log]
    OKF[okf_bridge.py: isolated]
    EX --> CTX
    EX --> API
    API --> FSM
    API --> SESS
    API --> ROLES
    FSM --> TURN
    FSM --> EVT
    TURN --> KINDS
    TURN --> CLS
    TURN --> ROLES
    KINDS -.types.-> CLS
    KINDS -.types.-> ROLES
```

One `API.aconverse`:

```mermaid
sequenceDiagram
    participant H as Host
    participant A as api/
    participant M as fsm/
    participant P as turn/
    participant K as kinds/
    H->>A: aconverse(message, root_id)
    A->>A: START settle
    A->>M: process_message on the top frame
    M->>M: claim TurnGate, charge TurnBudget, events.abegin_turn
    M->>P: acall process
    P->>K: Pass 1: executor_for(state), aextract
    P->>P: Pass 1: commit, evaluate, transition
    P->>K: Pass 1, if a transition ran: executor_for(new state), after_transition
    P->>P: Pass 2: reply from the post-transition state
    P-->>M: reply (or rollback and raise)
    M->>M: events.aend_turn, release gate
    M-->>A: reply
    A->>A: auto-save session, END settle
    A-->>H: reply plus greetings of pushed frames
```

## Subpackages

Five directories under `src/fsm_llm/engine/`. Source files in each carry the detail; the facts needed to work across them are in the table and in the invariants below.

| Dir | Role | Interface | Connects to |
| --- | --- | --- | --- |
| `api/` | Conversation class and everything around a turn: entries and twins, run loops (`run_until_terminal`), FSM stack (`push_fsm`/`pop_fsm`), settle (post-commit application of `call`/`parallel`/`wait` records), notices, sessions, fork/resume, event-log opt-in. `API` is composed of mixins | `API`, `FSMStackFrame`, `ContextMergeStrategy`; `settle` in `calls.py`; the approver ask for a tool a `call` state applies in `primitive_approval.py` | Drives `FSMManager`; reads `kinds` records and resolvers; uses `session`, `events`, `roles` |
| `fsm/` | Conversation registry and turn claiming: `TurnGate` per conversation, lifetime `TurnBudget`, LRU definition cache | `FSMManager`, `TurnGate`, `TurnBudget`, `check_turn_limits` | Builds and calls `MessagePipeline`; calls `events` around every turn; knows nothing of the stack |
| `turn/` | One turn's body and rollback: driver, Pass 1 seam, transitions, arrival effects, Pass 2 | `MessagePipeline` | Dispatches Pass 1 to `kinds`; uses `Classifier` for ties and `roles` for per-state role and interface |
| `kinds/` | Pass 1 per state kind (`conversation`, `llm`, `call`, `parallel`, `wait`) and the seams for call targets, tools and child frames | `StateExecutor`, `executor_for`, `register_executor`, `check_executors`; `TargetResolver`, `ToolSource`, `FrameBindings` | Called by `turn`; its `call`/`parallel`/`wait` executors only write records that `api` settles |
| `executables/` | Serve and run executables by id; host resumable and spawned runs | `GraphExecutable`, `CodeBackedExecutable`, `ExecutableRegistry`, `Runner` | Top of the layer: builds an `API` per run under a `RunContext`; an `ExecutableRegistry` is a `TargetResolver` for `call` states; `api` reaches a `Runner` only by duck type through the context |

## Key files (direct)

| File | Role | Notes |
| --- | --- | --- |
| `__init__.py` | Empty | Loads nothing on its own |
| `classification.py` | `Classifier`, `HierarchicalClassifier`, `HandlerFn` | One `LLMInterface.complete` per classification. Only `LLMResponseError` from `complete` becomes `ClassificationError`; do not widen to `except Exception`. Per-call context is appended to the cached prompt, never baked into `__init__` |
| `intent_router.py` | `IntentRouter` | `register`, `register_many`, `route`, `route_multi`, `validate`; missing handler falls back to the `fallback_intent` handler, else `ClassificationError` |
| `context.py` | `RunContext`, `RunBudget`, `CancelToken`, `RunCancelledError`, `LedgerRefusal` | Module docstring is the contract. `API` reads a context by attribute and does not import this module |
| `events.py` | State blob and turn boundary for the event log | With no scope bound, `open_turn` returns `None` (and `abegin_turn`, `aend_turn`, `end_closed_turn` do nothing for a `None` handle) and `record_budget_spent` is a no-op. The rest do not read the current scope: `record_state`/`arecord_state` and `state_ref_of` take an explicit log and write to it, `record_delta` takes an explicit scope, `state_blob` and `declared_internal_keys` always compute their value |
| `session.py` | `SessionState`, `SessionStore`, `FileSessionStore`, `EventLogSessionStore` | `FileSessionStore` writes through `fileio.atomic_write`; `EventLogSessionStore.save` is a no-op and `delete` raises `EventLogError` |
| `roles.py` | `RoleCatalog`, `check_roles`, `AmbientRole`, `ambient_role` | Authority for role names is host code. `tools` and `policy` imported only inside `__init__` when given |
| `okf_bridge.py` | `create_okf_handler`, re-export of `bundle_from_memory_entries` | The one engine module that imports `fsm_llm.okf`; imports no engine peer and no engine peer imports it. Import by module name |

## Public interface

From `import fsm_llm`: `API`, `ContextMergeStrategy`, `FSMManager`, `Classifier`, `HierarchicalClassifier`, `HandlerFn`, `IntentRouter`, `RoleCatalog`, `FileSessionStore`, `SessionState`, `SessionStore`. Everything else is imported by module or subpackage name. `HandlerFn` is the intent handler type `Callable[[str, dict[str, str | None]], Any]` (user message, entities), defined in `engine/classification.py` and used by `IntentRouter`.

Direct-module signatures:

```python
Classifier(schema, model=None, *, llm_interface=None, api_key=None, config=None, **llm_kwargs)
    classify / aclassify(user_message: str | None, context=None) -> ClassificationResult
    classify_multi / aclassify_multi(user_message, context=None) -> MultiClassificationResult
    is_low_confidence(result) -> bool
HierarchicalClassifier(schema, model=None, *, llm_interface=None, api_key=None, config=None, **llm_kwargs)
    classify / aclassify(user_message, context=None) -> HierarchicalResult
IntentRouter(schema, *, clarification_handler=None)

RunContext(llm_interface=None, llm_factory=None, event_log=None, max_steps=None,
           max_seconds=None, cancel=CancelToken(), callables=None, parent=None,
           registry=None, budget=None, instructions=None, tools=None,
           api_settings=None, depth=0, memory=None, runner=None)
    resolve_llm(), derive(*, parent, ...), step_hook(), adopt_into(kwargs)
RunBudget(max_steps=None, max_seconds=None, max_runs=None)   # charge, charge_run, spent
CancelToken(parent=None)                                     # cancel, cancelled, raise_if_cancelled

FileSessionStore(directory)
EventLogSessionStore(log, *, legacy_dir=None)

RoleCatalog(connections=None, *, tools=None, approvals=None)
    interface(name), facts(), built_interfaces(), usage()
ambient_role(name, role, catalog, outer=None) -> AmbientRole

create_okf_handler(bundle, *, context_key="okf_concepts", timing=HandlerTiming.PRE_PROCESSING,
                   states=(), query_key=None, max_items=..., include_deprecated=False,
                   name="OKFContext") -> BaseHandler
```

## Data shapes

- `SessionState`: `conversation_id`, `fsm_id`, `current_state`, `context_data`, `conversation_history`, `stack_depth` (advisory, never read by restore), `working_memory`, `conversation_summary`, `saved_at`, `metadata`. A state loaded from the log carries `pipeline_extracted`, `completion_context`, `unknown_tool_calls`, `last_seq` in `metadata` when non-empty. Session ids match `[a-zA-Z0-9_\-]+` with `fullmatch`.
- State blob (`events.state_blob`): `fsm_id`, `current_state`, `context_data`, `conversation_history`, `conversation_summary`, `working_memory`, `hidden_buffers`, `provenance`, `internal`.
- `RoleCatalog.facts()`: `{"connections": [names], "tools": {name: {requires_approval, read_only, open_world}}, "approvals": {name: "flagged" | "policy" | "none"}}`.
- Result records written by `call`, `parallel`, `wait` states are dicts at the state's `result_key`, stamped with `state`, with `status` `running` until settled; `mode` is one of `frame`, `primitive`, `spawn`, `parallel`, `wait`.

## Invariants and constraints

Import order (enforced by `.importlinter`):
- `turn` imports no `fsm`, `api`, `session`. `kinds` imports no `turn`, `fsm`, `api`, `session`. `fsm` imports no `api`.
- `classification`, `intent_router`, `roles`, `session` are leaves: they import none of `api`, `fsm`, `kinds`, `turn`.
- Modules below `executables` import neither `executables` nor `context` at runtime.
- Only `okf_bridge` imports `fsm_llm.okf`; no engine module imports `fsm_llm.skills`. No engine module imports an extension subpackage.
- `import fsm_llm` must not load `tools`, `policy`, `okf`, `skills`, `executables` or `context.py`; keep the lazy imports lazy (`tests/test_fsm_llm_regression/test_import_laziness.py`).

Turns:
- One turn per conversation. Lock order is `FSMManager._lock` then the `TurnGate`; never block on a gate under `_lock`. A `TurnGate` is owned by a ticket in a `ContextVar`, not by a thread: child tasks and `to_thread` workers of a turn re-enter, sibling tasks and plain threads do not. Do not replace it with an `RLock`.
- A turn is charged against its conversation's `TurnBudget` in `FSMManager._enter_turn`, once, after the claim; the count lives only in memory and never in context, snapshots or sessions.
- Per-turn rollback state is `_TurnSnapshot` (`turn/records.py`); the manager pops the user message, the pipeline restores the rest.
- The turn, stream and run-loop entries of `API`, the turn entries of `FSMManager` and `MessagePipeline`, and `Classifier.classify` are `run_sync`/`iterate_sync` wrappers over their `a` twin. Not every method has a twin, and not every pair works this way: `Runner.close` and `Runner.aclose` are separate bodies, and a `StateExecutor`'s default `aextract` offloads its sync `extract`.
- An `Exception` in Pass 1 keeps Pass 1's own partial commits; a failure in POST_PROCESSING or Pass 2, a cancel or an interrupt restores the whole turn snapshot. The manager pops the user message. An abandoned stream keeps its partial reply.

Settle and side effects:
- `call`/`parallel`/`wait` executors run nothing and make no model call. Side effects belong to settle in `api/`, after the commit.
- Settle re-derives target, inputs, role, budgets and approval flag from the parent's definition and context, never from the record.
- A record carrying `started` ends `failed/run_lost`; a tool or fan-out is never re-run.
- Skip-if-set for a record is by ownership (`record_belongs`: the record's `state` equals the state id or is absent); a transition into a state blanks only its own stamped record (`turn/arrival.py`), so a loop calls again.
- Approval has three enforcement sites, all fail closed. Keep them in step when changing what "needs approval" means:
  - A tool applied in place by a `call` state: `api/primitive_approval.review` is the only place that asks an approver and makes a grant.
  - A `parallel` state asks the approver per tool branch through `primitive_approval.review` (`api/parallel_run._judge_branches`); the `aggregate` tool is still refused with `approval_required` when it is flagged or the approver has a policy (`_needs_approval`, also read by `api/parallel_spawn.py`).
  - A mounted tool run directly as an executable: `executables/primitives.ToolExecutable.execute` refuses a flagged tool with `failed/approval_required` and asks nobody.
- Grants are in memory and never enter context, records, snapshots or events. A `RunContext` carries no approver and no grant.

Executables and `Runner`:
- A run owns its `API` and conversation; the conversation is ended or detached once in the `finally` of `FsmInstance._drive`. Whether a run continues is decided by the logged body rebuilding to the logged instance identity.
- One caller holds a run at a time (`RunHeldError` otherwise). The engine starts no timer or poll: a wait deadline is checked when the run is touched or by `Runner.expire()`. The only background work is a spawned child (task or daemon thread), joined by `Runner.close`/`aclose`.
- A registered executable (a built-in) wins over a file with the same id; one namespace for tools and executables (`NameCollisionError`).

Direct modules:
- `events.declared_internal_keys` is the allow-list of internal keys a log or a restore may carry (transcript and response-format keys of the definition, the visit counter, long wait arrivals). Never carry internal keys by prefix or deny-list.
- `events.open_turn` runs with the turn's gate held, reads `manager.instances[conversation_id]` (a missing id is a `KeyError`) and must not take `manager._lock`. `events._instance_of` is the `dict.get` reader that raises `FSMError` for a frame that is gone (used by `record_delta` and `_read_state_blob`); it takes no `manager._lock` either. A cancel landing on the `turn/end` write is raised, not swallowed (D-019 of plan 3f4530d3). `end_closed_turn` queues its write with `lane_after` and does not wait.
- `RunBudget` is one ledger shared by reference through `derive`, under one leaf lock, charged once per distinct step number. Do not keep it in context data or a snapshot.
- `RunContext.api_settings` accepts only `max_history_size`, `transition_config`, `handler_timeout`, checked on a copy of the mapping.
- `CancelToken` is checked between steps only; it interrupts no model call or approval wait.
- `RoleCatalog` uses one lock per connection name with a bounded wait; do not replace with one catalog lock or an unbounded acquire. The approval mode is derived from the object, never declared. A factory error message carries the exception class only (it may hold credentials).
- `Classifier` with an injected `llm_interface` uses it as is and refuses `api_key`, connection kwargs or a different `model`; the removed keyword `llm` is refused by name.
- `FileSessionStore.load` returns `None` for any unreadable or invalid file; the file holds the full context.
- OKF text is untrusted: the handler writes capped, control-stripped summaries, never a concept body.

## Dependencies

- Internal: `fsm_llm.core` (definitions, errors, loaders, codes, state kinds, expressions, transition evaluator, `RunResult`), `fsm_llm.llm`, `fsm_llm.runtime`, `fsm_llm.context`, `fsm_llm.handlers`, `fsm_llm.okf` (bridge only), and the kernel (`aio`, `constants`, `logging`, `security`, `fileio`, `memory`, `text`, `cli_support`). `fsm_llm.tools` and `fsm_llm.policy` lazily or by duck type.
- External: `pydantic`.

## Failure modes

| Condition | Surface |
| --- | --- |
| Unknown conversation id | `ValueError` or `FSMError("Conversation <id> not found")` depending on the entry point |
| Turn already in flight | `FSMError`; a blocking read from a sibling task of the turn's loop raises `ConversationBusyError` |
| Spent `max_steps` / `max_seconds` | `RunBudgetExceededError`; a shared `RunBudget` refuses with the subclass `LedgerRefusal` |
| Set `CancelToken` | `RunCancelledError` from a step hook; mapped to a result status by executables and settle |
| Definition needs an executor, resolver or role the engine lacks | `MissingExecutorError` |
| Call, tool or branch that cannot run | A final `failed` record with a `Reason`, routed by the state's `on_failure`, no exception |
| Classifier outage or unreadable reply | `ClassificationError`; the tie-break soft-fails and the turn stays |
| `set` expression fails on arrival | `TransitionEvaluationError`; the transition is rolled back |
| Event log write fails before a turn | `EventLogError`, the turn does not start; a failed `turn/end` write is a WARNING |
| Corrupt or shape-level log on `EventLogSessionStore.load` | `LogCorruptError` or `LogPrivacyError` |

## Working here

- Read the `# DECISION plan-.../D-NNN` comments next to the code before editing. Keep them with their code when moving it (`tests/test_fsm_llm_regression/test_decision_anchor_multiset.py`).
- Modules in `src/fsm_llm` are capped at 800 physical lines (`test_module_size_guard.py`); split in a pure-move commit before adding code to one near the cap.
- Import a private name from its defining module. A patch target aims at the module that performs the lookup, never at a package `__init__`.
- New state kind: `KindSpec` in `fsm_llm/core/state_kinds.py`, executor in `kinds/` registered in `kinds/registry.py`, settle side in `api/`, stale-record reset in `turn/arrival.py`. Do not branch on a kind's config fields in kind-agnostic pipeline code.
- New field a turn can mutate on the instance: add it to `_TurnSnapshot` in `turn/records.py`.
- New internal context key that must survive `fork`/`resume`: add it to `events.declared_internal_keys` with a checked restore path.
- New run-scoped host object: a field of `RunContext` if runners share it; never an approver or a grant.
- A public API change needs `make api-snapshot`; a behavior change needs a test that fails on the parent commit.
- Run from the git root with the project virtualenv:

```bash
.venv/bin/python -m pytest tests/test_fsm_llm/
.venv/bin/python -m pytest tests/test_fsm_llm/test_session.py tests/test_fsm_llm/test_event_log_sessions.py
.venv/bin/python -m pytest tests/test_fsm_llm/test_run_context.py tests/test_fsm_llm/test_role_catalog.py
.venv/bin/python -m pytest tests/test_fsm_llm/test_classification_transitions.py tests/test_fsm_llm/test_intent_entities_seam.py
.venv/bin/python -m pytest tests/test_fsm_llm/test_event_log_engine.py tests/test_fsm_llm/test_okf.py
make lint && make type-check && make lint-imports
```
