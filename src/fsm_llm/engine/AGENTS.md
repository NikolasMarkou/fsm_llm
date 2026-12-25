# engine

Path: `src/fsm_llm/engine`
Purpose: The one evaluator of `fsm_llm`: `API`, `FSMManager`, the 2-pass turn, the state-kind executors, settle of `call`, `parallel` and `wait` records, executables and the `Runner`. Everything that steps a state or holds a stack lives here (`docs/idea.md`, laws 2, 3 and 7).

## Scope

- In: running a conversation or an executable on a validated definition: turn entries, run loops, the FSM stack, settle, notices, `fork` and `resume`, the executable registry, hosted runs, the classifier, the run context, the role catalog.
- Out: definition models, JsonLogic, the static `KindSpec` table and the checkers (`fsm_llm.core`); provider calls (`fsm_llm.llm`); the event log store and its folds (`fsm_llm.runtime`); prompt text (`fsm_llm.context.layout`); `ToolRegistry` and `HumanInTheLoop` (reached lazily or by duck type).
- The engine imports no subpackage. `agents`, `reasoning`, `synthesis` and `meta` reach it through `API`, `Executable.run` and the namespaces `EXECUTABLE_KINDS` and `EXECUTABLE_SOURCES` (entry-point groups `fsm_llm.executable_kinds`, `fsm_llm.executable_sources`).
- Terms: a turn is one step of a conversation (a user message or a message-free `advance`). A frame is one FSM on a conversation's stack, with its own manager conversation id. A record is the dict a `call`, `parallel` or `wait` state keeps under its `result_key`. Settle applies a record after the turn committed. A leg is one stretch of work on a hosted run between two stops.

## Layout

| Path | Holds |
| --- | --- |
| `api/` (the class) | `API` as mixins: `conversation.py` (constructor, factories, `close`), `turn_entries.py`, `run.py` and `suspension.py` (run loops, dwell), `stack.py`, `frame_stacks.py`, `ledger.py` (push and pop of a `call` frame, temp definitions), `lifecycle.py`, `sessions.py` (the one restore body), `forks.py` (`fork`, `resume`), `events.py` (every event-log call of the API), `helpers.py`, `surface.py` (mypy-only declarations) |
| `api/` (settle) | `calls.py` (`settle`, `CallMarks`, the pop side), `call_push.py`, `pop_outcome.py`, `settle_site.py` (`SettleSite`, `frame_is_top`), `primitive_run.py`, `primitive_approval.py` (the one approval gate), `parallel_run.py`, `parallel_spawn.py`, `spawn_run.py`, `eval_run.py`, `frames.py` (program frames, approver lookup), `role_frames.py`, `notices.py`, `notice_payload.py`, `team_memory.py`, `chat_calls.py` |
| `fsm/` | `FSMManager` (`manager.py`, `starts.py`, `turns.py`, `snapshots.py`), `TurnGate` (`gate.py`), `TurnBudget` (`budget.py`). It knows nothing of a stack: a pushed frame is one more conversation |
| `turn/` | `MessagePipeline`: `driver.py` (`_run_turn`), `pass1.py` (the dispatch seam to the executor), `transitions.py` (evaluation, tie-break, the state move), `arrival.py`, `pass2.py`, `records.py` (`_TurnSnapshot`), `events.py` |
| `kinds/` | `base.py` (`StateExecutor`, `RecordExecutor`), `registry.py` (`executor_for`), `llm.py`, `call.py`, `call_records.py`, `call_inputs.py`, `parallel.py` (`branch_plan`), `wait.py`, `targets.py` (`TargetResolver`, `EvalScope`), `primitives.py` (`ToolSource`, `needs_approval`, `narrow_scope`), `frames.py` (`FrameProgram`), `bindings.py` (`FrameBindings`), `records.py`, `services.py` (`_PipelineServices`) |
| `kinds/conversation/` | Pass 1 of the conversation kind and of a state with no form: `executor.py` (the opt-in record of `conversation.result_key`), `extraction.py` (`_bulk_verdict`), `fields.py`, `classification.py` |
| `executables/` | `protocol.py`, `adapters.py` (`GraphExecutable`, `FsmInstance`), `run_outcome.py`, `code_backed.py`, `registry.py` with `reading.py`, `namespaces.py`, `directory.py`; `runner.py` with `runner_table.py`, `runner_children.py`, `runner_sites.py`, `runner_ends.py`, `runner_trees.py`; `team.py` |
| `classification.py` | `Classifier` |
| `context.py` | `RunContext`, `RunBudget`, `CancelToken`; `API` reads a context by attribute and never imports this module |
| `events.py` | The state blob, the turn boundary of the event log, `declared_internal_keys` |
| `roles.py` | `RoleCatalog`, `AmbientRole` |

## Rules

Layering:
- Inside the engine a module imports only downward: `executables` and `context.py`, then `api`, `fsm`, `turn`, `kinds`. `classification` and `roles` import none of those packages (`.importlinter`). The contracts do not see `TYPE_CHECKING` imports: keep those out of `kinds` by hand.
- `import fsm_llm` must not load `executables/`, `context.py`, `fsm_llm.tools`, `fsm_llm.policy` or `fsm_llm.text`: keep the in-function imports lazy.
- Kind-agnostic code never reads a kind's config field (`state.llm`, `state.call`): ask `kind_of(state)`. A new kind is a `KindSpec` in core, an executor in `kinds/`, a settle side in `api/`.

Locks and turns:
- Lock order is `FSMManager._lock`, then the conversation's `TurnGate`. Under `_lock` a gate is taken only with `blocking=False`. The release path and the identity re-checks take no `_lock`.
- A `TurnGate` is owned by a ticket in a ContextVar. Never replace it with an `RLock`, never add an async waiting acquire, and keep the direct hand-over to the oldest waiter.
- Leaf locks: `_fsm_cache_lock`, `API._inbox_lock`, `RunTable.lock`, `RunBudget`'s lock, `ExecutableRegistry._lock` (the one nesting is `_load_lock` then `_lock`). Under one: no other lock, no await, no I/O, no loader or callback.
- `API._stack_lock` is not reentrant: never hold it across a manager call or an `await`, and never call a `FrameStacks` method while holding it.
- Never resolve a definition inside a `_read_under_lock` snapshot function: a cache miss runs loader code under the gate.
- A turn is charged only in `FSMManager._enter_turn`, after the claim. The count lives only in `_turn_budgets`, never in context or a snapshot.
- `_TurnSnapshot` is the one list of what a turn rolls back: a new field a turn mutates on the instance goes there. An `Exception` in Pass 1 keeps Pass 1's own commits; a failure in POST_PROCESSING or Pass 2, a cancel or an interrupt restores the whole snapshot. The manager pops the user message, the pipeline never does.
- The order of the `except` arms in `FSMManager._turn_arms` and `_run_turn` is the mechanism. Never wrap a cancel or an interrupt.
- `_run_turn` serves the message and the message-free form: never copy it for the no-message case.
- The transition gate reads the committed context only: never pass `extracted_data` to `evaluate_transitions`. "Stay" from the tie-break is `None`, never the current state, so a declared self-loop still fires.
- The classifier uses the conversation's own interface, never `llm_for`. Its soft failure is `_CLASSIFICATION_SOFT_FAIL_EXCEPTIONS` only: never widen a site to `except Exception`.
- No hook: the engine runs no host code at a timing of a turn. An effect is a form (`call` on a primitive) or an arrival binding (`set`, `clear`); what happened is in the event log (`turn/end` with `error_type` for a failed turn, the `end` record of `end_conversation`). A handler keyword of `API` and `Agent`, which take open keywords, is refused by name through `turn/message_pipeline.refuse_handler_keywords`.
- Context reaches a prompt or a classifier only through `_apply_context_scope` (`read_keys` first, `context_keys` only narrows), never as raw `context.data`.
- Arrival effects (`clear`, `set`, the visit count) run on a transition and for the initial state at start, never at a restore, `fork` or `resume`. `arrival.ended_result` is the one reader of a terminal `result`, called after the reply, read once and kept on the instance; a blank text reads as missing, and what it cannot read is `failed/unexpected_error`, never `ok`. `blank_stale_record` sets the state's own stamped record to `None` in place, after the arrival effects.
- The async body is the one body; the sync name wraps it and reaches a model through `acall`. Only a public entry has a sync name: the pipeline, the executors and the other private bodies are async alone and are awaited by name. Kept apart on purpose: `Runner.close` beside `aclose`.

Kinds and settle:
- A `call`, `parallel` or `wait` executor makes no model call and runs nothing: it writes one record, which rolls back with the turn. Tools, pushes and notices are applied by settle, after the commit.
- Settle derives target, inputs, role, budgets and the approval flag again from the parent's own definition and context. A record is evidence, never an instruction.
- Marker before run: `started` is written, then the tool or the fan-out starts with no `await` in between. A record that carries `started` ends `failed/run_lost` and is never run again.
- `record_belongs` is the one skip-if-set rule and `is_own_record` the one blanking rule: do not add a third.
- An in-place record is written only through `SettleSite` (the frame is the idle top, in the expected state). A push and a pop name the frame settle decided on, and the stack compares it in the hold that changes it (`FrameMoved`).
- Never catch `BaseException` or `CancelledError` in settle: a cancel leaves the record `running`.
- The request of an `llm` state is its instructions, its one `<role>` section and the caller's transcript. An unpaired transcript is refused, never repaired, and the result is committed without `clean_context_keys`.
- The executor table (`kinds/registry.py`) is closed: one executor per form, no registration function and no per-API override.
- Conversation kind: `user_message=None` stays `None`, never `""`. A message-free bulk prompt renders context only through the scope. Field values and validation reasons are logged only through `redact_context`. `ConversationExecutor` is one shared instance: it stores no pipeline.
- Bulk extraction overwrites a set key only while the stored value matches its provenance digest, and never plants the agent marker or a secret-named, internal-prefixed or handler-only key.

Trust boundaries:
- `primitive_approval.review` is the only place that asks an approver and makes a grant. Only the value `True` is a yes. A grant is in memory, bound to the digest of tool, canonical inputs, conversation id and state id, redeemed once against the call derived again after the ask, and never stored in context, a record, a snapshot or an event. A set cancel token outranks a yes.
- Fail closed: nobody to ask or an approver that raises is `approval_required`; anything but `True` is `approval_denied`; `needs_approval` counts an unreadable tool source as flagged. A role's approver is asked in addition to the host's, never instead.
- `API(tools=)` is the one way a tool is a `call` target: an executable registry holds no tools. The exception is a tool an executable owns (`GraphExecutable(tools=)`): it is bound to that executable's own run and to the frame a `call` pushes for it (`ResolvedTarget.private`, `FrameBindings.private`), before the tools of the host (its own name wins there, as an inner scope does), and the executable's approver is asked in addition to the API's. A restore takes both from the registry again; when the host serves another executable or none, the call ends `run_lost`. A `RunContext` carries no approver and no grant. A `parallel` state with an `aggregate` tool ends `approval_required` when that tool is flagged or the approver has a policy (an aggregate has no fixed call to ask about).
- `settle` is the one caller of `StackMixin._apush` and `_pop`, the one push body and the one pop body: a child is handed the inputs its `call` names (`call_inputs`, then the `FRAME` filter) and the parent gets the keys it names (`pop_outcome.declared_returns`, every entry required). Never add a second body, a host entry or a merge option.
- `filter_caller_inputs` is the one filter of what a callee is handed, and `side` has no default. The `FRAME` side drops internal-prefixed and secret-looking names (judged by name, never by value), the child's result keys, and its outputs and `handler_only_keys` unless it declares them as inputs.
- One namespace: a name that is a tool and an executable raises `NameCollisionError` in `kinds/primitives.resolve_primitive`. Ask it before `resolve_target`, or the executable wins silently.
- Narrowing never widens: a role's `tools` bound tools, an `EvalScope` bounds executables too and every frame pushed inside it inherits it.
- A role is read from the parent's own state and roles table at the push and derived again at `fork` and `resume` (`restore_ambient`, `restore_scope`), never from a record, a snapshot or the log.
- A graph value is read from the parent's own definition and context and judged by `core/verify/eval_gate.py` before it is pushed. A restored frame its value no longer proves is lost.
- A restore seeds public keys only, plus the internal keys `events.declared_internal_keys` names from the running definition (an allow-list, never a prefix test). A frame above the root from a log is untrusted data. `resume` takes the writer lock before it reads.
- Every `API` has an event log (`api/events.py`): the host's `EventLog`, a directory it named, or its own in memory. Never add a branch for a missing log. The API's own log in memory forgets a conversation when it ends (`release_event_writer`) and keeps no history (`EventLog(history=False)`): `fork` refuses a turn before the latest finished one by name. A detached conversation keeps its lines for `resume`. A `Runner` refuses a log in memory.
- A turn logs the state before it and after it; `events.StateMemo` (one per conversation in `FSMManager._state_memos`, read under its `conv_lock`, dropped with the instance) gives an entry that is `_same` as in the last blob its filtered form from that blob. Never reuse an entry by `==` or by identity (`1` is not `True`, and a leaf may change in place), and never skip `filter_context` for an entry that changed.
- A notice is durable before it can be taken (`notice/send`), leaves the inbox only after the final record, and `notice/deliver` comes last (at least once). A deadline is checked before the inbox. A notice is never a user message, a history entry or an approval answer.
- A `run` notice gets `RUN_UNTRUSTED_LABEL` in `notice_payload.taken_payload` only, and is refused while the conversation awaits approval.
- `RoleCatalog`: the approval mode is derived from the object, never declared. A factory error carries the exception class only, raised `from None` (the text may quote a credential). One lock per connection name with a bounded wait.
- `Classifier` uses an injected `llm_interface` as is: never merge settings into it. Only `LLMResponseError` becomes `ClassificationError`.

Executables and `Runner`:
- A run owns its `API` and conversation, released once in the `finally` of `FsmInstance._drive`. Never catch `BaseException` there and never let `_release` raise.
- A run continues only when its logged body rebuilds to the logged instance identity, never by template identity. Only an explicit leg closes a lost run, never `load` or a broadcast.
- A leg's `API` gets the cancel token of its context (and the ledger as `run_ledger`), never the whole context. `seed`, `setup` and `finish` are the only seams of `FsmInstance.arun`; a seed never satisfies a declared input.
- The registry retains templates, never instances. A registered entry closes its id to files. `reload` validates first, then swaps one snapshot.
- One caller holds a run (`RunHeldError`): never hand a notice to a run another caller drives, queue one in the `Runner`, or step a run to probe it.
- The engine starts no timer and no poll: a wait deadline is read when the run is touched or by `Runner.expire()`. The only background work is a spawned child, started in a fresh Context and joined by `close` or `aclose`.
- Spawn: the handle is minted and written into the record before `runner.aspawn_all` (idempotent per handle). Refusals come before `RunBudget.charge_run()`, and a charge is never given back. With no `context.runner` the call ends `failed/push_failed`.
- A run that ends ends its spawned descendants; a run that only stops leaves them open. Never write `run/end` for a run a leg still holds. `call_done` is delivered at least once and never to a parent that waits for its approver or its user (`NOT_FOR_RUNS`).
- Team tools take a roster name or `parent`, never a handle, and send with source `run` only. `team_cancel` ends only a run the caller spawned. A tool parameter that names a memory entry is `entry`, never `key`.
- `RunBudget` is one ledger shared by reference through `derive`. A `CancelToken` is read between steps: it interrupts no model call and no approval wait.

Wire strings (do not rename):
- Record fields `status`, `state`, `mode`, `reason`, `value`, `started`, `awaiting`, `handle`, `handles`, `graph_digest`, `sends`, `deadline`, `program`, `private`; modes `frame`, `primitive`, `spawn`, `parallel`, `wait`; the value `approval` of `awaiting`.
- The decision marks `needs_user_input`, `spawn_abandoned`, `spawn_dropped`; the stream `team-<root handle>` and its kind `team_memory`; the output key `value` of a tool executable; the keys of `events.state_blob`.

## Failure modes

| Raised or written | When |
| --- | --- |
| `FSMError` | A second turn on a busy conversation (never queued), a turn in a terminal state, an unknown or ended id at the manager, a settle on a root another settle holds, a full inbox, a `run` notice during a pending approval |
| `ValueError` | An unknown id at most `API` entries; an LLM setting beside `llm_interface=`; a value given both by keyword and by `context=` |
| `ConversationBusyError` | A blocking read or end from a sibling task of the turn's loop; `end_conversation` that outwaits a turn on another thread |
| `RunBudgetExceededError` | A spent `max_steps` or `max_seconds`; the subclass `LedgerRefusal` for a shared `RunBudget` |
| `RunCancelledError` | A step hook that meets a set `CancelToken`; executables map it to `aborted/cancelled` |
| `MissingExecutorError` | A definition needs an executor, a target resolver or a role the engine was not given (construction, a `call` push, `fork`, `resume`) |
| `TransitionEvaluationError` | A `set` expression fails or an arrival write is refused; the transition is rolled back |
| `InvalidTransitionError`, `StateNotFoundError` | The tie-break named a target outside the tie; the current state is not in the definition |
| `ClassificationError` | A classifier outage or unreadable reply; the tie-break stays, a `required` classification entry fails Pass 1 |
| `LLMResponseError` | An `llm` state with a bad transcript, or a provider failure no transition reads `<result_key>.status` for; nothing is committed |
| `ExecutableError` | `ExecutableNotFoundError`, `ExecutableCollisionError`, `ExecutableKindError`, `ExecutableEvictedError`, `RunHeldError`; also a `resume` of a code-backed executable and any call on a closed `Runner` |
| `FrameMoved`, `FrameRefusedError` | Internal to settle and frame programs: the frame is no longer the expected top; a program refused the push |
| A final `failed` record | A call, tool or branch that cannot run: `unknown_target`, `inputs_missing`, `push_failed`, `depth_refused`, `run_lost`, `budget_spent`, `approval_required`, `approval_denied`, `tool_timeout`. Routed by `on_failure`, never an exception |
| `EventLogError`, `LogCorruptError`, `LogLockedError`, `LogPrivacyError` | From `fsm_llm.runtime`: a log that cannot be written refuses the turn; `fork` and `resume` raise on a log they cannot rebuild or lock |

## Testing

Run from the git root with `.venv/bin/python -m pytest tests/test_fsm_llm/<file>`. No default test calls a network or a model.

- Locks, gate, budgets: `test_fsm_lock_order.py`, `test_turn_gate.py`, `test_turn_budgets.py`.
- Rollback and cancel: `test_async_cancel.py`, `test_turn_history_rollback.py`.
- Turn and kinds: `test_pipeline.py`, `test_advance.py`, `test_classification_transitions.py`, `test_executors.py`, `test_state_kinds.py`, `test_llm_state.py`, `test_call_executor.py`, `test_caller_inputs.py`, `test_wait_engine.py`.
- Settle and approval: `test_call_settle.py`, `test_one_graph_call_primitive.py`, `test_one_graph_parallel.py`, `test_parallel_spawned.py`, `test_approval_suspension.py`, `test_one_graph_hitl.py`, `test_call_eval.py`, `test_role_frames.py`, `test_notices.py`.
- Restore: `test_event_log_forks.py`, `test_event_log_resume.py`.
- Executables and `Runner`: `test_executable_adapters.py`, `test_executable_resume.py`, `test_runner_spawn.py`, `test_team_primitives.py`, `test_one_graph_namespace.py`, `test_run_context.py`, `test_role_catalog.py`.
- Byte pins (a failure is a behaviour change to explain, not a fixture to refresh): `tests/test_fsm_llm/fixtures/kind_equality_baseline.json` (`test_kind_equality.py`; written only by `python -m tests.test_fsm_llm.kind_corpus --write`), `tests/test_fsm_llm/fixtures/event_log_parity_golden.json` (`test_event_log_parity.py`), `tests/fixtures/role_overlay_request_bytes.json` (`test_role_overlay.py`).
- Layout: `tests/test_fsm_llm_regression/test_import_contract.py`, `test_import_laziness.py`, `test_module_size_guard.py`, `test_patch_targets.py` (a patch aims at the module that performs the lookup, never at a package `__init__`). A public signature change needs `make api-snapshot`.
