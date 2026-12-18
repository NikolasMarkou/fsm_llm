# engine/fsm

Path: `src/fsm_llm/engine/fsm`
Purpose: `FSMManager`: conversation lifecycle (start, turn, read, end), the per-conversation `TurnGate`, the lifetime turn budget and the FSM definition cache of the fsm_llm 2-pass engine.

## Scope

In: registering and removing conversation instances, claiming a conversation for a turn or stream, mapping turn failures, locked reads and snapshots, the restore seed, lifetime turn budgets, the LRU definition cache.

Not here: Pass 1 / Pass 2, transitions, state kinds and handler dispatch bodies (`MessagePipeline` in `fsm_llm.engine.turn`); the conversation stack, `push_fsm`/`pop_fsm`, sessions, run loops, `fork`/`resume`, `settle` (`fsm_llm.engine.api`); event-log writing (`fsm_llm.engine.events`, called from `turns.py`). `FSMManager` knows nothing of a stack or a call mark: a pushed frame is just another manager conversation.

Terms used below:

- Conversation: one `FSMInstance` (current state, context, history) registered in `FSMManager.instances` under a conversation id.
- Turn: one step of a conversation, either a user message (`process_message`) or a step with no message (`advance`), plus their stream forms.
- Pass 1 / Pass 2: the two phases of a turn run by `MessagePipeline`. Pass 1 extracts data and moves the state, Pass 2 writes the reply.
- Frame: one FSM on a conversation stack. `API` (in `fsm_llm.engine.api`) lets a conversation push another FSM on top of it (`push_fsm`, or a `call` state that runs a child FSM). To this package a frame is just a conversation with its own id, gate and budget.
- `settle`: a function of `fsm_llm.engine.api` that runs after a turn commits. It applies the record a `call`, `parallel` or `wait` state wrote (pushes a child frame, runs a tool, takes a notice) and pops the child when it ends. Nothing in this package calls it.
- Call mark: in-memory bookkeeping of `API` (`CallMarks` in `engine/api/calls.py`) that remembers which child frames `settle` pushed. This package never sees it.
- Gate: the `TurnGate` of one conversation. `conv_lock` in code names the same object.

## Architecture

`FSMManager(StartsMixin, TurnsMixin, SnapshotsMixin)`. State owned by the instance: `instances`, `_conversation_locks` (id to `TurnGate`), `_active_turns`, `_out_of_turn_handlers`, `_turn_budgets`, `fsm_cache`.

```mermaid
sequenceDiagram
    participant C as caller
    participant T as TurnsMixin
    participant G as TurnGate
    participant B as TurnBudget
    participant P as MessagePipeline
    C->>T: process_message / advance (run_sync over the a twin)
    T->>T: _claim_turn under _lock -> _enter_turn
    T->>G: acquire(blocking=False), add id to _active_turns
    T->>B: charge(current_state), raises RunBudgetExceededError with claim undone
    T->>T: open_turn + abegin_turn (event log, no-op when off)
    T->>T: _turn_arms: terminal check, add user message
    T->>P: acall / acall_stream (process, advance, process_stream, advance_stream)
    P-->>T: reply, AdvanceResult or chunks
    T->>T: on exception: pop user message, ERROR handlers (FSMError and Exception, not interrupts)
    T->>T: finally: aend_turn (end_closed_turn when a non-stream turn gets GeneratorExit)
    T->>G: _release_turn: discard from _active_turns, release by ticket
```

Start path (`starts.py`): validate limits, create instance, seed `_conversation_id`, `_conversation_start`, `_timestamp`, `_fsm_id`, register instance + gate + budget under `_lock`, then unless `suppress_start`: `pipeline.apply_arrival`, START_CONVERSATION handlers, `generate_initial_response`. A failure in arrival or START handlers only drops the records; a non-interrupt failure in the greeting also runs END_CONVERSATION handlers (`_cleanup_after_failed_start`); an interrupt or `CancelledError` drops the records with no END handler.

## Key files

| File | Role | Notes |
| --- | --- | --- |
| `__init__.py` | Package surface | `__all__ = ["FSMManager", "with_conversation_context"]`. Import private helpers from their defining module. |
| `manager.py` | `FSMManager` shell | Constructor, `get_fsm_definition` (LRU, leaf `_fsm_cache_lock`), `update_conversation_context`, `end_conversation`, `detach_conversations`, budget reads, `peek_turn`, `_upkeep_hold`, `prune_orphaned_locks` |
| `starts.py` | `StartsMixin` | `start_conversation` / `astart_conversation`, `_cleanup_after_failed_start`, `_seed_inherited_history` (moves `_inherited_history` into a nested frame's `Conversation`) |
| `turns.py` | `TurnsMixin` | `_claim_turn`, `_release_turn`, `_turn_arms`, `_enter_turn`, `_handlers_out_of_turn`, turn and stream entries with `a` twins |
| `snapshots.py` | `SnapshotsMixin` | `_read_under_lock`, `_acquire_or_refuse`, getters, `get_conversation_snapshot`, `seed_restored_conversation`; module function `snapshot_from_instance` (also used by `engine/events.py`) |
| `gate.py` | `TurnGate`, `GateTicket` | Re-entrant lock owned by a ticket in a `ContextVar`; FIFO hand-over to blocked threads; no async acquire |
| `budget.py` | `TurnBudget`, validators | `check_turn_limits`, `_check_run_budgets`, `_check_dwell_steps`, `open_budget`, `EndedFrameOffer`, clock seam `_monotonic` |
| `helpers.py` | Module helpers | `_strip_internal_mapping`, `with_conversation_context`, `_conversation_entry`, `_require_registered`, `_not_found`, `_unexpected_turn_failure` |

## Public interface

Constructor:

```python
FSMManager(
    fsm_loader=load_fsm_definition, llm_interface=None,  # llm_interface required
    data_extraction_prompt_builder=None, response_generation_prompt_builder=None,
    field_extraction_prompt_builder=None, transition_evaluator=None,
    max_history_size=5, max_message_length=1000,
    handler_system=None, handler_error_mode=None, max_fsm_cache_size=64,
    *, executors=None, targets=None, roles=None, tools=None,
)
```

`ValueError` for: no `llm_interface`, `max_fsm_cache_size < 1`, limits `Conversation` refuses, `handler_error_mode` beside `handler_system`. `executors`, `targets`, `roles`, `tools` go to `MessagePipeline` unchanged. A bare manager does not check a definition against `roles` (`API` does).

Lifecycle and turns (start, the two turn methods and the two stream methods have async twins with the `a` prefix; the rest are sync only):

- `start_conversation(fsm_id, initial_context=None, *, suppress_start=False, conversation_id=None, nested=False, max_steps=None, max_seconds=None) -> tuple[str, str]`; `astart_conversation`
- `process_message(conversation_id, message) -> str`; `aprocess_message`
- `advance(conversation_id) -> AdvanceResult`; `aadvance`
- `process_message_stream(conversation_id, message) -> Iterator[str]`; `aprocess_message_stream -> AsyncGenerator[str, None]`
- `advance_stream(conversation_id) -> Iterator[str]`; `aadvance_stream`
- `update_conversation_context(conversation_id, context_update: dict) -> None`
- `end_conversation(conversation_id) -> None`
- `detach_conversations(conversation_ids: Sequence[str]) -> None`: drop several frames at once with no handler, all or nothing
- `register_handler(handler)`, `prune_orphaned_locks() -> list[str]`

Reads:

- Under the gate (wait for a turn on another thread): `get_conversation_data`, `get_conversation_state`, `get_conversation_history`, `has_conversation_ended`, `get_conversation_snapshot`, `get_complete_conversation`, `get_end_snapshot` (bounded wait). Writes under the gate: `set_conversation_state`, `seed_restored_conversation(conversation_id, *, summary, history, provenance, working_memory, internal_context=None)`.
- Never wait for a turn: `has_instance`, `copy_raw_context_data` (unfiltered shallow copy), `peek_turn -> (state, turn_in_flight) | None`, `turn_budget_spent -> "seconds" | "steps" | None`, `turn_budget_steps -> int | None`.
- `get_fsm_definition(fsm_id) -> FSMDefinition`, `resolve_state_definition(instance, conversation_id=None) -> State`.

Private names used outside this package (a rename or signature change must update these callers):

- `FSMManager._bindings`: `engine/api/call_push.py`, `eval_run.py`, `frames.py`, `parallel_spawn.py`, `role_frames.py`, `spawn_run.py` and `engine/executables/run_outcome.py`
- `FSMManager._cleanup_conversation_resources(conversation_id)`: `engine/api/push_support.py`, `engine/api/sessions.py`; drops instance, gate, budget and bindings with no handler
- `FSMManager._exempt_turn_seconds(conversation_id, states)`: `engine/api/call_push.py`
- `FSMManager._read_under_lock(conversation_id, snapshot_fn)`: `engine/events.py` (`_read_state_blob`)
- `FSMManager._scope_for(conversation_id)`: `engine/api/eval_run.py`, `frames.py`, `parallel_run.py`, `parallel_spawn.py`, `primitive_run.py`
- `FSMManager._upkeep_hold(conversation_id, drop)`: `engine/api/frames.py`
- `FSMManager.instances` (public attribute, read directly, never under `_lock`): `engine/events.py` (`_instance_of`, `open_turn`)
- `budget._check_dwell_steps`, `budget._check_run_budgets`, `budget.EndedFrameOffer`: `engine/api/run.py`
- `budget.EndedFrameOffer`, `budget.TurnBudget`, `budget.check_turn_limits`: `engine/context.py`
- `budget.check_turn_limits`: also `engine/api/conversation.py` and `engine/api/budget.py`
- `helpers._strip_internal_mapping`: `engine/api/suspension.py`
- `snapshots.snapshot_from_instance`: `engine/events.py`

## Data shapes

- `TurnBudget(max_steps, max_seconds, started, steps_taken=0, exempt=frozenset())`: one per manager conversation id that was given a limit. `exempt` holds state ids in which a spent clock does not forbid a turn. Seconds are reported before steps when both are spent.
- `get_conversation_snapshot` keys (built by `snapshots.snapshot_from_instance`): `current_state`, `context_data` (internal keys dropped), `conversation_history`, `working_memory` (dict or `None`), `hidden_buffers`, `provenance`, `conversation_summary`, and `visits` only when the conversation keeps a visit counter.
- `get_end_snapshot` keys: `data`, `state`, `history`.
- `get_complete_conversation` keys: `id`, `fsm_id`, `current_state` (`id`, `description`, `purpose`, `is_terminal`, plus `role` only if the state has one), `collected_data` (raw, unfiltered), `conversation_history`, `metadata`, `last_extraction_response`, `last_transition_decision`, `last_response_generation`.

## Invariants and constraints

Locking:

- Order is `_lock` then `conv_lock` (the `TurnGate`). While holding `_lock`, a gate is taken only with `blocking=False`; never block on a gate under `_lock`. The turn release path and the identity re-checks take no `_lock`. `end_conversation` does take `_lock` for its cleanup while still holding the gate, which is safe only because of the non-blocking rule.
- Readers take `_lock` for the dict lookup only, release it, then wait on the gate, then re-check identity with `_require_registered` (lock-free `instances.get(id) is instance`). `end_conversation` does the same re-check, so a second concurrent end raises not-found and runs no END handler.
- `_fsm_cache_lock` is a leaf lock: no other lock, no logging and no `fsm_loader` call under it.
- Never call `get_fsm_definition` or `resolve_state_definition` inside a `_read_under_lock` snapshot function: a cache miss runs arbitrary loader code under the gate.
- `instances` and `_conversation_locks` entries are created together and removed together.

Turns:

- One turn per conversation. `_enter_turn` refuses when the id is in `_active_turns` (same-owner re-entry included), when it is in `_out_of_turn_handlers` (an `update_context` or END handler is running for it), or when the gate is held by another owner. It never waits.
- `_active_turns` and `_out_of_turn_handlers` are separate sets. `peek_turn` reports `_active_turns` only; do not merge them.
- The release path discards from `_active_turns` without taking `_lock`, then releases by ticket.
- A stream claims the gate at its first step, inside the nested closure of `_open_locked_stream`. Do not hoist the acquire into the wrapper (a never-iterated generator must hold nothing) and do not turn the closure into a `self.` method.
- Except-arm order in `_turn_arms`: `FSMError` (ERROR handlers, re-raised unwrapped), then `KeyboardInterrupt`/`SystemExit`/`GeneratorExit`/`CancelledError` (re-raised bare, no handlers), then `Exception` (ERROR handlers, wrapped in `FSMError`). All three pop the trailing user message. If an ERROR handler raises, its exception replaces the original, chained from it.
- The snapshot rollback of state and data on failure or cancel is done by the pipeline's turn driver, not here. This module pops only the user message.
- The event-log turn boundary lives in `_run_locked_turn` and `_open_locked_stream`, with the gate held. The error is captured as its type by `except BaseException`, not read from `sys.exc_info()`.

Gate:

- Owner is a `GateTicket` in a `ContextVar`. Child tasks, `to_thread` workers and `copy_context().run` threads inherit it and re-enter; sibling tasks and plain threads do not.
- A blocking acquire on the thread of the event loop that took the current hold raises `ConversationBusyError` at once, whatever the timeout.
- The last release hands the gate directly to the oldest waiting thread. Do not replace with `owner = None` plus `notify_all` (reader starvation).
- Do not replace with `threading.RLock` and do not add an async waiting acquire.

Budget:

- Charged only in `_enter_turn`, after the claim and before any model call. A rolled-back or refused-as-terminal turn counts; the greeting does not. A spent budget undoes the claim before raising.
- The count lives only in `_turn_budgets`: never in context data, metadata, a snapshot or a saved session. Parent and pushed frame each have their own record.
- `budget.py` reads the clock through the module attribute `_monotonic`, which tests rebind.

Other:

- `update_conversation_context` rolls back exactly the keys it wrote if a CONTEXT_UPDATE handler raises (`commit_with_key_rollback`); deltas of handlers that succeeded survive.
- `end_conversation` cleans up the instance in a `finally`, so a raising END handler still removes the conversation and the exception propagates.
- `_strip_internal_mapping` drops internal-prefixed keys at every depth and never replaces them with `"<redacted>"`; no node budget (it feeds `get_data` and session saves).
- `seed_restored_conversation` sets the summary before replaying history. `internal_context` keys are vetted by the caller.
- Default prompt builders get `max_history_messages=max_history_size` (the validated value, unmultiplied).

## Dependencies

- `fsm_llm.engine.turn.MessagePipeline`: all Pass 1 / Pass 2 work, handler dispatch, `apply_arrival`, `bindings`, `scope_for`, `get_state`.
- `fsm_llm.engine.kinds` (`ExecutorsArg`, `FrameBindings`, `ToolSource`, `TargetResolver`), `fsm_llm.engine.roles.RoleCatalog`: constructor types.
- `fsm_llm.engine.events`: `open_turn`, `abegin_turn`, `aend_turn`, `end_closed_turn`, `record_budget_spent` (no-ops with the event log off).
- `fsm_llm.aio`: `run_sync`, `iterate_sync`, `acall`, `acall_stream`.
- `fsm_llm.core.definitions` (models, `FSMError`, `ConversationBusyError`, `RunBudgetExceededError`, `StateNotFoundError`), `fsm_llm.core.loaders`, `fsm_llm.core.transition_evaluator`.
- `fsm_llm.handlers`, `fsm_llm.context` (`commit_with_key_rollback`, `filtering.filter_context_tree`, `layout` prompt builders), `fsm_llm.llm.LLMInterface`, `fsm_llm.runtime.stores.check_conversation_id`, `fsm_llm.constants`, `fsm_llm.logging`.
- External: `pydantic` (`ValidationError` only, in `manager.py`).

## Failure modes

| Situation | Result |
| --- | --- |
| Unknown or ended conversation id | `FSMError("Conversation <id> not found")` |
| Turn already in flight, or out-of-turn handler running for the id | `FSMError("... already being processed ...")` |
| Turn in a terminal state | `FSMError("Conversation has ended - ...")` |
| Spent `max_steps` or `max_seconds` | `RunBudgetExceededError`; nothing stays claimed; one event-log decision record when logging is on |
| Blocking read or end from a sibling task of the turn's loop | `ConversationBusyError` immediately |
| `end_conversation` while a turn on another thread outlasts `END_CONVERSATION_LOCK_TIMEOUT_SECONDS` (30.0) | `ConversationBusyError`; instance untouched |
| `update_conversation_context` or `_upkeep_hold` while the gate is taken by another owner | `FSMError("... already being processed by another thread")`, nothing written |
| `update_conversation_context` with a non-dict | `FSMError("context_update must be a dictionary")` |
| Instance present with no gate | `FSMError` (broken invariant) for `_read_under_lock` reads and `update_conversation_context`; `KeyError` for turns; `set_conversation_state` and `end_conversation` proceed without a lock |
| Unexpected exception in a turn | logged, `FSMError("Failed to process message: ...")` or `"Failed to advance conversation: ..."` |
| Unexpected exception in a start | `FSMError("Failed to start conversation: ...")`, records dropped |
| Explicit `conversation_id` already live | `FSMError`; nothing registered |
| `detach_conversations` with any id busy | `FSMError`; nothing dropped |

## Working here

- Read the `# DECISION` anchors next to the code before editing it. They state what not to do, and their `plan-<id>/D-NNN` tokens are pinned by `tests/test_fsm_llm_regression/test_decision_anchor_multiset.py`.
- New turn kind: pass a new pipeline entry into `_run_locked_turn` or `_open_locked_stream`; do not copy the claim, the error arms or the event-log boundary.
- New read: go through `_read_under_lock` with a fast in-memory `snapshot_fn`, and resolve state definitions after it returns.
- Only the start, turn and stream methods have `a` twins. `start_conversation`, `process_message` and `advance` are `run_sync` wrappers, `process_message_stream` and `advance_stream` are `iterate_sync` wrappers: change their logic in the async body (`astart_conversation`, `_run_locked_turn`, `_open_locked_stream`), never in the sync name. Their pipeline calls go through `acall` / `acall_stream` so patches of the sync names still intercept in sync mode.
- Every other method is sync only, holds its own logic and has no `a` twin, for example `end_conversation`, `update_conversation_context`, `detach_conversations`, `set_conversation_state`, `seed_restored_conversation` and the getters. Edit them in place.
- Patch in tests at the module that performs the lookup, for example `fsm_llm.engine.fsm.snapshots.END_CONVERSATION_LOCK_TIMEOUT_SECONDS`, never at the package.
- Keep each file under the 800-line module cap (`tests/test_fsm_llm_regression/test_module_size_guard.py`).
- Use the project virtualenv and run from the repo root:

```bash
.venv/bin/python -m pytest tests/test_fsm_llm/test_fsm_lock_order.py
.venv/bin/python -m pytest tests/test_fsm_llm/test_turn_gate.py
.venv/bin/python -m pytest tests/test_fsm_llm/test_async_cancel.py
.venv/bin/python -m pytest tests/test_fsm_llm/test_turn_budgets.py
.venv/bin/python -m pytest tests/test_fsm_llm/
```
