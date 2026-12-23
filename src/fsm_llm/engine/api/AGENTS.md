# engine/api

Path: `src/fsm_llm/engine/api`
Purpose: The public conversation class `API` of FSM-LLM (package `fsm_llm`, import path `fsm_llm.engine.api`): turn entries, run loops, the FSM stack, the post-commit application of `call`/`parallel`/`wait` states (`settle`), notices, sessions, fork/resume and the event-log opt-in.

## Scope

- In: everything an `API` instance does around `FSMManager` (`fsm_llm.engine.fsm.manager`).
- Out: the 2-pass turn body (`fsm_llm.engine.turn`), turn gates and the manager (`fsm_llm.engine.fsm`), state executors that write the `running` records (`fsm_llm.engine.kinds`), the `Runner` and executable registry (`fsm_llm.engine.executables`), the event log implementation (`fsm_llm.runtime`), tool and approval classes (`fsm_llm.tools`, `fsm_llm.policy`; imported lazily or duck-typed).
- Terms: a *frame* is one FSM on a conversation's stack (root first, top last), each with its own manager conversation id. A *root id* is the id the caller holds. *Settle* is the step that applies a state's `running` record after the turn committed. A *record* is the dict a `call`/`parallel`/`wait` state keeps under its `result_key`. A *program frame* is a pushed child that carries its own tools, upkeep and verdict (a configured agent). *Ambient role* is the role a `call` state hands to the frame it pushes.

## Architecture

`API` (`conversation.py`) is composed of mixins: `TurnEntriesMixin`, `RunMixin`, `NoticesMixin`, `StackMixin` (inherits `PushSupportMixin`), `LifecycleMixin`, `SessionsMixin`, `HandlerRegistrationMixin`, `ForkMixin`. All share the mypy-only declarations of `surface._ApiSurface`.

```mermaid
sequenceDiagram
    participant H as Host
    participant T as turn_entries
    participant S as calls.settle
    participant M as FSMManager
    H->>T: aconverse(message, root)
    T->>S: START settle (unguarded)
    T->>T: upkeep_before_turn (program frames)
    T->>M: process_message(top frame id) under event_scope
    T->>T: auto-save session
    T->>S: END settle (inside _settle_after, Exception swallowed)
    T->>H: greetings_before + reply + greetings_after
```

```mermaid
flowchart TD
    R[calls._round: top frame, idle] --> P{child of a running call record, ended or spent?}
    P -- yes --> POP[_try_pop: one pop_fsm merge of returns + final record]
    P -- no --> K{kind of top state}
    K -- wait --> W[notices.settle_wait]
    K -- parallel, tools --> PT[parallel_run.settle_parallel]
    K -- parallel, any run branch --> PS[parallel_spawn.settle_runs]
    K -- call, mode primitive --> PR[primitive_run.settle_primitive -> primitive_approval.review]
    K -- call, mode spawn --> SP[spawn_run.settle_spawn]
    K -- call, mode frame, eval --> EV[eval_run.push_eval]
    K -- call, mode frame --> FR[call_push._push_plan -> API._apush]
```

`settle` repeats `_round` (one pop or one push or one in-place record per round) at most `_MAX_ROUNDS = 4 * DEFAULT_MAX_STACK_DEPTH` (40) times per call.

## Key files

| File | Role | Notes |
| --- | --- | --- |
| `conversation.py` | `API.__init__`, factories, `get_llm_interface`, `close`, `process_fsm_definition` | `fsm_id` is a content hash (`fsm_id_of`) of the parsed model, same for dict, object and file |
| `turn_entries.py` | start, `converse`, `advance`, streams, async twins | `_turn_errors`, `_open_stream`, `_settle_after`, `_auto_save_session` are module-level on purpose (`Mock(spec=API)` tests) |
| `run.py` | `run_until_terminal` + stream + twins | `_run_rounds` is the one round sequence for all four |
| `suspension.py` | `settled_suspension`, `_DwellWatch`, `run_suspension` | dwell view reads without conversation locks or idle refresh |
| `notices.py` | inbox, `notify`, `get_suspension`, `settle_wait` | also `matches`, `awaited`, `deadline`, `suspension_of`, `rebuilt_inbox`, `restore_inbox` read by the `Runner` or `forks.py` |
| `notice_payload.py` | `taken_payload` | the only place a `run` notice gets `RUN_UNTRUSTED_LABEL` |
| `stack.py` | `FSMStackFrame`, `ContextMergeStrategy`, push/pop, `update_context` | `apush_fsm`/`_apush` is the one push body |
| `push_support.py` | depth check, child context, `_rollback_push`, temp-definition release | |
| `lifecycle.py` | getters, ended cache, `end_conversation`, `detach`, idle sweep | ended cache bound `MAX_ENDED_CONVERSATIONS_CACHE = 10_000` |
| `sessions.py` | save/load/restore, `_restore_conversation`, `_abandon_half_restored` | the one restore body for `restore_session`, `fork`, `resume` |
| `forks.py` | `fork`, `resume`, `event_log` property, `event_scope` method | frames above the root are untrusted log data (`_frame_internal`) |
| `calls.py` | `settle`, `Settled`, `CallMarks`, pop side, `pops_ended_child` | one driver per root (`CallMarks.settling`) |
| `call_push.py` | push side, `_try_push`, `_push_plan`, run-ledger charge | charges `RunBudget.max_runs` once per request (`CallMarks.charged`) |
| `pop_outcome.py` | what a popped child merges | `_outcome`, `_mapped_returns` |
| `primitive_run.py` | tool applied in place | `started` marker, `returned`, `failure_reason`, `awaits_approval` |
| `primitive_approval.py` | the one approval gate | `review`, `ApprovalGrant`, `call_digest`, `BranchDerivation` |
| `parallel_run.py` | parallel over tools | shares `run_aggregate`, `conclude`, `_needs_approval` with `parallel_spawn.py`; `_branch_roles` applies each tool branch's `role` (narrows the name, adds its approvers) |
| `parallel_spawn.py` | parallel over runs | `ChildJoin`, `waiting_join`, `was_dropped`, `SPAWN_DROPPED` |
| `spawn_run.py` | `call.spawn` | handle minted and written before `runner.aspawn` |
| `eval_run.py` | `call.eval` frames | `EvalScope` bind, digest check, `restore_scope`, `bind_pushed` |
| `frames.py` | program frames, approver lookup | `approvers_of`, `ungrantable`, `before_turn`, `resolve_frame` |
| `role_frames.py` | ambient role of a frame | `ambient_for_role` is the one derivation (`ambient_for_call` for a `call` state, a `parallel` branch's role through it); re-derived on restore, never read from log or record |
| `settle_site.py` | guarded writes, push/pop claims | `SettleSite`, `frame_is_top`, `expecting`, `FrameMoved` |
| `events.py` | all event-log calls of the API | module functions taking the API; no-ops with the log off |
| `team_memory.py` | `team-<root>` event stream | `load/save/copy_team_memory`, `CLAIMS_BUFFER` |
| `frame_stacks.py` | `FrameStacks` | self-contained locked ops on `conversation_stacks` |
| `ledger.py` | `release_dropped_frames`, pending-push counts | |
| `budget.py` | `budget_kwargs`, `logged_limits` | |
| `helpers.py` | error wrapping, `_require_*` checks, `llm_settings_for`, context adoption | |
| `registration.py` | `register_handler(s)`, `create_handler` | |
| `chat_calls.py` | `finish_calls(api, conversation_id, reply) -> str` | used by `fsm_llm/runner.py` and `monitor/instance_manager/fsm.py`; `MAX_CHAT_FRAME_STEPS = 50`, `MAX_CHAT_CALLS = 16` |

## Public interface

`__init__.__all__`: `API`, `MAX_ENDED_CONVERSATIONS_CACHE`, `ContextMergeStrategy`, `FSMStackFrame`, `handle_conversation_errors`, `llm_settings_for`.

Constructor: `API(fsm_definition, llm_interface=None, model=None, api_key=None, temperature=None, max_tokens=None, max_history_size=..., max_message_length=..., handlers=None, handler_error_mode=HandlerErrorMode.CONTINUE, transition_config=None, session_store=None, handler_timeout=None, max_fsm_cache_size=..., *, executors=None, targets=None, roles=None, tools=None, approver=None, event_log=None, max_steps=None, max_seconds=None, context=None, **llm_kwargs)`. Factories: `from_file(path, **kw)` (`FileNotFoundError` for a missing path), `from_definition(fsm_definition=None, *, definition=None, **kw)` (exactly one of the two, else `TypeError`).

- `llm_interface=` refuses every other LLM setting beside it (`ValueError`); a `model` equal to the interface's own is allowed. With no interface, `resolve_model(model)` applies.
- `targets=` is a `TargetResolver`; `tools=` a `ToolSource` (with no `targets`, a one-purpose resolver is built); `roles=` a `RoleCatalog`; `approver=` a `HumanInTheLoop`-shaped object (host authority only); `executors=` a per-instance executor map. `event_log=` is an `EventLog` (shared, left open by `close`) or a path (owned, closed by `close`).
- `context=` is read by attribute only (`resolve_llm`, `step_hook`, `event_log`, `registry`, `cancel`, `budget`, `max_steps`, `max_seconds`; optional `tools`, `runner`, `held`, `run_ledger`): a missing name is `TypeError`, a value given both by keyword and by context is `ValueError`. `refuse_stopped_context` makes `astart_conversation` raise on a set token or spent ledger before the greeting call.
- `max_steps`/`max_seconds` are the default lifetime turn budget of the root and each pushed frame (`budget_kwargs`).

| Group | Methods |
| --- | --- |
| Turns | `start_conversation(initial_context=None, *, max_steps, max_seconds) -> (id, greeting)`, `converse(user_message, conversation_id) -> str`, `advance(conversation_id) -> AdvanceResult`, `converse_stream`, `advance_stream`; async `astart_conversation`, `aconverse`, `aadvance`, `aconverse_stream`, `aadvance_stream` |
| Runs | `run_until_terminal(id, *, max_steps, max_seconds=None, before_step=None, seconds_exempt_states=(), dwell_steps=3) -> tuple[AdvanceResult, ...]`, `run_until_terminal_stream`, `arun_until_terminal`, `arun_until_terminal_stream` |
| Notices | `notify(id, notice, payload=None, *, correlation=None, source=MessageSource.USER)`, `anotify`, `get_suspension(id) -> Reason \| None` |
| Stack | `push_fsm(id, new_fsm_definition, context_to_pass=None, return_context=None, shared_context_keys=None, preserve_history=False, inherit_context=True, *, max_steps, max_seconds) -> str`, `apush_fsm`, `pop_fsm(id, context_to_return=None, merge_strategy="update") -> str`, `update_context(id, dict)`, `get_stack_depth`, `get_sub_conversation_id` |
| Reads, end | `get_data`, `get_current_state`, `get_conversation_history`, `has_conversation_ended`, `list_active_conversations`, `end_conversation`, `detach`, `cleanup_stale_conversations(max_idle_seconds=3600.0)`, `close`, context manager |
| Sessions, log | `save_session`, `load_session`, `restore_session -> (id, SessionState) \| None`, `fork(id, *, at_turn) -> (new_id, SessionState)`, `resume(id) -> (id, SessionState)`, `event_log`, `event_scope(id)` |
| Handlers | `register_handler`, `register_handlers`, `create_handler` |

`start_conversation` also takes the private `_suppress_start` and `_conversation_id` (restore, fork, resume). Getters answer from the ended-conversation cache once a conversation is gone; `has_conversation_ended` returns `False` for an id never started. `update_context(id, dict)` raises `TypeError` for a non-dict and does nothing for an empty one.

## Data shapes

- `FSMStackFrame` (pydantic): `fsm_definition`, `conversation_id`, `return_context`, `shared_context_keys`, `preserve_history`, `fsm_id` (every construction site must set `fsm_id`; reference counting of temp definitions reads it).
- `ContextMergeStrategy`: `UPDATE = "update"`, `PRESERVE = "preserve"`; `from_string` lowercases and strips.
- `Settled(list[str])`: greetings of pushed children, `.changed` is true when a round pushed, popped or wrote a record.
- `CallMarks` (in memory, under `_stack_lock`): `settling`, `ending`, `pushed`, `wake`, `host`, `charged`.
- Inbox entry: `{notice, payload, correlation, source, seq}` in `API._inbox[root_id]`; `seq` is `None` with the log off, a `_PENDING` sentinel while the `notice/send` write is pending.
- Record modes routed by settle: `frame`, `primitive`, `spawn` on a `call`; `mode: wait` on a `wait`; `mode: parallel` on a `parallel` (gains `handles`, `joined`, `aggregating` for run branches). Markers: `started` (tool or fan-out began), `awaiting: "approval"`, `handle`, `graph_digest`, `sends` and `deadline` (wait).
- Team memory stream: event log stream `team-<root handle>`, `decision` events of kind `team_memory` with a `memory_ref` blob.

## Invariants and constraints

Read the comments beside the code before editing; they state what not to do.

Locking and async:
- `_stack_lock` is a plain non-reentrant `threading.Lock`. Never hold it across an `FSMManager` call or an `await`. Never call a `FrameStacks` method or `_release_unreferenced_temp_definitions` while holding it.
- `_inbox_lock` is a leaf lock: take no other lock under it and do not hold it across a write, a manager call or an `await`. A hold is short in-memory work and may be several operations (`anotify`: stack membership check, `setdefault`, `len`, `append`; `_forget`: scan, then delete).
- Streams acquire the conversation lazily, at their first step; the id check is eager. A stream saves the session in its `finally`, a sync turn only after success.
- Where a method has an async twin, the sync method is a `run_sync` / `iterate_sync` wrapper over the async body. Do not write a second sync body.

Settle:
- Target, inputs, role, budgets and approval flag are re-derived from the parent frame's own definition and context, never from the record.
- `update_context` writes to the top frame, so markers, refusals and the final records of in-place work (primitive, parallel, spawn, wait) are written through `SettleSite`, which writes only while the frame is the idle top in the expected state.
- The final record of a pushed frame-mode call does not go through `SettleSite`: `calls._try_pop` checks `frame_is_top`, then merges it with the returns in one `api.pop_fsm(root_id, context_to_return)` under `expecting(...)`.
- A push or pop made by settle is wrapped in `expecting(...)`; a push nobody claimed is the host's (`CallMarks.host`) and settle never pops it.
- A second settle on a busy root raises `FSMError`, unless called with `wake=True` (the holder looks again before it lets go).
- Settle does nothing while a turn of the top frame is in flight (`peek_turn`), and takes no conversation gate.
- Never run settle in a stream `finally`. Never catch `BaseException` or `CancelledError` in settle; a cancel leaves the record `running`. The START settle is not guarded; the END settle is (`_settle_after` logs an `Exception` and returns an empty `Settled`).
- The session is saved before the END settle, so an error there cannot lose the committed turn's reply.
- A pop whose end the manager refused is retried through `CallMarks.ending` with no second merge.

Tools and parallel:
- A record carrying `started` ends `failed/run_lost`; the tool or fan-out is never re-run. No `await` between writing the marker and starting the tool or branches.
- Approval is decided only in `primitive_approval.review`. Only the value `True` is a yes; `Reason.AWAITING_APPROVAL` (the member itself) is pending. A grant is in memory, bound to tool + canonical inputs + conversation id + state id, redeemed once against the call re-derived after the ask. Grants never enter context, records, snapshots or events.
- With several approvers (API or program frame, plus role frames and the role of the call state) all must let the call run, asked one after another; the first refusal, pending answer or stale read ends the review.
- A `parallel` state asks the approver about each tool branch, one after another, through `review` (with a `BranchDerivation`). A denied or undecidable branch is its own `failed` entry (`approval_denied`, `approval_required`) and the others run; a granted branch runs with `gated=True`; a pending answer leaves the record `running` with `awaiting: "approval"` and no marker. A branch may wear a role with the fields of a `call` state's role: `_branch_roles` narrows the name by its `tools` (off the list is `unknown_target`, a branch failure) and adds its approvers to that branch's `review` (`extra=`), exactly as a `call` state to a tool does. The `aggregate` tool has no fixed call to ask about, so a flagged one, or an approver with a policy, ends the state `failed/approval_required` (`parallel_run._needs_approval`, also read by `parallel_spawn._aggregate_plan`). Branches that are runs are not asked.
- In a held leg (`context.held is True`) a set cancel token writes nothing at a wait, a pending approval or an unstarted `parallel` state; otherwise it ends the record `cancelled`.
- A spawned or run-branch child is hosted by `context.runner`; with none the call ends `failed/push_failed`. A `spawn` or run branch from inside a role frame or an evaluated graph ends `failed/push_failed`.

Run loop:
- Per-round order in `_run_rounds`: ended check (settle pops a call child, else the hook may pop), waiting probe, seconds and steps budgets, dwell check, hooks (context hook first), ended and seconds re-check, step. A spent budget never starts a step.
- `seconds_exempt_states` waives only the seconds budget.
- A step error caused by the conversation being closed meanwhile ends the run normally (`_closed_conversation_ends_run`).

Notices:
- A notice is taken in settle after the turn committed and leaves the inbox only after its record is written. With a log: `notice/send` before it can be taken, `notice/deliver` after the record (at-least-once after a crash).
- A deadline is checked before the inbox; a late notice does not revive an expired wait.
- A `run` notice is refused (`FSMError`, nothing queued) while the conversation is `awaiting_approval`. A notice is never a user message, history entry or approval answer.

Stack and lifecycle:
- A pushed definition stays in `_temp_fsm_definitions` for the frame's lifetime. `_pending_push_ids` is a `Counter` of pushes in flight, not a set.
- Frames that are gone are cleaned only through `ledger.release_dropped_frames`. Do not call it for a frame whose end was refused (instance still present).
- `end_conversation` ends frames first and drops API bookkeeping after; a refusal keeps the conversation reachable.
- `detach` runs no END handler and writes no event; it needs a log that stores values.

Restore trust:
- A snapshot or fold seeds only public keys (`public_context`), plus declared internal keys through the checked paths. Frames above the root from a log get at most the default transcript key, checked visit counts and checked wait arrivals.
- `resume` takes the writer lock before reading. Both `fork` and `resume` re-derive ambient roles (`restore_ambient`) and eval scopes (`restore_scope`); an eval frame that cannot be proven is bound `lost`.
- A program frame whose in-memory program is gone is popped `run_lost`, never run on.
- `save_session` saves the root frame only, from one atomic manager snapshot.

## Dependencies

- `fsm_llm.engine.fsm` (manager, turn limits), `fsm_llm.engine.kinds` (records, targets, primitives, frames, inputs), `fsm_llm.engine.roles`, `fsm_llm.engine.session`, `fsm_llm.engine.events`.
- `fsm_llm.core` (definitions, codes, loaders, state kinds, expressions; `core.verify.eval_gate` and `core.verify.roles` imported lazily).
- `fsm_llm.runtime` (event log, stack and session folds, `filter_context`, `to_jsonable`), `fsm_llm.handlers`, `fsm_llm.llm`, `fsm_llm.aio`, `fsm_llm.constants`, `fsm_llm.logging`, `fsm_llm.memory`.
- `fsm_llm.tools` (`ToolCall`) and `fsm_llm.text` are imported inside functions so `import fsm_llm` does not load them. Keep those imports lazy.
- External: `pydantic` (`FSMStackFrame`).

## Failure modes

| Condition | Surface |
| --- | --- |
| Unknown conversation id | `ValueError` from turn entries, `get_data` and the other raising getters (when no ended-cache entry answers), `get_stack_depth`, `update_context`, `notify`; `FSMError` from `end_conversation`, `detach`, `push_fsm`, `pop_fsm`; no error from `has_conversation_ended` (`False`) or `get_suspension` (`None`) |
| Turn already running, ended conversation, settle mark held, full inbox, stack depth at `DEFAULT_MAX_STACK_DEPTH` (10) | `FSMError` (or `ConversationBusyError`) |
| Unexpected `Exception` in an entry | logged, re-raised as `FSMError` chained from it; `ValueError` and `FSMError` pass through |
| Definition needs an executor, resolver or role the API lacks | `MissingExecutorError` at construction, `push_fsm`, `fork`, `resume` |
| Run budget spent | `RunBudgetExceededError` |
| Call that cannot run | final `failed` record with a `Reason` (`unknown_target`, `inputs_missing`, `push_failed`, `depth_refused`, `run_lost`, `budget_spent`, ...), no exception |
| Tool raised or timed out | `failed` with `unexpected_error` or `tool_timeout`; exception text is not written to the record |
| END handler raises after teardown | frame is gone and bookkeeping done, then the error is raised |
| Log cannot rebuild a frame or a notice | `LogCorruptError`; a held writer lock is `LogLockedError` |
| `fork`/`resume` with no log, no recorded state, or (`resume`) a live id | `FSMError` |
| `close()` while a turn runs | WARNING, an owned event log stays open; call `close()` again |

## Working here

- Import a private helper from its defining module. A patch target aims at the module that performs the lookup (`fsm_llm.engine.api.conversation.LiteLLMInterface`, `fsm_llm.engine.api.run.time`), never at the package.
- Keep the helpers that tests reach under `Mock(spec=API)` module-level (`_turn_errors`, `_open_stream`, `_auto_save_session`, `events.*`, `budget.*`); a `self._helper()` call resolves to a Mock there.
- A new state kind that needs post-commit work: add it to `call_push._SETTLED_KINDS`, route it in `call_push._try_push`, and write the records it applies in place through `SettleSite`.
- A new exit that drops frames from a stack goes through `ledger.release_dropped_frames`.
- A new frame construction site must set `FSMStackFrame.fsm_id` and, on restore paths, derive ambient role and eval scope.
- A new method or attribute shared between mixins is declared in `surface._ApiSurface`.
- Modules in `src/fsm_llm` are capped at 800 lines; split in a pure-move commit before adding code to a file near the cap (`notices.py` at 708 and `events.py` at 672 are the largest here).
- A public signature change requires `make api-snapshot`; the `__init__.py` docstring lists the module roles and should follow a move.

Tests (run from the git repository root):

```bash
.venv/bin/python -m pytest tests/test_fsm_llm/test_api.py tests/test_fsm_llm/test_run_until_terminal.py
.venv/bin/python -m pytest tests/test_fsm_llm/test_call_settle.py tests/test_fsm_llm/test_one_graph_call_primitive.py
.venv/bin/python -m pytest tests/test_fsm_llm/test_notices.py tests/test_fsm_llm/test_approval_suspension.py
.venv/bin/python -m pytest tests/test_fsm_llm/test_event_log_forks.py tests/test_fsm_llm/test_event_log_resume.py
.venv/bin/python -m pytest tests/test_fsm_llm/test_one_graph_parallel.py tests/test_fsm_llm/test_parallel_spawned.py
.venv/bin/python -m pytest tests/test_fsm_llm/test_stack_lifecycle_seam.py tests/test_fsm_llm/test_role_frames.py
```
