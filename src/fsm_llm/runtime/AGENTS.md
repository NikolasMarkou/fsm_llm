# runtime

Path: `src/fsm_llm/runtime`
Purpose: Opt-in durable event log of FSM-LLM: one append-only JSONL file per conversation tree plus content-addressed blobs, the turn scope producers write through, and the folds behind resume, fork and restore.

## Scope

- Here: event format and encoder, `EventLog`, blob store, turn scope and model/tool/approval observers, lane threads, privacy and redaction, retention, usage projection. File-level I/O and replay folds live in the child package `stores/`.
- Not here: deciding what a turn is and calling `turn/start`, `turn/end`, stack and state producers (`fsm_llm/engine/`), the observer seams themselves (`fsm_llm/llm/observer.py`, `fsm_llm/core/tool_observer.py`), purpose and role scopes (`fsm_llm/llm/purpose.py`), the dashboard reader (`fsm_llm/monitor/eventlog.py`).
- Layer: sits above `core` and `llm`, below `context`/`okf`/`skills` and `engine`. Imports `core`, `llm` and kernel modules only, never `engine` or anything above. Enforced by `.importlinter` (`make lint-imports`).
- Logging is off by default: no events or blobs are written unless a host passes an `EventLog` (`API(event_log=)`) or calls one directly. Code in this package still runs with no log: `llm_call`/`allm_call` pass through without a scope, and helpers such as `to_jsonable`, `filter_context` and `filtering.visible_outputs` have callers that do not depend on a log (`visible_outputs` is called unconditionally in `fsm_llm/workflows/builder.py`). A change to those helpers affects log-off behavior.

## Architecture

```mermaid
flowchart TD
    E[engine turn] -->|bind / activate| S[scope.TurnScope in a ContextVar]
    E -->|llm_call / allm_call| C[calls.LlmCall]
    S -->|request observer| L[llm layer _send]
    S -->|tool observer| T[ToolRegistry.execute, HumanInTheLoop]
    C --> LOG[log.EventLog]
    L --> LOG
    T --> LOG
    LOG -->|async: lane_call / lane_after| LA[lanes.Lanes]
    LA --> LOG
    LOG -->|lease writer| J[stores.jsonl.JsonlWriter]
    LOG -->|put_json after redaction| B[blobs.BlobStore]
    J --> F[(root/logs/id.jsonl)]
    B --> BF[(root/blobs/aa/62 hex)]
    F --> P[stores.session.fold_session / stores.stack.fold_stack]
    BF --> P
    P --> R[engine resume, fork, restore]
    F --> U[usage.usage_from_events]
    F --> K[checkpoint: unresolved calls, run_marks, undelivered notices]
```

One logged non-streamed model call in async mode:

```mermaid
sequenceDiagram
    participant Loop as event loop
    participant Lane as lane thread of the root id
    participant Disk
    participant Model
    Loop->>Lane: await alog_request (one job)
    Lane->>Disk: prompt blob, llm/request line, fsync
    Lane-->>Loop: request seq
    Loop->>Model: provider call
    Model-->>Loop: reply or error
    Loop->>Lane: await reply job
    Lane->>Disk: response blob, llm/response line
    Note over Loop,Lane: on cancel the job still runs and provider/error is queued behind it
```

## Key files

| File | Role | Notes |
| --- | --- | --- |
| `__init__.py` | Import surface | Static `__all__`. Private and unlisted names (`scope.detach`, `filtering.visible_outputs`, `usage.*`) are imported from their module |
| `log.py` | `EventLog`, `warn_on_failure` | Writer table with `max_open_writers` eviction. Anchors: D-004 (plan 77e5fef9), D-007 (plan 5a6a1f80), D-016 (plan 5a6a1f80) |
| `scope.py` | `TurnScope`, `bind`, `activate`, `detach`, `emit`, `scoped_iter`, request/response field builders, observers | Anchor D-015 (plan 3f4530d3): cancelled request write |
| `calls.py` | `llm_call`, `allm_call`, `LlmCall` | Logs non-observed interfaces itself; for an observed one adds only stream reply and mid-stream error. Anchor D-007 (plan 77e5fef9) |
| `events.py` | `EventType`, `TurnOutcome`, `PRODUCED_TYPES`, error classes, `encode_event`, `decode_event`, `canonical_json`, `to_jsonable`, `check_depth` | `compaction/epoch` is the one declared type with no producer |
| `constants.py` | Caps, directory names, id regex, lane count, writer default | `MAX_*` are hard caps |
| `blobs.py` | `BlobStore`, `blob_ref`, `blob_path` | Write-if-absent: temp file, fsync, `os.replace`; re-hash on read. Anchor D-011 (plan 21e6f00d) |
| `checkpoint.py` | `CHECKPOINT_TYPES`, `is_checkpoint`, `unresolved_tool_calls`, `run_marks`, `undelivered_notices` | Pure functions over decoded events |
| `filtering.py` | `filter_context`, `visible_entries`, `visible_outputs` | Anchors D-009 (plan 21e6f00d), D-011 (plan d2ba974a). `visible_outputs` is used by `engine/executables/run_outcome.py` and `workflows/builder.py` |
| `lanes.py` | `Lanes`, `settle`, `on_lane_thread` | Lazily started single-thread FIFO executors owned by one `EventLog`. Anchor D-013 (plan 3f4530d3) |
| `privacy.py` | `PrivacyLevel`, `RedactionKind`, `SHAPE_FIELDS`, `run_redaction`, `refuse_shape` | |
| `retention.py` | `prune_root`, `PruneReport` | Mark and sweep, logs first. Anchor D-018 (plan 5a6a1f80) |
| `tool_events.py` | `ToolEventsMixin` of `EventLog` | `tool_begin`, `tool_end`, `approval_request`, `tool_call` |
| `usage.py` | `usage_from_events`, `usage_by_purpose`, `usage_by_role` | Never reads a blob; never summed with an interface's meter |
| `stores/` | Child package | `jsonl.py`: `JsonlWriter` (flock, `seq`, one `os.write` per append, torn-tail cut), `read_events`, `exclusive_lock` (used by `retention.py`), `fsync_directory` (used by `blobs.py`), the conversation-id file name rule. `session.py`: `SessionProjection`, `fold_session` (root frame only), session migration. `stack.py`: `fold_stack` (depth-indexed frames), `turn_cut`, `NON_MOVING_TYPES` |

## Public interface

`EventLog(root, *, privacy=PrivacyLevel.VALUES, redact=None, max_open_writers: int | None = 64)`; context manager.

- `append(conversation_id, type, *, frame=0, checkpoint=None, held=False, **fields) -> int` returns `seq`. `conversation_id` is the ROOT id of the tree. `held=True` raises `LogReleasedError` for an id already released.
- `append_batch(conversation_id, events, *, frame=0, checkpoint=None) -> list[int]`: one write; not crash atomic.
- `read(id, *, since_seq=0)`, `query(id, *, types=None, frame=None, since_seq=0, until_seq=None, limit=None)` -> iterators of dicts; a missing log yields nothing.
- `put_blob(bytes)`, `put_json(value, *, kind=None)`, `digest_json(value)` -> `sha256:` ref; `get_blob(ref)`, `get_json(ref)`. `kind` is required while a hook is set.
- `tool_begin`, `tool_end`, `approval_request`, `tool_call` (context manager), `unknown_tool_calls(id)`. `tool_begin` and `tool_end` raise when the append fails; `tool_call` raises too, except for the `failed` result of a body that raised.
- `open_existing(id) -> int` (takes the writer of an existing log, returns last `seq`), `has_writer(id)`, `open_writer_count()`, `conversation_ids()`.
- `release(id)`, `close()`, `prune(*, max_age_seconds=None, max_logs=None, blob_grace_seconds=3600.0, dry_run=False) -> PruneReport`.
- `async lane_call(id, fn, *args)`, `lane_after(id, fn, *, ordered=False)`; properties `privacy`, `stores_values`.

Scope and calls:

- `TurnScope(log, root_id, frame=0)`, `current_scope()`, `bind(log, root_id, frame=0)`, `activate(scope)`, `scope.detach()` (clear scope and observers for a log-less `API` nested under another log's scope).
- `emit(type, **fields) -> int | None`: `None` with no scope; a failing append raises.
- `scoped_iter(scope, iterator)`: binds the scope only while the iterator runs.
- `llm_call(interface, call_type, request, *, stream=False)` / `async with allm_call(...)` yield an `LlmCall` with `response`, `aresponse`, `stream`, `astream`, `stream_done(text, *, abandoned=None)`.

Re-exported helpers: `BlobStore`, `blob_ref`, `filter_context`, `visible_entries`, `is_checkpoint`, `unresolved_tool_calls`, `canonical_json`, `check_depth`, `encode_event`, `decode_event`, `to_jsonable`, `warn_on_failure`, `PrivacyLevel`, `RedactionKind`, `PruneReport`, `EventType`, `TurnOutcome`, `LOG_FORMAT_VERSION`, `DECLARED_TYPES`, `PRODUCED_TYPES`, `CHECKPOINT_TYPES`, and the error classes below except `LogReleasedError`.

The folds and the writer are imported from `fsm_llm.runtime.stores` (`fold_session`, `fold_stack`, `turn_cut`, `JsonlWriter`, `read_events`, `SessionProjection`, `StackProjection`, `FrameProjection`, `migrate_session`).

## Data shapes

- Layout: `<root>/logs/<root conversation id>.jsonl` (+ `.lock`), `<root>/blobs/<first 2 hex>/<62 hex>`.
- Event line: compact ASCII JSON, sorted keys, one `\n`. Envelope `v` (1), `seq` (1-based, the order), `ts` (ISO 8601 UTC, informational only), `conversation_id`, `frame`, `type`; `lvl: "shape"` on shape events. Producers cannot set these.
- Event types (`EventType` wire strings): `turn/start`, `turn/end`, `llm/request`, `llm/response`, `provider/error`, `extraction`, `extraction/miss`, `intent/out_of_scope`, `transition`, `decision`, `handler`, `tool/call`, `tool/result`, `approval/request`, `approval/outcome`, `executor/start`, `executor/result`, `executable/resolve`, `stack/push`, `stack/pop`, `context/record`, `compaction/epoch`, `run/start`, `run/end`, `notice/send`, `notice/deliver`.
- `TurnOutcome`: `committed`, `rolled_back`, `abandoned`, `interrupted`.
- Model-call events carry `source` (`provider` or `engine`), `call_type`, `purpose`; request adds `model`, `stream`, `prompt_ref`, and `role` only under a role scope; response adds `request_seq`, `response_ref`, `finish_reason` or `unrecorded: true`, and token integers when the provider gave usage; error adds `request_seq`, `error_type`, `failure_code`, optional `status_code`, never message text.
- Caps (`constants.py`): `MAX_EVENT_BYTES` 65,536; `MAX_BLOB_BYTES` 16 MiB; `MAX_PAYLOAD_DEPTH` 32; `MAX_INLINE_BYTES` 8,192 (tool arguments inline, else `arguments_ref`); `MAX_SESSION_FILE_BYTES` 32 MiB; `LANE_COUNT` 4; `LANE_WAIT_SECONDS` 5.0; `DEFAULT_MAX_OPEN_WRITERS` 64.
- Conversation id: `[a-z0-9_-]{1,64}`, not a Windows device name.

## Invariants and constraints

Writes and durability:
- Checkpoints: `llm/request`, `turn/end`, `run/start`, `notice/send`, and `tool/call` unless `side_effecting` is exactly `False`. A checkpoint is fsynced before `append` returns.
- Fail closed before the act: a request or a `tool/call` that cannot be logged raises and the call is not made.
- After the act, it depends on the writer. `llm/response` and `provider/error` written by `LlmCall` and the scope's request observer, and `tool/result` written by the scope's tool observer, go through `warn_on_failure`: a failed write is a WARNING and does not mask the outcome. `EventLog.tool_call` warns only when the body raised an `Exception` (the body's error is re-raised); on a normal exit its `tool/result` write is unguarded and a failure raises to the caller after the body ran. `EventLog.tool_end` and `EventLog.append` called directly raise.
- A blob is written before the event that names it.
- A failed write or fsync poisons that id's writer until `release(id)` or `close()`.

Writer table (`log.py`):
- `_guard` is a leaf lock for the table. A writer with an append in flight is pinned; a poisoned writer is never evicted; eviction closes inside `_guard`.
- `_live` is the in-process owner rule after an eviction dropped the flock. A re-open uses `create=False`; a vanished file is `LogCorruptError`, never recreated.
- `open_existing` takes the lock before the caller reads anything. Do not fold first and lock after.
- Privacy is applied in `_envelope`, which every append path passes. Do not filter `shape` fields in producers.

Lanes (async):
- In async mode a boundary write is one whole job on the lane of the root id (FIFO per tree); with `aio.SYNC` set it runs inline. Never queue appends as data, split a blob and its line across threads, use the default executor, or make `Lanes` global.
- A cancelled await returns at once and its job still runs; the matching `provider/error` is queued on the same lane.
- Bodies that read live objects are built on the loop before the job is created.
- Deferred writes (`lane_after(..., ordered=True)`) block later inline appends of the same tree until they finish, or the append is refused after `LANE_WAIT_SECONDS`.
- A lane thread never waits for a lane (`settle` returns at once there).

Payload safety:
- Structured context goes through `filter_context` before logging: secret-looking values redacted, internal-prefixed keys dropped at every depth except top-level names in `keep_internal`. `append` itself does not run the secret filter.
- Never use `default=str` for encoding; non-JSON leaves become type markers through `to_jsonable`.
- Depth checks are iterative on write and read.
- The redaction hook runs after the built-in filters, gets a deep copy, must be pure and deterministic. While it is set, `put_blob` (raw bytes) is refused. In async mode it can run on a lane thread.

Scope:
- The scope is a `ContextVar`. A worker thread sees it only when started with a copied Context. Never hold the binding across a `yield` (`scoped_iter`, `LlmCall.stream`).
- An engine-logged call switches the inner request observer off so a wrapped `LiteLLMInterface` is not logged twice.
- `purpose` and `role` are resolved on the caller's side and are labels only; nothing decides on them.

Recovery and retention:
- A `tool/call` with no `tool/result` of the same `call_id` is `unknown`; nothing retries it.
- `run/start` with no later `run/end` is an open run. A `notice/send` that no `notice/deliver` names by `send_seq` is undelivered (delivery is at least once).
- `prune` deletes nothing without `max_age_seconds` or `max_logs`, uses file mtime (never `ts`), skips held or live logs, never unlinks `.lock`, and sweeps no blobs if any file cannot be read. It is for a root with no active writer on the same blobs.
- A log is untrusted on read: folds drop internal-prefixed context keys and refuse events marked `lvl`.

## Dependencies

- `fsm_llm.core`: `definitions.FSMError`, `definitions.role.is_role_name`, `definitions.LLMUsage` and `LLMCallCounts`, `codes` (`Purpose`, `_parse`), `redaction.redact_context`, `tool_observer`.
- `fsm_llm.llm`: `observer`, `purpose` (`resolve_purpose`, `current_role`, `purpose_of`), `failures.classify_failure`, `usage` (`usage_counts`, `fold`), `parsing`, `interface.interface_model`.
- Kernel: `fsm_llm.aio` (`SYNC`, `run_sync`), `fsm_llm.constants` (`has_internal_prefix`, `is_forbidden_context_entry`), `fsm_llm.fileio`, `fsm_llm.logging`, `fsm_llm.security.names`.
- External: pydantic (projection models in `stores/`); otherwise the standard library.

## Failure modes

All errors subclass `EventLogError(FSMError)`.

| Error | Raised when |
| --- | --- |
| `LogWriteError` | Disk failure, poisoned or closed writer/log, unrecordable request, deferred write of the tree still running past the wait bound |
| `LogReleasedError` (a `LogWriteError`, not in `__all__`) | `append(held=True)` for an id that was released |
| `LogLockedError` | Another writer holds the id, or `open_existing` on an id live in this `EventLog`; never waited for |
| `LogCorruptError` | Bad or misnumbered line, over-cap line, too deep, missing or altered blob, log vanished or changed while its writer was evicted |
| `LogPrivacyError` | A fold meets an event marked `lvl` (a `shape` log) |
| `EventPayloadError` | Bad id or envelope field, unencodable or oversized payload, failing redaction hook, blob at level `shape` |

`ValueError` for an unknown event type, a bad `max_open_writers` or a bad prune limit; `TypeError` for a non-callable `redact`.

## Working here

- Read the `# DECISION` comment above code before changing it; each states what not to do.
- New event type: add it to `EventType`, to `PRODUCED_TYPES` once a product path writes it, to `privacy.SHAPE_FIELDS` (an unlisted type keeps no fields at `shape`), to `checkpoint.CHECKPOINT_TYPES` if it announces an act, and to `stores.stack.NON_MOVING_TYPES` if it can arrive below the top frame without implying a pop.
- New field on a produced event: it is dropped at `shape` unless added to `SHAPE_FIELDS`. Never add a `*_ref` or free text there.
- A new async write path goes through `EventLog.lane_call` or `lane_after`; keep the sync path inline.
- Tests in `tests/test_fsm_llm/test_event_log_*.py` and `test_usage_projection.py`, run from the repository root:

```bash
.venv/bin/python -m pytest tests/test_fsm_llm/ -k "event_log or usage_projection"
.venv/bin/python -m pytest tests/test_fsm_llm/test_event_log_producers.py tests/test_fsm_llm/test_event_log_parity.py
.venv/bin/python -m pytest tests/test_fsm_llm/test_event_log_census.py tests/test_fsm_llm/test_event_log_lanes.py
make lint-imports
```
