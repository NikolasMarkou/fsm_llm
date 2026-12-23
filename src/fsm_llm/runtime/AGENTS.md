# runtime

Path: `src/fsm_llm/runtime`
Purpose: The event log every `API` writes: one append-only run of lines per conversation tree plus content-addressed blobs, in a directory (JSONL files, durable) or in memory (the default), the turn scope producers write through, and the fold behind `API.resume` and `API.fork`.

## Scope

- Here: the event format and its safe encoder, `EventLog`, the blob store, the turn scope with its request and tool observers, the lane threads, privacy and redaction, retention, the usage fold, and in `stores/` the file writer and reader, their in-memory twin and the fold.
- Not here: deciding what a turn is and when an event is written (`engine/`), the observer seams (`llm/observer.py`, `core/tool_observer.py`), the purpose and role scopes (`llm/purpose.py`), applying a projection to a live conversation (`engine/api/forks.py`, `engine/api/sessions.py`), the dashboard reader (`monitor/eventlog.py`).
- Layer: imports `core`, `llm` and the kernel only, never `engine` or anything above it (`.importlinter`). A projection is a plain dict or a pydantic model of this package, never an engine type.
- Some helpers run with no scope bound (a manager no `API` drives): `llm_call` and `allm_call` pass through, and `to_jsonable`, `filter_context` and `filtering.visible_outputs` have callers outside the log (`engine/`, `workflows/builder.py`). A change to them changes what those callers do.

## Layout

| Path | Holds |
| --- | --- |
| `__init__.py` | The import surface (static `__all__`). A private or unlisted name (`filtering.visible_outputs`, `usage.*`, `LogReleasedError`) is imported from its module |
| `log.py` | `EventLog`: the choice of store (a root or memory), the envelope, the checkpoint rule, the writer table with `max_open_writers` eviction, reads and queries, blobs, `lane_call`, `lane_after`, `open_existing`, `release`, `drop`, `close`, `prune`; `warn_on_failure` |
| `tool_events.py` | `ToolEventsMixin` of `EventLog`: `tool_begin`, `tool_end`, `approval_request`, `tool_call` |
| `scope.py` | `TurnScope` in a `ContextVar`, `bind`, `activate`, `emit`, `scoped_iter`, `log_request`, `alog_request`, the request observer and the tool observer of a scope |
| `calls.py` | `llm_call`, `allm_call`, `LlmCall`: the recorder of one engine model call and of a stream's joined reply |
| `events.py` | `EventType`, `TurnOutcome`, `DECLARED_TYPES`, `PRODUCED_TYPES`, the error classes, `encode_event`, `decode_event`, `canonical_json`, `to_jsonable`, `check_depth` |
| `constants.py` | The caps (`MAX_EVENT_BYTES`, `MAX_BLOB_BYTES`, `MAX_PAYLOAD_DEPTH`, `MAX_INLINE_BYTES`), directory names, the conversation id rule, `LANE_COUNT`, `LANE_WAIT_SECONDS`, `DEFAULT_MAX_OPEN_WRITERS` |
| `blobs.py` | `BlobStore`: write-if-absent files named by sha256 (temp file, fsync, `os.replace`), re-hashed on every read |
| `checkpoint.py` | `CHECKPOINT_TYPES`, `is_checkpoint`, `unresolved_tool_calls`, `run_marks`, `undelivered_notices`: pure functions over decoded events |
| `filtering.py` | `filter_context` (the one way a structured payload becomes log-safe), `visible_entries`, `visible_outputs` |
| `lanes.py` | `Lanes`: lazily started single-thread FIFO executors owned by one `EventLog`; `settle`, `on_lane_thread` |
| `privacy.py` | `PrivacyLevel`, `RedactionKind`, `SHAPE_FIELDS`, `run_redaction`, `refuse_shape` |
| `retention.py` | `prune_root` behind `EventLog.prune`, `PruneReport`: mark and sweep, logs first |
| `usage.py` | `usage_from_events`, `usage_by_purpose`, `usage_by_role`: usage folded from `llm/response` and `provider/error` events |
| `stores/jsonl.py` | `JsonlStore` (the line store of a directory), `JsonlWriter` (advisory lock, `seq`, one `os.write` per append, torn-tail cut), `read_events`, `check_conversation_id`, `exclusive_lock`, `fsync_directory` |
| `stores/memory.py` | `MemoryStore` (the line store and the blob store of a log with no directory, with the count of the lines that hold each blob and, with `history=False`, the release at each `turn/end`), `MemoryWriter` |
| `stores/session.py` | `SessionProjection` (one frame of a log) and the state rule and builder of the fold (`apply_state`, `build_projection`, `public_context`) |
| `stores/stack.py` | `fold_stack` (every frame, depth-indexed), its one step `move_stack` and `stack_refs` (the blobs a projection reads), `turn_cut` (the `seq` a fork cuts at), `FrameProjection`, `StackProjection`, `NON_MOVING_TYPES` |

Files of a directory log: `<root>/logs/<root conversation id>.jsonl` with a `.lock` beside it, and `<root>/blobs/<2 hex>/<62 hex>`. A line is compact ASCII JSON with sorted keys and one `\n`; the envelope is `v`, `seq`, `ts`, `conversation_id`, `frame`, `type`, plus `lvl` on an event written at level `shape`.

## Rules

In memory by default:
- `EventLog()` with no root keeps its lines and blobs in one `MemoryStore`, behind the interface `JsonlStore` and `BlobStore` give `log.py`. Never add a file, a lock, an fsync, a directory or a lane thread to it. `log.py` reads the root only in `__init__`, `lane_call`, `drop` and `prune`: a new difference between the two belongs in the stores.
- A log in memory holds the same events and the same blob references as a directory log, so every fold, query and privacy rule reads both alike. It keeps an event as the mapping the log built and encodes it only when it is read (`MemoryStore.read` gives what a line of a file gives): never encode on append there. The byte caps of a file (`MAX_EVENT_BYTES`, `MAX_BLOB_BYTES`) do not apply to it: a conversation with no directory is refused nothing for its size. The conversation id rule is unchanged (`FSMManager.start_conversation` applies it to every given id). The rules below that name a file, a lock, an fsync or a lane thread hold for a directory log only.
- The log an `API` builds for itself in memory forgets the lines of a conversation when it ends (`engine/api/events.release_event_writer`); a host that wants to read a finished conversation passes its own `EventLog()` and calls `drop(conversation_id)` itself. A detached conversation keeps its lines.
- `MemoryStore` deletes a blob when the last line holding it is dropped or released and no `put` of it still waits for its line. A blob whose line was never written stays until the store goes.
- No history: `EventLog(history=False)` (a log in memory only; the one an `API` builds for itself) keeps the lines of a conversation but only the blobs its latest finished turn still needs. At each `turn/end` the store releases every line of the tree so far and holds instead what a fold of the log as it stands reads: `stores/memory._Needed` moves a replayed stack with the fold's own step (`stack.move_stack`, `stack.stack_refs`) and adds the blob of a notice not delivered, of a tool call with no result and of a run with no end. Never release between two `turn/end` (a fork of the turn that just ended, a resume and a detach read those blobs), never guess what a fold reads in a second place, and when the replay refuses a stack that tree keeps everything. `API.fork` refuses a turn before the latest finished one on such a log (`engine/api/forks.py`); a host-owned `EventLog()` and a directory keep everything. The lines themselves are kept: they hold names, counts and references, not values.
- What needs a directory refuses a log in memory by name: `prune` (`EventLogError`), a `Runner` (`FSMError`), and `fork` or `resume` of an id the log no longer holds (`FSMError` naming `event_log=<directory>`). `drop` refuses a directory log, and a directory log refuses `history=False` (`ValueError`).
- With no scope bound (a manager no `API` drives) `emit` returns `None` and writes nothing.

Order and durability:
- The order of events is `seq` (one-based, contiguous per tree, assigned by the writer). `ts` is informational: never sort, cut or age by it.
- Checkpoints are `llm/request`, `turn/end`, `run/start`, `notice/send`, and `tool/call` unless `side_effecting` is exactly `False`. A checkpoint is fsynced before `append` returns, so before the act it announces.
- Fail closed before the act: a request or a `tool/call` that cannot be logged raises (`log_request` turns every failure into `LogWriteError`) and the model call or tool body must not run. A blob is written before the event that names it.
- After the act, a failed `llm/response`, `provider/error` or `tool/result` write of the scope is a WARNING through `warn_on_failure`; it must never hide the outcome it records. A direct `EventLog.append` or `tool_end` still raises.
- One event is one unbuffered `os.write` of the whole line; a batch is one write and is not crash atomic. No buffered or text-mode open, no `str.splitlines`, no second write per event.
- The newline is the only commit marker. Only the writer that holds the lock cuts a torn tail; a reader never writes. A bad or misnumbered line in the middle is `LogCorruptError`, never skipped.
- A failed or interrupted write or fsync poisons the writer of that id: every later append raises `LogWriteError` until `release(conversation_id)` or `close()`.
- Never encode with `default=str`: a leaf JSON cannot hold becomes a typed marker through `to_jsonable`. Depth checks are iterative on write and on read.

Files and locks:
- A log path that is not a regular file (a link, a directory) is refused by an `lstat` check before anything is opened, and the log and the lock are opened with `O_NOFOLLOW` where the platform has it. Windows has no `O_NOFOLLOW`: the `lstat` check is the whole defense there.
- The writer lock is refused (`LogLockedError`), never waited for. A `.lock` file is never unlinked.
- `open_existing` takes the lock before the caller reads the log. Never fold first and lock after, and never create a file, a lock or a directory for an unknown id.
- In `JsonlWriter` the line is written under `_guard` and the fsync runs after it under `_sync_guard`. The order is `_sync_guard` then `_guard`; never nest them the other way or return before the fsync.
- `EventLog._guard` is a leaf lock over the writer table. It is never held across an append or a call into another component.

Writer table and eviction:
- At most `max_open_writers` idle writers stay open. The victim is the least recently used writer that is not pinned (no append in flight) and not poisoned, and it is closed inside `_guard`. Never evict a poisoned writer: the re-open would heal it.
- After an eviction `_live` is the owner rule in this process: `open_existing` refuses a live id, `prune` skips it, `release` and `close` forget it. An evicted idle conversation holds no file lock, so another process can write or prune it; `max_open_writers=None` keeps every lock.
- A re-open of an evicted writer never recreates a log (a vanished file is `LogCorruptError`) and reads only a bounded tail, checking the inode, the device and the last `seq`. Never use the tail path for a first open or for `resume`: they scan the whole log.

Lanes (async mode):
- A boundary write is one whole job on the lane thread of the ROOT conversation id, FIFO per tree; with `aio.SYNC` set it runs inline. Never queue appends as data, split a blob and its line across threads, use the default executor or a process-global pool, or make `Lanes` global. A new async write path goes through `EventLog.lane_call` or `lane_after`.
- A cancelled await returns at once and its job still runs. The `provider/error` of the cancelled request is queued on the same lane behind it: never shield or await in that arm, and never narrow it to `Exception`.
- A body that reads live objects (the request, the state) is built on the loop before the job exists.
- A deferred write (`lane_after(..., ordered=True)`: the joined reply of a stream, `stack/push`) makes every later `append` of the tree wait for it, bounded by `LANE_WAIT_SECONDS`; past the bound the append is refused, never made out of order. A lane thread never waits for a lane: `settle` returns `False` at once there.

Privacy and redaction:
- Levels: `values` (the default) stores prompts, replies, user messages and states as blobs; `shape` stores no blob and no `*_ref`, marks every event `lvl`, and can never be folded, forked or resumed (`LogPrivacyError`).
- The level is applied in `EventLog._envelope`, which every append passes. Never filter in a producer or infer the level from a missing ref. A field that is not in `privacy.SHAPE_FIELDS` is dropped at `shape`; never list a `*_ref`, a value or free text there.
- Built-in redaction covers context ENTRIES only: `filter_context` replaces secret-looking values (`core.redaction.redact_context`, judged by `is_forbidden_context_entry`) and drops internal-prefixed keys at every depth, keeping only the top-level names in `keep_internal`. Never keep an internal key by prefix or deny-list. `append` itself does not run this filter: pass structured context through `filter_context` first.
- Tool arguments and the request blob of an engine-logged call go through `redact_context`; a tool result value and provider error text are never written.
- Free text (a prompt, a reply, a user message) reaches disk as the model saw it at `values`. Only the host's `redact=` hook handles it, so keep the log directory private.
- The hook runs inside the log (`put_json` and the inline arguments of a tool call), after the built-in filters, on a deep copy, and in async mode on a lane thread. It must be pure and deterministic. Any failure is `EventPayloadError` and the checkpoint it guards fails. `put_blob` (raw bytes) is refused while a hook is set.

Scope:
- The scope is a `ContextVar`, never process-global. A worker thread sees it only when started with a copied Context. Never hold the binding across a `yield` (`scoped_iter`, `LlmCall.stream`).
- An interface with a request observer is logged by the scope's observer; any other interface is logged by `llm_call`, which switches the inner observer off so a wrapped `LiteLLMInterface` is not logged twice.
- `purpose` and `role` on an event are labels resolved on the caller's side. Nothing decides on them.

Recovery, trust and retention:
- A `tool/call` with no `tool/result` of the same `call_id` is `unknown`; nothing executes or retries it. A `run/start` with no later `run/end` is an open run. A `notice/send` that no `notice/deliver` names by `send_seq` is undelivered, so delivery is at least once.
- A log is a file and may be forged. The fold drops internal-prefixed keys of `context_data`, of a frame's `return_context` and of its `shared_context_keys` (two stored fields no restore applies any more), at the one reader, never in the callers. `definition_ref` is only checked to be a JSON object here: the restore loads it and compares the `fsm_id`.
- `fold_stack` is the one fold: depth-indexed in `seq` order, and a `stack/push` is the only commit of a frame. Never count pushes and pops or guess a lost push. A rule for a state-carrying event belongs in `session.apply_state`.
- An observer reads the log, never a hook: `API.end_conversation` appends a `context/record` with `source: "end"` and the `state` the top frame ended in (no reference, so no fold reads it; not written to the `API`'s own log in memory, which forgets the conversation), and a `turn/end` of a turn an exception ended carries `error_type`, the type name and never the text.
- A new event type goes into `EventType`, into `PRODUCED_TYPES` once a product path writes it, into `SHAPE_FIELDS`, into `CHECKPOINT_TYPES` if it announces an act, and into `stack.NON_MOVING_TYPES` if it can arrive below the top frame without implying a pop.
- `prune` deletes nothing unless `max_age_seconds` or `max_logs` is given. It ages a log by file mtime, skips a log whose lock is held or whose id is live, and sweeps no blob when any file cannot be read. It is for a root with no active writer on the same blobs. No background thread, no reference count.
- Usage from events and the meter of an interface are two records of the same calls: read one, never sum them. The usage fold never reads a blob.
- Not proven by tests: power-loss durability (the entries of `logs/` and `blobs/` in the root are not fsynced) and the Windows lock, truncate and unlink behavior.

## Failure modes

Every error subclasses `EventLogError(FSMError)`.

| Error | Raised when |
| --- | --- |
| `LogWriteError` | A disk failure, a poisoned or closed writer or log, a request that cannot be recorded, a deferred write of the tree still running past the wait bound |
| `LogReleasedError` (a `LogWriteError`) | `append(held=True)` for an id this log no longer holds |
| `LogLockedError` | Another writer holds the id, or `open_existing` on an id live in this `EventLog` |
| `LogCorruptError` | A bad, misnumbered or over-cap line, a payload nested too deep, a missing or altered blob, a log that is no regular file, a log that vanished or changed while its writer was evicted, a frame the stack fold cannot give back |
| `LogPrivacyError` | A fold meets an event marked `lvl` (`turn_cut` reads no state and does not refuse) |
| `EventPayloadError` | A bad conversation id or envelope field, an unencodable or oversized payload, a failing redaction hook, a blob at level `shape` |
| `EventLogError` itself | `prune` on a log in memory, `drop` on a directory log |

Plain errors: `ValueError` for an unknown event type, a bad `max_open_writers`, a bad prune limit or a bad `at_turn`; `TypeError` for a `redact` that is not callable; `FileNotFoundError` from `open_existing` and `read_events` for a missing file. The fold returns `None` when no event of frame 0 carries a state.

## Testing

```bash
.venv/bin/python -m pytest tests/test_fsm_llm/ -k "event_log or usage_projection or notices"
.venv/bin/python -m pytest tests/test_fsm_llm_regression/test_import_contract.py
```

- The suites are `tests/test_fsm_llm/test_event_log_*.py`, `test_usage_projection.py` and `test_notices.py`; `event_log_support.py`, `event_log_child.py` and `event_log_parity_cells.py` are their helpers.
- `tests/test_fsm_llm/fixtures/event_log_parity_golden.json` pins what a run with the default log in memory does, byte for byte (`test_event_log_parity.py`: the default equals the golden, a directory log equals the default, and the sync and async logs hold the same event types and prompt bytes). `test_event_log_memory.py` holds the rules of the log in memory, the log with no history included. A mismatch is a producer that moved a byte, never a fixture to refresh.
- `test_event_log_census.py` counts `fsync`, blob replace, `mkdir`, temp-file and `os.open` calls on the loop thread of a logged async turn, never by clock. `test_event_log_producers.py` holds `PRODUCED_TYPES` to what product paths write.
- `test_event_log_crash.py`, `test_event_log_stack_crash.py` and `test_notices.py` sweep a kill at every event offset; `test_event_log_restore_trust.py` covers a forged log.
- Tests patch the module globals `_write`, `_fsync` and `_truncate` of `stores/jsonl.py`, `_unlink` and `_stat` of `retention.py`, and `_replace` and `_utime` of `blobs.py`; keep the calls going through them.
