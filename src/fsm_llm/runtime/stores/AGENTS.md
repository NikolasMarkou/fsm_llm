# runtime/stores

Path: `src/fsm_llm/runtime/stores`
Purpose: Storage side of the opt-in event log: the locked JSONL writer and reader for one conversation tree, and the folds that turn a log back into a session or a whole stack of frames.

## Scope

- Here: line-level file I/O and locking of `<id>.jsonl`, the conversation-id file name rule, `SessionProjection` and its v1 to v2 migration, `fold_session` (root only), `fold_stack` (all frames), `turn_cut`.
- Not here: `EventLog` and writer-table/lane management (`fsm_llm/runtime/log.py`, `lanes.py`), the event format and encoder (`runtime/events.py`), blobs (`runtime/blobs.py`), retention (`runtime/retention.py`), privacy (`runtime/privacy.py`), applying a projection to a live conversation (`fsm_llm/engine/`).
- Layer `runtime`: may import `core`, `llm` and kernel modules; never `engine` or anything above. Projections are plain dicts and this package's own pydantic models, never engine types.

## Architecture

```mermaid
flowchart TD
    W[JsonlWriter.append / append_many] -->|flock, seq, one os.write| F[(logs/id.jsonl)]
    F --> R[read_events / _scan]
    R --> S[session.fold_session<br/>frame 0 only]
    R --> K[stack.fold_stack<br/>depth-indexed frames]
    R --> C[stack.turn_cut<br/>seq of a fork cut]
    S --> AP[session.apply_state]
    K --> AP
    S --> B[session.build_projection]
    K --> B
    B -->|load_blob sha256 ref| P[SessionProjection]
    K --> SP[StackProjection: root + FrameProjection list]
```

Writer open sequence (`JsonlWriter._open`):

```mermaid
stateDiagram-v2
    [*] --> lstat: mkdir 0o700 if create
    lstat --> locked: regular file or missing, take id.lock
    locked --> opened: open log O_APPEND, O_NOFOLLOW
    opened --> scanned: full _scan, or _tail when expect= is set
    scanned --> ready: cut torn tail
    ready --> poisoned: write or fsync failure
    ready --> [*]: close
    poisoned --> [*]: close
```

## Key files

| File | Role | Notes |
| --- | --- | --- |
| `__init__.py` | Import surface | Static `__all__`; private and non-listed names are imported from their module |
| `jsonl.py` | `JsonlWriter`, `read_events`, id rule, locks, `fsync_directory` | `_write`, `_fsync`, `_truncate` are module globals that tests patch; `fcntl`/`msvcrt` imported inside functions. Anchors: D-005 (plan 77e5fef9), D-011 (plan 21e6f00d), D-014 (plan 3f4530d3) |
| `session.py` | `SessionProjection`, migration, root fold, shared state rule | `apply_state` and `build_projection` are the one state rule and the one builder for both folds. Anchors: D-009 (plan 21e6f00d), D-007 (plan d2ba974a) |
| `stack.py` | `fold_stack`, `turn_cut`, frame models, `NON_MOVING_TYPES` | Recovery rule of the fold is written at `fold_stack`. Anchors: D-004 and D-009 (plan 5a6a1f80) |

External users: `runtime/log.py`, `runtime/blobs.py` (`fsync_directory`), `runtime/retention.py` (`exclusive_lock`), `engine/session.py`, `engine/api/forks.py`, `engine/api/sessions.py` (`public_context`), `engine/fsm/starts.py`, `engine/executables/runner_sites.py`, `monitor/eventlog.py`.

## Public interface

Re-exported from `fsm_llm.runtime.stores`:

- `JsonlWriter(path, *, create: bool = True, expect: tuple[int, int, int] | None = None)`
  - `append(event: Mapping, *, checkpoint=False) -> int` returns the assigned `seq`.
  - `append_many(events: Sequence[Mapping], *, checkpoint=False) -> list[int]` writes all lines in one write, one fsync if `checkpoint`.
  - `close()`, context manager, properties `last_seq`, `resume_point` (`(seq, st_dev, st_ino)`), `poisoned`.
  - `create=False` on a missing log raises `FileNotFoundError` before creating anything. `expect=resume_point` is the bounded re-open of an evicted writer.
- `read_events(path) -> Iterator[dict]`: committed events in file order; never writes.
- `check_conversation_id(conversation_id: str) -> str`: returns the id or raises `EventPayloadError`.
- `fold_session(events, load_blob) -> SessionProjection | None`
- `migrate_session(payload: Mapping) -> SessionProjection`
- `projection_from_legacy_file(path) -> SessionProjection`
- `fold_stack(events, load_blob) -> StackProjection | None`
- `turn_cut(events, at_turn: int) -> int`
- Models: `SessionProjection`, `StackProjection`, `FrameProjection`; exception `SessionVersionError(EventLogError, ValueError)`.

Imported by module name (not in `__all__`): `jsonl.is_conversation_id`, `jsonl.exclusive_lock(log_dir, conversation_id, *, create=True)` (context manager yielding `bool` held), `jsonl.fsync_directory`, `jsonl.LOG_SUFFIX` (`.jsonl`), `jsonl.LOCK_SUFFIX` (`.lock`), `session.public_context`, `session.ReplayFrame`, `session.apply_state`, `session.build_projection`, `session.carries_state`, `session.event_ref`, `session.SESSION_PROJECTION_VERSION` (2), `stack.NON_MOVING_TYPES`.

## Data shapes

- Log line: compact ASCII JSON, sorted keys, one `\n`, at most `MAX_EVENT_BYTES` (65,536) bytes including the newline. The caller supplies envelope keys such as `ts`, `type`, `conversation_id`, `frame`; the writer assigns `v` (`LOG_FORMAT_VERSION`) and `seq` and refuses an event that already has either.
- `seq` equals the 1-based line number and is the order. `ts` is not.
- `SessionProjection` (`extra="forbid"`): `v=2`, `conversation_id`, `fsm_id`, `current_state`, `context_data`, `conversation_history`, `conversation_summary`, `working_memory` (`{"buffers", "hidden_buffers"}` or None), `provenance`, `completion_context`, `unknown_tool_calls`, `last_seq`.
- State blob fields read by `build_projection`: `fsm_id`, `current_state`, `context_data`, `internal` (becomes `completion_context`), `conversation_history`, `conversation_summary`, `working_memory`, `hidden_buffers`, `provenance`.
- Delta blob: `{"context": {...}, "internal": {...}}`.
- `FrameProjection` (frozen): `depth` (>= 2), `child_conversation_id`, `fsm_id`, `definition_ref`, `state`, `return_context`, `shared_context_keys`, `preserve_history`, `max_steps`, `max_seconds`.
- `StackProjection` (frozen): `root`, `frames` (bottom to top), property `depth`.
- Legacy session file (no `v`): old `SessionState` JSON; `metadata["pipeline_extracted"]` becomes `provenance`, other metadata is dropped. Read cap `MAX_SESSION_FILE_BYTES` (32 MiB). Payload nesting cap `MAX_PAYLOAD_DEPTH` (32).

## Invariants and constraints

Writer:
- One event is one `_write` of the whole line (a batch is one `_write`), looped only over short writes. No buffered open, no text mode, no `splitlines`.
- The newline is the only commit marker. Only the lock-holding writer truncates a torn tail; readers never write.
- The lock is refused, never waited for. `.lock` files are never unlinked here.
- Log and lock are opened with `O_NOFOLLOW` where available; a log path that is not a regular file is refused. Files are `0o600`, the created directory `0o700`.
- A checkpoint returns only after its fsync. The fsync runs under `_sync_guard`, outside `_guard`. Lock order is `_sync_guard` then `_guard`; never take `_sync_guard` while holding `_guard`.
- Any interrupted write or failed fsync poisons the writer; all later appends raise.
- `expect=` reopen reads only the last `2 * MAX_EVENT_BYTES + 1` bytes and checks inode/device and last `seq`. A first open and `create=False` without `expect` scan the whole log. Do not use the tail path for a first open or `resume`.

Folds:
- A `turn/end` with outcome `rolled_back` returns the frame to the state of its own `turn/start`. A crash with no `turn/end` leaves the open turn's `turn/start` state.
- A `context/record` with `state_ref` replaces the state; with only `delta_ref` it appends a delta on top. A `None` value in a delta is set, not deleted.
- `fold_session` reads frame 0 only. It takes the `state_ref` of a `stack/pop` at frame 0 only while a push is open, and never the `state_ref` of a `stack/push`.
- `fold_stack` is depth-indexed: a push of depth d makes frame d-1 (depth must be 2 to `DEFAULT_MAX_STACK_DEPTH`, which is 10), a pop of depth d truncates to d frames, an event at a lower frame infers a lost pop, a repeated push or pop is a no-op. Never count pushes and pops.
- Event types in `NON_MOVING_TYPES` (tool result, approval, extraction family, handler, executable resolve, run start/end, notice send/deliver) never move the stack. A new event type that can arrive at a frame below the top without implying a pop must be added there.
- `unresolved_tool_calls` over tool events of any frame become `root.unknown_tool_calls`; nothing is re-executed.
- Blobs of popped frames are never read.

Trust (a log is a file and may be forged):
- Internal-prefixed keys are dropped from `context_data` in every projection and both migration versions via `public_context` / `has_internal_prefix`, and from a frame's `return_context` and `shared_context_keys` names. Internal values reach only `completion_context`, which the restore must check against a definition.
- `definition_ref` is only verified to be a JSON object here; parsing it and comparing `fsm_id` is the caller's job.

`turn_cut`:
- A turn is one `turn/start` .. `turn/end` pair at any frame; rolled-back turns count; the greeting is not a turn. `at_turn=0` returns the last seq before the first `turn/start`; `at_turn=N` returns the seq of the Nth `turn/end`.

## Dependencies

- `fsm_llm.fileio`: `open_bytes`, `read_bytes` (bounded, `regular_only` reads).
- `fsm_llm.constants`: `has_internal_prefix`, `DEFAULT_MAX_STACK_DEPTH`.
- `fsm_llm.runtime.events`: `encode_event`, `decode_event`, `check_depth`, `EventType`, `TurnOutcome`, the `Log*Error` classes, `EventPayloadError`, `EventLogError`.
- `fsm_llm.runtime.constants`: size, depth and id limits.
- `fsm_llm.runtime.checkpoint.unresolved_tool_calls`, `fsm_llm.runtime.privacy.refuse_shape`.
- External: pydantic (projection models); otherwise standard library (`os`, `fcntl`, `msvcrt`, `threading`).

## Failure modes

| Condition | Result |
| --- | --- |
| Bad id, bad file name, event with `v`/`seq`, unencodable or oversized event | `EventPayloadError`, nothing written |
| Lock held by another writer | `LogLockedError` |
| Other `OSError` while opening a writer | `LogWriteError` (except `FileNotFoundError` with `create=False`) |
| Write or fsync failure; append on a closed or poisoned writer | `LogWriteError` (a non-`OSError` interrupt re-raises as itself) |
| Bad or misnumbered committed line, over-cap newline-free tail, not a regular file, file replaced or changed while idle | `LogCorruptError` |
| Missing file in `read_events` / `projection_from_legacy_file` | `FileNotFoundError` |
| State or delta blob of the wrong shape, frame with no covering push, frame with no recorded state, definition or return context, impossible push/pop depth, bad `max_steps`/`max_seconds` | `LogCorruptError` |
| Event carrying the `lvl` marker (privacy level `shape`) in either fold | `LogPrivacyError`; `turn_cut` does not refuse |
| Session payload with `v` > 2 | `SessionVersionError` |
| Invalid session JSON, bad version type, too deep, over the file cap | `LogCorruptError` |
| No state-carrying event for frame 0 | fold returns `None` |
| `at_turn` not a non-negative int, past the last turn, or unfinished | `ValueError` |

## Working here

- Read the `# DECISION` comment above any code you change; each states what not to do.
- Validation errors name failing fields and do not echo payload values (`_validated`, `_frame_projection`); keep that.
- A rule that changes how a state-carrying event is applied belongs in `session.apply_state`, shared by both folds. Push and pop handling is separate in each fold; check both.
- `fold_session` stays root-only; `fold_stack` is the reader of frames above the root.
- Not tested or unverified, per the module docstring: Windows lock and truncate behavior, power-loss durability, fsync of the `logs/` and `blobs/` directory entries.
- Tests, run from the repository root with the project virtualenv:

```bash
.venv/bin/python -m pytest tests/test_fsm_llm/test_event_log_jsonl.py
.venv/bin/python -m pytest tests/test_fsm_llm/test_event_log_sessions.py tests/test_fsm_llm/test_event_log_stack.py
.venv/bin/python -m pytest tests/test_fsm_llm/test_event_log_crash.py tests/test_fsm_llm/test_event_log_stack_crash.py
.venv/bin/python -m pytest tests/test_fsm_llm/test_event_log_forks.py tests/test_fsm_llm/test_event_log_resume.py tests/test_fsm_llm/test_event_log_restore_trust.py tests/test_fsm_llm/test_event_log_bounded.py
make lint-imports
```
