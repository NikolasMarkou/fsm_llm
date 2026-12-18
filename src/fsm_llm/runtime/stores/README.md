# runtime/stores

This package (`fsm_llm.runtime.stores`, in `src/fsm_llm/runtime/stores/`) writes FSM-LLM's event log to disk and reads conversation state back out of it. An event log is a file with one JSON object per line, each describing something that happened in a conversation.

## What it is for

A process running a conversation can crash at any moment. The event log records what happened, so a conversation can be restored, resumed or forked (copied from an earlier turn) later. This package does three jobs for that. It appends events to the file so that a crash loses at most an unfinished line. It replays ("folds") the events into the state of the root conversation. It also replays them into the whole stack, when one state machine has pushed child state machines (called frames) on top of itself.

## How it works

```text
          event (dict with ts, type, conversation_id, frame)
                                │
                                ▼
                  ┌───────────────────────────┐
                  │ jsonl.JsonlWriter         │
                  │ lock, add v and seq,      │
                  │ one os.write per append   │
                  └───────────────────────────┘
                                │
                                ▼
                    logs/<conversation id>.jsonl
                                │
                                ▼
                  ┌───────────────────────────┐
                  │ jsonl.read_events         │
                  │ committed lines, in order │
                  └───────────────────────────┘
                                │
                 ┌──────────────┴──────────────┐
                 ▼                             ▼
     ┌───────────────────────┐     ┌───────────────────────┐
     │ session.fold_session  │     │ stack.fold_stack      │
     │ root frame only       │     │ root and all frames   │
     └───────────────────────┘     └───────────────────────┘
                 │                             │
                 ▼                             ▼
         SessionProjection              StackProjection
```

Events are small. Large values such as the full context are stored elsewhere as blobs (files addressed by a `sha256:` hash), and an event only holds the reference. The fold functions take a `load_blob` callable and read only the blobs that the final state needs.

## Files

- `__init__.py` - re-exports the public names of the package.
- `jsonl.py` - the locked, append-only writer and the reader for one log file, plus the file name rule for conversation ids, the lock helper `exclusive_lock` (used by log retention) and `fsync_directory` (used by the blob store).
- `session.py` - the `SessionProjection` model, the fold of the root conversation, and the migration of old session JSON files.
- `stack.py` - the fold of a log into all frames of the stack, and `turn_cut`, which finds where to cut a log to fork at turn N.

## How to use it

Most code does not call this package directly. The engine uses it through `fsm_llm.runtime.EventLog`, `API.fork` and `API.resume`. The writer and reader also work on their own:

```python
import tempfile
from pathlib import Path

from fsm_llm.runtime.stores import JsonlWriter, read_events, turn_cut

path = Path(tempfile.mkdtemp()) / "logs" / "demo.jsonl"
base = {"ts": 0.0, "conversation_id": "demo", "frame": 0}

with JsonlWriter(path) as writer:
    writer.append({**base, "type": "turn/start"})
    writer.append({**base, "type": "turn/end"}, checkpoint=True)

events = list(read_events(path))
print([(e["seq"], e["type"]) for e in events])  # [(1, 'turn/start'), (2, 'turn/end')]
print(turn_cut(events, 1))                      # 2
```

## Things to know

- Each appended event gets a `v` (format version) and a `seq` (its 1-based line number, which is the order of events) from the writer. The caller must not set either.
- A line counts as written only once its newline is on disk. A reader ignores a half-written last line. The next writer to take the lock cuts it off.
- A broken or misnumbered line in the middle of a log raises `LogCorruptError`. It is never skipped.
- Only one writer can hold a log at a time. A second one gets `LogLockedError` at once; it does not wait.
- Only appends with `checkpoint=True` are followed by an `fsync` (a forced flush to disk).
- After a failed write or fsync a writer refuses all further appends. Open a new writer to continue.
- Conversation ids used as file names are limited to `a-z`, `0-9`, `_` and `-`, 1 to 64 characters, and may not be Windows device names such as `con`.
- One event line is at most 65,536 bytes including the newline.
- A log is treated as untrusted on read: context keys with an internal prefix (such as `_approval_granted`) are dropped from restored context.
- The code itself marks some Windows behavior (the file lock, `O_BINARY`, truncation) as unverified, and power-loss durability as argued but not tested.
