# runtime

This package (`fsm_llm.runtime`, in `src/fsm_llm/runtime/`) is the durable event log of FSM-LLM, a Python framework that runs conversations as finite state machines driven by an LLM. An event log is an append-only file with one JSON object per line, each saying what happened: a turn started, a model was called, a tool ran, a state changed.

## What it is for

A process running a conversation can crash halfway through a turn. With the log on, you can see what was sent to the model, resume the conversation where it stopped, or fork it from an earlier turn. Before a model call or a tool call with side effects runs, the log writes and flushes a line announcing it, so a crash never hides that the call may have happened. The log is off by default; a host turns it on by passing an `EventLog` to `fsm_llm.API(event_log=...)`. This package writes and reads the log, and a few of its helpers (safe JSON conversion, filtering of secret-looking keys) are also used by code that runs with no log. Deciding when a turn starts, and applying a restored state to a live conversation, is the engine's job (`src/fsm_llm/engine/`).

## How it works

```text
      engine turn            model call              tool call
           │                     │                       │
           └─────────────────────┼───────────────────────┘
                                 ▼
                   ┌───────────────────────────┐
                   │ scope / calls             │
                   │ which log, which root id, │
                   │ which stack frame         │
                   └───────────────────────────┘
                                 │
                                 ▼
                   ┌───────────────────────────┐      async turns run
                   │ log.EventLog              │      the slow writes on
                   │ envelope, privacy,        │◄──── lanes (background
                   │ redaction, checkpoints    │      threads, lanes.py)
                   └───────────────────────────┘
                                 │
                  ┌──────────────┴──────────────┐
                  ▼                             ▼
        ┌───────────────────┐         ┌───────────────────┐
        │ stores.jsonl      │         │ blobs.BlobStore   │
        │ small event lines │         │ large values,     │
        │ logs/<id>.jsonl   │         │ blobs/, by sha256 │
        └───────────────────┘         └───────────────────┘
                  │                             │
                  └──────────────┬──────────────┘
                                 ▼
                   ┌───────────────────────────┐
                   │ stores.session and stack  │
                   │ replay events back into   │
                   │ state: resume, fork       │
                   └───────────────────────────┘
```

1. The engine binds a "turn scope": the log, the id of the root conversation, and the frame (0 for the root, higher for a state machine pushed on top of it).
2. Code that calls a model or a tool reports through that scope. With no scope bound, nothing is logged.
3. `EventLog` adds the timestamp and ids, applies the privacy level and any redaction hook, and appends one line. Large values go to the blob store and the line keeps a `sha256:` reference.
4. Events that announce something risky are "checkpoints": the file is fsynced (forced to disk) before the call goes ahead. If that write fails, the call is not made.
5. To resume or fork, the `stores` subpackage reads the lines back and folds (replays) them into the state of the conversation and its stack of frames.

## Files

- `__init__.py` - the public names of the package.
- `log.py` - `EventLog`, the object a host creates: append, read, query, blobs, release, prune, close.
- `scope.py` - the turn scope, and the observers that log provider requests, tool calls and approvals.
- `calls.py` - `llm_call` and `allm_call`, which wrap one engine model call so its request and outcome are logged.
- `events.py` - the list of event types, the error classes, and the safe JSON encoder and decoder.
- `constants.py` - size caps, directory names, the id rule and other limits.
- `blobs.py` - `BlobStore`, files named by the SHA-256 of their content and re-checked on every read.
- `checkpoint.py` - which events must be fsynced, and how to tell which tool calls, runs and notices were left unfinished.
- `filtering.py` - removes secret-looking and internal context keys from data before it is logged.
- `privacy.py` - the two privacy levels (`values` and `shape`) and the redaction hook.
- `lanes.py` - background threads that keep fsyncs off the asyncio event loop.
- `tool_events.py` - the `tool/call`, `tool/result` and `approval/request` writers, mixed into `EventLog`.
- `retention.py` - `EventLog.prune`: deletes old logs and the blobs nothing references, only when asked.
- `usage.py` - counts model calls and tokens from logged events, in total, per purpose or per role.
- `stores/` - the file-level layer: `jsonl.py` (locked writer and reader for one log file, plus the file lock and directory fsync helpers the blob store and `prune` reuse), `session.py` (replay into the root conversation's state) and `stack.py` (replay into all frames, and finding the cut point for a fork).

## How to use it

Writing and reading a log directly, with no model involved:

```python
import tempfile

from fsm_llm.runtime import EventLog

root = tempfile.mkdtemp()
with EventLog(root) as log:
    ref = log.put_json({"topic": "weather"})
    log.append("demo", "turn/start", state="start")
    log.append("demo", "tool/call", name="send_mail", call_id="c1", side_effecting=True)

    for event in log.read("demo"):
        print(event["seq"], event["type"])   # 1 turn/start / 2 tool/call
    print(log.get_json(ref))                 # {'topic': 'weather'}
    print(log.unknown_tool_calls("demo"))    # send_mail, status 'unknown': no result was logged
```

In an application, pass the log to the API and the engine does the writing:

```python
from fsm_llm import API
from fsm_llm.runtime import EventLog

api = API.from_file("bot.json", model="...", event_log=EventLog("runs"))
```

## Things to know

- At the default privacy level `values`, the log holds prompts, replies and user messages as text. Keep the directory as private as the data. Only secret-looking context entries are redacted automatically; free text needs your own `redact=` hook.
- At level `shape` the log holds only names, ids, counts and codes. Such a log cannot be resumed, forked or restored.
- One writer per conversation log. A second one gets `LogLockedError` immediately.
- By default at most 64 idle writers stay open. A closed idle writer holds no file lock, so another process could write that conversation. Pass `max_open_writers=None` to keep every lock.
- After a failed write, appends for that conversation raise `LogWriteError` until `release(conversation_id)` is called.
- A tool call with no logged result is reported as `unknown` and is never retried.
- Nothing is deleted automatically. `prune()` with no limits deletes nothing.
- An event line is at most 65,536 bytes and a blob at most 16 MiB.
- Power-loss durability is argued in the code but not tested, and the code marks some Windows behavior as unverified.
