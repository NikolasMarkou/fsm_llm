# fsm_llm.meta.design

The design session of the FSM-LLM meta-builder, at `src/fsm_llm/meta/design`. It lets you keep changing a draft FSM (finite state machine), workflow or agent by talking to a model, check and try the draft, and save it.

## What it is for

The meta-builder turns a description into a JSON artifact. Without this package the conversation ends at the first build, and any change means starting again or editing JSON by hand. A `DesignSession` wraps one `MetaBuilderAgent` and keeps the draft alive as a list of versions with undo and redo. After the first build, every plain message is one change request. Everything else (show, diff, check, try, save) is a method, or a `/command` in the terminal chat. It is used by `fsm-llm-meta --chat`, `--edit NAME` and `--resume NAME`, and by the Builder page of `fsm-llm-monitor`.

Three words used below:

- Draft or artifact: the JSON document being designed. Its kind is `fsm`, `workflow` or `agent`.
- Compact spec: the short description of the draft that the model writes and code compiles into the document.
- Op: one operation from a closed list (for example `add_state`) that the model answers with to change the spec.

## How it works

```text
            you: a plain line or a /command
                        │
                        ▼
              ┌───────────────────┐
              │  DesignSession    │   commands such as /show, /diff,
              │  decides the path │   /check, /undo: code only,
              └───────────────────┘   no model call
                        │
         ┌──────────────┴──────────────┐
         │ before the first build      │ after it
         ▼                             ▼
 ┌────────────────┐          ┌──────────────────┐
 │ MetaBuilder-   │          │ EditLane         │
 │ Agent collects │          │ model writes a   │
 │ and builds     │          │ list of ops      │
 └────────────────┘          └──────────────────┘
         │                             │
         │                             ▼
         │                   ┌──────────────────┐
         │                   │ code applies the │
         │                   │ ops, compiles    │◄── repair round,
         │                   │ and checks       │    at most 2 by default
         │                   └──────────────────┘
         │                             │
         └──────────────┬──────────────┘
                        ▼
              ┌───────────────────┐
              │ accepted: new     │   refused, invalid or outage:
              │ version           │   the draft stays as it was
              └───────────────────┘
                        │
                        ▼
              /save writes the artifact
              /save-session keeps the versions
```

For an FSM the ops add, change or remove states and transitions (and, only when the operator supplies role facts, roles). For a workflow or an agent they set whole fields of the spec (name, steps, task text, options). Either way the model never gets a file path or a tool, and the real checker decides whether the result is accepted. If the model's list has one bad op, the whole list is thrown away and the repair round asks again.

## Files

- `__init__.py` - the public names of the package.
- `session.py` - `DesignSession`: start, send, show, check, diff, undo, redo, goto, versions, snapshot.
- `session_edit.py` - one free-text change through the op lane, and the request lines each version carries.
- `session_fix.py` - suggestions, `fix` and `fix_run`.
- `session_run.py` - `try_run`, which runs the draft.
- `session_library.py` - load a saved artifact, list the library, adopt a hand-edited document.
- `session_save.py` - `save` and its overwrite and error rules.
- `session_durable.py` - `save_session` and `resume`.
- `session_surface.py` - type declarations shared by the session mixins, plus `canon` and `count`.
- `binding.py` - which library files this session loaded or saved and may replace.
- `store.py` - the format of a kept session file, read strictly.
- `save_port.py` - the seam that writes an artifact into a library folder.
- `history.py` - the capped, undoable list of versions.
- `diff.py` - what changed between two drafts.
- `checks.py` - the one place a draft is judged.
- `suggest.py` - numbered fix suggestions made by code from the checker's findings.
- `show.py` - draws a draft as plain text.
- `decompile.py`, `decompile_read.py` - read a saved document back into a compact spec, if possible.
- `ops.py` - runs a list of ops and builds the edit prompt.
- `ops_fsm.py` - the six FSM ops and the base class of an op list.
- `ops_roles.py` - four more FSM ops for roles, only when the operator supplies role facts.
- `ops_documents.py` - the ops for a workflow or an agent.
- `editlane.py` - `EditLane`: the model call, the judging and the repair rounds.
- `tryrun.py` - run reports and the in-process try of an FSM.
- `run_port.py` - the try of a workflow or agent in a killable child process.
- `progress.py` - the stage of the model call in flight, for progress display.
- `reply.py` - `DesignReply` and `DesignSnapshot`, what the session answers with.
- `chat.py` - `run_chat`, the slash-command loop for the terminal.

## How to use it

In a terminal, with a model configured:

```bash
fsm-llm-meta --chat --library ./library --model ollama_chat/qwen3.5:4b
```

Then describe what you want, say `build it`, and keep talking. `/help` lists the commands: `/show`, `/diff`, `/check`, `/suggest`, `/fix`, `/undo`, `/redo`, `/goto`, `/versions`, `/try`, `/fixrun`, `/load`, `/list`, `/save`, `/save!`, `/save-session`, `/sessions`, `/resume`, `/quit`.

The parts that need no model can be called from Python:

```python
from fsm_llm.meta.design import check_draft, diff_artifacts, show_draft

old = {
    "name": "greeter",
    "description": "Ask for a name, then say goodbye",
    "initial_state": "ask",
    "states": {
        "ask": {
            "id": "ask",
            "description": "Ask the name",
            "purpose": "Learn the name",
            "extraction_instructions": "Extract the user name as name",
            "response_instructions": "Ask for the name",
            "required_context_keys": ["name"],
            "transitions": [{
                "target_state": "bye",
                "description": "Name given",
                "conditions": [{"description": "name is set",
                                "requires_context_keys": ["name"]}],
            }],
        },
        "bye": {"id": "bye", "description": "End", "purpose": "Say goodbye",
                "response_instructions": "Say goodbye"},
    },
}
new = {**old, "description": "Ask for a name and say goodbye warmly"}

print(show_draft("fsm", old))
print(check_draft("fsm", old).render())          # The fsm is valid: 0 error(s), 0 warning(s).
print(diff_artifacts("fsm", old, new).render())  # 1 change, then one line per changed field
```

## Things to know

- There is no built-in model. Set `--model` or `LLM_MODEL`, or pass an `llm_interface`.
- Nothing is saved until you ask. `/save` writes the artifact; `/save-session` writes `<library>/design/NAME.json`, and from then on every change updates that file. They are separate files.
- A draft with check errors is not saved unless you use `/save!`, and even then the library refuses a document that does not load.
- A file the session did not load or create is not replaced, and neither is one that somebody changed since the session loaded or saved it, unless overwrite is explicitly allowed.
- If a change you typed is refused, your words are sent again with your next changes on that version, until a change is applied or the model says nothing needs changing. `/undo`, `/redo` and `/goto` clear them.
- A saved document that the builder could not have written opens read-only. You can still show, check, diff, try and save it.
- A session keeps at most 20 versions. The model cannot edit a draft whose spec is over 16000 characters (for an FSM or an agent, the document counts too when a saved one is opened).
- `/try` on an FSM calls the model in process (up to 12 messages, 120 seconds, read between turns). A workflow or agent runs in a child process with a 240 second budget. An FSM with a `call` state, or with a role that names a model connection, is refused for a try.
- A `DesignSession` is not re-entrant: make one call at a time.
- A kept session file stores your request lines (cleaned and cut) and is created with mode 0600. Do not type secrets, and resume only files you trust.
- Tests are in `tests/test_fsm_llm_meta/test_design_*.py` and, for the Builder page, `tests/test_fsm_llm_monitor/test_builder_design*.py` and `test_builder_progress.py`.
