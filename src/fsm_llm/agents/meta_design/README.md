# fsm_llm.agents.meta_design

The design session of the meta-builder, at `src/fsm_llm/agents/meta_design`: talk to the builder after its first build and keep changing the draft FSM, workflow or agent until it is right, then save it. It is the code behind `fsm-llm-meta --chat`, `--edit NAME` and `--resume NAME` and behind the Builder page of `fsm-llm-monitor`.

## What it is for

`fsm-llm-meta` used to be a conversation that ended at the first build: to change what it made you started again or edited JSON by hand. A `DesignSession` wraps one `MetaBuilderAgent` and keeps the draft alive. After the first build, every plain line you type is one change request; everything else is a command that starts with `/`, and a command that is not a change never guesses what you meant.

- Versions: every accepted change is a version, with `/undo`, `/redo` and `/goto N`; a change that gives the draft it already was adds none. A change the draft cannot take is refused with every reason, the repair rounds that ran and a next step, and the last three changes you typed that were refused are remembered for your next change on that version, so "yes, do that" still says what "that" is.
- Look: `/show` draws the draft, `/diff` says what changed between two versions, `/check` and `/suggest` give the checker's findings as numbered suggestions, and `/fix N` or `/fix all` sends them back to the builder as one change.
- Try: `/try` runs the draft (an FSM in process against the messages you type, a workflow or agent in a killable child process), `/try auto` plays model-written user scripts on an FSM, and `/fixrun` turns a failed run into one change.
- Ask: `/ask QUESTION` is the model's reading of the draft, labelled as such, never a change. `/suggest more` is the model's own ideas, labelled its opinion, applied only by `/apply N`.
- Open: `--edit NAME` opens a saved artifact as version 1, editable when the builder can write it again and read-only, with the reason, when it cannot.
- Save: `/save` writes the artifact (a draft with check errors is refused, `/save!` saves it anyway when the library accepts it; a name the session did not open or create is not replaced; the monitor page uses the same command, with no overwrite box); `/save-session` keeps the session itself in `<library>/design/NAME.json` so `--resume NAME` brings the versions and the undo position back.

## How it works

```mermaid
flowchart LR
    U[you: a plain line or a /command] --> S[DesignSession]
    S -->|first build| A[MetaBuilderAgent]
    S -->|FSM change| L[op lane: a closed list of operations]
    S -->|workflow or agent change| R[refine on a re-seeded agent]
    L --> J[real loader, validator, flow checks]
    R --> J
    J -->|accepted| V[a new version]
    J -->|refused or invalid| K[the draft stands, one plain reason]
```

The model writes only a compact spec or a list of operations; code compiles it, the real checkers judge it, and the model repairs what they name for a few rounds. The checker, not the model's opinion of its own draft, is the authority. Every text of a document, a model reply or a check is defanged and capped before it reaches a person or a prompt. A saved file is untrusted text.

## Status

Measured on one local model only, `ollama_chat/bonsai-2:27b`: an FSM change takes 3 to 12 seconds on a warm server, `/try auto` of 3 scripts 69 to 88 seconds, `/ask` 1 to 3 seconds; the model's more ideas were 7 of 15 useful when read by hand, 6 neutral, 2 wrong (4 of 15 useful on the stricter reading of the same notes, which does not count a way out of a designed stay-in-state as a gap). The 9b was not measured. The numbers, the probe that chose the edit method and the limits you will meet are in [the command line page](../../../../docs/cli.md#the-design-chat). The routes of the monitor are in [the API reference](../../../../docs/api_reference.md#design-routes-of-the-builder).

## Files

- `session.py` and the `session_*.py` mixins: `DesignSession`.
- `chat.py`: the slash-command loop. `reply.py`, `show.py`: replies and drawing.
- `history.py`, `diff.py`, `checks.py`, `suggest.py`: versions, the diff, the one place a draft is judged, suggestions. No model call.
- `decompile.py`, `decompile_read.py`, `ops.py`, `editlane.py`: a saved document read back as the builder's spec, and the op lane.
- `tryrun.py`, `run_port.py`, `auto.py`: run feedback.
- `ideas.py`, `ask.py`, `progress.py`: the model's ideas, its reading of a draft, the stage of a call in flight.
- `store.py`, `save_port.py`: the design file format and the save seam.

## Tests

`tests/test_fsm_llm_meta/test_design_*.py` and, for the monitor, `tests/test_fsm_llm_monitor/test_builder_design.py` and `test_builder_progress.py`. No test calls a real model; a counting double proves that the commands that say "no model call" make none.
