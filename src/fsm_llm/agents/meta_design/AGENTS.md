# fsm_llm.agents.meta_design

Path: `src/fsm_llm/agents/meta_design`
Purpose: The design session of the meta-builder: keep changing a draft FSM, workflow or agent after its first build, by talking. One `DesignSession` wraps one `MetaBuilderAgent` and adds a capped list of versions with undo and redo, a diff, a checker, suggestions, a try of the draft, saved artifacts opened for editing, and durable sessions. Two callers: the `fsm-llm-meta --chat`, `--edit` and `--resume` loop (`chat.py`) and the monitor Builder routes.

## Scope

- In: everything between a user's change request and a new version of the draft: collect before the first build, one change per message after it, `show`, `diff`, `check`, `suggestions`, `fix`, `try` and `try auto`, `ask`, `suggest more`, `load` and `adopt`, `save`, `save_session` and `resume`, the stage of a call in flight, and the slash-command chat loop.
- Out: building an artifact from nothing (that is `agents/meta_builder` and `agents/meta_builders`, which this package imports and which never import it, D-002 of plan 030aea07), the CLI flags (`agents/meta_cli.py` wires them), the HTTP routes and the page (`monitor/server/routes_builder.py`, `design_wire.py`, `monitor/static/pages/builder_design.js`), and the plain-file stores (`core/fsm_library.py`, `core/executable_library.py`, `core/design_library.py`).
- Only `save_port.py` writes an FSM or an executable (through `save_fsm` and `save_executable`, a test reads the AST) and only `session_durable.py` writes a design file (through `core.design_library`). A session that never calls `save` or `save_session` leaves the library as it found it.

## Architecture

```mermaid
flowchart TD
    chat[chat.run_chat: slash commands] --> session
    routes[monitor routes_builder, design_wire] --> session
    session[DesignSession: mixins over session_surface] --> agent[MetaBuilderAgent via adopt, get_draft, refine]
    session --> lane[EditLane + ops: the FSM op lane]
    session --> checks[checks.check_draft: check_fsm or check_executable]
    session --> ports[RunPort: FsmTryPort, SubprocessRunPort; SavePort]
    session --> store[store + core.design_library: the design file]
    session --> pure[history, diff, suggest, show, decompile, ideas, auto: no model call]
```

One rule decides what a line is (D-004): before the first accepted build a message goes to the agent unchanged (kind `collect`); after it every free-text message is ONE change request. Everything else is a method and a command, so nothing guesses intent and a wrong guess costs nothing. An FSM change is the op lane (`EditLane`: the model answers a closed list of six operations against the decompiled spec, code applies them to a copy, the real assembly and `check_fsm` judge the result, at most two repair rounds; D-017). A workflow or agent change is `MetaBuilderAgent.refine` on an agent re-seeded with `adopt` (the seed was chosen by a probe on the 27b: S3 7 of 8 FSM cells good, S1d 4 of 8, S2 0 of 8; S2 3 of 4 for workflow and agent; no significance). The model is never given a path or a tool.

## Key files

| File | Role | Notes |
| --- | --- | --- |
| `session.py`, `session_edit.py`, `session_surface.py`, `session_fix.py`, `session_run.py`, `session_library.py`, `session_save.py`, `session_ideas.py`, `session_ask.py`, `session_auto.py`, `session_durable.py` | `DesignSession` and its mixins | Not re-entrant (the monitor serialises with its busy slot). The version caches (verdict, editable) are keyed by the version OBJECT because a number is reused after an undo and a new edit |
| `reply.py`, `show.py` | `DesignReply`, `DesignSnapshot` (the `design` object of the monitor), `ReplyKind`, `show_draft` | `DesignSnapshot.as_dict` is a wire contract; a key added is a contract change (`progress` is always `None` in it, the route reads the holder) |
| `history.py`, `diff.py` | `DraftHistory` (capped at `HISTORY_CAP` 20, undoable), `diff_artifacts` | Pure, no model call. A result equal to the draft (canonical JSON) adds no version |
| `checks.py`, `suggest.py` | `check_draft` (the one place a draft is judged), `save_policy`, `suggestions_from`, `change_for` | `suggest.TEMPLATES` has an entry for every check code and a test reads the code set from the checker source |
| `decompile.py`, `decompile_read.py` | A saved document read back as the builder's compact spec | `editable` only when the spec compiled again through the REAL assembly gives the document back after NORM; never widen it by dropping a field from the comparison |
| `ops.py`, `editlane.py` | The op lane | `apply_ops` voids the whole list on any refusal, except an `add_transition` of an edge the spec already has: a reported no-op in `ApplyResult.already` (D-001 of plan fbd481b2; do not widen it to another refusal); a warning the INPUT spec already had opens no repair round; the lane repair turn says nothing of the last list was kept and asks for the whole corrected list (`repair_message(ending=)`); the edit prompt shares `WHEN_RULES` with the build hint (`meta_prompts.py`) and says to `remove_transition` an open edge before adding it again with a `when` (a gated edge beside it holds nothing; the checker's `redundant-gate` warning gives the repair round, D-008 of plan fbd481b2) |
| `tryrun.py`, `run_port.py`, `auto.py` | `RunReport`, `RunPort`, `FsmTryPort` (in process, `simulation.play`), `SubprocessRunPort` (a killable child of `fsm-llm-run --json` against a temporary library), `AutoReport`, the scenario-writer prompts | A port never raises an `Exception`: an error, a refusal or a timeout is a `RunReport`. Run text reaches a model only through `fix_run` |
| `ideas.py`, `ask.py` | The model's more ideas and its reading of a draft | Both are labelled as the model's, and neither changes anything by itself |
| `progress.py` | `Progress`, the stage holder | A closed vocabulary and a detail of two whole numbers, never model text; read by a route and a CLI listener with no lock of the session |
| `store.py` | The design file format | Strict and fail closed, `fsm-llm/design-session` version 1 |
| `save_port.py` | `SavePort`, `LibrarySavePort`, `library_folder` | The overwrite rule lives in `session_save.py` |
| `chat.py` | `run_chat`, `COMMANDS` | Owns no draft state and writes no file; defangs every line it prints |

## Public interface

`__init__` re-exports with a static `__all__`: `DesignSession`, `DesignReply`, `DesignSnapshot`, `ReplyKind`, `DraftHistory`, `DraftVersion`, `VersionEntry`, `HISTORY_CAP`, `diff_artifacts`, `ArtifactDiff`, `Change`, `FieldChange`, `check_draft`, `DraftCheck`, `DraftFinding`, `save_policy`, `suggestions_from`, `Suggestion`, `change_for`, `decompile`, `Decompiled`, `EditLane`, `EditOutcome`, `EditResult`, `apply_ops`, `ApplyResult`, `RunPort`, `RunReport`, `FsmTryPort`, `SubprocessRunPort`, `TurnRecord`, `TRY_SECONDS`, `SavePort`, `LibrarySavePort`, `SaveResult`, `library_folder`, `find_saved`, `SavedDocument`, `MAX_ADOPT_CHARS`, `MAX_LIBRARY_ENTRIES`, `find_design`, `list_saved_sessions`, `SavedDesign`, `run_change`, `run_chat`, `show_draft`. Usage and the method list are in `docs/api_reference.md` ("Design session"), the commands in `docs/cli.md` ("The design chat"), the routes in `docs/api_reference.md` ("Design routes of the Builder").

CLI commands of the chat (`COMMANDS`): `/help`, `/show`, `/diff [A B]`, `/check`, `/suggest [more]`, `/apply N`, `/ask QUESTION`, `/fix N [N...] | all`, `/undo`, `/redo`, `/goto N`, `/versions`, `/try MSG | MSG`, `/try auto [N]`, `/fixrun`, `/load NAME [KIND]`, `/list`, `/save [NAME]`, `/save! [NAME]`, `/save-session [NAME]`, `/sessions`, `/resume NAME`, `/quit`.

## Data shapes

- `design` object keys: `active`, `kind`, `loaded_name`, `session_name`, `editable`, `editable_reason`, `model_label`, `banner`, `versions`, `can_undo`, `can_redo`, `suggestions`, `ideas`, `ideas_note`, `check`, `diff`, `run`, `progress`.
- A reply of a refused command carries `reason` only when it has one (`DesignReply.reason`, on the wire next to `reply_kind`): `invalid` (a draft with check errors, `save` without `allow_invalid`), `exists` (a name the session did not open or create), `changed` (an owned entry somebody else changed since the load or the last save) and `bound` (`fix run` of a try that ended on its own time bound). A library refusal (a bad name, a built-in id, a document that does not load) has none.
- Version sources (`history.SOURCES`): `build`, `refine`, `fix`, `idea`, `undo-parent`, `load`, `adopt`.
- The design file `<library>/design/NAME.json`: `{format: "fsm-llm/design-session", format_version: 1, ...}` with the versions (artifact, spec text or none, request lines, change, source, time), the cursor, the kind, the loaded name, the last saved name and the owned entries with a digest. Never a model, a key, a verdict or a try report. At most `MAX_DESIGN_BYTES` (4 MiB), at most 100 files listed.

## Invariants and constraints

- Read the `# DECISION plan-2026-11-30T235344-030aea07/D-NNN` anchors, and D-001 of plan fbd481b2 (the anchor in `ops.py`: a duplicate `add_transition` is a no-op and nothing else is), before editing: D-004 (free text after a build is one change), D-017 and D-021 (the op lane and the order of edges inside a state), D-018 (a change composed by code is carried as code's own line, because `<requirement>` sits outside the data fences), D-022 (inherited base-pattern warnings are not suggestions), D-024 and D-025 (ideas are a change only by `/apply N`, code filters them), D-026 (`/ask` is a read), D-027 (no model judges a try script), D-030 and D-031 (progress words only, stage lines only on a terminal), D-034 to D-037 (durable sessions), D-038 (the monitor looks a resume up before it takes the slot), D-040 (a resumed spec is kept only when it compiles to its artifact, and `save` checks the digest of an owned entry), D-041 (stored files are read as regular files only, design files are 0600), D-044 (the op lane applies a result whose errors the input already had), D-045 (`/diff` compares every top-level key of an FSM and ignores spacing-only and `id` noise), D-046 (a time bound is no defect; a script that does not fit is skipped), D-047 (the carry is the first request and the last seven MESSAGES, the build trigger is not one, a blank gate is no gate, D-021 supersedes D-017 on priority), D-048 (the monitor command `save` and the reply `reason`), D-051 (the page saves only through that command: no Overwrite box, a "Save anyway" for `invalid`, and a draft that does not load cannot be saved whatever the flag says).
- Text that came from a document, a model reply, a check or a file reaches a reply only through `plain` or `safe_text`; text that reaches a model is data between marker lines with the marker spellings escaped. A saved file is untrusted: hand-written files exist and a model wrote the others.
- The package imports `core` (the three library stores and the checkers), `llm`, `engine.executables`, `simulation`, the kernel (`text`, `constants`, `logging`) and the `agents` builder modules (`meta_builder`, `meta_builders`, `meta_output`, `meta_prompts`, `definitions`, `constants`, `exceptions`); no `meta_builder`, `meta_builders` or pattern module imports it (contract `agents-meta-design-imports-no-pattern` and the four forbidden lists of `.importlinter`).
- The reply of a refused or invalid lane edit (`_not_applied(rounds=...)`) lists every refusal line the lane kept (`_PROBLEMS` is the lane's own `MAX_ERRORS`, 20, each cut at 300 characters), the repair rounds that ran and one next step; a read-only draft and an outage pass no `rounds` and keep their short text. The last `KEPT_REFUSALS` (3) changes the USER typed that the lane or a refine refused are held in memory as `(version object, changes)` (D-003 of plan fbd481b2) and added, in order, to the prompt of the NEXT change the user types on that same version object, once (`_spend`: an accepted or no-change attempt uses them up, a refused one appends its own words), in the user's own words only (never a refusal line, a check finding or the model's note) and never stored in the accepted version's requirement lines; a change that code composed (`/fix`, `/fixrun`, `/apply`) neither reads nor changes them; `/undo`, `/redo`, `/goto` (when the version moved), `/load`, `/adopt` and `/resume` drop them, and they are not in the design file (lost on `/resume`). A repair round of only duplicate edges after a refused or invalid round keeps that refusal (`EditResult.already` beside its errors), it is never a no-change.
- Ceilings: the model sees the first request (600 characters) and the last seven messages of the chat (190 each; the words that ask for the build are not carried), plus the held refused change when there is one (it counts as one of those messages); a draft or spec over `MetaDefaults.REFINE_ARTIFACT_CHARS` (16000) opens read-only; a try message is at most 2000 characters and 12 messages; an auto try is at most 5 scripts of 6 turns in 210 seconds; an ask question is at most 500 characters; an idea at most 220.
- The edit path (`_edit`, `_accept`, the carry of request lines, the two spec readers) lives in `session_edit.py` (`EditMixin`, a pure move out of `session.py` in step 24); `session.py` is 574 lines and `tryrun.py` 555, the largest. The headroom rule of the module-size guard (a pure-move split before code is added to a module within 50 lines of the cap) applies when one grows.

## Dependencies

No third-party dependency of its own. It uses `MetaBuilderAgent`, `check_fsm` and `check_executable`, `fsm_llm.simulation` (`play`, `write_scenarios`) and `fsm_llm.llm` (`LiteLLMInterface`, `resolve_model`). The child process of a workflow or agent try needs the `fsm-llm-run` module (`fsm_llm.run_cli`).

## Failure modes

- Nothing raises for what a model writes: an outage, an unreadable reply or an invalid change is a `not_applied` or `refused` reply and the draft stands. `MetaBuilderError` of the agent propagates only from `start` and from a `send` before the first build; after the build a refused refine is a `not_applied` reply.
- A failed write of the design file is one plain line added to that reply; the change stands and the next change tries again.
- A draft that already has check errors (a hand edit, an old file) takes a change that adds none (D-044) and is kept flagged invalid; `save` refuses it unless `allow_invalid`, and even then the library refuses what the loader or the validator calls an error, so "save anyway" has this limit: a draft that does not load cannot be saved. A workflow or agent draft is not covered by D-044 (its change must give a valid document; carried).
- A resumed file: a version keeps its stored spec only when it compiles back to its document (D-040); `loaded_name` and `last_saved` come back only when the library has no such entry or an owned row backs them, otherwise a reply line names them; the request lines are the user's own words (D-042, accepted residual: resume only files you or your team made); a design file is 0600 and a typed secret in a request line is stored as typed (D-041).
- A resumed file the format refuses is a `refused` reply (a 400 in the monitor), never an empty session.
- Known limits (measured on the 27b only, listed in `docs/cli.md`): a workflow try with reasoning strategies can hit its 240 second cap, `/fixrun` would turn that into a change about a budget, the `/suggest more` rate is 7 of 15 useful, two sessions resuming one file write it last-writer-wins, and Windows is not verified.

## Working here

- Tests: `tests/test_fsm_llm_meta/test_design_*.py` (session, chat, CLI, store, resume, try, auto, ideas, ask, progress, fix, save, suggest, diff, history, decompile, ops, edit lane, port, show, checks) and `tests/test_fsm_llm_monitor/test_builder_design.py` and `test_builder_progress.py`. `tests/test_fsm_llm_meta/test_design_docs.py` pins that the stale sentences of the one-shot builder are gone from the docs and the page.
- A behaviour change needs a row that fails on the parent commit. `make api-snapshot` after a change of `__all__`.
- The probe, the live readings and the numbered rulings are in the plan record of `plan-2026-11-30T235344-030aea07` while it exists; the measured numbers a reader needs are in `docs/cli.md`.
