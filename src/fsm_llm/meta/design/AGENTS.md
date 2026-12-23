# fsm_llm.meta.design

Path: `src/fsm_llm/meta/design`
Purpose: The design session of the FSM-LLM meta-builder: keep changing a draft FSM, workflow or agent by talking after its first build, with versions, checks, a try of the draft, library save and durable sessions.

## Scope

- In: `DesignSession` and everything between a user's message and a new draft version, plus the slash-command loop `run_chat`.
- Out: building an artifact from nothing (`fsm_llm.meta.builder`, `fsm_llm.meta.builders`, imported here and never importing this package), the CLI flags (`src/fsm_llm/meta/cli.py`), the HTTP routes and page (`src/fsm_llm/monitor/server/routes_builder.py`, `design_wire.py`, `src/fsm_llm/monitor/static/pages/builder_design.js`), and the file stores (`fsm_llm.core.fsm_library`, `fsm_llm.core.executable_library`, `fsm_llm.core.design_library`).
- Outside consumers: `meta.cli` and the monitor (`routes_builder.py`, `design_wire.py`, `routes_fsm.py`; the last also imports from `session_library`).
- Part of `fsm_llm` (distribution `llm-fsm`), subpackage `meta`; import by name, `fsm_llm/__init__.py` never loads it.
- "Kind" is `fsm`, `workflow` or `agent`. "Spec" is the compact JSON the model writes and `meta.builder` assembles into the document. "Op" is one operation of a closed list the model answers with to change a spec. A "workflow" is an executable envelope whose graph holds `call` states; an "agent" is a `pattern` envelope (a preset that extends a base pattern).

## Architecture

```mermaid
flowchart TD
    chat[chat.run_chat] --> S[DesignSession]
    routes[monitor routes] --> S
    S -->|before first build| A[MetaBuilderAgent.send]
    A -->|accepted build| H[DraftHistory.append]
    S -->|free text after build| E[EditMixin._edit]
    E --> SP[_spec_of: kept spec or decompile]
    SP -->|not editable| NA[not_applied reply]
    SP --> L[EditLane.edit]
    L --> D[ops.dialect_for kind, roles]
    L --> M[llm.complete with op schema]
    M --> AP[ops.apply_with on a copy of the spec]
    AP --> J[meta.builder.judge.judge_reply]
    J -->|findings, rounds left| M
    J -->|applied| H
    J -->|refused, invalid, outage| NA
    S -->|try_run| P[FsmTryPort or SubprocessRunPort]
    S -->|save| SV[SavePort]
    S -->|save_session, resume| ST[store + core.design_library]
```

`DesignSession` is the class in `session.py` over six mixins: `DurableMixin`, `EditMixin`, `FixMixin`, `TryMixin`, `LibraryMixin`, `SaveMixin`, all subclasses of `session_surface._SessionSurface` (declarations for mypy only). Every reply goes through `DesignSession._reply`, which first calls `DurableMixin._keep` (rewrites the design file if the session is kept and moved) and attaches a fresh snapshot.

Before the first accepted build, `send` goes to `_collect`, which hands the message to the agent unchanged; the accepted build becomes version 1 (source `build`) and its reply text ends with the session's own closing line instead of the agent's. After it `send` goes to `_edit`.

## Key files

| File | Role | Notes |
| --- | --- | --- |
| `session.py` | `DesignSession`: construction, collect, commands without a model, snapshot | Verdict and editable caches are keyed by the `DraftVersion` object, because a number is reused after undo plus a new edit |
| `session_edit.py` | The edit path, carried request lines, held refused words, `_spec_of` | Constants `FIRST_REQUEST_CHARS` 600, `CHANGE_CARRY_CHARS` 190, `KEPT_CHANGES` 7, `KEPT_REFUSALS` 3 |
| `session_fix.py` | `suggestions`, `fix`, `fix_run`, `run_change` | Code-composed changes carry `FIX_CARRY` or `RUN_FIX_CARRY`, never the finding or run text |
| `session_run.py` | `try_run`; `TRY_SECONDS` = fsm 120, workflow 240, agent 240 | A draft with check errors is not run |
| `session_library.py` | `load`, `open_saved`, `find_saved`, `library_entries`, `adopt_document`; shared listing helpers `library_rows`, `read_row`, `editable_fields` | `load` resets the history to version 1 and detaches a kept session name. `MAX_LIBRARY_ENTRIES` 100 |
| `session_save.py` | `save` | Applies the errors rule and the overwrite rule |
| `session_durable.py` | `save_session`, `resume`, `open_design`, `saved_sessions`, automatic rewrite | The only module that writes a design file |
| `binding.py` | `LibraryBinding` | One owner of the loaded name, last saved name, owned `(folder, name)` files and their digests |
| `store.py` | Design file encode/decode, `find_design`, `list_saved_sessions`, `entry_digest` | Strict and fail closed |
| `save_port.py` | `SavePort` protocol, `LibrarySavePort`, `SaveResult`, `library_folder` | The only module that writes an FSM or executable into a library |
| `history.py` | `DraftVersion` (immutable), `DraftHistory` (cursor, `revision`), `HISTORY_CAP` 20, `SOURCES` | No I/O |
| `diff.py` | `diff_artifacts` | Pure. Condition texts compare without spacing around commas and brackets; a workflow/agent `id` is ignored |
| `checks.py` | `check_draft`, `save_policy`, `DraftCheck`, `DraftFinding`, `plain` | `save_policy` is shared by the checker and the save so they cannot disagree on the allow-list |
| `suggest.py` | `suggestions_from`, `change_for`, `TEMPLATES` | Every check code needs a `TEMPLATES` entry (a test enforces it); agent `contract` findings and the shared-call-result `body` warning are not suggested |
| `show.py` | `show_draft` | FSM via `core.visualize`, document defanged before drawing; output cut at 4000 chars |
| `decompile.py`, `decompile_read.py` | Saved document back to spec; `decompile`, `spec_matches`, `spec_text` | `editable` only if the spec recompiles through `meta.builder.assembly.assemble_reply` to the document after normalization |
| `ops.py` | `apply_ops`, `apply_with`, `dialect_for`, `edit_prompt`, `prompt_for`, `parse_reply` | Voiding rule: one refusal voids the whole list |
| `ops_fsm.py` | `OpDialect` contract, `FsmDialect` with six ops, caps `MAX_OPS` 24, `MAX_TEXT_CHARS` 2000, `MAX_ID_CHARS` 64, `MAX_KEYS` 20 | Gates are `when {key, op, value}`, judged by `compile_when` |
| `ops_roles.py` | `RolesDialect`: adds `add_role`, `update_role`, `remove_role`, `set_state_role`, and `role` on `add_state` | Only with operator `RoleFacts`; role content judged by `meta.builder.roles.compile_role`; at most `MetaDefaults.MAX_ROLES` (8) roles |
| `ops_documents.py` | `DocumentDialect`: `set_info`, `set_steps` (workflow, at most `MAX_STEPS` 40), `set_agent` (agent) | Whole-field ops; allowed executables are read from the registry and put in the prompt and schema enum |
| `editlane.py` | `EditLane`, `EditResult`, `EditOutcome`, `finding_key`, `MAX_ERRORS` 20 | One `llm.complete` call per round, no tools |
| `tryrun.py` | `RunReport`, `TurnRecord`, `RunPort`, `FsmTryPort`, `validate_request`, `public_data` | FSM runs in process through `fsm_llm.simulation.play` |
| `run_port.py` | `SubprocessRunPort` | Temporary library plus `python -m fsm_llm.run_cli NAME --library TMP --json`; child is killed after `max_seconds + grace_seconds` (grace 15 s) |
| `progress.py` | `Progress`, `STAGES`, `line` | Stages: `collect`, `build`, `edit`, `repair`, `judge`, `run`; detail only `round k of n` |
| `reply.py` | `ReplyKind`, `DesignReply`, `DesignSnapshot` | `DesignSnapshot.as_dict` keys are a wire contract |
| `chat.py` | `run_chat`, `COMMANDS` | Owns no draft state, writes no file, injected `read`/`write`/`notice` |

## Public interface

`__init__.py` re-exports with a static `__all__`: `ApplyResult`, `ArtifactDiff`, `Change`, `Decompiled`, `DesignReply`, `DesignSession`, `DesignSnapshot`, `DraftCheck`, `DraftFinding`, `DraftHistory`, `DraftVersion`, `EditLane`, `EditOutcome`, `EditResult`, `FieldChange`, `FsmTryPort`, `HISTORY_CAP`, `LibrarySavePort`, `MAX_ADOPT_CHARS`, `MAX_LIBRARY_ENTRIES`, `ReplyKind`, `RunPort`, `RunReport`, `SavePort`, `SaveResult`, `SavedDesign`, `SavedDocument`, `SubprocessRunPort`, `Suggestion`, `TRY_SECONDS`, `TurnRecord`, `VersionEntry`, `apply_ops`, `change_for`, `check_draft`, `decompile`, `diff_artifacts`, `find_design`, `find_saved`, `library_folder`, `list_saved_sessions`, `run_change`, `run_chat`, `save_policy`, `show_draft`, `suggestions_from`.

```python
DesignSession(llm_interface=None, *, config=None, registry=None, allow_executables=(),
              executables_dir=None, banner="", run_ports=None, save_port=None,
              library_dir=None, env_file=None, overwrite_names=(), try_seconds=None,
              history_cap=20, clock=time.time, agent=None, roles=None)
```

`agent` is an already built `MetaBuilderAgent` to wrap (the monitor's); `roles` is the operator's names-only `RoleFacts` (a wrapped agent must have been given the same facts). `library_dir` serves `load`, `library_entries`, `save` and the default run port.

Methods returning `DesignReply` unless noted:

- `start(first_message="", *, artifact_type=None)`, `send(message)`
- `show()`, `check()`, `diff(a=None, b=None)`, `undo()`, `redo()`, `goto(number)`, `versions()`
- `suggestions()`, `fix(numbers=None, all=False)`, `fix_run()`
- `try_run(messages=(), inputs=None)`
- `load(name, kind=None)`, `open_saved(saved)`, `adopt_document(document)`, `library_entries() -> list[dict]`
- `save(name=None, *, allow_invalid=False, overwrite=False)`
- `save_session(name=None, *, overwrite=False)`, `resume(name)`, `open_design(saved)`, `saved_sessions() -> list[dict]`
- `snapshot() -> DesignSnapshot`, `is_complete() -> bool`, `get_internal_state() -> dict`
- Properties `current`, `history`, `session_name`; attributes `progress` (a `Progress`), `run_ports`, `save_port`, `executables_dir`.

`run_chat(session, *, read, write, notice=None, opening="", library=None, model=None, overwrite=False, show_working=False, clock=time.monotonic) -> int` returns 0 on `/quit` or EOF and 130 on `KeyboardInterrupt`. The caller opens the session first (`start`, `load` or `resume`).

Chat commands (`COMMANDS`): `/help`, `/show`, `/diff [A B]`, `/check`, `/suggest`, `/fix N [N...] | all`, `/undo`, `/redo`, `/goto N`, `/versions`, `/try MSG | MSG` (workflow or agent: `KEY=VALUE | KEY=VALUE`), `/fixrun`, `/load NAME [KIND]`, `/list`, `/save [NAME]`, `/save! [NAME]`, `/save-session [NAME]`, `/sessions`, `/resume NAME`, `/quit`.

`find_saved(root, name, kind=None) -> SavedDocument(name, kind, document)` raises `SavedRefusal` (a `LibraryError` with codes `bad_name`, `not_found`, `invalid`, `io`, `unsafe_path`); the monitor calls it first to map a refusal to an HTTP status, then `open_saved`.

## Data shapes

- `ReplyKind` values: `collect`, `build`, `edit`, `no_change`, `not_applied`, `command`, `refused`.
- `DesignReply(text, kind, design, version=None, reason="")`; `reason`: `""`, or `invalid`, `exists`, `changed` (from `save`), `bound` (from `fix_run`).
- `design` object (`DesignSnapshot.as_dict`): `active`, `kind`, `loaded_name`, `session_name`, `editable`, `editable_reason`, `model_label`, `banner`, `versions`, `can_undo`, `can_redo`, `suggestions`, `check`, `diff`, `run`, `progress`. `progress` is always `None` here; the route reads the holder.
- `EditOutcome` values: `applied`, `unchanged`, `refused`, `invalid`, `outage`.
- `RunReport.status`: `ok`, `failed`, `error`, `timeout`, `refused`.
- Version sources (`history.SOURCES`): `build`, `refine`, `fix`, `idea`, `undo-parent`, `load`, `adopt`. Code in this package writes `build`, `refine`, `fix`, `load`, `adopt`.
- Library names: an FSM is `<library>/fsms/NAME.json`, a workflow or agent `<library>/executables/NAME.json` (`library_folder`), so one name can exist as two files.
- Design file `<library>/design/NAME.json`: `format` `"fsm-llm/design-session"`, `format_version` 1, `kind`, `saved_at`, `loaded_name`, `last_saved`, `owned` (at most 8 `{folder, name, digest}`), `current`, `versions` (`number`, `source`, `change`, `created`, `requirements` (at most 8 lines), `spec`, `artifact`). No verdict, model or key is stored. File cap `MAX_DESIGN_BYTES` 4 MiB and mode 0600 are set in `fsm_llm.core.design_library`.

## Invariants and constraints

Read the comments beside the code before editing near them.

- After the first build every free-text message is ONE change request. Do not add intent routing (D-004 of plan 030aea07).
- The op list is closed and capped. A reply over a cap or outside the list is a refusal for the repair round, never cut or partly applied. The one no-op exception is an `add_transition` of an edge that already exists, reported in `already` (D-017 of plan 030aea07, D-001 of plan fbd481b2).
- `remove_transition` removes every edge between two states, so one that follows an `add_transition` of the same pair in the same list is refused.
- A gated, non-self edge is inserted before the source state's first fallback edge (self-loop or ungated); edge order is priority order (D-021).
- The op dialect is chosen from the kind and the operator's `roles` facts only, never from an op name or spec field. `roles` comes from a constructor argument, never a reply or request field. With `roles=None` the six-op request bytes are pinned by `tests/test_fsm_llm_meta/test_builder_prompt_bytes.py`.
- Workflow and agent edits use the same lane with `set_*` ops. Do not reintroduce a whole-spec rewrite or per-step ops (D-019 of plan 156336e1).
- An input that already has check errors takes an edit that adds none; the version is kept with `is_valid` false (D-044). Errors are compared by text with names blanked and quoted names as a subset, not by (code, state).
- Repair rounds re-apply the model's list to the ORIGINAL spec; the repair turn asks for the whole corrected list. Rounds and seconds come from the agent's `meta_config` (`max_repair_rounds`, `max_repair_seconds`; defaults 2 and 300 s).
- A result equal to the current draft (canonical JSON, `session_surface.canon`) adds no version.
- Held refused words (`EditMixin._hold`, `_spend`, D-003 of plan fbd481b2): only changes the user typed, keyed by the version object, the last 3, deduplicated, memory only, cleared by `undo`/`redo`/`goto`. They are sent with each user-typed change on that version until spent:
  - Spent only by an attempt that ends applied (a new version) or `no_change`.
  - A `refused` or `invalid` attempt keeps them and adds its own words.
  - A first reply with a non-empty op list that changes nothing (spec or compiled document) while words are held is reported `not_applied`, keeps them and adds its own words. In `_edit_ops` the artifact comparison must happen before `_spend`, or the words are lost.
  - An outage neither spends them nor adds the new words.
- Code-composed changes (`carry` not `None`) neither read nor change the held words. Never hold a refusal line, a finding or the model's note, and never store held words in a version's requirement lines.
- `<requirement>` sits outside the data fences of the prompt. A change composed by code is carried only as code's own line (D-018); stored request lines are cleaned on decode and re-cut on resume (D-036, D-037).
- Text from a document, model reply, check or file reaches a reply only through `checks.plain` or `fsm_llm.text.safe_text`.
- `editable` must not be widened by dropping a field from the round-trip comparison or by guessing a field the spec cannot express; no second compiler.
- A spec stored beside a document in a design file is kept only when `spec_matches` proves it compiles to that document (D-040).
- Ownership of a library file is by folder, name and content digest, checked again at each save and at resume (D-035, D-040). Never compare modified times. `overwrite=True` and `overwrite_names` still replace.
- Nothing is written to the design folder until `save_session` is called; afterwards every reply that changed history or ownership rewrites the file (D-034).
- `fix_run` refuses a `timeout` run and a `failed` run with reason `budget_spent` without a model call (D-046). It is the only path by which run text reaches a model.
- `Progress` carries only words of `STAGES` and `round k of n`, never model text, and is read without any session lock (D-030).
- Chat stage lines are printed on the error channel only when `show_working` is true (D-031).
- A try never builds a role catalog and never runs a role connection on the base model; it refuses (D-018 of plan 32019baf).
- `DesignSession` is not re-entrant; the caller serializes calls.
- Ceilings: `HISTORY_CAP` 20 versions, `SUGGESTION_CAP` 12, `MetaDefaults.EDIT_ARTIFACT_CHARS` 16000 (a larger spec, or a larger FSM or agent document, is read-only; a workflow graph itself is not counted), `MetaDefaults.EDIT_CHANGE_CHARS` 2000, try limits `MAX_MESSAGES` 12 messages of 2000 chars and `MAX_INPUTS` 20 inputs of 4000 chars.

## Dependencies

- `fsm_llm.meta`: `MetaBuilderAgent`, `builder.judge`, `builder.assembly`, `builder.conditions.compile_when`, `builder.roles`, `builders.executables`, `builders.fsm`, `constants`, `definitions`, `exceptions`, `output`, `prompts`.
- `fsm_llm.core`: `verify.check` (`check_fsm`, `check_executable`), `verify.roles.RoleFacts`, `fsm_library`, `executable_library`, `design_library`, `visualize`, `definitions` (including `CompletionRequest`, `LLMResponseError`, `MissingExecutorError`), `codes.Status`.
- `fsm_llm.llm` (`LLMInterface`, `LiteLLMInterface`, `resolve_model`, `json_extraction`), `fsm_llm.engine.executables` (`ExecutableRegistry`), `fsm_llm.engine.api.conversation.API` and `fsm_llm.simulation.play` (FSM try), kernel modules `text`, `constants`, `logging`.
- `fsm_llm.run_cli` is executed as a child process only, never imported.
- The `.importlinter` contract `meta-design-imports-no-pattern` forbids `fsm_llm.agents.*` pattern and transport modules (agent, agent_skills, mcp, okf, python_tools, reasoning_tool, remote, semantic_memory, semantic_tools, tool_registries) and `fsm_llm.meta.cli`.
- No third-party dependency of its own.

## Failure modes

- Nothing raises for what a model writes: an outage, unreadable reply, refused list or invalid result is a `not_applied` reply and the draft stands. A refused or invalid lane edit lists up to 20 problem lines, the repair rounds that ran and one next step.
- `MetaBuilderError` of the agent propagates from `start` and from `send` before the first build. `ModelNotConfiguredError` surfaces at the first model call when no interface or model is available.
- A `LLMResponseError` on the first edit call is `EditOutcome.OUTAGE`; in a later repair round the previous result stands.
- An op list that changes nothing (the spec, or the compiled document) ends by the round it came in (end of `EditLane.edit`, then `EditMixin._edit_ops`):
  - In any round after a warning-only (`repair`) round kept as `best`: that earlier build stands, empty list or not.
  - Non-empty, in a repair round after a refused or invalid round, no `best`: the earlier refusal stands and the reply is `not_applied`, whether or not refused words are held. The restated edges are listed beside it.
  - Non-empty, as the first reply: `not_applied` for a user-typed change while refused words are held for the version, else `no_change`.
  - Empty, with no `best` (first reply or a repair round): `no_change`.
- A failed rewrite of the design file adds one line to the reply; the change stands and the next change retries.
- A design file with a wrong `format` tag, `format_version`, kind, version count, version number or source is refused whole; an owned row or a spec that cannot be kept is dropped.
- On resume (`LibraryBinding.restore`), a loaded or last saved name is dropped as the draft's name, and named in the reply, in two cases: its recorded library file no longer has the recorded digest, or the library has that entry and no owned row backs it. A name with no owned row and no library file is kept (a save creates it).
- `decompile` never raises: an unreadable document opens read-only with a reason.
- Run ports never raise an `Exception`: errors, refusals and timeouts are `RunReport`s. `FsmTryPort` reads its time bound between turns only, so a model call in flight is not cut. On Windows `SubprocessRunPort` does not kill grandchildren.
- `run_chat` catches command errors and prints one defanged line; only `KeyboardInterrupt` ends it with 130.

## Working here

- Tests: `.venv/bin/python -m pytest tests/test_fsm_llm_meta/ -k design` (files `test_design_*.py`; `test_live_design.py` is the live-model file) and `tests/test_fsm_llm_monitor/test_builder_design.py`, `test_builder_design_page.py`, `test_builder_progress.py`.
- Lint, types, import contracts: `make lint`, `make type-check`, `make lint-imports`.
- New check code in the checker: add an entry to `suggest.TEMPLATES`.
- New op or op argument: change the dialect's `args` table, argument check, `apply`, `rules` and `response_format` together. For an FSM op also check `ops_roles.op_args`, which extends `ops_fsm._ARGS`. Run `test_builder_prompt_bytes.py`.
- New field the builder writes into a document: update `decompile_read` (allowed keys and reading) and the NORM functions in `decompile.py`, or saved documents open read-only.
- New key in `DesignSnapshot.as_dict` or new `ReplyKind` or `reason`: it is a wire change for the monitor routes and page.
- New chat command: add the `COMMANDS` row and the handler in `_Chat.__init__`.
- New persisted field: change `store.encode_design` and `store._decode` together; files with another `format_version` are refused.
- Every module stays under the repo's 800-line cap (no count is kept here); split in a pure-move commit before adding code to a module near it.
- No emoji and no em dash in text written here.
