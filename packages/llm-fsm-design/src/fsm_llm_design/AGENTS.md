# fsm_llm_design

Path: `packages/llm-fsm-design/src/fsm_llm_design` (distribution `llm-fsm-design`, released with `llm-fsm` at the same version)
Purpose: The design chat of FSM-LLM. The meta-builder builds a draft (an FSM, a workflow or an agent) and a design session keeps changing it through a closed list of edit ops, checks it, tries it and saves it on request.

## Scope

- In: `DesignSession`, the edit lane and its op dialects, the draft versions, the try of a draft, the save port, the design file codec, the chat loop, the command `fsm-llm-design [--edit NAME | --resume NAME]` (`cli.py`, entry `main_cli`).
- Out: the meta-builder and the flags both builder commands share (`fsm_llm.meta`, `fsm_llm.meta.cli_support`), the checkers (`fsm_llm/core/verify/check.py`), the file stores (`fsm_llm/core/fsm_library.py`, `executable_library.py`, `design_library.py`), the monitor's Builder page, which hosts a session.
- `fsm_llm` never imports this package; the monitor is the one listed exception (`.importlinter`). This package is a consumer of `MetaBuilderAgent`: it imports the meta-builder and the rest of `fsm_llm` through public names only, and no agent pattern or transport.

## Layout

| Path | Holds |
| --- | --- |
| `__init__.py` | The import surface (static `__all__`) |
| `cli.py` | `fsm-llm-design`: the shared builder flags plus `--type`, `--library`, `--overwrite`, `--edit` and `--resume`; opens the session (a new build, a saved artifact or a kept session) and hands it to `run_chat` |
| `session.py`, `session_*.py` | `DesignSession` over its mixins: edit (`session_edit.py`), fix (`session_fix.py`), try (`session_run.py`), library load (`session_library.py`), save (`session_save.py`), kept sessions (`session_durable.py`); `session_surface.py` holds declarations for the type checker and `canon` |
| `editlane.py`, `ops.py`, `ops_fsm.py`, `ops_roles.py`, `ops_documents.py` | `EditLane` (one `llm.complete` call per round, no tools) and the op dialects: FSM state and transition ops, role ops, and the whole-field `set_*` ops of a workflow or agent |
| `history.py`, `diff.py`, `checks.py`, `suggest.py`, `show.py`, `reply.py`, `progress.py` | Versions with undo and redo; `diff_artifacts`; `check_draft`, `plain`; fix suggestions (`TEMPLATES`); the drawing; `DesignReply`, `DesignSnapshot`, `ReplyKind`; the progress holder |
| `decompile.py`, `decompile_read.py` | A saved document back to its spec; decides whether a draft is `editable` |
| `tryrun.py`, `run_port.py` | A try of the draft: an FSM in process through `fsm_llm.simulation.play` (`FsmTryPort`), a workflow or agent in a child process running `fsm_llm.run_cli` (`SubprocessRunPort`) |
| `save_port.py`, `binding.py`, `store.py` | `LibrarySavePort` (the only module that writes a draft into a library), `LibraryBinding` (which library files the session owns), the design file codec |
| `chat.py` | `run_chat` and `COMMANDS`: the slash-command loop. Owns no draft state and writes no file |

## Rules

- After the first build every free-text message is one change request. Do not add intent routing.
- The op list is closed and capped. One refusal, an off-list op or a reply over a cap voids the whole list: nothing is cut or partly applied. The one reported no-op is an `add_transition` of an edge that already exists.
- The op dialect comes from the kind and the operator's role facts (`DesignSession(roles=)`) only, never from an op name. A workflow or agent is edited with whole-field `set_*` ops: no whole-spec rewrite and no per-step op.
- A refused, invalid or failed edit leaves the draft unchanged. A result equal to the current draft adds no version.
- Held refused words are memory only: never store them in a version's requirement lines, and never hold a finding, a refusal line or the model's note.
- `editable` is true only when the spec recompiles through `fsm_llm.meta.builder.assembly.assemble_reply` to the document. Do not widen it by dropping a field from the comparison, and do not write a second compiler. A change of a generated document shape needs the matching change in `decompile.py` and `decompile_read.py`, or saved documents open read-only.
- This package builds no request of its own outside `EditLane`, which calls `LLMInterface.complete`.
- Text from a document, a reply, a check or a file reaches a reply only through `checks.plain` or `safe_text`, and run output reaches a model only through `fix_run`.
- A try builds no role catalog and never runs a role connection on the base model: it refuses.
- `Progress` carries stage words and round numbers only, never model or draft text. `DesignSession` is not re-entrant: the caller serializes.
- `DesignSnapshot.as_dict` keys, `ReplyKind` values and reply `reason` values are a wire contract with the monitor.
- Nothing is written unasked. The library is written only by `/save` (`/save!`), and a design file only after `/save-session`, after which each reply that changed the history rewrites it.
- A library save is the one `fsm-llm-meta --library` makes (`save_fsm`, or `save_executable` at origin `model`), with the allow-list and bases of `fsm_llm.meta.builders.executables.save_policy`, the same construction `check_draft` uses, against the registry the build used. A draft with check errors is saved only with `allow_invalid=True`, and the library still refuses what does not load.
- A session replaces an existing library file only when it owns it or the caller passed `overwrite`. Ownership is by folder, name and content digest, checked again at each save and at resume, never by modified time.
- A design file is data from disk and fails closed: one wrong field refuses the whole file, every version is judged again, and no stored verdict is trusted.

## Failure modes

- The session raises nothing for what a model wrote: an outage, an unreadable reply, a refused list or an invalid result is a `not_applied` reply. Run ports return a `RunReport` for every error, refusal and timeout.
- `SavedRefusal` (`session_library.py`) is the coded subclass of the core `LibraryError`, raised when a library refused a save or a load.
- `fsm-llm-design` exits 0 when the chat ends, 1 for a missing model, a bad env or role file or an `--edit` or `--resume` entry the library cannot open, 2 for a usage error, 130 on Ctrl-C. An error is one stderr line, never a traceback.

## Testing

- The tests are in `tests/test_fsm_llm_meta/`: `test_design_{chat,checks,cli,decompile,diff,editlane,fix,history,load,ops,ops_documents,port,progress,resume,resume_cli,review_a,roles,save,session,show_defang,store,suggest,try,tryrun}.py`. The monitor's hosting of a session is `tests/test_fsm_llm_monitor/test_builder_design.py`, `test_builder_design_page.py` and `test_builder_sessions.py`. `test_live_design.py` and `test_live_edit.py` call a real model and are skipped by default.
- `tests/fixtures/design/` holds recorded documents the design tests read. A change of an op dialect can move the digests of `tests/fixtures/builder_prompt_bytes.json` (`test_builder_prompt_bytes.py`): a difference means the edit lane now sends something else.
- A new check code gets an entry in `suggest.TEMPLATES` (a code with none gets the generic sentence). A new persisted field changes `store.encode_design` and `store._decode` together.
- A test patch aims at the module that performs the lookup, never at the package `__init__`. Run `make lint-imports` after an import change.
