# fsm_llm.meta

Path: `src/fsm_llm/meta`
Purpose: the meta-builder of FSM-LLM. A model writes a compact spec and code compiles, checks and (on request) saves an FSM definition, or a workflow or agent as an executable document; a design session keeps changing the draft afterwards.

## Scope

- One subpackage of the `llm-fsm` distribution (extra `meta`, no dependencies). Import by name; `fsm_llm/__init__.py` never loads it. No shim exists at the old `fsm_llm.agents` paths it was moved from.
- Layer (`.importlinter`, `layers-section-5-2`): above `agents`, `synthesis`, `workflows` and `reasoning`, below `monitor` and `eval`. It imports `fsm_llm.agents`; `fsm_llm.agents` imports nothing of it.
- Console script `fsm-llm-meta = fsm_llm.meta.cli:main_cli`.
- The executable `meta_builder` is served by the `meta` source of `executable_sources`: registered on import of this package and declared as the entry point `meta = "fsm_llm.meta:_builtin_executables"` in `pyproject.toml`. After an entry-point change run `.venv/bin/pip install -e . --no-deps`.
- It is no agent pattern: `create_agent` does not build it.
- Outside consumers: `fsm_llm.run_cli` and `fsm_llm.runner` (from `builders.executables`), `fsm_llm.monitor` (Builder routes, FSM/library routes, instance registry), `examples/meta/`.

## Architecture

Package structure and import direction:

```mermaid
flowchart TD
    cli[cli.py fsm-llm-meta] --> B[builder/ MetaBuilderAgent]
    cli --> D[design/ DesignSession, run_chat]
    cli --> O[output.py]
    exe[executable.py meta_builder, meta_build] --> B
    mon[fsm_llm.monitor] --> D
    mon --> B
    D --> B
    D --> BS[builders/ fsm.py, executables.py]
    B --> BS
    B --> DEF[definition.py five-state FSM]
    B --> P[prompts.py]
    B --> API[core fsm_llm.API]
    BS --> CHK[core check_fsm / check_executable]
    D --> CHK
    D --> LLM[LLMInterface.complete for op rounds]
```

The FSM the agent runs (`definition.build_meta_builder_fsm`):

```mermaid
stateDiagram-v2
    [*] --> start
    start --> build: build_requested === true (p10)
    start --> collect: default (p900)
    collect --> build: build_requested === true (p20)
    build --> done: build_outcome === "valid" (p10)
    build --> build_failed: default (p900)
    build_failed --> build: build_requested === true (p20)
    build_failed --> collect: default (p900)
    done --> [*]
```

- `start`, `build`, `build_failed` and `done` are silent; only `collect` writes a reply. `build` is an `llm` state: one structured completion over `_build_messages` with the response format in `_build_response_format`, result in `build_reply`.
- The artifact type is the caller's (`fsm` default), written into the handler-only key `artifact_type`; nothing classifies or switches it.
- Handlers in `builder/` judge the reply and write the outcome. The driver repairs by taking the existing `build_failed -> build` edge, bounded by `max_repair_rounds` and `max_repair_seconds`.
- After the first accepted build, `design/` changes the draft through `EditLane`: the model answers with ops from a closed list (FSM state/transition ops, `set_*` ops for a workflow or agent), code applies them to the spec and the same judge decides.

## Key files

| Path | Role | Notes |
| --- | --- | --- |
| `__init__.py` | Public names; registers the `meta` executable source | Static `__all__`; importing it loads neither `executable` nor `design` |
| `cli.py` | `fsm-llm-meta`: flags, one-shot build, interactive build, design chat, saving | Built on `fsm_llm.cli_support`. Anchor D-054 of plan 276ef57a at `_save` |
| `definition.py` | `build_meta_builder_fsm()` and private state/edge dict helpers | Anchors D-011, D-022 (plan 944e2692: `===` gates), D-017 (plan 156336e1: no classify state, silent `start`) |
| `definitions.py` | `ArtifactType`, `BuildProgress`, `MetaBuilderConfig`, `MetaBuilderResult`, `MetaDraft` | Field rules of the config are shared functions from `fsm_llm.agents.definitions` |
| `constants.py` | `MetaDefaults`, state and context-key classes, `MetaBuildOutcome`, triggers, `META_WHEN_OPS`, `META_NOTES`, `META_HANDLER_ONLY_KEYS`, `META_BUILD_OUTPUT_KEYS` | One home for names, caps and trigger words |
| `prompts.py` | Schemas, `build_response_format`, `build_artifact_prompt`, `repair_turn`, `repair_message`, `WHEN_RULES`, `ROLE_RULES`, review and welcome text | One home for build-request bytes; role text appears only with `RoleFacts`. Anchors D-070 (plan 276ef57a), D-018 (plan 32019baf), D-010 (plan c1d5bfbc) |
| `output.py` | `format_artifact_json`, `format_summary`, `save_artifact`, `build_report`, `strict_failed` | `strict_failed` is the one rule behind `--strict` exit, save and report |
| `executable.py` | `MetaBuilderExecutable` (id `meta_builder`, kind `pattern`, code-backed), `meta_build_tool` | Anchor D-068 of plan ace7a8c8 |
| `exceptions.py` | `MetaBuilderError(AgentError)` and subclasses | |
| `builder/` | `MetaBuilderAgent` as a shell (`agent.py`) over mixins (`session.py`, `runs.py`, `results.py`, `handlers.py`, `hints.py`), plus `judge`, `assembly`, `conditions`, `roles`, `specs`, `names`, `surface` | No LLM call of its own: every call is a turn or step on the core `API`. Imports neither `design` nor `cli` |
| `builders/` | `fsm.py` (`FSMArtifactBuilder`, `check_context_key`, `check_role_name`), `executables.py` (`Target`, `workflow_targets`, `agent_bases`, `compile_workflow`, `compile_agent`, `assemble_workflow`, `assemble_agent`, `check_document`, `default_registry`, `bases_lookup`, `Draft`) | No model call, no file write. The two modules do not import each other. `fsm.py` is 786 lines, near the 800-line module cap: split in a pure-move commit before adding code |
| `design/` | `DesignSession` (six mixins in `session_*.py`), `EditLane` (`editlane.py`), op dialects (`ops*.py`), `DraftHistory`, `diff`, `checks`, `suggest`, try ports (`tryrun.py`, `run_port.py`), `save_port.py`, `store.py`, `binding.py`, `run_chat` (`chat.py`) | Consumer of `builder` and `builders`; they never import it. Only module here that writes a library entry or a design file, through `save_port.py` and `session_durable.py` |

## Children

- `builder/` (`MetaBuilderAgent`): session state lives in the conversation context and FSM state, not in Python (only the `API`, conversation id, `_result` and `_turn_count`). `judge.judge_reply` and `repair_text` get the same `roles` as `check_fsm(catalog=)`. Repair uses the existing `build_failed -> build` edge from `_build_loop`; no extra state, edge or counter, and no retry after an outage. Every refused item of a model reply becomes an error line. `handlers.py` registers two handlers, `meta_build_entry` and `meta_build_reply` (its docstring says four). Build-request bytes are pinned by `tests/fixtures/builder_prompt_bytes.json`.
- `builders/`: code, not the model, writes keys, the document id (`_slug(name)`), contract and requirements. A state with keys carries `field_extractions` and no state-level `extraction_instructions`. A workflow step id is lower case, an identifier, and not `input`, `done` or `failed`. An agent base must declare only variables in `agents.pattern_inputs.DERIVED_VARIABLES`. `assemble_*` return `(refused items, Draft)`: callers read both `errors` and `Draft.errors`. `check_role_name` stays in `fsm.py` (moving it would create an import cycle).
- `design/`: after the first build every free-text message is ONE change request, with no intent routing. The op list is closed and capped, and one refusal voids the whole list. The op dialect comes from the kind and the operator's `roles` facts only. Held refused words are memory-only and spent by an applied or `no_change` attempt. Library ownership is by folder, name and content digest, never by modified time. `DesignSession` is not re-entrant. `DesignSnapshot.as_dict` keys and `ReplyKind` values are a wire contract with the monitor. A draft opens read-only (`editable` false) when `decompile` cannot prove the spec recompiles to the document.

## Public interface

`fsm_llm.meta.__all__`: `ArtifactType`, `BuildProgress`, `BuilderError`, `FSMArtifactBuilder`, `MetaBuilderAgent`, `MetaBuilderConfig`, `MetaBuilderError`, `MetaBuilderResult`, `MetaDraft`, `MetaValidationError`, `OutputError`, `build_meta_builder_fsm`, `format_artifact_json`, `format_summary`, `save_artifact`.

- `MetaBuilderAgent(config: MetaBuilderConfig | None = None, *, registry=None, allow_executables=(), roles: RoleFacts | None = None, **api_kwargs)`. `model`, `temperature`, `max_tokens`, `timeout_seconds` as keywords are a `TypeError` (they belong on the config); `llm_interface=` is accepted.
  - `run(task, initial_context=None, *, artifact_type=None) -> MetaBuilderResult`, `arun(...)`
  - `start(initial_message="", *, artifact_type=None) -> str` (never builds), `send(message) -> str`
  - `is_complete()`, `get_result()`, `get_draft() -> MetaDraft | None`, `get_internal_state()`, `run_interactive()`; optional `stage_hook(round, max_repair_rounds)`
  - There is no `refine` or `adopt` method on the agent.
- `save_artifact(artifact: dict, path: str | Path) -> Path`: atomic write, no base-directory confinement, `OutputError` on failure.
- `fsm_llm.meta.executable.meta_build_tool(*, llm_interface=None, model=None) -> ToolDefinition`: tool `meta_build` with inputs `request` and `artifact_type`; returns `{"status", "artifact", "reason"}` (`reason` `compile_failed` or `malformed_output` on failure); a provider outage raises. It saves nothing.
- `fsm_llm.meta.executable.MetaBuilderExecutable()`: input `task`, outputs `artifact` and `artifact_type`, capability `conversational`.
- `fsm_llm.meta.design.DesignSession` and `run_chat`: `send`, `show`, `check`, `diff`, `undo`, `redo`, `goto`, `try_run`, `fix`, `save`, `save_session`, `resume`, and more. Not re-exported from `fsm_llm.meta`.

### CLI

```
fsm-llm-meta [--model M] [--env-file PATH] [--output|-o FILE] [--temperature T] [--max-turns N]
             [--executables DIR] [--allow-executable ID ...] [--allow-roles] [--role-catalog FILE]
             [--request TEXT|-] [--type fsm|workflow|agent] [--json]
             [--library DIR --name NAME [--overwrite]] [--repair-rounds N] [--strict]
             [--chat | --edit NAME | --resume NAME]
```

- Without `--chat`/`--edit`/`--resume`: `--type` needs `--request`, `--library` and `--name` go together, `--overwrite` needs `--library`, `--library` and `--output` exclude each other.
- `--edit` and `--resume` imply `--chat`, need `--library` and exclude each other; `--resume` takes no `--type`. Chat modes refuse `--request`, `--json`, `--output`, `--strict`, `--name`.
- `--library DIR --name N` saves a valid FSM with `save_fsm` to `DIR/fsms/N.json` and a valid workflow or agent with `save_executable` to `DIR/executables/N.json`. A name clash without `--overwrite` or a reserved built-in id is refused before the first model call.
- `--json`: one object on stdout (`output.build_report`), prose on stderr.
- A saved workflow declares the required contract input `text` (`builders.executables.INPUT_KEY`): run it with `fsm-llm-run NAME --library DIR --input text=...`, otherwise the run ends `failed/inputs_missing`.
- Exit codes: 0 valid (and saved when asked) or chat `/quit`/EOF; 1 invalid build, failed save, no build, missing model, `--strict` with warnings, bad env or role file; 2 usage error; 130 Ctrl-C.

## Data shapes

- `MetaBuilderConfig` (`extra="forbid"`): `model` (default from env `LLM_MODEL`), `timeout_seconds`, `temperature` 0.7, `max_tokens` 4096, `max_turns` 50, `max_repair_rounds` 2, `max_repair_seconds` 300.0.
- `MetaBuilderResult` (`extra="forbid"`): `answer`, `status`, `artifact_type`, `artifact`, `artifact_json`, `is_valid`, `validation_errors`, `validation_warnings`, `repair_rounds_used`, `repair_seconds`, `conversation_turns`, `final_context`. `success` is a property derived from `status`; `run_result()` projects to core `RunResult` (`failed` when not valid).
- `MetaDraft` (frozen): `artifact_type`, `artifact`, `spec`, `requirements`, `warnings`, `is_valid`, `repair_rounds_used`.
- Reply specs the model writes: FSM `{name, description, persona, states, transitions}` with edge gates `when {key, op, value}`; workflow `{name, description, steps: [{id, run, reads}]}`; agent `{name, description, extends, task_template, options}`.
- `build_report` keys: `artifact_type`, `is_valid`, `runnable`, `validation_errors`, `validation_warnings`, `artifact`, `saved_to`, `model`, `repair_rounds_used`, `note`, `strict` (`{enabled, failed}`).
- `MetaBuildOutcome`: `valid`, `repair`, `invalid`, `malformed`. `repair` is an FSM with only warnings while a repair round is open; it counts as valid in a result.

## Invariants and constraints

- Gate keys and build verdicts are driver or handler written, listed in `META_HANDLER_ONLY_KEYS`, and compared with `===`. Do not relax to `==` (core `==` passes `"true"` and `1`).
- `start` stays silent: a speaking initial state costs a greeting model call. Do not add a classification state or a type switch.
- Do not add a state, an edge or a round counter on the agent for repair, and do not put session state in Python beyond the API handle, conversation id, result and turn count.
- The model never writes raw JsonLogic: conditions come only from `builder.conditions.compile_when` over the closed `META_WHEN_OPS`.
- Roles exist in prompts, schemas and output only when the operator supplied `RoleFacts`: `--allow-roles` or `--role-catalog FILE` on the CLI, `MetaBuilderAgent(roles=...)` or `DesignSession(roles=...)` in code. No reply or request field enables them. With `roles=None` the request bytes are unchanged.
- `check_fsm` judges an assembled FSM and `check_executable(origin="model")` a workflow or agent document. Id, keys, contract and requirements of a built document are code's.
- A workflow or agent is saved against the registry the build used (built-ins plus `--executables DIR`), never against `DIR/executables` of the library.
- In the design session an op list with one refusal is voided whole, and a failed or refused edit leaves the draft unchanged. The library is written only by `/save`; a design file only after `/save-session`.
- Text quoted back to a model in a repair message is defanged with `text.safe_text` and framed as data.

## Dependencies

- Core: `fsm_llm` (`API`, `LiteLLMInterface`), `fsm_llm.core` (`definitions`, `codes`, `results`, `verify.check`, `verify.roles`, `fsm_library`, `executable_library`, `design_library`, `visualize`), `fsm_llm.llm`, `fsm_llm.engine` (`context.RunContext`, `executables`), `fsm_llm.tools`, `fsm_llm.simulation` (FSM try), kernel modules `cli_support`, `fileio`, `text`, `constants`, `logging`, `aio`.
- `fsm_llm.agents`: setting validators and `config_for_interface` from `definitions`, `constants`, `outcome`, `pattern_inputs`, `executables` (`checked_task`, `run_agent`).
- External: `pydantic`.
- Extra import contracts in `.importlinter`: `meta-builders-imports-no-pattern`, `meta-builders-modules-are-independent`, `meta-builder-imports-no-pattern`, `meta-builder-mixins-do-not-import-the-shell`, `meta-design-imports-no-pattern`.

## Failure modes

- `MetaBuilderError` (an `AgentError`, so an `FSMError`) -> `BuilderError(message, action)` (also a core `BuildError`), `MetaValidationError(message, errors)`, `OutputError(message, path)`.
- No model configured: `ModelNotConfiguredError`; the CLI prints one line and exits 1.
- Provider outage on the first build call: `BuilderError` chained from `LLMResponseError` from `run`; from `send`, a failed-build reply with the session open. Outage on a collect reply: a canned reply ending with `META_BUILD_PROMPT`. Outage in a repair round: the previous judged build stands.
- Schema echo or wrong-typed field: outcome `malformed`; `run` raises `MetaValidationError` when that is the final outcome. An empty or unparseable reply is `invalid`: `run` returns a result with `is_valid` False.
- Design session: an outage, unreadable reply, refused op list or invalid result is a `not_applied` reply and nothing raises for what a model wrote.

## Working here

- Read the `# DECISION` anchors next to the code before editing.
- Where to edit: states and edges in `definition.py`; names, caps and trigger words in `constants.py`; any build-request text or schema in `prompts.py`; document shapes in `builders/`; edit ops in `design/ops_*.py`; CLI flags in `cli.py`.
- A change to a generated document shape needs the matching change in `design/decompile.py` and `design/decompile_read.py`, or saved documents open read-only.
- `builders.executables.default_registry` and `bases_lookup` have callers in `run_cli.py`, `runner.py` and `monitor/`.
- A patch in a test aims at the module that performs the lookup (for example `fsm_llm.meta.builder.handlers.API`), never a package `__init__`.
- Build-request bytes are pinned by `tests/fixtures/builder_prompt_bytes.json`.
- An example under `examples/meta/` is updated in the commit that changes an API it calls.
- Run from the repository root:

```bash
.venv/bin/python -m pytest tests/test_fsm_llm_meta/
.venv/bin/python -m pytest tests/test_fsm_llm_monitor/   # Builder page and routes
make lint
make type-check
make lint-imports
```
