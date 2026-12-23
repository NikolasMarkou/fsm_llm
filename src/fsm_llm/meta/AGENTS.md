# fsm_llm.meta

Path: `src/fsm_llm/meta`
Purpose: the meta-builder of FSM-LLM. A model writes a compact spec and code compiles, checks and (on request) saves an FSM definition, or a workflow or an agent as an executable document.

## Scope

- Here: `MetaBuilderAgent` (a five-state FSM run on the core `API`), the deterministic artifact builders, the `fsm-llm-meta` command (`cli.py`, entry `main_cli`), and the executable `meta_builder` with the tool `meta_build`.
- Not here: the checkers (`core/verify/check.py`: `check_fsm`, `check_executable`), the file stores (`core/fsm_library.py`, `core/executable_library.py`), the monitor's Builder routes and page (`fsm_llm.monitor`), the agent patterns a built agent extends (`fsm_llm.agents`), the design chat that keeps changing a built draft (the distribution `llm-fsm-design`, package `fsm_llm_design`, which imports this package and is never imported by it).
- Imported by name; `import fsm_llm` never loads it. It sits one layer above `fsm_llm.agents`, which imports nothing of it. `fsm_llm.meta.executable` is not re-exported from the package.
- It is no agent pattern: `create_agent` does not build it. The executable `meta_builder` is served by the `meta` source of `executable_sources`, registered on import and declared as an entry point in `pyproject.toml` (after a change there run `.venv/bin/pip install -e . --no-deps`).

## Layout

| Path | Holds |
| --- | --- |
| `__init__.py` | The public names (static `__all__`) and the registration of the `meta` executable source. Does not load `executable` |
| `cli.py` | `fsm-llm-meta`: flags, the one-shot build (`--request`), the interactive build, the preflight of a library name and `_save` |
| `cli_support.py` | What every builder command shares, once: `add_builder_flags` (model, settings, executables, roles), `user_registry`, `role_facts`, `build_config`, `BUILDER_CLI_ERRORS` |
| `definition.py` | `build_meta_builder_fsm()`: the states `start`, `collect`, `build`, `build_failed`, `done`. Only `collect` speaks; `build` is an `llm` state (one structured completion) |
| `definitions.py`, `constants.py`, `exceptions.py` | `ArtifactType`, `MetaBuilderConfig`, `MetaBuilderResult`, `MetaDraft`, `BuildProgress`; defaults, caps, state and key names, build trigger words, `META_WHEN_OPS`, `META_HANDLER_ONLY_KEYS`, `META_BUILD_OUTPUT_KEYS`; the exception classes |
| `prompts.py` | The one home of build-request text: the per-type schemas, `build_response_format`, `build_artifact_prompt`, `repair_turn`, `repair_message`, `WHEN_RULES`, `ROLE_RULES`, the collect and review text |
| `output.py` | `format_artifact_json`, `format_summary`, `save_artifact`, `build_report` (the `--json` object), `strict_failed` (the one rule behind `--strict`) |
| `executable.py` | `MetaBuilderExecutable` (id `meta_builder`, code-backed) and `meta_build_tool`, a tool a `call` state can apply; it saves nothing |
| `builder/` | `MetaBuilderAgent`: the shell `agent.py` over the mixins `session.py` (`start`, `send`), `runs.py` (`run`, `arun`, the repair loop), `results.py`, `handlers.py` (the build entry and reply handlers), `hints.py` (the build trigger); `judge.py` (`judge_reply`, `repair_text`, `Verdict`), `assembly.py` (`assemble_reply`), `conditions.py` (`compile_when`), `roles.py` (`compile_role`), `specs.py` (reply models), `surface.py` (declarations for mypy only) |
| `builders/` | Deterministic document writers, no model call and no file write. `fsm.py`: the private `_FsmDocument` a reply is assembled into, `check_context_key`, `check_role_name`. `executables.py`: `workflow_targets`, `agent_bases`, `compile_workflow`, `compile_agent`, `assemble_workflow`, `assemble_agent`, `check_document`, `answer_key`, `save_policy`, `Target`, `Draft` |

## Rules

What a model may write:
- A model never writes a setting, an id, a key, a contract or a requirement of a document: code does. The document id is derived from the name, and a step id is a validated identifier (never `input`, `done` or `failed`).
- A model never writes JsonLogic. An edge gate is `when {key, op, value}`, compiled only by `builder.conditions.compile_when` over the closed `META_WHEN_OPS`. Do not accept raw logic, widen the list or nest.
- Workflow step targets and agent bases are offered as an enum of ids from the registry, never as a free string. An agent base must declare only variables in `agents.pattern_inputs.DERIVED_VARIABLES`.
- Roles exist in prompts, schemas, ops and output only when the operator supplied `RoleFacts`: `--allow-roles` or `--role-catalog FILE`, `MetaBuilderAgent(roles=)`, or the monitor's catalog. Never turn them on from a reply field or a request field. A role's `model` is a connection name of those facts; a model never writes a role's `tools`, `approval` or `max_seconds`.
- With `roles=None` a reply's `roles` and `state.role` are ignored like any unknown key, and every request byte is unchanged.
- The artifact type is the caller's (`artifact_type=`, `--type`, default `fsm`). Do not add a classification state or let the conversation switch it.
- Text quoted back to a model (a finding, an earlier reply) is defanged with `text.safe_text` and framed as data.

The agent (`builder/`):
- Every model call is a turn or a step on the core `API`; this package builds no request of its own.
- Gate keys and build verdicts are written by the driver or a handler, listed in `META_HANDLER_ONLY_KEYS`, and compared with `===`. Never relax to `==`: core's `==` passes `"true"` and `1`.
- Session state lives in the conversation context and the FSM state. On the agent keep only the `API`, the conversation id, the result and the turn count.
- Repair takes the existing `build_failed -> build` edge, bounded by `max_repair_rounds` and `max_repair_seconds`. Do not add a state, an edge, a counter on the agent or a retry after an outage. Never jump with `set_conversation_state`.
- Model output must never make the judging handler raise. Every refused item of a reply becomes an error line for the repair loop, never a silent drop.
- `check_fsm` is the one verdict of an assembled FSM, and `judge_reply` and `repair_text` get the same `roles`. A warning never invalidates a build.
- `builder/` imports neither `cli` nor `cli_support`; its mixins do not import `agent.py`; the two modules of `builders/` do not import each other (`.importlinter`).

Saving:
- Nothing is written unasked. A build saves only with `--library DIR --name NAME` or `--output FILE`.
- Before a library save: an FSM goes through `save_fsm` (loader and `FSMValidator` errors refuse it; with role facts also `catalog=`), a workflow or agent through `save_executable` at origin `model` with the allow-list and bases of `builders.executables.save_policy`. A built-in id is reserved.
- A workflow or agent is checked against the registry the build used (the built-ins plus `--executables DIR`), never against `DIR/executables` of the library.
- A build that is invalid, or has a warning under `--strict`, saves nothing.
- `save_artifact` writes wherever it is told, with no base-directory confinement: check a path that comes from untrusted input.

## Failure modes

- `MetaBuilderError` (an `AgentError`, so an `FSMError`): a session used out of order (started twice, `send` before `start`, after completion or past `max_turns`), an unknown artifact type in `start`, an `allow_executables` id that is no workflow target. `run` raises `ValueError` for an unknown artifact type.
- `BuilderError(message, action)` (also a core `BuildError`): a refused builder argument (state id, context key, role), and from `run` a provider outage on the first build call, chained from `LLMResponseError`. `ConditionError` is its subclass for a refused `when`.
- `MetaValidationError(message, errors)`: `run` when the final outcome is `malformed` (a schema echo or a wrong-typed field). An empty or unparseable reply is `invalid`: `run` returns a result with `is_valid` false and does not raise.
- `OutputError(message, path)`: `save_artifact` failed. `LibraryError` (core): a library refused a save or a load.
- `TypeError` from `MetaBuilderAgent(...)`: `model`, `temperature`, `max_tokens` or `timeout_seconds` as a keyword (they belong on `MetaBuilderConfig`), or a config of another type.
- `send` never raises for an outage: a failed build call is a failed-build reply with the session open; an outage on a collect reply is a canned reply. In a repair round the previous judged build stands.
- `fsm-llm-meta` exits 0 for a valid build (saved when asked), 1 for an invalid build, a failed save, a missing model, a warning under `--strict` or a bad env or role file, 2 for a usage error, 130 on Ctrl-C.

## Testing

- `.venv/bin/python -m pytest tests/test_fsm_llm_meta/`; the Builder routes and page are tested in `tests/test_fsm_llm_monitor/` (`test_builder_*.py`). Run `make lint-imports` after an import change.
- Request bytes: `tests/fixtures/builder_prompt_bytes.json` holds a digest of every prompt, schema, response format, build request, assembled document and verdict of a fixed corpus (`builder_bytes_corpus.py`, `test_builder_prompt_bytes.py`) with roles off. Any change of `prompts.py` or of generated document text can move it: a difference means the builder now sends something else.
- Recorded documents: `tests/fixtures/meta_builds/` holds built artifacts that the checker tests read.
- `test_live_build.py` calls a real model and is skipped by default.
- A test patch aims at the module that performs the lookup (`fsm_llm.meta.builder.handlers.API`), never at a package.
