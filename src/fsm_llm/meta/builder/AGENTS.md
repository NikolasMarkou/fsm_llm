# fsm_llm.meta.builder

Path: `src/fsm_llm/meta/builder`
Purpose: `MetaBuilderAgent`, which builds an FSM definition, or a workflow or agent executable document, from a description by driving a five-state FSM on the core `fsm_llm.API`.

## Scope

- Here: the agent class and its mixins, the build-trigger hint, the two build handlers, assembly and judging of a build reply, the repair loop, the closed `when` grammar, role compilation.
- Not here: the meta FSM definition (`fsm_llm.meta.definition.build_meta_builder_fsm`), prompts and schemas (`fsm_llm.meta.prompts`), constants and context keys (`fsm_llm.meta.constants`), config and result models (`fsm_llm.meta.definitions`), the FSM artifact builder and the workflow/agent compilers (`fsm_llm.meta.builders`), the CLI (`fsm_llm.meta.cli`), the design session that edits a finished build (`fsm_llm.meta.design`).
- This package makes no LLM call of its own; every model call is a core turn or step on the `API`.

## Architecture

The meta FSM (defined in `meta/definition.py`), as this package drives it:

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

One build reply:

```mermaid
flowchart TD
    E[entry to build] -->|handler meta_build_entry| W[_write_build_request: clear outputs, write messages and response format]
    W --> C[api.advance: one structured completion into build_reply]
    C -->|critical handler meta_build_reply| J[judge.judge_reply]
    J --> A[assembly.assemble_reply]
    A -->|fsm| F[_assemble_fsm on a fresh FSMArtifactBuilder]
    A -->|workflow or agent| X[builders.executables assemble_workflow / assemble_agent]
    F --> K[check_fsm with catalog=roles]
    X --> V[Verdict]
    K --> V
    V --> O[context keys: build_outcome, artifact, build_spec, validation_errors, review_presentation, build_progress, build_summary]
    O --> L{_build_loop: valid or no round left?}
    L -->|no| R[write repair_turn into repair history, set build_requested, advance to build]
    R --> E
    L -->|yes| D[stop]
```

`MetaBuilderAgent` = `HintsMixin, HandlersMixin, RunMixin, SessionMixin, ResultsMixin`, all subclasses of `_MetaBuilderSurface` (declarations under `TYPE_CHECKING` only).

## Key files

| File | Role | Notes |
| --- | --- | --- |
| `__init__.py` | re-exports `MetaBuilderAgent`, `MetaBuilderConfig` | static `__all__` |
| `agent.py` | constructor, keyword refusals, session attributes | anchor D-035 of plan f2de25c6 (`_CONFIG_OWNED`, `_UNREAD`) |
| `session.py` | `SessionMixin`: `start`, `send`, `_turn`, `_build_turn`, `_record_failed_build`, `_collect_fallback`; `_with_build_prompt` | anchors D-025, D-023 (plan 944e2692), D-076 (plan 276ef57a) |
| `runs.py` | `RunMixin`: `run`, `arun`, `_build_loop`, `_advance_build`, `_keep_build`, `_repair_text` | anchor D-016 (plan 276ef57a); `_clock` is a module name so a test can replace it |
| `results.py` | `ResultsMixin`: `is_complete`, `get_result`, `get_draft`, `get_internal_state`, `run_interactive`, `_result_from` | `_ACCEPTED` = `VALID` and `REPAIR` |
| `handlers.py` | `HandlersMixin`: `_create_api`, `_targets_for`, `_lookup`, `_write_build_request`, `_judge_build_reply` | anchor D-035 (plan 944e2692); loads the default registry lazily |
| `hints.py` | `HintsMixin`: `_is_build_trigger`, `_turn_hints`; module `_normalize_message` | anchor D-044 (plan 944e2692) |
| `assembly.py` | `assemble_reply`, `_draft`, `_assemble_fsm`, `_assemble_roles`, `_state_role`, `_is_schema_echo` | anchors D-003 (plan 276ef57a), D-018 (plan 32019baf), stale D-001 |
| `judge.py` | `Verdict` (frozen dataclass: `outcome`, `errors`, `warnings`, `draft`, property `artifact`), `judge_reply`, `repair_text` | anchor D-004 (plan 276ef57a); no mixin; also called by `fsm_llm.meta.design` |
| `conditions.py` | `compile_when`, `ConditionError(BuilderError)` | anchor D-002 (plan 276ef57a) |
| `roles.py` | `compile_role`, `compile_roles`, `ROLE_SPEC_FIELDS`; re-exports `check_role_name` | pure functions; anchor D-018 (plan 32019baf) |
| `specs.py` | `_FSMSpec`, `_WorkflowSpec`, `_AgentSpec`, `_SPEC_MODELS`, `_given`, `_shape_errors` | `StrictStr`, `extra="ignore"` |
| `names.py` | `_S` states, `_K` context keys, `_TYPE_VALUES` | |
| `surface.py` | `_MetaBuilderSurface` | mypy only, runtime no-op |

## Public interface

- `MetaBuilderAgent(config: MetaBuilderConfig | None = None, *, registry: ExecutableRegistry | None = None, allow_executables: Iterable[str] = (), roles: RoleFacts | None = None, **api_kwargs)`
  - `api_kwargs` go to `API.from_definition` (`llm_interface=`, call kwargs such as `seed`).
  - `TypeError` for `model`, `temperature`, `max_tokens`, `timeout_seconds`, for each name in `agent._UNREAD`, for a non-None `context=`, for a `config` that is not a `MetaBuilderConfig`, and for keywords refused by `fsm_llm.agents.outcome.reject_misplaced_kwargs`.
  - `MetaBuilderError` when an `allow_executables` id is no workflow target.
- `run(task: str, initial_context=None, *, artifact_type: ArtifactType | str | None = None) -> MetaBuilderResult`. `initial_context` is accepted for the agent call shape and not read; the start context is the hints from `_turn_hints` plus `artifact_type`. Raises `ValueError` (unknown type), `BuilderError` (first call failed or the reply handler raised), `MetaValidationError` (final outcome `malformed`).
- `async arun(...)`: `aoffload(self.run, ...)`.
- `start(initial_message: str = "", *, artifact_type=None) -> str`: canned welcome for `""`, else a collect turn with `build_requested=False`. `MetaBuilderError` if already started or the type is unknown.
- `send(message: str) -> str`: `MetaBuilderError` if not started, already complete, or past `config.max_turns`.
- `is_complete() -> bool`: `_result` is set, or the conversation is in `done`.
- `get_result() -> MetaBuilderResult` (`MetaBuilderError` before completion), `get_draft() -> MetaDraft | None` (deep-copied artifact), `get_internal_state() -> dict`, `run_interactive() -> MetaBuilderResult`.
- `stage_hook: Callable[[int, int], None] | None`: called before each build call with `(round, max_repair_rounds)`; round 0 is the first build.
- Module functions used by `fsm_llm.meta.design`: `judge.judge_reply(...) -> Verdict`, `judge.repair_text(...) -> str`, `conditions.compile_when(when) -> dict`.

## Data shapes

- Outcomes (`MetaBuildOutcome`): `valid`, `invalid`, `malformed`, `repair`. `repair` is an FSM with no errors but warnings worth a round, produced only while `REPAIR_OPEN` is true; it takes the failure edge and counts as valid in results.
- FSM reply spec: `{name, description, persona, states: [{state_id, description, purpose, extraction_instructions, response_instructions, required_context_keys, role}], transitions: [{from_state, target_state, description, when: {key, op, value}}], roles}`. The first accepted state is the initial state.
- Workflow reply spec: `{name, description, steps: [{id, run, reads}]}`; a missing `id` becomes `step_<i>`, `reads` defaults to `"input"`.
- Agent reply spec: `{name, description, extends, task_template, options}`.
- `when` ops (`META_WHEN_OPS`): `==`, `!=`, `>`, `>=`, `<`, `<=`, `in` (comma list), `exists` (no value, no `logic`). Ordered ops need a plain decimal number. Value cap `MetaDefaults.MAX_WHEN_VALUE_CHARS` (200).
- Edge priorities assigned by code: the n-th gated edge of a source gets `n * GATED_PRIORITY_STEP` (10), an ungated edge `FALLBACK_PRIORITY` (900). Ungated edges from one source to more than one target are an assembly error.
- Role spec keys: `name`, `persona`, `instructions`, `model`, `context_scope` (`read_keys` only). At most `MAX_ROLES` (8) roles and `MAX_ROLE_READ_KEYS` (20) keys. `model` must be a connection name of the operator's `RoleFacts`.
- A failed build step is recorded as `build_reply = {"kind": META_BUILD_CALL_FAILED, "text": ..., "calls": []}`.

## Invariants and constraints

- Session state lives in the conversation context and FSM state. On the agent: only the `API`, conversation id, `_result` and `_turn_count`. Do not mirror a builder, artifact type or completion flag in Python (D-035).
- Model output must not make `_judge_build_reply` raise. Every refused item of an FSM reply becomes an error line, never a silent drop (D-003).
- `check_fsm(catalog=roles)` is the one check of an assembled FSM, and `judge_reply` and `repair_text` must get the same `roles` (D-004). Check warnings never invalidate a build.
- The model writes `{key, op, value}` only. Do not accept raw JsonLogic or widen the op list without a new decision (D-002).
- Repair uses the existing `build_failed -> build` edge from `_build_loop`. Do not add a state or edge, a round counter on the agent, or a retry after an outage (D-016). If a later round ends `invalid` or `malformed`, the last `repair`-outcome build is restored.
- `_write_build_request` clears every key in `META_BUILD_OUTPUT_KEYS` on entry: core skips an llm state whose result key is set.
- A failed build step is routed to `build_failed` by recording the failure as the result and advancing. Do not leave the conversation in `build` and do not use `set_conversation_state` (D-023).
- A valid build written back after a broken repair round completes the session through `_result`, even though the FSM is in `build_failed` (D-076).
- The build prompt sentence (`META_BUILD_PROMPT`) is appended to the returned collect reply, not to stored history (D-025).
- A negation blocks a build phrase only when it governs it: right before it, filler words allowed (D-044).
- With `roles=None` a reply's `roles` and each state's `role` are never read, and prompts, schema and output stay as they are without roles. `role` and `roles` in `specs.py` are typed `Any` on purpose. Role text with control characters is refused, not stripped (D-018).
- Without an injected `llm_interface`, `_create_api` passes `timeout=config.timeout_seconds` to the `API`, and a `timeout=` keyword given to `MetaBuilderAgent` (not refused) overrides it. With an injected `llm_interface`, the config timeout is not added.

## Dependencies

- `fsm_llm` (`API`), `fsm_llm.context.clear_keys_delta`, `fsm_llm.handlers.HandlerExecutionError`, `fsm_llm.engine.api.helpers.llm_settings_for`, `fsm_llm.aio.aoffload`, `fsm_llm.llm.json_extraction.extract_json_from_text`, `fsm_llm.text.strip_unsafe_text`, `fsm_llm.logging`.
- `fsm_llm.core`: `codes.Status`, `definitions.LLMResponseError`, `definitions.role.Role`, `verify.check.check_fsm` and `with_fix`, `verify.roles.RoleFacts` and `read_facts`.
- `fsm_llm.engine.executables.ExecutableRegistry` for workflow targets and agent base patterns.
- `fsm_llm.agents`: `definitions.config_for_interface`, `outcome.reject_misplaced_kwargs`.
- Siblings in `fsm_llm.meta`: `builders`, `builders.fsm`, `builders.executables`, `constants`, `definition`, `definitions`, `exceptions`, `output`, `prompts`.
- External: `pydantic`.
- Import contracts in `.importlinter`: `meta-builder-imports-no-pattern` (no `fsm_llm.meta.design`, no `fsm_llm.meta.cli`, none of the listed `fsm_llm.agents` modules) and `meta-builder-mixins-do-not-import-the-shell` (`assembly`, `handlers`, `hints`, `judge`, `names`, `results`, `runs`, `session`, `specs` and `surface` of this package do not import `agent`; modules outside the package may, and `fsm_llm.meta.executable` and `fsm_llm.monitor.server.routes_builder` do).

## Failure modes

- Provider outage on the first build call: `BuilderError` chained from `LLMResponseError` from `run`; from `send`, a failed-build reply with the session open.
- Outage or handler failure in a repair round: the loop stops and the outputs of the previous judged build are written back.
- Schema echo or wrong-typed field: outcome `malformed`; `run` raises `MetaValidationError(errors=...)` when that is the final outcome (after repair rounds and any restore of an earlier `repair` build), `send` lists the errors.
- Empty or unparseable reply: assembles nothing, outcome `invalid`; as the final outcome `run` returns a result with `is_valid` False and does not raise.
- Outage on a collect reply: the turn is rolled back and `_collect_fallback` returns a canned reply ending with `META_BUILD_PROMPT`.
- `HandlerExecutionError` from the build step is re-raised as `BuilderError`.

## Working here

- Read the `# DECISION` anchors next to the code before changing it.
- A private name is imported from its defining module (`fsm_llm.meta.builder.hints._normalize_message`). A patch aims at the module that performs the lookup (`fsm_llm.meta.builder.handlers.API`), never the package. Loguru records are named after the module.
- A method one mixin calls on another is declared in `surface.py`.
- `_turn_hints` resets `repair_history` to `[]` on every user turn, so a repair history never outlives the turn that began it.
- `_build_loop` writes `_repair_open` (`REPAIR_OPEN`) before each build call; the judge reads it as `repair_open`.
- Build-request bytes are pinned by `tests/fixtures/builder_prompt_bytes.json`.
- State names, context keys, trigger words and caps are edited in `fsm_llm/meta/constants.py`; states and edges in `fsm_llm/meta/definition.py`.
- The docstring of `handlers.py` says "four handlers"; `_create_api` registers two (`meta_build_entry`, `meta_build_reply`).
- From the repository root: `.venv/bin/python -m pytest tests/test_fsm_llm_meta/` (tests of the Builder page are in `tests/test_fsm_llm_monitor/`), `make lint`, `make type-check`, `make lint-imports`.
