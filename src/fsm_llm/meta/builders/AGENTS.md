# fsm_llm.meta.builders

Path: `src/fsm_llm/meta/builders`
Purpose: artifact profiles of the FSM-LLM meta-builder: an incremental FSM builder, and a compiler plus checker for workflow and agent executable documents.

## Scope

- In: deterministic assembly and checking of what a model proposes. `fsm.py` builds an `FSMDefinition` dict; `executables.py` compiles a compact spec into an executable document (header `schema: "fsm-llm/executable"`, `schema_version: "2.0"`).
- Out: model calls, prompts, reply parsing, the repair loop, `when`-gate compilation, role compilation, the CLI, saving and the design chat. Those live in the sibling modules of `src/fsm_llm/meta/` (`builder/`, `prompts.py`, `cli.py`, `output.py`, `design/`).
- Nothing here makes a model call or writes a file.

## Architecture

```mermaid
flowchart TD
    subgraph fsm[fsm.py]
        M[add_state / update_state / add_transition / set_role] --> A[_apply_extraction]
        M --> D[to_dict]
        D --> V[validate_complete: FSMDefinition + reachability]
        V -->|no errors| B[build: deep copy]
        V -->|errors| E[BuildError]
    end
    subgraph ex[executables.py]
        R[ExecutableRegistry] --> WT[workflow_targets]
        R --> AB[agent_bases]
        WT --> AW[assemble_workflow]
        AB --> AA[assemble_agent]
        AW --> S[_step per reply item] --> CW[compile_workflow -> call_chain]
        AA --> CA[compile_agent]
        CW --> C[check_document -> check_executable, origin model]
        CA --> C
        C --> DR["(errors, Draft)"]
    end
```

The two modules do not import each other (contract `meta-builders-modules-are-independent` in `.importlinter`).

## Key files

| File | Role | Notes |
| --- | --- | --- |
| `__init__.py` | Re-exports `FSMArtifactBuilder` | Static `__all__` with that one name; everything else is imported from its module |
| `fsm.py` | `FSMArtifactBuilder`, `check_context_key`, `check_role_name`, `FIELD_EXTRACTION_CLAUSE`, `FIELD_NULL_SENTENCE`, private `_field_extractions` | The only module here that logs. Within 50 lines of the repo's 800-line module cap: split in a pure-move commit before adding code |
| `executables.py` | `Target`, `Draft`, allow-list functions, `compile_*`, `assemble_*`, `check_document`, `default_registry`, `answer_key` | Module docstring is the interface contract; keep it in step with changes |

## Public interface

### `fsm.py`

- `check_context_key(key: object) -> str`: stripped name; `BuilderError` unless it is an ASCII identifier of at most `MetaDefaults.MAX_KEY_CHARS` (64), not internal-prefixed and not secret-looking.
- `check_role_name(name: object) -> str`: stripped name; `BuilderError` unless `core.definitions.role.is_role_name` accepts it.
- `FSMArtifactBuilder()`:
  - Every mutator returns the builder (fluent) and records soft warnings for `take_warnings()`.
  - `set_overview(name, description, persona=None)`
  - `add_state(state_id, description, purpose, extraction_instructions=None, response_instructions=None, required_context_keys=None, role=None)`: an existing id is overwritten (warning, transitions reset); the first state becomes initial; `role` must already be in `roles`.
  - `update_state(state_id, **fields)`: allowed fields are `description`, `purpose`, `extraction_instructions`, `response_instructions`, `required_context_keys`. Unknown fields and `None` values are ignored with a warning.
  - `add_transition(from_state, target_state, description, priority=MetaDefaults.DEFAULT_PRIORITY, conditions=None)`: both states must exist. `conditions` are stored as given.
  - `remove_state(state_id)` (also drops edges into it; clears the initial state if it was that one), `remove_transition(from_state, target_state)` (all edges to that target). Missing items are no-ops.
  - `set_initial_state(state_id)`, `set_role(name, role: dict)` (at most `MetaDefaults.MAX_ROLES` = 8 names; validated by `Role.model_validate`).
  - `take_warnings() -> list[str]` returns and clears.
  - `to_dict()`, `build()` (deep copy; `BuildError` with `errors=` if incomplete).
  - `validate_partial() -> list[str]`, `validate_complete() -> list[str]` (non-raising).
  - `get_missing_fields() -> list[str]`, `get_progress() -> BuildProgress`, `get_summary(detail_level="full") -> str` (`minimal`, `standard`, anything else is `full`).
  - Attributes: `name`, `description`, `persona`, `initial_state`, `states`; property `roles`.

### `executables.py`

- `Target(id: str, takes: str, description: str)`: for a workflow target `takes` is its one input name; for an agent base it is the caller-settable options as `name=default`, comma separated.
- `default_registry() -> ExecutableRegistry`: a new registry after `load_sources()`.
- `workflow_targets(registry, only=()) -> tuple[Target, ...]`: exactly one input, no callables, not conversational, not in `_DENIED` (`orchestrator`, `meta_builder`), `requires.tools` is `"none"` or `[]`, and `resolve_target` gives a frame with a `program` or an `answer_key`.
- `agent_bases(registry, only=()) -> tuple[Target, ...]`: kind `pattern` with an envelope, the one input `task`, variables a subset of `agents.pattern_inputs.DERIVED_VARIABLES`, not in `_DENIED` or `_NOT_BASES` (`adapt`, `self_consistency`, `parallel_react`), no callables, not conversational.
- Both raise `ValueError` when a non-empty `only` names an id that does not qualify.
- `bases_lookup(registry) -> Callable[[str], Any]`: pattern id to envelope, else `None`. Passed as `bases=` to the loader and checker.
- `answer_key(step_id: str) -> str`: `executable_<step_id>_answer`.
- `compile_workflow(name, description, steps, takes) -> dict`: `steps` are `{id, run, reads}`; `takes` maps a target id to its input name (default `INPUT_KEY` = `"text"`).
- `compile_agent(name, description, extends, task_template, options) -> dict`
- `check_document(doc, ids, lookup=None) -> CheckReport`: `check_executable` with `allow={"executables": ids, "callables": [], "tools": []}` (origin `model` is its default).
- `assemble_workflow(name, description, steps: Iterable[tuple[id, run, reads]], targets) -> tuple[list[str], Draft]`
- `assemble_agent(name, description, extends, task_template, options, bases, lookup) -> tuple[list[str], Draft]`

## Data shapes

- FSM `to_dict()`: `{name, description, initial_state, version, states}` plus `persona` and `roles` only when set. `version` is the default of `FSMDefinition`. Unset name and description render as `unnamed_fsm` and `No description`.
- A `field_extractions` entry: `{field_name, field_type, extraction_instructions}`. `field_type` is `bool` when an edge of the state compares the key with `==` or `!=` to true or false, else `str`. The text is `Extract the '<key>' field. <text> <FIELD_EXTRACTION_CLAUSE> <FIELD_NULL_SENTENCE>`; `<text>` is cut at 4000 characters, and each fixed sentence is skipped when the text already says it.
- Workflow document: header (`schema`, `schema_version`, `id`, `name`, `description`), `contract {inputs: ["text"], outputs: [answer key of the last step]}`, `requires {tools: "none", executables: sorted targets}`, `body.fsm` from `core.definitions.call_chain.call_chain`: one silent `call` state per step (inputs read through expressions, `on_failure` `failed`, result key `step_<n>_result`), an `ok` edge at priority 100 to the next step (the last one to `done`) and a `failed` or `aborted` edge at priority 200 to `failed`; the `failed` state exists only when there is a step. The document `id` is `_slug(name)` (lower case, runs of other characters become `_`, at most 64 characters, `executable` when empty); `name` is cut at 128 characters.
- A step reading one source gets that key as is. A step reading several gets one text of parts labelled `Original request` (for `input`) and `Result of step <id>`.
- Agent document: header, `contract {inputs: ["task"], input_templates: {task: <text>}}`, `body {extends, options}` (`options` omitted when empty), no `requires`. `AGENT_CLOSING` is appended to the task text once, only if the result fits `MAX_TEMPLATE_CHARS` (2000).
- `Draft(document: dict, errors: list[str], progress: BuildProgress, summary: str, review: str)`. For workflow and agent, `summary` and `review` are the same text. `Draft.errors` is what keeps the document from loading; the first element of the `assemble_*` return is the list of refused items (steps, an unknown base, a nameless option). Callers must read both.

## Invariants and constraints

- `# DECISION` anchors in both files state what not to do. Read the one next to the code before editing it.
- A state with keys (required keys, or failing that the `requires_context_keys` of its edges) carries `field_extractions` and no state-level `extraction_instructions` (D-044). `_apply_extraction` re-derives this after every mutation that can change keys or edges. A state written into `states` by hand, with no recorded text, is left untouched.
- Mutators raise `BuilderError` at call time only for unusable arguments (D-005 of plan 89b03f61); other validation belongs in `validate_complete()` and `build()`.
- `_warnings`, `_extraction_text` and `roles` are lazy per-instance properties stored in `__dict__`, so a subclass may skip `super().__init__()`. Do not make them class-level containers.
- A build with no role writes no `roles` key.
- Code, not the model, writes keys, document id, contract and requirements (D-039). The id is `_slug(name)`.
- Step ids and sources go through `_step_name` and the `safe_name` grammar (D-077): a valid id is lower case, an identifier, and not `input`, `done` or `failed`. Labels in joined input text are code's words, never the model's (D-071).
- An agent base must declare only variables in `DERIVED_VARIABLES` (D-040); passing the V1 to V7 checks alone does not make a base usable.
- `compile_workflow` and `compile_agent` return a dict for any strings and leave judging it to `check_document`.
- A patch in a test aims at the module that performs the lookup (for example `fsm_llm.meta.builders.executables.check_document`), never at the package.

## Dependencies

- `fsm_llm.core.definitions` (`FSMDefinition`, `BuildError`, `Role`, `reachable_from`, `ASCII_IDENTIFIER_PATTERN`), `core.definitions.role`, `core.definitions.call_chain`, `core.definitions.schema`.
- `fsm_llm.core.verify.check` (`check_executable`, `CheckReport`), `fsm_llm.core.fsm_library` (`safe_name`, `LibraryError`), `fsm_llm.engine.executables` (`ExecutableRegistry`).
- `fsm_llm.agents.pattern_inputs` (`DERIVED_OPTIONS`, `DERIVED_VARIABLES`), `fsm_llm.constants` (key filters), `fsm_llm.text` (`safe_text`), `fsm_llm.logging`.
- `fsm_llm.meta.constants`, `fsm_llm.meta.definitions`, `fsm_llm.meta.exceptions`.
- External: `pydantic` (`ValidationError`, in `fsm.py`).
- Forbidden by `.importlinter` (`meta-builders-imports-no-pattern`), among others: `fsm_llm.agents.agent`, `fsm_llm.meta.builder`, `fsm_llm.meta.design`, `fsm_llm.meta.prompts`, `fsm_llm.meta.output`, `fsm_llm.meta.cli`.

## Failure modes

- `BuilderError(message, action=...)` (a `MetaBuilderError` and a core `BuildError`): bad state id, missing state, bad context key, bad or unknown role, too many roles.
- `BuildError(..., errors=[...])` from `FSMArtifactBuilder.build()`.
- `assemble_workflow` catches `BuilderError` per step, records `Step #<i> '<id>': <message>` and continues; later steps that read the refused step are refused in turn.
- `assemble_agent` records an unknown base (and clears it, only when the allowed list is non-empty) and an option with an empty name; a missing base, a missing task text or a task text without `{{request}}` goes into `Draft.errors`, and in that case `check_document` is not run.
- `ValueError` from `workflow_targets` / `agent_bases` for a non-qualifying id in `only`.

## Working here

- Name and key rules have one home each: `check_context_key` and `check_role_name` in `fsm.py`. `meta/builder/conditions.py`, `meta/builder/roles.py` and `meta/builder/assembly.py` import them; do not copy them.
- `check_role_name` stays in `fsm.py`: moving it to `meta/builder/roles.py` would create an import cycle.
- `meta/design/decompile_read.py` reads back what `_field_extractions` writes, and `meta/design/decompile.py` reads the workflow and agent document shapes. Change them together with any change to the generated shape.
- Callers of `executables.py` outside this package (all paths under `src/fsm_llm/`). Check them before changing a signature or name:
  - Top level: `run_cli.py` and `runner.py` (`default_registry`, `bases_lookup`; `runner.py` imports it inside a function).
  - `monitor/`: `pipeline.py`, `server/routes_fsm.py`, `instance_manager/pipeline.py` (`answer_key`), `instance_manager/registry.py` (`default_registry`).
  - `meta/`: `prompts.py`, `cli.py`.
  - `meta/builder/`: `assembly.py`, `handlers.py`, `judge.py` (`Draft`, `Target`), and `surface.py` (imports `Target` only under `TYPE_CHECKING`).
  - `meta/design/`: `ops.py`, `ops_fsm.py`, `ops_roles.py`, `ops_documents.py`, `checks.py`, `editlane.py`, `save_port.py`, `decompile.py`, `decompile_read.py`.
- Callers of `fsm.py` outside this package: `FSMArtifactBuilder` through the package, in `meta/__init__.py` and `meta/builder/assembly.py`; `check_context_key` and `check_role_name` in `meta/builder/assembly.py`, `conditions.py`, `roles.py`; `meta/design/decompile_read.py` (also reads what `_field_extractions` writes).
- Generated text can reach a build-request or document byte pinned by tests (`tests/fixtures/builder_prompt_bytes.json`).
- Run from the repo root with the project virtualenv:

```bash
.venv/bin/python -m pytest tests/test_fsm_llm_meta/test_builders.py tests/test_fsm_llm_meta/test_builders_elaborate.py tests/test_fsm_llm_meta/test_field_extractions.py tests/test_fsm_llm_meta/test_document_profiles.py tests/test_fsm_llm_meta/test_workflow_reads.py
.venv/bin/python -m pytest tests/test_fsm_llm_meta/
make lint
make type-check
make lint-imports
```
