# core/verify

Path: `src/fsm_llm/core/verify`
Purpose: Static verification of FSM definitions and executable envelopes: validator, data-flow and liveness analyses, `check_fsm`, model-origin gates, role and team rules, file upgrades, and the `fsm-llm-validate` CLI.

## Scope

- In: everything that judges or rewrites a definition document without running it. No module here calls a model or executes anything from a document.
- Out: the pydantic models and the loader (`fsm_llm.core.definitions`, `fsm_llm.core.loaders`), state-kind specs (`fsm_llm.core.state_kinds`), the runtime of a turn (`fsm_llm.engine`), synthesis gate G5 itself (`fsm_llm.synthesis.policy`, which imports predicates from here), file libraries (`fsm_llm.core.fsm_library`, `fsm_llm.core.executable_library`).
- Core layer: modules here import no engine module and no `synthesis`.

## Architecture

```mermaid
flowchart TD
    cli[cli.main] --> VF[validate_fsm_from_file]
    cli --> UP[upgrade.upgrade_fsm_file / upgrade_executable_file]
    cli --> LE[executable.load_executable]
    VF --> V[validator.FSMValidator]
    V --> S[structure.StructureMixin]
    V --> G[graph.GraphMixin]
    G --> F[flow.strongly_connected_components]
    CF[check.check_fsm] --> V
    CF --> FA[flow.analyze_data_flow + analyze_liveness]
    CF --> R[roles: unused_role_findings, catalog_findings]
    CF --> T[team.team_findings]
    CE[check.check_executable] --> LE
    CE --> R
    CE --> T
    LE --> V
    LE --> FA
    LE --> EP[executable_pattern]
    LE --> EM[executable_model V7]
    EG[eval_gate.judge_eval_graph] --> EM
    EG --> KP[key_positions]
    EG --> CF
    EM --> KP
    RF[role_file.read_role_file] --> R
```

`FSMValidator.validate()` stages: (0) pydantic schema, then a well-typedness gate on the raw dicts, (1) structure (stops on any error), (2-3) terminal states, required keys, handler-only keys, kind lints, unknown keys, schema versions, `transition_classification` keys, (4-6) complexity, cycles and traps, shortest paths. A template document is expanded and a 4.x `completion` field is read as `llm` in `__init__`, before any stage.

## Key files

| File | Role | Notes |
| --- | --- | --- |
| `__init__.py` | Public re-exports of validator and FSM upgrade | `import fsm_llm` loads this package; keep executable modules out of it |
| `validator.py` | `FSMValidator`, `validate_fsm_from_file` | Pydantic error types on an allow-list become errors, unknown types stay warnings |
| `structure.py` | `StructureMixin`, `NO_GATING_EDGE` | Reads raw dicts; uses `or []` for optional lists (a dump holds `None`) |
| `graph.py` | `GraphMixin` | Cycle search capped by `MAX_REPORTED_CYCLES` = 100 and `MAX_CYCLE_SEARCH_STEPS` = 200_000; all searches iterative |
| `result.py` | `FSMValidationResult`, private `_Finding` | `_add` keeps a structured record beside each line; errors and warnings are logged as added |
| `flow.py` | `analyze_data_flow`, `analyze_liveness`, `declared_available`, `strongly_connected_components`, `FlowFinding` | Pure, no logging, never raises on a loaded definition |
| `check.py` | `check_fsm`, `check_executable`, `CheckReport`, `CheckFinding`, `with_fix`, `REPAIR_LINE_CHARS` | Also holds the lint rules `_rules`, `_pass_through`, `_narration`, `_redundant_gates` |
| `roles.py` | `RoleFacts`, `ToolFacts`, `read_facts`, `catalog_findings`, `unused_role_findings` | Imports `CheckFinding` from `check`, so `check` imports it lazily |
| `role_file.py` | `read_role_file`, `read_role_document`, `read_connection_records`, `RoleFile`, `ConnectionRecord` | File cap `ROLE_FILE_MAX_BYTES` = 256 KiB; refusals never echo a value |
| `team.py` | `team_findings` | Imports `CheckFinding` from `check`; lazily imported by `check` |
| `executable.py` | `load_executable`, `_load_executable` | Steps tagged `schema`, `body`, `variables`, `inputs`, `contract`, `names`, `model`; lazy module |
| `executable_model.py` | V7 (`_model_problems`) and the predicates shared with G5 and the eval gate | `refused_key_kinds`, `document_refusals`, `state_claim_refusals`, `setting_refusals`, `declared_names`, `unwritable_forms`, `expression_reads`, `MODEL_SETTING_KEYS`, `LLM_SETTING_KEYS` |
| `executable_pattern.py` | Pattern-only rules: `build_instances`, `hitl_problems`, `hole_text_problems`, `template_problems`, `model_problems`, `TEXT_KEYS` | Pure functions returning problem lines |
| `key_positions.py` | `key_uses`, `form_written_keys`, `Position`, `Kind`, `KeyUse` | The one walker of where a raw state names a context key; policy stays with each caller |
| `eval_gate.py` | `read_graph_value`, `judge_eval_graph`, `GraphValue`, `GraphVerdict`, `EVAL_OFF_LIST` | Only place a `call.eval` graph value becomes a runnable definition; verdict cache under a lock |
| `upgrade.py` | `upgrade_fsm_file`, `upgrade_executable_file`, `convert_envelope`, `UpgradeResult` | The one reader of 1.x executable documents; `import fsm_llm` loads it, so converter-only imports are inside functions |
| `cli.py` | `main(fsm_path, upgrade=False)`, `main_cli()` | Console script `fsm-llm-validate` (`pyproject.toml`); also called by `fsm-llm` in `fsm_llm/__main__.py` |

## Public interface

- `FSMValidator(fsm_data: dict).validate() -> FSMValidationResult`
- `validate_fsm_from_file(json_file: str) -> FSMValidationResult`: captures read and parse failures in the result.
- `check_fsm(data, *, inputs=(), catalog=None, options=None) -> CheckReport`: never raises for a document; a malformed `catalog` raises `ValueError`. `options` are template options.
- `check_executable(doc, *, allow=None, bases=None, resolver=None, origin="model", catalog=None) -> CheckReport`. Note the default origin is `"model"`.
- `load_executable(data, *, variables=None, resolver=None, origin="operator", allow=None, bases=None, base_unavailable=False) -> (ExecutableEnvelope | None, FSMValidationResult)`. Envelope is `None` when invalid. `origin` other than `operator` or `model`, or `base_unavailable` with `origin="model"`, raises `ValueError`. `resolver` is `Callable[[category, name], bool]` with categories `tools`, `callables`, `executables`.
- `analyze_data_flow(definition, *, inputs=(), return_keys=(), require_guaranteed_return_keys=True) -> list[FlowFinding]`
- `analyze_liveness(definition, *, inputs=(), max_turns=40) -> list[FlowFinding]`
- `declared_available(definition, inputs=()) -> dict[str, frozenset[str]]`
- `read_graph_value(value) -> GraphValue | str` (a str is a refusal code: `not-a-graph`, `too-large`, `too-deep`).
- `judge_eval_graph(value: GraphValue, *, allow, inputs=()) -> GraphVerdict` (`codes` empty and `definition` set on success).
- `upgrade_fsm_file(path: str) -> UpgradeResult`, `upgrade_executable_file(path: str) -> UpgradeResult`: never raise; `refusal is not None` means an asked upgrade was not done.
- `convert_envelope(document) -> dict`: pure; raises `ExecutableDocumentError` with `problems`.
- `read_facts(source) -> RoleFacts`, `RoleFacts.from_catalog / from_dict / from_json / allow_list / facts`.
- `read_role_file(path) -> RoleFile`: an `OSError` on stat, open or read, a non-regular file, and the size, UTF-8, JSON and record-rule refusals are one `ValueError` starting `role file:`. Not every failure has that form (the module docstring says it does): only `OSError` is caught around `os.stat` and `open`, so a path with a NUL byte raises a plain `ValueError('embedded null byte')` and a `str` path with a lone surrogate raises `UnicodeEncodeError`; a connection `temperature` that is an integer too large for a float raises `OverflowError` (from `math.isfinite` in `_number`, also through `read_role_document` and `read_connection_records`), which is not a `ValueError`. `RoleFacts.from_json` calls it and raises the same.

CLI: `fsm-llm-validate --fsm PATH [-f PATH] [--upgrade]`. JSON report on stdout, logs on stderr. A file whose `schema` header is `fsm-llm/executable` takes the executable path; anything else the FSM path. Exit 0 only when valid and no upgrade was refused.

## Data shapes

- `FSMValidationResult`: `fsm_name`, `is_valid`, `errors`, `warnings`, `info`; `as_dict()` has these five keys.
- `CheckFinding(severity, code, state, message, fix="", role="", subject="")`; `state` is `""` for a document-level finding.
- `CheckReport(fsm_name, findings, info)`: `errors`, `warnings`, `load_errors`, `is_valid`, `needs_repair`, `as_dict()`, `as_verdict()` (adds `check`), `repair_text(cap=2000)`.
- `FlowFinding(analysis, code, state, message)`, `analysis` is `"data-flow"` or `"liveness"`.
- Catalog facts: `{"connections": [...], "tools": {name: {"requires_approval", "read_only", "open_world"}}, "approvals": {name: "flagged" | "policy" | "none"}}`.
- Role file: top-level `connections`, `tools`, `approvals`. A connection takes `model` (required), `temperature` (0 to 2), `max_tokens`, `api_base`, `api_key_env`. A tool entry must state `requires_approval`.

Finding codes of `check_fsm`:

| Source | Errors | Warnings |
| --- | --- | --- |
| validator | `schema` (error types), `structure`, `not-an-object` | `validator-warning`, `ungated-key`, `schema` (unknown pydantic types) |
| data flow | `undeclared-read`, `undeclared-input`, `unresolvable-read` | `bulk-extraction`, `return-key-undeclared`, `return-key-not-guaranteed` (the last two need `return_keys`, which `check_fsm` does not pass) |
| liveness | `trap`, `cycle-no-exit`, `shadowed-edge`, `permanent-tie` | `path-exceeds-budget` |
| lint (`check.py`) | none | `hollow-state`, `negation-operands`, `silent-state`, `pass-through-gate`, `narration-state`, `redundant-gate` |
| roles | `role-connection-unknown`, `role-tool-unknown`, `role-approval-unknown`, `role-flagged-tool-no-approval`, `role-approval-without-tools` | `unused-role`, `role-side-effect-unapproved`, `role-taint` |
| team | `team-unknown-member` | `wait-unsent-notice`, `spawn-unjoined` |

## Invariants and constraints

- `FSMValidator.validate()` is never stricter than the loader (`FSMDefinition(**data)`). New stricter rules go in `check.py`, `roles.py` or `team.py`. In `_validate_pydantic_schema`, keep the `else` branch that downgrades unknown pydantic error types to warnings.
- `validate()` calls neither `analyze_data_flow` nor `analyze_liveness`.
- `load_errors` excludes `_CHECK_ONLY_ERRORS` (the flow errors plus `team-unknown-member`). It is the save gate for a hand-written FSM; do not make a flow error refuse a save.
- `_NOT_REPAIRED` (`path-exceeds-budget`, `ungated-key`, `narration-state`, `role-taint`) is excluded from `repair_text` and `needs_repair`.
- Finding text may quote model-authored names. `CheckReport.repair_text` (control-stripped, defanged) is the only way it should reach a prompt. Executable verdict lines are capped by `capped_line`.
- V7 refuses on both claims and body content. Claim refusals (`_model_problems` in `executable_model.py`): `requires.tools` `"some"`; `requires.tools` `"none"` beside declared body tools, or written on a preset (`extends`); any `requires.tools`, `callables` or `executables` name not on the allow-list; any `lifecycle` other than `draft`.
- A claim never lifts or skips a body refusal, and there is no early return on a claim: body tools and call targets are judged against the allow-list whatever `requires` says, and a call target must be on `allow["executables"]` and in `requires.executables`. A preset is judged as written (no body is passed to V7) and its base must be on `allow["executables"]`.
- A predicate shared by V7, G5 and the eval gate lives once in `executable_model.py`; where a raw state names a key lives once in `key_positions.py`. Add a new key-naming field to `key_positions.Position` and `key_uses`, then decide in each gate whether it is judged (`_V7_POSITIONS`, `_V7_NAMED_POSITIONS`, `eval_gate._JUDGED`, `synthesis/policy.py`).
- A model never writes `parallel`, `wait`, `synthesize`, roles, a state `role`, `origin`, template syntax or a persona.
- `judge_eval_graph`: judge raw keys before loading; never expand a template; refusal codes hold no model text; the cache key includes digest, allow-list and inputs; an analysis that raised returns `("check",)` and is not cached.
- Pattern bodies: the `hitl` capability and a `call` state whose `set` has `approval_required: true` must appear together, judged on template and instances. A free-text string option (no `enum`) may not sit under a key in `TEXT_KEYS`.
- A 1.x executable document is converted only by `upgrade.convert_envelope` behind `--upgrade`; `load_executable` refuses it in one line. Do not add a second 1.x reader.
- `upgrade_fsm_file` writes only when the file loads as an `FSMDefinition`, declares a version `N.M` with 4.0 <= v < `SCHEMA_VERSION_DEFAULT`, has no `template` header and nests at most 256 levels. The upgraded result must load before the write. Writes go through `fileio.atomic_write` with the file mode kept. Nothing is printed to stdout.
- Graph walks are iterative (a long chain or deep data must not hit the recursion limit).
- `executable.py`, `executable_model.py`, `executable_pattern.py`, `eval_gate.py` are lazy: `import fsm_llm` and `fsm-llm-validate` on an FSM file must not load the executable loader.
- `role_file.py`: a key is never stored in the file, a refusal never echoes a value, and a request must never supply the file.
- `RoleFacts` with `host=False` (`allow_list()`) makes `catalog_findings` return `[]`. `read_facts` re-validates a hand-built `RoleFacts`.

## Dependencies

- `fsm_llm.core.definitions` (models, JsonLogic read helpers, `reachable_from`, schema versions, template expansion, executable envelope models), `fsm_llm.core.loaders` (`expand_if_template`, `read_json_object`), `fsm_llm.core.state_kinds` (`kind_of`, `KINDS`, `raw_kinds`, kind lint hooks), `fsm_llm.core.codes`.
- Kernel: `fsm_llm.constants` (`has_internal_prefix`, `is_forbidden_context_entry`), `fsm_llm.text` (`safe_text`, `capped_line`, `capped_lines`, `shown`), `fsm_llm.fileio` (`atomic_write`), `fsm_llm.logging`.
- `fsm_llm.security.shape_data` (credential value prefixes, in `role_file.py`).
- External: `pydantic` (`ValidationError`, `BaseModel`).

Callers include `fsm_llm.__init__`, `fsm_llm.__main__`, `engine/api/eval_run.py`, `engine/api/helpers.py`, `engine/executables/registry.py`, `meta/`, `monitor/server/`, `synthesis/`, `reasoning/executables.py`.

## Failure modes

- Invalid documents are results, not exceptions: `FSMValidationResult`, `CheckReport`, `GraphVerdict` or `UpgradeResult.refusal`.
- `ValueError` is raised for host bugs: malformed catalog facts or `catalog=`, a malformed role file (except the `OverflowError` of a huge integer `temperature`), a bad `origin` to `load_executable`.
- `ExecutableDocumentError` is raised by `convert_envelope` and caught by `upgrade_executable_file`.
- A template that does not expand is one error starting `Template expansion failed`.
- `strongly_connected_components` raises `KeyError` for a successor that is not a node.
- A preset with no `bases` is a `[schema]` error, except with `base_unavailable=True` (CLI), which gives one INFO line and checks no further.

## Working here

- Read the `# DECISION plan-.../D-NNN` comments next to the code you change; they state what not to do.
- New lint rule over a loaded FSM: add it to `check_fsm` in `check.py` (or `roles.py` / `team.py`), pick a code, decide error vs warning and whether it belongs in `_FLOW_ERRORS`, `_CHECK_ONLY_ERRORS` or `_NOT_REPAIRED`, and give it a `fix` if a repair loop should act on it. `narration-state` and `redundant-gate` have corpus tests over `examples/` in `tests/test_fsm_llm/test_check_fsm.py`.
- New model-origin refusal: add the predicate to `executable_model.py` so V7 and G5 share it, and check whether `eval_gate._state_codes` needs it too.
- New string field read by a prompt: consider adding it to `executable_pattern.TEXT_KEYS`.
- Keep `src` modules under 800 physical lines.
- Run tests from the repository root with the project venv:

```bash
.venv/bin/python -m pytest tests/test_fsm_llm/test_check_fsm.py tests/test_fsm_llm/test_check_executable.py
.venv/bin/python -m pytest tests/test_fsm_llm/test_validator_unit.py tests/test_fsm_llm/test_flow_analysis.py
.venv/bin/python -m pytest tests/test_fsm_llm/test_executable_load.py tests/test_fsm_llm/test_upgrade_executable.py
.venv/bin/python -m pytest tests/test_fsm_llm/test_call_eval.py tests/test_fsm_llm/test_call_eval_refusals.py tests/test_fsm_llm/test_model_key_positions.py
.venv/bin/python -m pytest tests/test_fsm_llm/test_role_check.py tests/test_fsm_llm/test_role_catalog_rules.py tests/test_fsm_llm/test_role_facts.py tests/test_fsm_llm/test_team_checks.py
make lint && make type-check && make lint-imports
```
