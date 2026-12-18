# fsm_llm.synthesis

Path: `src/fsm_llm/synthesis`
Purpose: Runtime FSM synthesis, a subpackage of the `llm-fsm` distribution: a model compiles a goal into a finite state machine (FSM), gates judge it, a content-addressed library stores it, and a host conversation runs it as an evaluated graph.

## Scope

- Here: the compile document (`documents/compile.json`) and its private tools, gates G1 to G6b, the G5 policy, the procedure library, `SynthesisRegistry` (the host entry point) and six public graph and library tools.
- Gate names: G1 load, G2 structure, G3 data flow, G4 liveness, G5 policy allow-list, G6a dead edges, G6b bounded simulation, G7 approval.
- Not here: the `synthesize` state field and its expansion (`src/fsm_llm/core/definitions/synthesize_form.py`), G3 and G4 algorithms (`src/fsm_llm/core/verify/flow.py`), the `call.eval` gate (`src/fsm_llm/core/verify/eval_gate.py`), frame programs (`src/fsm_llm/engine/kinds/frames.py`), the generic `Simulator` (`fsm_llm.simulation`), any provider module, any CLI, any bench.
- Imported by name (`from fsm_llm.synthesis import SynthesisRegistry`); `import fsm_llm` does not load it. Extra `synthesis = []` (no third-party deps). `documents/*.json` ships as package data.
- A pre-registered bench of this package was run and was INCONCLUSIVE on all three blocks; the script was deleted (the 16 reference tasks live on in `tests/test_fsm_llm_synthesis/reference_tasks.py`). Do not write in a doc that synthesis helps.

## Architecture

The loader expands a host state `S` with a `synthesize` field into `S` (call `synthesis.compile`), `S__run` (call with `eval` on the returned graph, empty allow-list, `max_steps` 40), `S__count` (sets the author's result key, calls tool `synthesis_record_run`) and `S__done` (clears helper keys, carries the author's edges). This package serves `synthesis.compile` and `synthesis_record_run`.

```mermaid
flowchart TD
    reuse[reuse: compile_reuse] -- hit --> done[done: ok]
    reuse -- refused --> refused[refused: failed]
    reuse -- miss --> prompt[prompt: compile_prompt]
    prompt --> write[write: llm plain call]
    write --> judge[judge: compile_judge]
    judge -- gates fail, attempts left --> repair[repair: record codes]
    repair --> write
    judge -- gates fail, none left --> exhausted[exhausted: compile_failed]
    judge -- pass, simulator given --> simulate[simulate: compile_simulate]
    judge -- pass, no simulator --> review[review: compile_review]
    simulate -- passed --> review
    simulate -- failed --> simrep[sim_repair: compile_repair]
    simrep -- round left --> repair
    simrep -- bound spent or incomplete --> exhausted
    simulate -- unable, outage included --> unsim[unsimulated: not_simulated]
    review -- refused --> refused
    review -- needs approval --> approve[approve: approve_procedure, flagged]
    approve -- denied or no reviewer --> unapproved[unapproved: failed]
    approve -- granted --> store[store: compile_store]
    review -- no approval needed --> store
    store -- refused --> refused
    store -- ok --> done
```

Call failures route to `failed_library` (reuse, review, store), `failed_compile` (prompt, judge, sim_repair), `unsimulated` (simulate) or `unapproved` (approve). `refused` and `unapproved` take their reported reason from the tool result (`host._outcome`).

```mermaid
stateDiagram-v2
    [*] --> draft: put(lifecycle=draft)
    [*] --> verified: put(lifecycle=verified)
    draft --> verified: verify / ensure_verified
    verified --> trusted: approve(by) or record_run with trust_after_successes
    draft --> deprecated: deprecate
    verified --> deprecated: deprecate
    trusted --> deprecated: deprecate (keep_trusted=True leaves it)
    deprecated --> [*]
```

## Key files

| File | Role | Notes |
| --- | --- | --- |
| `host.py` | `SynthesisRegistry`, `Obtained`, `_CompileFrame` | Target resolver for `synthesis.compile` and its frame program; registers `synthesis_record_run` on the tool registry; `admits_graph_value` |
| `documents/compile.json` | The compile as a `template` FSM document | Options `max_tokens`, `attempts` (1 + `max_repair_rounds`), `simulate`, `sim_rounds`, filled by `host._document` |
| `compile_primitives.py` | The 8 private tools of the document, `checked_request` | `compile_reuse`, `compile_prompt`, `compile_judge`, `compile_repair`, `compile_simulate`, `compile_review`, `approve_procedure` (flagged), `compile_store`. One `_Run` per compile holds the simulated and approved digests in memory |
| `reply.py` | `_judge`, `normalise_extraction`, `_repair_brackets`, `_parser_detail` | One model reply to one `GateReport`; synchronous, no model call |
| `prompts.py` | `system_prompt`, `compile_messages`, `repair_message`, `goal_block`, `reference_block`, `EXAMPLE_FSM` | System prompt is built from the policy only |
| `policy.py` | `SynthesisPolicy`, `PolicyFinding`, `check_policy` (G5), `needs_approval` | Pure, no LLM, no I/O, no logging. Shared predicates come from `core/verify/executable_model.py`, name positions from `core/verify/key_positions.py` |
| `gates.py` | `run_gates`, `verify_stored`, `GateReport`, `GateFinding`, `GATES`, `simulated` | `repair_text` is the only way a finding reaches a prompt |
| `dryrun.py` | `analyze_dryrun` (G6a), `edge_witnesses`, `fallback_witness` | Runs the real `TransitionEvaluator` over a bounded value pool |
| `simulation.py` | `run_g6b`, `SimulationReport`, `happy_path`, `checked_roles` | G6b over a `fsm_llm.simulation.Simulator` |
| `library.py` | `FSMLibrary`, `LibraryRecord`, `LibraryMatch`, `digest_of`, `stored_goal` | File store through `fsm_llm.core.fsm_library` helpers |
| `procedures.py` | `admission`, `lifecycle_reason`, `procedure_source` | The one check before a procedure is stored or served; source factory for an `ExecutableRegistry` |
| `primitives.py`, `primitive_support.py` | `create_graph_tools` and its helpers | Tools `graph_check`, `graph_patch`, `graph_simulate`, `library_search`, `library_get`, `library_put` for a host's own `call` states |
| `results.py` | `synthesis_run_result` | Reads the result dict into a core `RunResult`; never changes the dict |
| `constants.py` | Caps, lifecycle names, untrusted labels, `RESULT_CONTEXT_KEY` | Synthesis names live here, not in `fsm_llm/constants.py` |
| `exceptions.py` | `SynthesisError`, `SynthesisRefusedError`, `LibraryError` | Rooted at `FSMError` |
| `__init__.py`, `__version__.py` | Static `__all__`; version re-exported from `fsm_llm` | |

## Public interface

`__all__`: `FSMLibrary`, `GateFinding`, `GateReport`, `LibraryError`, `LibraryMatch`, `LibraryRecord`, `Obtained`, `PolicyFinding`, `SimulationReport`, `SynthesisError`, `SynthesisPolicy`, `SynthesisRefusedError`, `SynthesisRegistry`, `analyze_dryrun`, `check_policy`, `create_graph_tools`, `digest_of`, `needs_approval`, `procedure_source`, `run_g6b`, `run_gates`, `synthesis_run_result`, `verify_stored`.

- `SynthesisRegistry(llm=None, *, model=None, library=None, policy=None, reviewer=None, embed=None, simulator=None, targets=None, tools=None)`. At most one of `llm` and `model` (`ValueError`). With neither, a compile frame speaks on the host `API`'s interface.
  - `api_options() -> {"targets": self, "tools": self.tools}` for `API(...)`.
  - `drive(api, conversation_id) -> list[str]`: advance while a synthesize state or the compile document is on top; returns non-empty replies.
  - `obtain(goal, *, inputs=(), return_keys, min_lifecycle="verified") -> Obtained`; `aobtain` is the async body. Needs `llm=` or `model=`.
  - `admits_graph_value(result_key, data, digest) -> bool`: True for a value this registry handed out, or for any value when `policy.require_approval` is False.
  - `reviewer(request) -> bool` is wrapped in `HumanInTheLoop(approval_callback=...)`. The host `API`'s approver is never used for a compile.
- `Obtained(digest, data, version, rounds=())`, property `.definition`.
- `run_gates(data, policy, *, inputs=(), return_keys=()) -> GateReport` and `verify_stored(definition, policy, *, inputs=(), return_keys=())`. Neither raises. `GateReport{findings, definition, data, skipped}`, `.passed`, `.verdicts`, `.repair_text(cap=2000)`.
- `check_policy(data, policy) -> list[PolicyFinding]`; `needs_approval(data, policy) -> bool` (policy flag or an `llm` state listing tools).
- `analyze_dryrun(definition, *, inputs=()) -> list[FlowFinding]`.
- `run_g6b(simulator, definition, *, goal, inputs, return_keys, policy) -> SimulationReport{findings, scenarios, overall, happy, generated, calls, roles}`.
- `FSMLibrary(path)`: `get_record`, `get_definition`, `put(definition, *, goal, inputs_required, return_keys, synthesizing_model="", gates_passed=(), approved_by=None, lifecycle="draft", parent=None, parent_run=None, repair=None, replay=None)`, `verify`, `ensure_verified`, `approve(digest, by)`, `deprecate(digest, *, keep_trusted=False)`, `record_run(digest, success, *, trust_after_successes=None)`, `search(goal, *, inputs_available, return_keys, tools_allowed, min_lifecycle, embed=None, top_k=3)`, `near_misses(...)` (same arguments, `top_k=1`: records refused only for key names).
- `create_graph_tools(*, library, policy=None, simulator=None, embed=None, approve_put=False, verified_put=False) -> list[ToolDefinition]`. One call keeps one simulation-round counter; build one per run. A failure is a value `{"status": "failed", "reason": ...}`; a malformed argument raises `ToolArgumentError`.
- `procedure_source(library, *, policy=None) -> Callable[[], Iterator[dict]]`: envelope documents with id `procedure.<first 12 of the digest>`.
- `synthesis_run_result(result: Mapping) -> RunResult`; `TypeError` for a non-mapping, `ValueError` for an unknown status or reason.

Not exported, import from the module: `happy_path`, `edge_witnesses`, `admission`, `simulated`, `GATES`, `goal_block`, `EXAMPLE_FSM`, the constants.

## Data shapes

- `SynthesisPolicy` (frozen, validated at construction, never clamped). Defaults: `max_states=12`, `max_transitions_per_state=6`, `max_fields_per_state=10`, `max_text_chars=600`, `max_repair_rounds=3` (min 0), `max_turns=40`, `max_compile_tokens=8192`, `max_synthesis_seconds=300`, `max_sim_turns=12`, `sim_trials=2`, `max_simulation_seconds=300`, `max_simulation_calls=400`, `max_simulation_rounds=2`, `min_pass_rate=0.5`, `reuse_min_score=0.8`, `trust_after_successes=None`, `allowed_tools=frozenset()`, `allowed_executables=frozenset()`, `require_approval=False`, `require_simulation=False`, `allow_classification=False`.
- Host result value (`synthesize.result_key`, default `synthesis_result`): `{status, procedure_id, version, reason}`; `status` is `ok|failed|aborted`, `reason` a `core.codes.Reason` value or `None`. Edges read it; it is a wire contract.
- `LibraryRecord` (frozen, `extra="forbid"`): `digest`, `name`, `version` (`major.minor`), `lifecycle`, `signature{inputs_required, return_keys, tools_used}`, `provenance{synthesizing_model, goal, parent_run, gates_passed, approved_by, parent, created_at, repair, replay}` (exactly these keys; goal capped at 500 chars), `stats{runs, successes}`.
- Library layout: `definitions/<sha256>.json`, `records/<sha256>.json`. Digest is `definition_canonical(definition)[0]`.
- Scenario: `{kind, turns}`; kinds `happy` plus generated `missing_info`, `correction`, `off_topic`, `adversarial`; at most 6 generated, 12 turns, 300 chars per turn. `happy` and `correction` must end with every return key; the others only if they ended.
- Finding codes:
  - G1: pydantic error types, `not-loadable`, `reply-truncated`, `reply-malformed`, `reply-not-json-object`.
  - G2: `structure`.
  - G3, G4: codes of `analyze_data_flow` and `analyze_liveness` in `core/verify/flow.py`.
  - G5: `too-many-states`, `too-many-transitions`, `too-many-fields`, `text-too-long`, `unknown-key`, `persona-set`, `roles-set`, `role-set`, `reserved-key`, `internal-key`, `secret-key`, `control-text`, `priority-reserved`, `priority-type`, `model-setting`, `llm-setting`, `regex-pattern`, `completion-tool-not-allowed`, `nested-synthesize`, `origin-set`, `template-set`, `handler-only-key`, `call-state`, `call-setting`, `call-key`, `bad-shape`.
  - G6a: `edge-unfireable`, `terminal-unreachable`, `negation-operands`.
  - G6b: `happy-path-failing`, `pass-rate-low`, `simulation-incomplete`, `no-progress`.
- `GATES = ("G1", "G2", "G3", "G4", "G5", "G6a")`; a simulated record adds `"G6b"` to `gates_passed`.

## Invariants and constraints

Gates and policy
- Gate order is fixed: G1; G2, G3, G4, G6a only if G1 loaded; G5 always, on the raw dict. Do not stop at the first failing gate. Do not make G2 stricter than the loader.
- G5 is an allow-list over the raw compile and only gets stricter. A compile may not set a persona, roles, a state role, an origin, a template, classification `model`/`prompt_config`, a regex `pattern`, an llm call setting, a `parallel` or `wait` state, a `call` that evaluates, spawns, hands over history or reads its inputs as a string, or a nested `synthesize`. A `call` state may name only an executable id in `policy.allowed_executables` (empty by default); any other target is `call-state`. A priority must be a real `int` of 1 or more.
- G5 admits a listed `call` state, and `procedures.admission` admits a `call` state whose targets are all in `policy.allowed_executables` (the same list G5 reads); a `call` that evaluates a graph, names no target or names an unlisted one, and every `llm`, `parallel` or `wait` state, stay refused (`completion_unsupported`). A compile that fails admission never stores. The graph tools (`library_put`) judge with `run_gates` only.
- There is no abort state. A procedure stored by an older version with the removed abort state fails `priority-reserved` and is skipped and recompiled. Do not add the state back or make that rule lenient.
- Predicates G5 shares with the model-origin executable check live once in `core/verify/executable_model.py`; edit them there.
- G6a judges only the fragment in `dryrun._judge`; anything else is unknown and counts as firing. Do not widen it to arithmetic or string ordering, do not trim the value pool. `fallback_witness` only feeds the G6b happy path and never a G6a verdict.
- G6b expectations are owned by the gate (`simulation._passes`); a generated scenario carries only kind and turns. The happy path is built from the definition. Bounds are read between turns.
- A judge that is not distinct from the strong model is refused before the first model request (`checked_roles`), and a required simulation with no simulator is refused by `compile_reuse` on a miss.

Compile
- A reply cut off at `max_tokens` is a failed round and is never parsed.
- `_repair_brackets` runs only when no JSON object was found and the reply is not cut; it only changes the kind of a wrong closer. Every gate still judges the result.
- `normalise_extraction` runs before the gates, so the stored and hashed definition is the normalised one. It never touches `logic`.
- A provider outage in the `write` state (the strong model's call) raises to the host with no retry; `obtain` re-raises it as `SynthesisError` chained from `LLMResponseError`.
- A provider outage in the G6b step does not raise out of the compile: a failed scenario writer means no generated scenarios, and `compile_simulate` catches the `SynthesisError` that `run_g6b` raises when every trial errored and returns `outcome: unable` (the compile ends `failed/not_simulated`). `graph_simulate` returns the same outage as the value `failed/provider_error`.
- `GateReport.repair_text` defangs model text. Fixed ASCII notes (the operator list, `_KEY_NAME_NOTE`, `_MISSING_NOTE`, `_VALUE_GATE_NOTE`) are never defanged. The operator list is built from `fsm_llm.constants.ALLOWED_JSONLOGIC_OPERATIONS`; do not hand-copy it.
- `policy.allow_classification` only adds `CLASSIFICATION_RULE` to the system prompt; G5 does not read it.
- A compile frame (`host._open`) has `max_steps = 20 + 6 * (1 + max_repair_rounds)` and `max_seconds = max_synthesis_seconds`; the states `approve` and `store` are exempt from the seconds budget. `obtain` runs it with `dwell_steps=None`.
- `compile_review` refuses a digest already stored as `deprecated` (`lifecycle_too_low`) before the approver is asked; nothing leaves `deprecated`.

Untrusted text
- The goal reaches the strong model and the scenario writer only through `prompts.goal_block` (one defanged line, 2000 chars, fixed begin and end lines). The system prompt holds no caller text.
- A near miss is shown to the strong model as valid compact JSON in a code fence under `PROCEDURE_UNTRUSTED_LABEL`, in the user turn only, not defanged and not cut (over `REFERENCE_CHARS` = 6000 it is not shown). Never remap or reuse it.
- Text shown to a reviewer starts with `APPROVAL_UNTRUSTED_LABEL`. A stored goal, name or definition returned by the graph tools carries `PROCEDURE_UNTRUSTED_LABEL` (`library_search` returns the stored goal, defanged and cut to 200 chars).
- Tool results do carry untrusted text: `compile_prompt` returns messages holding the fenced goal, `compile_judge` and `compile_repair` return messages holding the model's reply, `compile_review` returns a review text holding the goal. Treat these as data.
- G6b findings and the outage `SynthesisError` of `run_g6b` hold no scenario turn, reply or provider text; keep it so. A `LibraryError` for a corrupt file quotes the validation error, which can contain file content.
- Never put synthesized text into a tool description, `instructions`, persona or state instruction.

Approval, reuse, library
- Approval fails closed. The approval of a compile is the fact that the flagged `approve_procedure` body ran in this compile's private tools; `compile_store` checks that set. Do not move it into a context key, record or call input, and do not unflag the tool.
- Reuse does not need equal key names. `FSMLibrary._rank` admits a record whose required inputs are a subset of the available inputs, whose return keys are a superset of the requested ones and whose tools are within `policy.allowed_tools`. When the stored signature differs from the request, `_Run._hit` requires `admission` to pass under both. `near_misses` returns the records that fail the key-name test.
- A stored hit that the current policy needs approved and whose record has no approver is skipped. The reviewer is not re-asked for a hit.
- Reuse threshold: embedder cosine against `policy.reuse_min_score`; the word score reuses only at 1.0. Never apply one threshold to both scales.
- `require_simulation` binds every path that serves a stored procedure; use `gates.simulated` through `procedures.admission`.
- `admission` refuses a procedure holding a state of a kind with `supported_in_procedure` false, except a `call` whose targets are all in `policy.allowed_executables` (reason `completion_unsupported` otherwise); it is the first check, before lifecycle, G6b record, `verify_stored` and approval.
- `synthesis_record_run` counts only an `ok` or `failed` run of a value this registry handed out, once per handout; never an `aborted` or `run_lost` run. After a restart the registry has handed out nothing.
- `library_put` stores a `draft` unless the host gave `approve_put` (flagged) or `verified_put`; it never sets `trusted` and never skips the gates.
- `procedure_source` never offers a `draft` or `deprecated` record and never puts the stored goal or name into the document.
- A repaired child (`repair` provenance set) is never trusted by run count, only by `approve`.
- Library writes are atomic, mode 0600, confined to the root; one `threading.Lock` per `FSMLibrary` around each read-modify-write. A corrupt file is never overwritten. Lifecycle edges are the table `_EDGES`.

## Dependencies

- `fsm_llm.core`: definitions and errors, `core.codes` (`Reason`, `Status`), `core.results`, `core.state_kinds`, `core.transition_evaluator`, `core.expressions`, `core.verify` (`FSMValidator`, `flow`, `check`, `eval_gate`, `executable_model`, `key_positions`), `core.visualize` (the approval diagram), `core.fsm_library` (store helpers, `LibraryFailure`).
- `fsm_llm.engine`: `API` (in `obtain`), `engine.kinds.frames`, `engine.kinds.targets`.
- `fsm_llm.llm`: `LLMInterface`, `LiteLLMInterface` (built only for `SynthesisRegistry(model=)`), `EmbedTextsFn`, `cosine_similarity`, `json_extraction`.
- `fsm_llm.tools`, `fsm_llm.policy` (`HumanInTheLoop`), `fsm_llm.runtime` (`to_jsonable`, `filter_context`), `fsm_llm.okf` (text helpers), `fsm_llm.simulation`.
- Kernel: `fsm_llm.aio`, `fsm_llm.constants`, `fsm_llm.logging`, `fsm_llm.text`.
- No `fsm_llm.agents`, no `fsm_llm.eval`, no `litellm` import. External: `pydantic`.

## Failure modes

- `SynthesisError(FSMError)`: bad policy value, bad argument, a compile that never passed (`details["rounds"]`), a failed strong model call or spent budget in `obtain`, and a direct `run_g6b` call where every trial errored.
- `SynthesisRefusedError(message, code, details=None)`: branch on `code` (a `Reason` value or `judge_not_distinct`), never the message.
- `LibraryError(SynthesisError, LibraryFailure)`: unreadable, corrupt, mismatched digest, unknown digest, illegal lifecycle edge, symlink or escape. A human fixes a corrupt file.
- `ValueError`: bad goal or key names in `checked_request` (before any model call); `llm` and `model` together; `obtain` on a registry with neither.
- In a compile frame: a `LibraryError` in `compile_reuse` or `compile_store` routes to `failed/library_error`; a spent frame budget ends `aborted/budget_spent`; a frame whose program is gone after a restart, resume or fork ends `failed/run_lost`.
- A stored hit that fails admission is skipped with a WARNING; a compile follows when no other match is served. A library that cannot give a near miss logs a WARNING and compiles without one. `record_run` failing after a run is a WARNING.
- Two processes on one library directory: last writer wins on `stats`.

## Working here

- Tests: `.venv/bin/python -m pytest tests/test_fsm_llm_synthesis -q`. Offline; `conftest.py` blocks the network and the strong model is scripted.
- Lint and types: `.venv/bin/python -m ruff check src/fsm_llm/synthesis tests/test_fsm_llm_synthesis`, `.venv/bin/python -m ruff format --check src/fsm_llm/synthesis tests/test_fsm_llm_synthesis`, `make type-check`.
- Read the `# DECISION plan-<id>/D-NNN` anchors before editing nearby (they are in most modules here); they state what not to do. Keep them when moving code.
- New gate finding: add it to `run_gates` in the fixed order with a test where it fails a compile; keep it model-free unless it is G6b.
- New policy field: validate it in `SynthesisPolicy.__post_init__` (integers through `_INT_LIMITS`) and add a reader in the same change.
- New reason code: a member of `fsm_llm.core.codes.Reason`.
- New export: add it to the static `__all__`; the public API snapshot (`make api-snapshot`) changes with it.
- A change to a compile tool's inputs or returns must be made in `compile_primitives.py` and `documents/compile.json` together.
- `EXAMPLE_FSM` in `prompts.py` must keep passing `run_gates` with `EXAMPLE_INPUTS` and `EXAMPLE_RETURN_KEYS`.
- Do not add a stall watch here: `run_until_terminal(dwell_steps=)` owns that rule.
- No emoji and no em dash in text written here.
