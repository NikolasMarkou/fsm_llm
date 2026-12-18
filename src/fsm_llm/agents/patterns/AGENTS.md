# fsm_llm.agents patterns

Path: `src/fsm_llm/agents/patterns`
Purpose: The shipped agent pattern files: one `fsm-llm/executable` 2.0 JSON document per built-in pattern or preset, run by `fsm_llm.agents.Agent` on the FSM engine of the `fsm_llm` package.

## Scope

- In: JSON data only, 19 files. Graph templates (states, edges, prompts, `set`, `call`, `parallel`, `llm` forms), typed options, named variants, the `agent` block, and five presets that `extends` `react`.
- Not here: any Python. The loader is `src/fsm_llm/agents/pattern_files.py`; instantiation is `agents/pattern_inputs.py`; graph runs are `agents/pattern_graph.py`; the private tools the files call are `agents/pattern_primitives.py` and its step modules; per-pattern keywords and facts are `agents/pattern_specs.py`; the envelope models are `src/fsm_llm/core/definitions/executable*.py`.
- Not here either: team documents (`agents/teams/*.json`).
- No file binds a handler.
- Terms: a "pattern" is a graph template with options; a "preset" is a file whose `body.extends` names another pattern; a "variant" is a named list of JSON patch ops applied to the graph before expansion; a "private tool" is a Python step a `call` or `parallel` state applies by name and no model can choose.

## Architecture

```mermaid
flowchart TD
    O["pattern_files.PATTERN_ORDER"] --> L["load_envelope(name)\nparse + load_executable, cached\npresets flattened"]
    F["patterns/NAME.json"] --> L
    L --> I["pattern_inputs.pattern_fsm\nderive variants, options, text variables"]
    I --> X["expand template\n$ / $each / {{variables}}"]
    X --> D["concrete FSM definition, version 5.0"]
    D --> R["Agent: FsmInstance.arun\ntools and approver via pattern_graph"]
    P["pattern_primitives.primitive_registry\nprivate tools"] --> R
    R --> V["RunResult\nanswer_keys / success_keys / evidence_keys"]
```

ReAct graph (`react.json`, default variant):

```mermaid
stateDiagram-v2
    [*] --> start
    start --> think
    think --> conclude: terminate with evidence or budget spent
    think --> select
    select --> premature: no tool, first turn, wants to stop
    select --> no_tool: no usable tool
    select --> run_tool: tool of the run
    no_tool --> stalled: streak >= 3
    no_tool --> warn
    no_tool --> note
    run_tool --> tool_ran: ok
    run_tool --> call_failed: failed or aborted
    call_failed --> tool_ran: tool ran and failed
    call_failed --> denied: approval_denied
    call_failed --> refused: did not run
    tool_ran --> recorded
    recorded --> think
    premature --> think
    warn --> think
    note --> think
    denied --> think
    refused --> think
    stalled --> conclude
    conclude --> done_stalled
    conclude --> done_forced
    conclude --> done_ok
```

The states `premature`, `stalled`, `warn`, `note`, `recorded`, `denied` and `refused` share one pair of edges (`loop_edges`): to `conclude` (priority 1) when `should_terminate` is true with `observation_count` above 0, or `max_iterations_reached` is true; else to `think` (priority 900). In `reflexion.json` the second edge goes to `evaluate`, except `denied`, which has its own edges and returns to `think`. `reflexion` adds `evaluate` (to `conclude` or `reflect`), `reflect` and `remember`, which loops back to `think`.

## Key files

| File | Loop (states) | Options (defaults) | Variants | Private or host targets |
| --- | --- | --- | --- | --- |
| `react.json` | graph above | `tools`, `max_iterations` 5, `context_keys`, `classification`, `schema_field_names`, `tool_intents`, `reflect_every_n` 3 | `approval`, `classification`, `memory`, `memory_verify`, `reflect`, `structured`, `verify` | agent's tools; `memory_recall`, `memory_remember` (memory); `verify_answer` (verify) |
| `reflexion.json` | react loop plus `evaluate`, `reflect`, `remember` | `tools`, `max_iterations` 5, `max_reflections` 3, `context_keys` | `approval`, `structured` | agent's tools |
| `parallel_react.json` | `start`, `think`, `select`, `act` (parallel map over `batch`), `record`, `recorded`, `conclude`, `done_ok`, `done_forced` | `tool_targets`, `max_iterations` 5, `max_parallel` 4, `context_keys`, `schema_field_names` | `structured` | agent's tools; `parallel_react_record` |
| `rewoo.json` | `plan_all`, `execute_plans`, `solve`; `plan_cut` ends `failed` | `context_keys`, `max_iterations` 10 | none | `rewoo_execute` |
| `plan_execute.json` | `plan`, `describe_step`, `execute_step`, `check_result`, `recorded`, `replan`, `check_failed`, `synthesize` | `max_replans` 2 | `without_tools` | `plan_execute_describe`, `plan_execute_check` |
| `native_fc.json` | `call_model` (llm), `run_tools`, `force_final` (llm), `run_forced`, `repair` (llm), `check_repair`, `conclude` | `tool_schemas`, `forced_tools`, `force_final_tool`, `without_force_final`, `without_repair` | `without_force_final`, `without_repair` | `native_fc_turn`, `native_fc_forced`, `native_fc_repair` |
| `orchestrator.json` | `orchestrate`, `delegate`, `collect`, `synthesize` | `context_keys` `["worker_results"]`, `max_workers` 5, `max_iterations` 10 | none | `orchestrator_delegate` |
| `adapt.json` | `attempt`, `assess`, `decompose`, `run_subtasks`, `combine` | `context_keys`, `max_depth` 3, `depth` 0 | none | `adapt_subtasks` |
| `self_consistency.json` | `start`, `sample_all` (parallel map over `temperatures`), `vote`, `done` | `temperatures` (5 values, 0.5 to 1.0), `max_workers` 1 | none | `self_consistency_sample`, `self_consistency_vote` |
| `debate.json` | `propose`, `critique`, `counter`, `position`, `judge`, `record`, `conclude`, `failed` | `max_rounds` 3, `context_keys`; `agent.step_budget` 7 | none | `debate_position` (`agents/debate_position.py`) |
| `maker_checker.json` | `make`, `check`, `revise`, `output` | `cap` false, `max_revisions` 3, `quality_threshold` 0.7, `max_iterations` 10; `agent.step_budget` 1, `judged` | `cap` (selected by the boolean option `cap`) | none (no call state) |
| `evaluator_optimizer.json` | `generate`, `evaluate`, `judge`, `refine`, `output` | `max_refinements` 3, `evaluator` `"evaluator"`, `evaluation_context_keys`, `max_iterations` 10, `context_keys`; `agent.step_budget` 2, `judged` | none | host tool named by `evaluator` (`agents/host_tools.py`) |
| `prompt_chain.json` | `step_N` per step, one gate state per gated step, `output`, all from `$each` over `chain_states` | `steps`, `max_iterations` 6, `validation_context_keys`, `context_keys`, derived `chain_states`/`chain_gates`/`chain_output`; `agent.step_budget` 2 | none | host gate tools named by each step's `gate` |
| `swarm.json` | `pick`, one `member_<name>` call state per member, `done`, `member_failed`, `over_limit`, `unknown_member` | `members` (max 32), `entry`, `max_handoffs` 5; `agent.step_budget` 40; `roles` table built from members with a `role` | none | `m.target` of each member, resolved in the host's `targets` |
| `verified_react.json` | preset of `react` | `max_iterations` 10, `max_verify_retries` 1 | inherited | as `react` |
| `auto_memory.json` | preset of `react` | `max_iterations` 10, `recall_k` 3, `recall_min_score` 0.25, `auto_remember` true, `remember_only_on_success` false | inherited | as `react` |
| `code-review.json` | preset of `react` | `temperature` 0.3, `max_iterations` 5; input template over `language`, `code` | inherited | as `react` |
| `summarize.json` | preset of `react` | `temperature` 0.3, `max_iterations` 3; input template over `num_points`, `text` | inherited | as `react` |
| `data-extraction.json` | preset of `react` | `temperature` 0.1, `max_iterations` 3; input template over `fields`, `text` | inherited | as `react` |

## Public interface

The files are read only through `fsm_llm.agents.pattern_files` (`__all__` of three names):

- `PATTERN_ORDER: tuple[str, ...]` the 19 ids served, in registry order. The one id list of the built-in files.
- `load_document(name: str) -> dict[str, Any]` deep copy of the parsed file. `KeyError` for a name not in the tuple.
- `load_envelope(name: str) -> ExecutableEnvelope` loaded and checked envelope, presets flattened, cached and shared (do not mutate). Raises `ExecutableError` for a shipped file that does not load.

Consumers reach a pattern by id: `fsm_llm.agents.create_agent(pattern, tools=None, *, registry=None, **settings)` and `builtin_executables()` in `agents/executables.py`.

## Data shapes

Top level of a full file: `schema` `"fsm-llm/executable"`, `schema_version` `"2.0"`, `id` (equals the file stem), `name`, `description`, `contract` (`inputs` `["task"]`, `outputs` `[]`), `requires` (`tools`: `"some"` or `"none"`, `callables`), `capabilities`, `lifecycle` `"builtin"`, `variables` (names of the `{{...}}` text variables the file needs), `body`. Presets omit most of these; they keep `schema`, `schema_version`, `id`, `name`, `description` and `lifecycle`, may add `contract.input_templates` and `metadata.category`, and have no `requires`.

- `requires.tools` is `"some"` in `react`, `reflexion`, `parallel_react`, `rewoo` and `native_fc`, and `"none"` in the other full files. `capabilities` is `["tools", "hitl"]` in `react` and `reflexion`, `["tools"]` in `parallel_react`, `rewoo` and `native_fc`, empty elsewhere.
- `requires.callables` names what the host must pass: `tools` (the tool-taking files and `evaluator_optimizer`), `maker_instructions` and `checker_instructions` (`maker_checker`), `chain` (`prompt_chain`), `targets` (`swarm`).

`body`:

- `fsm` or `extends` (never both), `options_schema`, `options`, `variants`, `agent`.
- `fsm.template.id` is `<pattern>_graph`; `pattern_specs.spec_of` finds a pattern's Python-side facts by that name.
- `variants`: name to a list of JSON patch ops (`add`, `replace`, `remove`) applied to `body.fsm` before expansion.
- `agent`: `answer_keys`, `success_keys`, `evidence_keys`, `judged`, `context_seed` (public scalars or lists of scalars), `step_budget` (engine steps of the dearest loop turn). `react`, `reflexion`, `parallel_react` and the presets have no `agent` block in the file.

Shared context keys used across files: `task`, `observations`, `agent_trace`, `iteration_count`, `max_iterations_reached`, `observation_count`, `should_terminate`, `forced_stop_reason`, `agent_feedback`, `refused_actions`, and the form records `call_result` and `parallel_result`.

`forced_stop_reason` values written by these files: `stalled` (`react`, `reflexion`), `forced_pass` (`debate`, `evaluator_optimizer`, `maker_checker`, `reflexion`), `no_result` (`adapt`, `debate`, `orchestrator`, `plan_execute`), `gate_failed` (`prompt_chain`), `truncated` (`rewoo`), `verification_failed` (`react`). `native_fc` copies its `native_stop` into it.

## Invariants and constraints

- `PATTERN_ORDER` equals the set of `*.json` stems in this directory (`test_the_order_names_exactly_the_files_on_disk`).
- Canonical bytes: `json.dumps(doc, indent=2, ensure_ascii=True) + "\n"`, ASCII, LF. Non-ASCII text is written as `\u` escapes.
- `task` is the only contract input; description text never carries a task.
- JSON carries no `# DECISION` comment. Rules for these files are anchored in `agents/pattern_files.py` (plan a555dcfe D-015, plan e2f26d0e D-009) and held by `tests/test_fsm_llm_agents/test_pattern_shapes.py`. They include: an unconditional lowest-priority fallback edge, conclude on evidence, strict `===` flags, `any` for artifact fields, no `None` `context_keys`, no state-level bulk extraction call (the `classification` variant of `think` in `react` is the exception).
- The `approval` variant is selected by the agent's HITL predicate only. Never make an option select it. In `react` and `reflexion` it sets `approval_required` on `run_tool` and replaces the `conclude` instructions so a refused action is reported as not performed.
- In `react.json` and `reflexion.json`, `states` is produced by a one-item `$each` that binds `loop_edges`. Do not read `body.fsm["states"]` of these files, do not move the edges into options. Variant ops address `/$each/do/$value/<state>`.
- Variant ops address array elements by index (for example `/think/field_extractions/0` in `react` `classification`, `/states/run_tools/transitions/1` in `native_fc` `without_repair`, `memory_verify` removing `verify/transitions/2` twice). Reordering fields or transitions silently retargets them; check every variant of the file after a reorder.
- `plan_execute` `without_tools` removes `execute_step` field extractions 1 then 0 and makes the remaining `step_result` required. Keep `tool_name`, `tool_input`, `step_result` in that order.
- `max_iterations_reached` in the react family turns true at `visits.think >= max(1, max_iterations - 1)`.
- `rewoo` routes to `plan_cut` (priority 50) before execution when `_cut_off.fields` names `plan_blueprint`: a cut plan must run no tool.
- Terminal states that carry a `result` are removed by the `structured` variants of `react`, `reflexion` and `parallel_react`; there `conclude` becomes terminal so it can fill the output schema.
- Context keys a graph writes for itself are listed in the file's `handler_only_keys`; a caller's `initial_context` may not seed them. Add a new self-written flag to that list.

## Dependencies

- `fsm_llm.core.definitions` (envelope models, template expander, patch ops) and `fsm_llm.core.verify.executable.load_executable` for loading.
- `fsm_llm.agents`: private tool names must match the constants in `agents/pattern_primitives.py`, `agents/self_consistency_steps.py`, `agents/auto_memory_steps.py`, `agents/verify_steps.py` and `agents/debate_position.py`.
- `pyproject.toml` `[tool.setuptools.package-data]`: `"fsm_llm.agents" = ["patterns/*.json", "teams/*.json"]`.

## Failure modes

- A file that does not load raises `ExecutableError` from `load_envelope`, naming the file and up to five problems.
- Graph-level terminal results: `done_forced` in `react`, `reflexion`, `parallel_react` is `aborted/budget_spent`; `done_stalled` (`react`, `reflexion`) is `failed`; the `verify` variant's `failed_verification` is `failed`; `rewoo` `plan_cut` is `failed`; `debate` `failed` is `failed`; `swarm` `over_limit` is `failed/budget_spent`, `unknown_member` is `failed/unknown_target`, `member_failed` is `failed`.
- A failed private call usually routes on: `rewoo` goes to `solve`, `adapt` to `combine`, `orchestrator` to `synthesize`, `plan_execute` to `check_failed` then `synthesize`, `native_fc` to `conclude`, `debate` to `failed`, `self_consistency` to `vote` or `done`, `evaluator_optimizer` to `judge`.

## Working here

- New pattern or preset: add `NAME.json` with `id` `NAME`, add `NAME` to `PATTERN_ORDER`, and add a `PatternSpec` in `agents/pattern_specs.py` only if it needs Python-side facts (keywords, run outputs, verdict rules). A new private call target also needs its body in `agents/pattern_primitives.py`.
- After editing, run from the repo root:

```bash
.venv/bin/python -m pytest tests/test_fsm_llm_agents/test_pattern_files.py tests/test_fsm_llm_agents/test_pattern_shapes.py tests/test_fsm_llm_agents/test_shipped_pattern_findings.py
.venv/bin/python -m pytest tests/test_fsm_llm_agents/test_graph_pattern_bytes.py tests/test_fsm_llm_agents/test_pattern_request_bytes.py
```

- Each pattern also has its own suite, `tests/test_fsm_llm_agents/test_pattern_<name>.py` for most, plus `test_swarm_template.py`, `test_preset_files.py`, `test_preset_graphs.py` and `test_graph_mode_variants.py`.
- The byte tests compare what a pattern sends to the model against committed fixtures. Do not regenerate a fixture (`python -m tests.executables_corpus --write`) to make a failure go away; a difference means the pattern now sends something else.
- Write files canonically, for example by loading, editing the dict and dumping with `json.dumps(doc, indent=2, ensure_ascii=True) + "\n"`.
