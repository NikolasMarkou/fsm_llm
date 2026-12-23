# fsm_llm.reasoning strategies

Path: `src/fsm_llm/reasoning/strategies`
Purpose: Package data for `fsm_llm.reasoning` (the multi-strategy reasoning subpackage of the `fsm_llm` FSM-LLM framework): eleven `fsm-llm/executable` JSON envelopes (orchestrator, classifier, nine reasoning strategies) run by the core FSM engine.

## Scope

- In: FSM definitions, their prompts, envelope headers, and per-strategy declarations. JSON only.
- Not here: the loader (`../strategy_files.py`), the solve body (`../solving.py`), the private tools `reasoning_select`, `reasoning_validate`, `reasoning_calculate` (`../primitives.py`), the arithmetic evaluator (`../calculator.py`), registration as executables (`../executables.py`).
- Shipped through `[tool.setuptools.package-data]` `"fsm_llm.reasoning" = ["strategies/*.json"]` in `pyproject.toml`. Read with `importlib.resources`, never imported as code.

## Architecture

```mermaid
stateDiagram-v2
    [*] --> problem_analysis
    problem_analysis --> strategy_selection: problem_type and problem_components set
    strategy_selection --> classify
    classify --> select: call reasoning.classifier ok
    classify --> solve_failed: failed or aborted
    select --> record_selection: reasoning_select ok
    select --> solve_failed: failed or aborted
    record_selection --> execute_reasoning
    execute_reasoning --> synthesize_solution: call ok, failed or aborted
    synthesize_solution --> validate
    validate --> validate_refine: reasoning_validate ok
    validate --> solve_failed: failed or aborted
    validate_refine --> final_answer: validation_result or max_retries_reached
    validate_refine --> execute_reasoning: validation_result false, retries left
    final_answer --> [*]
    solve_failed --> [*]: result status failed
```

The diagram is `orchestrator.json`. `execute_reasoning` is a `call` with `choose.key` `classified_problem_type`, the nine `reasoning.<name>` ids as closed `targets` (plus `targets_from` `{"capability": "strategy"}`), and `fallback` `reasoning.analytical`. In a solve, Python fits the `targets` and the classifier intents to the eligible strategies; the file holds the shipped nine.

## Key files

| File | id | States in order | `solution_key` |
| --- | --- | --- | --- |
| `orchestrator.json` | `reasoning.solve` | problem_analysis, strategy_selection, classify, select, record_selection, execute_reasoning, synthesize_solution, validate, validate_refine, final_answer, solve_failed | none |
| `classifier.json` | `reasoning.classifier` | analyze_domain, analyze_structure, identify_reasoning_needs, recommend_strategy | none |
| `simple_calculator.json` | `reasoning.simple_calculator` | extract_elements, perform_calculation, record_calculation | `calculation_result` |
| `analytical.json` | `reasoning.analytical` | decompose, analyze_components, identify_patterns, integrate_findings | `integrated_analysis` |
| `deductive.json` | `reasoning.deductive` | identify_premises, apply_logic, derive_conclusion | `deductive_conclusion` |
| `inductive.json` | `reasoning.inductive` | gather_observations, identify_commonalities, form_hypothesis, test_generalization | `inductive_hypothesis` |
| `abductive.json` | `reasoning.abductive` | identify_observations, generate_hypotheses, evaluate_hypotheses, select_best_explanation | `best_explanation` |
| `analogical.json` | `reasoning.analogical` | define_target_problem, find_source_analogs, map_correspondences, transfer_insights, evaluate_analogy_fit | `analogical_solution` |
| `creative.json` | `reasoning.creative` | explore_perspectives, generate_ideas, combine_concepts, evaluate_novelty | `best_creative_solution` |
| `critical.json` | `reasoning.critical` | identify_claims, examine_evidence, analyze_logic, consider_alternatives, form_judgment | `critical_assessment` |
| `hybrid.json` | `reasoning.hybrid` | identify_components, apply_analytical, apply_logical, apply_creative, critical_evaluation, integrate_solution, finalize_hybrid | `final_hybrid_solution` |

## Public interface

Read through `fsm_llm.reasoning.strategy_files`:

- `FSM_NAMES: tuple[str, ...]` (11 file stems), `STRATEGY_ORDER: tuple[str, ...]` (9 strategy stems, written explicitly, not globbed; the solution keys of the final answer are read in this order).
- `load_document(name: str) -> dict`: deep copy of the envelope; `KeyError` for a name outside `FSM_NAMES`.
- `load_fsm(name: str) -> dict`: deep copy of `body.fsm`; same `KeyError`.
- `strategy_facts(name: str) -> dict`: `{aliases, results, solution_key, description}`; `KeyError` for a name outside `STRATEGY_ORDER`.
- `solution_keys() -> tuple[str, ...]`: in `STRATEGY_ORDER`.
- `strategy_id(name: str) -> str`: `reasoning.<name>`.

## Data shapes

Envelope: `schema` `"fsm-llm/executable"`, `schema_version` `"2.0"`, `id`, `name`, `description`, `capabilities`, `lifecycle` `"builtin"`, `body.fsm`. Per file: `contract` (all but `classifier.json`) and `requires` (all but `hybrid.json`).

- Strategies: `capabilities` `["strategy"]`, `contract.inputs` `["problem_statement"]`, `contract.outputs` `[]`. `body.strategy` = `{aliases, results, solution_key}`. `requires` is `{}` except for `simple_calculator.json` and absent in `hybrid.json`.
- `orchestrator.json`: `capabilities` `[]`; `contract` `problem` in, `final_solution` out; `requires.tools` `reasoning_select`, `reasoning_validate`; `requires.executables` `reasoning.classifier`. No `body.strategy`. The key `problem_statement` the states read is seeded by `../solving.py`, not declared in the contract.
- `classifier.json`: `capabilities` `[]`, no `contract`, `requires.tools` `[]`, no `body.strategy`.
- `simple_calculator.json`: `requires.tools` `["reasoning_calculate"]`.

`body.strategy.results` maps the key written into the caller's context to the key in the strategy's own context:

| Strategy | Caller key <- strategy key |
| --- | --- |
| analytical | `key_insights`, `integrated_analysis` (same names) |
| deductive | `deductive_conclusion` <- `conclusion`; `logical_validity` |
| inductive | `inductive_hypothesis` <- `hypothesis`; `generalization_strength` |
| abductive | `best_explanation` <- `best_hypothesis`; `explanation_confidence` <- `confidence_in_explanation` |
| analogical | `analogical_solution` <- `adapted_solution_or_understanding`; `analogy_confidence` <- `analogy_confidence_rating` |
| creative | `best_creative_solution`, `innovation_rating` (same names) |
| critical | `critical_assessment`; `assessment_confidence` <- `confidence_rating` |
| hybrid | `final_hybrid_solution`; `hybrid_synthesis_summary` <- `reasoning_synthesis` |
| simple_calculator | `calculation_result` and `proposed_solution` <- `calculation_result`; `calculation_error_details` <- `calculation_error` |

Orchestrator call wiring: `classify` passes `problem_statement`, `problem_type`, `problem_components` and nulls `recommended_reasoning_type`, `classification_justification`, `problem_domain`, `alternative_approaches` on entry. `select` applies `reasoning_select` with one `state` object holding `recommended_reasoning_type` and `preferred_reasoning_type`. `execute_reasoning` passes `problem_statement`, `problem_components`, `constraints`, `problem_type`. `validate` applies `reasoning_validate` with one `state` object and `result_key` `validation_record`.

## Invariants and constraints

General:

- No handler is needed by any file. Fixed steps are `set`, `clear` and `call` in the JSON.
- State `id` equals its key. Prompts tell the model not to ask the user questions; runs are message-free.
- File text must equal `json.dumps(json.loads(text), indent=2, ensure_ascii=True) + "\n"` (ASCII, LF). All eleven files do today.
- Comments cannot live in JSON. The comments that state the rules of these files are in `../strategy_files.py`; read them before editing.

Orchestrator:

- `handler_only_keys`: `validation_result`, `validation_checks`, `max_retries_reached`, `retry_count`, `solution_confidence`, `reasoning_type_selected`, `classified_problem_type`, `calculation_result`, `calculation_error_details`, `preferred_reasoning_type`. Do not remove one; a model reply could then pick the strategy or open the validation gate.
- `classified_problem_type` is set only from `call_result.value.target` in `record_selection`; the verdict keys only from `validation_record.value.*` in `validate_refine`. The model-extracted `reasoning_strategy` (`strategy_selection`) must not drive the choice.
- `execute_reasoning` clears `proposed_solution`, `key_insights`, `validation_result` and sets `calculation_result` and `calculation_error_details` to null on every entry. Do not move the clear to `synthesize_solution`.
- A failed `classify`, `select` or `validate` goes to `solve_failed`. A failed strategy call goes on to `synthesize_solution`.
- At most 3 attempts (2 re-runs of the strategy). `reasoning_validate` increments `retry_count` on a failed check before it computes `max_retries_reached = retry_count >= 3` (`Defaults.MAX_RETRIES` in `../constants.py`), so the third failure goes to `final_answer`. The `validate_refine` `purpose` text "max 3 times" is prompt text and does not set the limit.
- Frame budgets: `classify` `max_steps` 10, `execute_reasoning` `max_steps` 30. The solve's total step budget is derived from these in Python.
- `final_answer` sets `final_solution` to the calculation result as text or to `The calculation could not be completed: <reason>` when `reasoning_type_selected` is `simple_calculator`; otherwise the `set` yields null.
- `problem_analysis` sets `reasoning_trace` to `[]` and `retry_count` to 0 on arrival; later states append their own name to `reasoning_trace` with `merge`.

Classifier:

- Only `recommend_strategy` has `classification_extractions`: field `recommended_reasoning_type`, nine intents, `fallback_intent` `analytical`, `confidence_threshold` 0.6, `required` false.
- That state is generated from `../selection.py` by `tests/test_fsm_llm_reasoning/classifier_file.py`; never type it by hand.

Strategies:

- All are linear chains to a terminal state except `hybrid`. `critical_evaluation` returns to `identify_components` when `needs_refinement == true` and `visits.critical_evaluation < 3`, else goes to `integrate_solution`.
- `hybrid.identify_components` clears the pre-integration body keys and `needs_refinement` on every entry. Without the clear the back edge is a no-op. Do not replace the `visits` bound with a model-counted value.
- Every state of the eight chat strategies (all but `simple_calculator`) has `context_scope.read_keys`: the four problem keys (`problem_statement`, `problem_components`, `constraints`, `problem_type`) plus keys of earlier states, never its own declared keys. `hybrid` has its own windows and its first state also reads `evaluation_results`. Do not strip or widen a scope: unscoped prompts exceeded the prompt size cap.

Calculator:

- `calculation_result` and `calculation_error` are `handler_only_keys`, written only by `record_calculation`'s `set` from `call_result`. A call whose status is not `ok` yields `the calculator did not run`.
- The edge `extract_elements` to `perform_calculation` is unconditional. Do not gate it on the expression.
- All three states have `response_instructions` `""` (no reply call).

## Dependencies

- Core `fsm_llm`: executable envelope loader, FSM engine, `call`/`set`/`clear` state fields, `handler_only_keys`, `context_scope`, `visits`, `classification_extractions`, JsonLogic expressions.
- `../primitives.py` serves the three tools named in `requires.tools`.
- No third-party packages.

## Failure modes

- A missing or unparsable file raises its own error from `strategy_files._document`; it is treated as a packaging bug.
- A file that is not a valid executable makes `executables._envelope` raise `ExecutableError` with the first five validation errors.
- `fsm-llm-validate` exits valid but warns: `required_context_keys` with no transition condition on them (most files), and in the orchestrator `select` and `execute_reasoning` sharing the result key `call_result` with `classify`. The records are stamped per state, so the files work as written.
- The `validate_refine` extraction instructions say "Handlers set validation_result and manage retry_count", but no handler exists; the state's `set` writes both.

## Working here

- New strategy: add `<name>.json` with the envelope shape above; add the name to `FSM_NAMES` and `STRATEGY_ORDER` in `../strategy_files.py`; add the `ReasoningType` member in `../constants.py`; add `reasoning.<name>` to `execute_reasoning.call.choose.targets`; regenerate `classifier.json` with `.venv/bin/python -m tests.test_fsm_llm_reasoning.classifier_file --write`.
- After editing any `body.fsm`, regenerate the fixtures in `tests/fixtures/executables/reasoning/` with `.venv/bin/python -m tests.executables_corpus --write` and review the hash pins in `tests/test_fsm_llm_reasoning/test_golden_tables.py`.
- Keep the calculator instruction text in sync in both places it appears in `simple_calculator.json` (`field_extractions[0].extraction_instructions` and the state's `extraction_instructions`); they are currently identical.
- Check one file: `.venv/bin/fsm-llm-validate --fsm src/fsm_llm/reasoning/strategies/<name>.json`.
- Run tests: `.venv/bin/python -m pytest tests/test_fsm_llm_reasoning/` (relevant: `test_strategy_files.py`, `test_strategy_scopes.py`, `test_strategy_contract.py`, `test_golden_tables.py`, `test_classifier_intents.py`, `test_orchestrator_call.py`).
