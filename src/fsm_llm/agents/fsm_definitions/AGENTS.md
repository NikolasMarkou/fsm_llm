# fsm_llm.agents.fsm_definitions

Path: `src/fsm_llm/agents/fsm_definitions`
Purpose: The Python code beside the agent pattern files: text variables, run options, run seed and typed-field helpers.

## Scope

- Sits in the `fsm_llm.agents` subpackage (agent patterns of the `llm-fsm` distribution). A pattern is an FSM stored as a JSON file in `patterns/`; most of it is data, and this directory holds the Python parts that depend on the caller or that the JSON cannot say. Importers: `agents/pattern_specs.py`, `agents/pattern_inputs.py`, `agents/pattern_chain.py`, `agents/agent.py`, `agents/agent_context.py`.
- In: prompt text variables for `patterns/debate.json` and `patterns/maker_checker.json`; system message, step ceiling, seed and run options for `patterns/native_fc.json`; the typed-field helpers in `_loop.py`; the `# DECISION` rules of those JSON files (JSON holds no comments).
- Not here: any FSM builder (there is no `build_*_fsm`). The FSM of a pattern is made by `pattern_fsm` in `src/fsm_llm/agents/pattern_inputs.py`. The JSON files are in `src/fsm_llm/agents/patterns/`, prompt wording in `fsm_llm.agents.prompts`, the runner in `src/fsm_llm/agents/agent.py`.
- No model calls, no handlers, no run loop.

## Architecture

```mermaid
flowchart TD
    specs[agents/pattern_specs.py] -->|debate_texts, default personas| debate[debate.py]
    specs -->|maker_checker_texts| mc[maker_checker.py]
    debate --> prompts[agents.prompts]
    mc --> prompts
    agent[agents/agent.py] -->|native_run_inputs, native_step_ceiling| nfc[native_fc.py]
    ctx[agents/agent_context.py] -->|native_seed| nfc
    inputs[agents/pattern_inputs.py] -->|loop_field_context_keys, _schema_field_names| loop[_loop.py]
    chain[agents/pattern_chain.py] -->|_field| loop
    loop --> core[fsm_llm.typed_field_extraction]
```

## Key files

| File | Role | Notes |
| --- | --- | --- |
| `__init__.py` | Package surface | `__all__ = ["loop_field_context_keys"]` only. Import private helpers from the defining module, not from here. |
| `_loop.py` | Typed-field helpers | `loop_field_context_keys`, `_field`, `_schema_field_names`. Holds the D-050 rule (`any` vs `str` field types) and D-017 (never drop `context_keys`). |
| `debate.py` | Texts for `patterns/debate.json` | `debate_texts`, `DEFAULT_PROPOSER_PERSONA`, `DEFAULT_CRITIC_PERSONA`, `DEFAULT_JUDGE_PERSONA`. Trailing comment block holds the rules of the JSON file (round clearing, round recording, answer and success key). |
| `maker_checker.py` | Texts for `patterns/maker_checker.json` | `maker_checker_texts`. Trailing comment block holds the rules of the JSON file (check counting, draft stash, forced pass placement, `iteration_count`). |
| `native_fc.py` | Run rules for `patterns/native_fc.json` | System message, `system_policy` check, step ceiling, seed, options and removal variants. |

## Public interface

`_loop.py`:

- `loop_field_context_keys(extra_context_keys: Sequence[str] = ()) -> list[str]`: `task`, `observations`, then the extras, order kept, duplicates dropped. `ValueError` for `agent_trace` or an internal-prefixed key.
- `_field(name: str, field_type: TypedFieldType, instructions: str, extra: Sequence[str] = (), *, required: bool = True) -> dict[str, Any]`: `fsm_llm.typed_field_extraction` with `context_keys=loop_field_context_keys(extra)`. Used by `agents/pattern_chain.py`.
- `_schema_field_names(output_schema: type | None) -> list[str]`: keys of `output_schema.model_fields`; `[]` for `None` or a class without `model_fields`. Used by `agents/pattern_inputs.py`.

`debate.py`:

- `debate_texts(proposer_persona: str, critic_persona: str, judge_persona: str, max_rounds: int) -> dict[str, str]`

`maker_checker.py`:

- `maker_checker_texts(maker_instructions: str, checker_instructions: str) -> dict[str, str]`

`native_fc.py`:

- `NATIVE_SYSTEM_PROMPT: str`
- `check_system_policy(value: str | None) -> str | None`: `TypeError` for a value that is neither `str` nor `None`.
- `native_system_message(policy: str | None) -> str`: the base prompt for a falsy policy, else base prompt + `"\n\n"` + policy.
- `native_step_ceiling(max_iterations: int) -> tuple[int, str]`: `Defaults.NATIVE_FC_STEPS_PER_TURN` (2) x `max_iterations` + `Defaults.NATIVE_FC_POST_LOOP_STEPS` (4), and the formula as text.
- `native_seed(context: dict[str, Any], task: str) -> dict[str, Any]`: mutates and returns `context`. Deletes `agent_trace` (the key must be present, else `KeyError`), sets `NativeFCContextKeys.TRANSCRIPT` to one user turn of `str(task)`, sets `NativeFCContextKeys.TRACE` to `[]`, pops `CONTEXT_KEY_VISITS_INTERNAL`.
- `native_fc_options(schemas: Sequence[dict[str, Any]], force_final_tool: str | None, repair: bool) -> dict[str, Any]`
- `native_run_inputs(tool_schemas: Sequence[dict[str, Any]], force_final_tool: str | None, repair: bool, policy: str | None) -> tuple[dict[str, Any], dict[str, str]]`: `(native_fc_options(...), {"system_message": ...})`. `Agent` passes `repair = config.output_schema is not None`.

## Data shapes

Text variables returned (keys are variable names of the JSON file):

- `debate_texts`: `debate_persona` (the proposer persona, else a built-in FSM persona), `proposition_instructions`, `critique_instructions`, `counter_instructions`, `verdict_instructions`, `consensus_instructions`.
- `maker_checker_texts`: `make_instructions`, `revise_instructions`, `feedback_instructions`, `score_instructions`, `verdict_instructions`.

`native_fc_options` returns:

- `tool_schemas`: copies of all given schemas.
- `forced_tools`: the schemas whose `function.name` equals `force_final_tool`, else `[]`.
- `force_final_tool`: the name when it matched a schema, else `""`.
- `without_force_final`: `True` when no schema matched.
- `without_repair`: `not repair`.

## Invariants and constraints

- Agent typed fields always carry explicit `context_keys`. `None` would put all visible context, including the unbounded `agent_trace`, into every per-field prompt.
- Whole generated artifacts are typed `any`; short prose fields are typed `str` (anchor D-050 in `_loop.py`).
- `native_fc`: the transcript is built from the task alone; a caller's transcript is never kept. `agent_trace` must not be seeded: with the key present each `call` state costs an extra core step.
- `native_fc`: the forced-tool and repair nudges are not appended to the shared transcript. Model turns are `llm` states run by core; do not add a model loop, provider call or completion function here.
- `native_fc`: post-loop turns are exempt from the run clock through `NativeFCStates.SECONDS_EXEMPT`, passed by `Agent`. Do not add a clock check here.
- `native_fc`: the JSON file holds the full machine plus two removal variants, `without_repair` declared first, and their patches use edge indexes. Do not reorder them, turn them into add-variants, or add an edge to the file without redoing both index lists.
- `debate`: `consensus_reached` and the round fields are cleared by the `clear` of `propose`; the round number is `visits.propose`; a round is recorded on arrival of `record` or `conclude`; `record` stays its own state. The answer is the terminal `conclude` reply and `proposition` is only the success key.
- `maker_checker`: checks are counted by `visits.check`, never by an extraction. A `forced_pass` comes only after a check turn, and where it is written depends on the limit:
  - Revision cap with the `cap` variant (how `Agent` runs it, `defaults={"cap": True}` in `agents/pattern_specs.py`): the `check` edge goes straight to `output` at `visits.check >= max_revisions`, and the `set` of `output` writes `forced_pass` unless the draft passed on its own verdict or score.
  - Revision cap without the variant (the file's default, `cap: false`): the `set` of `revise` writes it at `visits.check >= max_revisions`.
  - `max_iterations` budget: the `set` of `revise` writes it at `2 * visits.check >= max_iterations`. If `max_iterations_reached` already turned true on entry to `check` (`2 * earlier checks + 1 >= max_iterations`), the `check` edge goes to `output` and the `set` of `output` writes it, again unless the draft passed.
- `maker_checker`: a forced `revise` arrival keeps the judged `draft_output`. `iteration_count` is a list length taken twice, not `2 * visits.check` (JsonLogic arithmetic gives a float).

## Dependencies

- `fsm_llm.typed_field_extraction` and, for annotations only, `fsm_llm.core.definitions.TypedFieldType`.
- `fsm_llm.constants`: `has_internal_prefix`, `CONTEXT_KEY_VISITS_INTERNAL`.
- `fsm_llm.agents.constants`: `ContextKeys`, `Defaults`, `MakerCheckerStates`, `NativeFCContextKeys`.
- `fsm_llm.agents.prompts`: `build_debate_field_instructions`, `build_maker_checker_field_instructions`.
- No third-party imports.

## Failure modes

- `ValueError` from `loop_field_context_keys` (and so from `_field`) for `agent_trace` or an internal-prefixed key.
- `TypeError` from `check_system_policy` (and so from `native_run_inputs`) for a non-str, non-None policy.
- `KeyError` from `native_seed` when the context has no `agent_trace` key.
- A `force_final_tool` that names no given tool raises nothing: the run is built without the forced state (`without_force_final`).

## Working here

- Read the `# DECISION plan-.../D-NNN` comments before editing a function here or the pattern JSON it describes. A rule about a JSON file belongs in the matching module here, since JSON has no comments. Keep the anchors: `tests/fixtures/anchor_multiset.json` counts them and `make decision-check` checks them.
- Prompt text and options change request bytes, which golden tests pin.
- Keep `__all__` in `__init__.py` to `loop_field_context_keys`; `tests/test_fsm_llm_agents/test_public_api.py` checks that removed names stay gone.
- Tests, from the repo root:

```bash
.venv/bin/python -m pytest \
  tests/test_fsm_llm_agents/test_pattern_debate.py \
  tests/test_fsm_llm_agents/test_pattern_maker_checker.py \
  tests/test_fsm_llm_agents/test_pattern_native_fc.py \
  tests/test_fsm_llm_agents/test_native_fc.py \
  tests/test_fsm_llm_agents/test_native_fc_fsm.py \
  tests/test_fsm_llm_agents/test_native_fc_golden.py \
  tests/test_fsm_llm_agents/test_fsm_definitions_golden.py \
  tests/test_fsm_llm_agents/test_pattern_request_bytes.py
```
