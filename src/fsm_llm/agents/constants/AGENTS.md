# fsm_llm.agents.constants

Path: `src/fsm_llm/agents/constants`
Purpose: Context keys, defaults, message templates, handler names, state ids, key sets and stop reasons for the agents package (`fsm_llm.agents`).

## Scope

- In: constant classes, frozen sets/tuples of key names, the `StopReason` enum.
- Out: logic that applies them. The caller-input filter is `filter_caller_inputs` in `engine/kinds/call_inputs.py`; `agents/outcome.py` builds the key sets it excludes (`run_owned_keys`, `pattern_run_output_keys`) and holds the misplaced-kwarg check (`reject_misplaced_kwargs`). Also elsewhere: handler registration in `agents/agent_context.py`, result key dropping in `agents/agent_verdict.py`, the stop reason to status mapping in `core/codes.py`.
- `ToolRunStatus`, `ToolObservationPrefix`, `OBSERVATION_ENTRY` and the `MirroredConstants` metaclass are defined in `fsm_llm.tools.constants`. The first three are re-exported here.

## Architecture

```mermaid
flowchart TD
    tools[fsm_llm.tools.constants] -->|mirrored values| core[core.py]
    policy[fsm_llm.policy.constants] -->|mirrored values| core
    base[fsm_llm.constants, fsm_llm.llm] -->|temperature, max tokens, trace key| core
    core -->|ContextKeys| keys[keys.py]
    limits[fsm_llm.core.definitions.limits] -->|DEFAULT_PARALLEL_RESULT_KEY| keys
    codes[fsm_llm.core.codes] -->|_parse| outcomes[outcomes.py]
    names[handler_names.py] --> init[__init__.py]
    states[states.py] --> init
    core --> init
    keys --> init
    outcomes --> init
    tools -->|re-exports| init
```

## Key files

| File | Role | Notes |
| --- | --- | --- |
| `__init__.py` | Single import surface, static `__all__` | Add every new public name to the import and to `__all__` |
| `core.py` | `ContextKeys`, `Defaults`, `ErrorMessages`, `LogMessages` | All four use `MirroredConstants` with `mirrors=` |
| `handler_names.py` | `HandlerNames`, `HandlerPriorities` | Plain classes; read by `agents/agent_context.py` |
| `keys.py` | Key sets, kwarg sets, `ReasoningIntegrationKeys` | Trust-boundary sets; each carries a `# DECISION` anchor or feeds one |
| `outcomes.py` | `StopReason`, `FORCED_STOP_REASONS` | Values are wire strings |
| `states.py` | State-id classes, native function-calling keys, states and loop-end values | Only patterns that need names in Python have a class |

## Public interface

Import from `fsm_llm.agents.constants`.

- `ContextKeys`: context key strings grouped by pattern (task, tool selection and results, observations, budget, HITL, Reflexion, Plan-and-Execute, REWOO, Evaluator-Optimizer, Maker-Checker, Prompt Chaining, Self-Consistency, Orchestrator-Workers, Debate, ADaPT).
- `Defaults`: among others `MAX_ITERATIONS = 10`, `TIMEOUT_SECONDS = 300.0`, `MCP_TIMEOUT_SECONDS = 30.0`, `REMOTE_TOOL_TIMEOUT_SECONDS = 120.0`, `MAX_OBSERVATIONS = 20`, `MAX_INSTRUCTIONS_LENGTH = 2000`, `FSM_BUDGET_MULTIPLIER = 3`, `NATIVE_FC_STEPS_PER_TURN = 2`, `NATIVE_FC_POST_LOOP_STEPS = 4`, `MAX_REFLECTIONS = 3`, `MAX_PLAN_STEPS = 10`, `MAX_REPLANS = 2`, `SAMPLE_TEMPERATURE_RANGE = (0.5, 1.0)`, `MAX_WORKERS = 5`, `ADAPT_MAX_SUBTASKS = 8`, `SERVER_MAX_CONCURRENT = 8`.
- `ErrorMessages`, `LogMessages`: `str.format` templates (for example `PROMPT_SLOT_OVERFLOW` takes `slot`, `limit`, `instructions`, `tools`; `PLAN_STEP` takes `current`, `total`, `description`).
- `HandlerNames`: `ERROR`, `CONTEXT_COMPACTOR`, `OBSERVATION_SUMMARIZER`.
- `HandlerPriorities`: `END_CONVERSATION = 200`, `ERROR = 200`. Lower runs first.
- `StopReason(str, Enum)` with `StopReason.from_string(value: StopReason | str) -> StopReason` (raises `ValueError` on an unknown value).
- `FORCED_STOP_REASONS: frozenset[StopReason]`: `MAX_ITERATIONS`, `FORCED_PASS`, `STALLED`, `GATE_FAILED`, `ENDED`, `TRUNCATED`.
- `RESULT_DROPPED_CONTEXT_KEYS: frozenset[str]`: stash and record keys left out of `RunResult.outputs` (read by `agents/agent_verdict.py`).
- `RUN_OUTPUT_KEYS: frozenset[str]`: keys a run writes for itself; caller context never supplies them.
- `FRAMEWORK_ONLY_KEYS: tuple[str, ...]`: `max_iterations_reached`, `forced_stop_reason`, `iteration_count`, `observation_count`, `refused_actions`; used as `handler_only_keys` (`agents/self_consistency_steps.py`, `meta/definition.py`).
- `MISPLACED_AGENT_KWARGS`: `{"hitl", "tools", "approval_callback"}`.
- `CONFIG_OWNED_KWARGS`: `{"model", "temperature", "max_tokens"}`.
- `ReasoningIntegrationKeys`: `REASONING_TOOL_NAME = "reason"`, `SOLVE_EXECUTABLE_ID = "reasoning.solve"`.
- `MakerCheckerStates`, `PromptChainStates`, `SelfConsistencyStates`, `NativeFCStates` (including `SECONDS_EXEMPT`, read by `agents/agent_context.py`), `NativeFCContextKeys`, `NativeLoopEnd`, `NATIVE_FC_HANDLER_ONLY_KEYS: tuple[str, ...]` (read by `agents/pattern_specs.py` as the `run_outputs` of `native_fc`).
- Re-exported: `ToolRunStatus`, `ToolObservationPrefix`, `OBSERVATION_ENTRY`.

## Data shapes

`StopReason` value, then the status from `core.codes.status_of_stop_reason`:

| Member | Value | Status |
| --- | --- | --- |
| `ANSWERED` | `answered` | ok |
| `EVIDENCE` | `evidence` | ok |
| `MAX_ITERATIONS` | `max_iterations` | aborted / budget_spent |
| `ENDED` | `ended` | aborted |
| `FORCED_PASS` | `forced_pass` | failed |
| `STALLED` | `stalled` | failed |
| `VERIFICATION_FAILED` | `verification_failed` | failed |
| `NO_RESULT` | `no_result` | failed |
| `GATE_FAILED` | `gate_failed` | failed |
| `TRUNCATED` | `truncated` | failed |

`NativeLoopEnd` values of `NativeFCContextKeys.LOOP_END`: `final`, `malformed`, `exhausted` (plain class, not an enum; `""` while the loop runs).

## Invariants and constraints

- Mirroring: an attribute assigned from a lower layer's class of the same name must hold the very same object when the class is created (`mirror` raises `ValueError` otherwise). Set or delete on either class reaches the other. `ContextKeys` and `ErrorMessages` mirror the tools classes, `Defaults` and `LogMessages` mirror the tools and policy classes. Assign shared values from the lower class; do not re-type the literal.
- `FORCED_STOP_REASON` is public on purpose. Do not rename it to `_forced_stop_reason`: `API.get_data` drops internal keys and a forced pass would read as success (anchor D-027 of plan 06a5ec0a).
- A human denial is reported through `REFUSED_ACTIONS`, not through `agent_feedback` and not as an observation (anchor D-034 of plan 07ad3f8c).
- `DRIVER_APPROVAL` and `APPROVALS_SPENT` are reserved: nothing writes or reads them as a grant. They stay in `RUN_OUTPUT_KEYS`.
- `FINAL_ANSWER` is written and read by no pattern. It stays in `RUN_OUTPUT_KEYS` so a caller cannot seed an answer.
- Add any new `previous_*` stash key to `RESULT_DROPPED_CONTEXT_KEYS`. Do not give stash keys an internal prefix: internal keys are hidden from prompts (anchor D-012 of plan c1d5bfbc).
- Do not add the whole internal-prefix family to `RUN_OUTPUT_KEYS`: some internal policy inputs arrive through `initial_context` (anchor D-002 of plan 06a5ec0a).
- Do not drop a key from `FRAMEWORK_ONLY_KEYS` to let a state extract it (anchor D-051 of plan 06a5ec0a).
- `MISPLACED_AGENT_KWARGS` is a denylist. Do not turn it into a whitelist: litellm and `API` kwargs are open-ended (anchor D-003 of plan 06a5ec0a).
- State ids used by a Python-built FSM, its prompt maps and its handler registrations are read from the classes in `states.py`, never written as literals (anchor D-047 of plan 07ad3f8c).
- `NativeFCStates.SECONDS_EXEMPT` excludes `CALL_MODEL`, so the wall clock is checked before every loop model turn.
- `TRUNCATED` must not be reported as success (anchor D-025 of plan 0068b055).

## Dependencies

- `fsm_llm.tools.constants`: tool keys, limits, messages, `MirroredConstants`, the re-exported tool names.
- `fsm_llm.policy.constants`: `CONFIDENCE_THRESHOLD` and the approval log templates.
- `fsm_llm.constants`: `CONTEXT_KEY_AGENT_TRACE`, `DEFAULT_TEMPERATURE`.
- `fsm_llm.llm`: `DEFAULT_MAX_TOKENS`.
- `fsm_llm.core.codes`: `_parse`, used by `StopReason.from_string`.
- `fsm_llm.core.definitions.limits`: `DEFAULT_PARALLEL_RESULT_KEY`.

## Failure modes

- `StopReason.from_string` raises `ValueError` for a value that is not a member.
- `core.codes.status_of_stop_reason` raises `ValueError` for a value missing from its table, so a member added only here fails there.
- A mirrored attribute that is not the same object as the lower class's raises `ValueError` at import (`tools.constants.mirror`; a class not built with `MirroredConstants` raises `TypeError` there).

## Working here

- New stop reason: add the member in `outcomes.py`, add its row to `_STOP_REASON_CODES` in `src/fsm_llm/core/codes.py`, and add it to `FORCED_STOP_REASONS` if a handler or the run loop may record it as a forced stop.
- New public name: export it from `__init__.py` and `__all__`, then run `make api-snapshot` if the public API snapshot changes.
- Write `.value` for a `StopReason` in messages, context dicts and definitions.
- Do not rename a key or enum value as part of an identifier rename; they are wire strings.
- Read the `# DECISION` comments next to a set or key before editing it. `make decision-check` checks anchors against `plans/ANCHORS.md`.
- Tests: `.venv/bin/python -m pytest tests/test_fsm_llm_agents/test_constants.py tests/test_fsm_llm_agents/test_constants_mirror.py tests/test_fsm_llm_agents/test_stop_reason.py`. `tests/test_fsm_llm_agents/test_reasoning_react.py` pins `ReasoningIntegrationKeys` and holds `SOLVE_EXECUTABLE_ID` equal to `fsm_llm.reasoning.constants.SOLVE_ID`.
