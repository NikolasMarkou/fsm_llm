# tools

Path: `src/fsm_llm/tools`
Purpose: The tool layer of the `fsm_llm` package (a Python framework for FSM-driven LLM conversations; distribution `llm-fsm`): tool models, the `ToolRegistry` that runs them, schema inference, argument binding and per-call timeouts. A layer package: it ships with the core, sits on the L3 row beside `context`, `okf` and `skills`, and `policy` sits one row above it.

## Scope

In: tool definitions and results, registration and execution, the JSON schema a model is shown, argument recovery, timeouts, display redaction, the shared memory tool bodies, result truncation.

Not here:
- Approval and HITL (`fsm_llm.policy`, one layer above). `requires_approval` is a flag this package stores and never enforces.
- Caching, retrying, overlay and semantic registries (subclasses of `ToolRegistry` in `fsm_llm/agents/tool_registries.py` and `fsm_llm/agents/semantic_tools.py`).
- MCP tools, Python-file tool loading, agent loops (`fsm_llm/agents/`).
- The event log itself (`fsm_llm/runtime/`). This package only calls the seam `fsm_llm.core.tool_observer`.

`import fsm_llm` does not load this package; engine modules import it inside functions.

## Architecture

```mermaid
flowchart TD
    A["ToolRegistry.execute(ToolCall, gated=)"] --> B{name registered?}
    B -- no --> C["ToolResult error_code=UNKNOWN_TOOL, nothing logged"]
    B -- yes --> D[_validate_tool_params: warnings only]
    D --> E["begin_tool: tool/call event, before the body"]
    E -- raises --> F["failed ToolResult, TOOL_NOT_LOGGED, body not run"]
    E -- ok --> G{timeout_seconds set?}
    G -- no --> H[_invoke_tool_fn inline]
    G -- yes --> I["call_with_timeout: daemon thread, copied contextvars"]
    I --> H
    H --> J[bind arguments, or fallback remap]
    J -- cannot bind --> K["ToolArgumentError -> INVALID_ARGS"]
    J -- bound --> L[call the function once]
    L --> M[ToolResult]
    K --> M
    I -- expiry --> N["ToolTimedOut -> timed_out=True, TIMEOUT"]
    N --> M
    M --> O["end_tool: tool/result event on the calling thread"]
```

Calling convention in `ToolRegistry._invoke_tool_fn`, in order:
1. Coroutine function (also a partial or callable instance that is async): run with `asyncio.run`, on a fresh thread with copied context variables when a loop is already running.
2. No parameters: `fn()`.
3. One parameter that can be passed by position, with no schema properties: `fn(parameters)`.
4. One parameter that can be passed by position, annotated `dict` (or a `dict[...]`/string dict annotation not named in the schema properties): `fn(parameters)`.
5. Otherwise: unwrap a nested `{"tool_input": {...}}`, filter to schema properties (not filtered when the function has named parameters plus `**kw`), bind with `_bind_by_name`; on a bind failure try `_fallback_arguments` once; then call once.

## Key files

| File | Role | Notes |
| --- | --- | --- |
| `__init__.py` | Import surface, static `__all__` | Private names are imported from their defining module |
| `models.py` | `ToolDefinition`, `ToolCall`, `ToolResult`, `ToolAnnotations`, `READ_ONLY_ANNOTATIONS`, `handler_tool` | `_TOOL_NAME_PATTERN` is the provider contract; read its anchor |
| `registry.py` | `ToolRegistry`, `registry_from` | Holds a `NameRegistry("tools")` from `fsm_llm.core.names`; its lock is the only lock |
| `decorator.py` | `@tool` | Attaches `fn._tool_definition`; description is `description` or the first docstring line |
| `schema.py` | Schema inference and reading, args model | `tool_parameters_schema` is the one schema source for anything a model is shown; `required_names`, `defaulted_parameters` are used by agents |
| `hints.py` | Annotation and signature helpers, `callable_name` | `_introspection_target` unwraps partials and callable instances |
| `arguments.py` | Argument unwrapping, binding, fallback remap, `redact_secret_entries` | Redaction reuses `fsm_llm.core.redaction.redact_context` |
| `timeouts.py` | `call_with_timeout`, `check_timeout`, `ToolTimedOut`, `call_abandoned` | `check_timeout` is the one timeout predicate, shared with `HumanInTheLoop` |
| `memory.py` | `memory_tool_definitions` | One body for `agents.memory_tools` and the `team_*` tools of `engine/executables/team.py`; not in the package `__all__` |
| `truncation.py` | `smart_truncate(text, max_length=2000)` | Head about 60%, tail about 40%, marker in the middle |
| `limits.py` | `require_int_limit`, `bounded_repr` | Shared integer-limit check for agents and synthesis |
| `errors.py` | `ToolExecutionError`, `ToolArgumentError`, `ToolNotFoundError` | All subclass `AgentError` from `fsm_llm.core.definitions`; `ToolArgumentError` is not in `__all__` |
| `constants.py` | `ContextKeys`, `Defaults`, `ErrorMessages`, `LogMessages`, `ToolRunStatus`, `ToolObservationPrefix`, `OBSERVATION_ENTRY`, `MirroredConstants`, `mirror` | Shared names are mirrored with the same-named agents and policy classes |

## Public interface

Exported from `fsm_llm.tools`: `READ_ONLY_ANNOTATIONS`, `ToolAnnotations`, `ToolCall`, `ToolDefinition`, `ToolExecutionError`, `ToolNotFoundError`, `ToolObservationPrefix`, `ToolRegistry`, `ToolResult`, `ToolRunStatus`, `ToolTimedOut`, `bounded_repr`, `call_with_timeout`, `callable_name`, `check_timeout`, `infer_schema_from_hints`, `redact_secret_entries`, `registry_from`, `require_int_limit`, `schema_types`, `smart_truncate`, `tool`, `tool_parameters_schema`.

`ToolRegistry`:
- `register(tool: ToolDefinition, *, replace=False) -> ToolRegistry`: `ValueError` for a missing `execute_fn` or the name `none`; `NameCollisionError` for a taken name unless `replace=True`.
- `register_function(fn, name=None, description=None, parameter_schema=None, requires_approval=False, *, annotations=None, timeout_seconds=None, replace=False) -> ToolRegistry`: description defaults to the whole docstring (stripped).
- `register_agent(agent, name, description, *, replace=False) -> ToolRegistry`: one `task` string parameter; a result that is not successful or not readable as a `RunResult` fails the call.
- `register_python_tool(tool, *, replace=False) -> ToolRegistry`: registers `tool.to_tool_definition()`.
- `get(name) -> ToolDefinition` (raises `ToolNotFoundError`), `list_tools() -> list[ToolDefinition]` (snapshot), `tool_names` (property), `len()`, `in`.
- `subset(names: Iterable[str]) -> ToolRegistry`: new registry of the same class, same definition objects, original registration order; `TypeError` for a single string, `ToolNotFoundError` for an unknown name. Subclasses with constructor state override `_empty_like()`.
- `execute(tool_call: ToolCall, *, gated: bool = False) -> ToolResult`
- `to_prompt_description() -> str`, `get_json_schemas() -> list[dict]`, `to_classification_schema() -> dict` (adds a `none` fallback intent, threshold `Defaults.TOOL_CONFIDENCE_THRESHOLD` = 0.4).

Functions:
- `tool(fn=None, *, name, description, parameter_schema, requires_approval, annotations, timeout_seconds)`
- `registry_from(tools: Iterable[Any]) -> ToolRegistry`: items are `ToolDefinition`, `@tool` functions or plain functions.
- `infer_schema_from_hints(fn) -> dict`, `tool_parameters_schema(tool) -> dict`, `schema_types(prop, *, root=None) -> list[str]`
- `call_with_timeout(call: Callable[[], Any], tool_name: str, timeout_seconds: float) -> Any`
- `check_timeout(tool_name: str, timeout_seconds) -> None`
- `redact_secret_entries(value) -> Any`, `smart_truncate(text, max_length=2000) -> str`
- `require_int_limit(name, value, *, minimum, error=AgentError) -> int`, `bounded_repr(value, limit=40) -> str`

Imported by module name:
- `fsm_llm.tools.models.handler_tool(name, body, *, reads, writes, description, timeout_seconds=None) -> ToolDefinition` (used by `agents/pattern_primitives.py` and `reasoning/primitives.py`).
- `fsm_llm.tools.memory.memory_tool_definitions(memory, *, prefix="", present=None, recall_annotations=READ_ONLY_ANNOTATIONS, changed=None) -> list[ToolDefinition]`
- `fsm_llm.tools.timeouts.call_abandoned() -> bool`: True once the caller of an enclosing timed call stopped waiting.
- `fsm_llm.tools.schema.required_names(definition)`, `defaulted_parameters(definition)`
- `fsm_llm.tools.errors.ToolArgumentError`

## Data shapes

- `ToolDefinition`: `name`, `description`, `parameter_schema` (dict), `requires_approval` (False), `annotations`, `timeout_seconds` (None, or finite, `> 0`, `<= threading.TIMEOUT_MAX`); `execute_fn` and `args_model` are excluded from serialization. `extra="forbid"`.
- `ToolAnnotations` (frozen, `extra="forbid"`): `read_only`, `destructive`, `idempotent`, `open_world`, each `bool | None`; `retry_safe` is true only for an explicit `idempotent=True` or `read_only=True`.
- `ToolCall`: `tool_name`, `parameters` (dict), `reasoning` (str).
- `ToolResult`: `tool_name`, `success`, `result`, `error`, `execution_time_ms`, `timed_out`, `error_code: ToolErrorCode | None`. Properties: `status` (`success`, `failed`, `unknown`), `summary` (cut at `Defaults.MAX_OBSERVATION_LENGTH` = 2000), `observation` (prefixed `[TOOL FAILED]` or `[TOOL OUTCOME UNKNOWN]` on failure), `truncated`.
- `tool/result` event status written by the registry: `ok`, `failed` or `unknown` (not the same strings as `ToolResult.status`, which says `success`).
- `handler_tool` wire form: each read is a one-entry object (`{"v": value}`); each write is one field of the returned dict; a leading `_` is stripped from parameter and field names.
- `OBSERVATION_ENTRY = "[Step {step}] Tool: {tool} | Input: {input} | Result: {result}"`: formatted by `agents/recording.py` to store a tool step, and by `agents/untrusted_reply.py` to measure the wrapper when it sizes a tool reply (`agents/okf.py` budgets through that module). `agents/outcome.py` reads an observation back by splitting on the last `Result:`. No module under `synthesis/` uses it (the comment above the constant naming synthesis tools' `_room` is stale).

## Invariants and constraints

- Imports allowed: the kernel (`fsm_llm.logging`, `fsm_llm.memory`, ...) and `fsm_llm.core`. No `llm`, `context`, `okf`, `skills`, `policy`, `engine` or any subpackage. Checked by `.importlinter` (`make lint-imports`): contract `l3-layers-import-no-llm` forbids `llm`, the layers contract keeps the rest above this package.
- `execute` catches `Exception` and returns a failed `ToolResult`. A `BaseException` raised by the tool is not converted.
- `tool/call` is written (`begin_tool`) before the body runs. If that raises, the body must not run. `side_effecting` is `annotations.read_only is not True`. `tool/result` is written by the caller thread, never by the timeout worker. An unregistered name logs nothing.
- Arguments are bound before the call and the function is called once. Do not reintroduce "call, catch `TypeError`, retry": it re-ran tools whose body raised `TypeError` after a side effect.
- A fallback remap only takes values from keys that name no parameter, and never maps a stray value into a keyword-only mapping parameter.
- A timeout means outcome unknown (`timed_out=True`), never a plain failure; the thread keeps running. In `call_with_timeout` do not add any step that can raise after `thread.start()`. Tools without `timeout_seconds` run inline, with no thread.
- A looping tool body learns it was abandoned through `call_abandoned()`, not by measuring its own deadline.
- The registry lock is non-reentrant and leaf-level. Never hold it across a tool function or a callback; iterate over `list_tools()` snapshots.
- A taken name raises unless `replace=True`, so an ungated tool cannot silently replace one with `requires_approval`.
- `subset` keeps the very same `ToolDefinition` objects, so approval flags and timeouts carry over.
- Anything shown to a model about a tool's parameters comes from `tool_parameters_schema`, not from `tool.parameter_schema` directly.
- `redact_secret_entries` returns a copy for display. Do not feed its output to a tool or to an approver.
- Constants shared with `fsm_llm.agents` / `fsm_llm.policy` classes are linked by `MirroredConstants`: setting or deleting a shared name on one class changes all, under one module `RLock`. Do not turn the copies into subclasses or descriptors.
- `memory_tool_definitions` never lists, searches, forgets or writes `memory.hidden_buffers`, and redacts secret-looking values in what it returns.

## Dependencies

- `fsm_llm.core.definitions`: `AgentError`.
- `fsm_llm.core.codes`: `Status`, `ToolErrorCode`.
- `fsm_llm.core.names`: `NameRegistry`.
- `fsm_llm.core.results`: `as_run_result` (for `register_agent`).
- `fsm_llm.core.tool_observer`: `begin_tool`, `end_tool`, `ToolHandle`.
- `fsm_llm.core.redaction`: `redact_context`.
- `fsm_llm.logging`: `logger`. `fsm_llm.memory`: `BUFFER_CORE`, `WorkingMemory` (only in `memory.py`).
- External: `pydantic` (models, `create_model` for args models).

## Failure modes

| Situation | Result |
| --- | --- |
| Unknown tool name in `execute` | `success=False`, `error_code=UNKNOWN_TOOL` |
| Arguments do not bind | `success=False`, `error_code=INVALID_ARGS`, body never ran |
| Tool body raises | `success=False`, `error=str(e)`, `error_code=EXECUTION_FAILED` |
| Body exceeds `timeout_seconds` | `success=False`, `timed_out=True`, `error_code=TIMEOUT`; late result discarded with a WARNING |
| Event log cannot record `tool/call` | `success=False`, fixed `TOOL_NOT_LOGGED` text, body never ran |
| `tool/result` cannot be written | one WARNING, the `ToolResult` is returned unchanged |
| Invalid value passed as `timeout_seconds` to `call_with_timeout` | `ToolExecutionError` (`TOOL_BAD_TIMEOUT`), nothing run |
| Type hints cannot be resolved | `infer_schema_from_hints` returns `{}`; `_args_model_from_hints` returns `None` |

## Working here

- Read the `# DECISION` anchors next to the code you change; they list approaches that were tried and must not return. The repo checks that anchors are not lost.
- A new public name goes into `__init__.py` `__all__`; then run `make api-snapshot` and review the diff.
- A change to `subset` semantics or a new `ToolRegistry` subclass needs a row in the wrapper policy table of `ToolRegistry.subset` and usually an `_empty_like` override.
- A new constant shared with the agents or policy constants classes must stay linked through `mirrors=`; do not copy the value by hand.
- `@tool` and `register_function` share one inference rule (`infer_schema_from_hints`). Do not add a second pre-check to either.
- Tests (run from the repository root, with `.venv`):
  - `.venv/bin/python -m pytest tests/test_fsm_llm_agents/test_tools.py tests/test_fsm_llm_agents/test_tools_layer.py tests/test_fsm_llm_agents/test_toolspec.py`
  - Timeouts: `tests/test_fsm_llm_agents/test_tool_timeouts.py`
  - Subsets and names: `tests/test_fsm_llm_agents/test_tool_registry_subset.py`, `tests/test_fsm_llm_agents/test_tool_registry_names.py`
  - Truncation: `tests/test_fsm_llm_agents/test_truncation.py`
  - Memory tools: `tests/test_fsm_llm_agents/test_memory_tools.py`
  - Event log seam: `tests/test_fsm_llm/test_event_log_tools.py`
  - Import contracts: `make lint-imports`
