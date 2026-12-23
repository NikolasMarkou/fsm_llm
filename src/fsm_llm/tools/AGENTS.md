# tools

Path: `src/fsm_llm/tools`
Purpose: The tool layer: the tool models, the `ToolRegistry` that runs a tool, schema inference, argument binding and the per-call timeout.

## Scope

- In: tool definitions and results, registration and execution, the JSON schema a model is shown, argument recovery, timeouts, display redaction, the shared memory tool bodies, result truncation.
- Out: approval (`fsm_llm.policy` and `engine/api/primitive_approval.py`), the caching, retrying and semantic registries, MCP and Python-file tools (`fsm_llm.agents`), the event log (`fsm_llm.runtime`; this package calls only the seam `core/tool_observer.py`).
- A layer package: it ships with the core, `import fsm_llm` does not load it, and engine modules import it inside functions.

## Layout

| Path | Holds |
| --- | --- |
| `__init__.py` | The import surface (static `__all__`) |
| `models.py` | `ToolDefinition`, `ToolCall`, `ToolResult`, `ToolAnnotations`, `READ_ONLY_ANNOTATIONS`, `handler_tool` |
| `registry.py` | `ToolRegistry` (`register*`, `get`, `subset`, `execute`, the prompt and schema views), `registry_from` |
| `decorator.py` | `@tool` |
| `schema.py` | `infer_schema_from_hints`, `tool_parameters_schema`, `schema_types`, the args model |
| `hints.py` | Annotation and signature helpers, `callable_name` |
| `arguments.py` | Argument unwrapping, binding by name, the fallback remap, `redact_secret_entries` |
| `timeouts.py` | `call_with_timeout`, `check_timeout`, `ToolTimedOut`, `call_abandoned` |
| `memory.py` | `memory_tool_definitions`: the one body of the agents memory tools and the `team_*` tools |
| `truncation.py` | `smart_truncate` (head and tail kept, a marker in the middle) |
| `limits.py` | `require_int_limit`, `bounded_repr` |
| `errors.py` | `ToolExecutionError`, `ToolArgumentError`, `ToolNotFoundError` |
| `constants.py` | The constants classes, `ToolRunStatus`, `ToolObservationPrefix`, `OBSERVATION_ENTRY`, `MirroredConstants` |

## Rules

- `requires_approval` is a flag this package stores and never enforces: `execute` runs a flagged tool like any other. The gate is the caller's (the engine or an agent), which runs a flagged tool only after a grant.
- `execute(..., gated=True)` only marks a call an approver granted. A registry that re-runs calls (a retrying subclass) must never re-run a gated one.
- A taken name raises `NameCollisionError` unless `replace=True`, so a tool built ungated cannot silently replace one with `requires_approval`. `subset` keeps the same `ToolDefinition` objects, so flags and timeouts carry over.
- `execute` never raises for an `Exception` of the tool: it returns a failed `ToolResult`. A `BaseException` is not converted.
- `tool/call` is written (`begin_tool`) before the body; when that write fails the body must not run. `tool/result` is written on the calling thread, never by the timeout worker. An unregistered name logs nothing.
- A tool is side-effecting unless `annotations.read_only is True`.
- Arguments are bound before the call and the function is called once. Never go back to "call, catch `TypeError`, retry": it re-ran a tool after a side effect.
- The fallback remap takes values only from keys that name no parameter and never maps a stray value into a keyword-only mapping parameter.
- A timeout means outcome unknown (`timed_out=True`), never a plain failure: the worker thread cannot be stopped and its side effects may still happen. Never claim the tool was stopped.
- In `call_with_timeout` every step that can fail runs before `thread.start()`. A tool with no `timeout_seconds` runs inline, with no thread.
- A looping tool body learns it was abandoned through `call_abandoned()`, never by measuring a deadline of its own.
- `check_timeout` is the one timeout predicate, shared with `HumanInTheLoop`. A removed keyword spelling on `ToolDefinition` must raise (`extra="forbid"`), or the tool would run with no limit.
- The registry lock is one non-reentrant leaf lock. Never hold it across a tool function or a callback; iterate over a `list_tools()` snapshot.
- Everything a model is shown about a tool's parameters comes from `tool_parameters_schema`, never from `tool.parameter_schema` directly.
- `@tool` and `register_function` share one inference rule (`infer_schema_from_hints`). Do not add a second one.
- A tool name follows the provider contract `_TOOL_NAME_PATTERN` (ASCII letters, digits, `_`, `-`, at most 64): never a Unicode-aware check.
- `redact_secret_entries` returns a copy for display (logs, observations, tool replies). Never feed its output to a tool or to an approver: both get the real input.
- `memory_tool_definitions` never lists, searches, forgets or writes `memory.hidden_buffers`, and redacts secret-looking values in what it returns.
- Constants shared with the agents and policy classes are linked by `MirroredConstants` under one module lock. Do not turn the copies into subclasses or properties.
- Imports: the kernel and `fsm_llm.core` only. Never `llm`, `context`, `okf`, `skills`, `policy`, `engine` or a subpackage (`.importlinter`).

## Failure modes

- `ToolRegistry.execute` returns `success=False` with an `error_code`: `UNKNOWN_TOOL`, `INVALID_ARGS` (the body never ran), `EXECUTION_FAILED` (the body raised), `TIMEOUT` (with `timed_out=True`; a late result is dropped with a WARNING). A `tool/call` that cannot be logged is a failed result with a fixed text and the body never ran.
- `ToolNotFoundError`: `get` or `subset` of an unknown name. `NameCollisionError`: a taken name. `ValueError`: a definition with no `execute_fn` or the reserved name `none`.
- `ToolExecutionError`: a bad timeout value given to `check_timeout` or `call_with_timeout`; nothing runs.
- `ToolArgumentError`: arguments that do not bind, turned into `INVALID_ARGS` by `execute`.
- All three error classes subclass `AgentError` (`core/definitions`).

## Testing

- `pytest tests/test_fsm_llm_agents/test_tools.py tests/test_fsm_llm_agents/test_tools_layer.py tests/test_fsm_llm_agents/test_toolspec.py`
- Timeouts `test_tool_timeouts.py`, subsets and names `test_tool_registry_subset.py` and `test_tool_registry_names.py`, truncation `test_truncation.py`, memory tools `test_memory_tools.py` (all in `tests/test_fsm_llm_agents/`).
- The event log seam: `tests/test_fsm_llm/test_event_log_tools.py`.
