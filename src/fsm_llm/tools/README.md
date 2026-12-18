# tools

`fsm_llm.tools` (`src/fsm_llm/tools/`) is the tool layer of the FSM-LLM package, a Python framework for stateful chat AI built on finite state machines driven by an LLM. This package turns a Python function into a named tool with a JSON parameter schema, keeps tools in a registry and runs a call to one of them.

## What it is for

A language model can ask for an action by name ("call `search` with `query=...`"). Something has to describe the available tools to the model, check and bind the arguments it sends back, run the function, and report what happened. This package does that. It also handles the awkward cases: misnamed arguments, async functions, calls that hang, long results, and secret-looking values that must not be shown. Agents, the engine's `call` states, synthesis and the approval policy are all built on it. It does not decide whether a call is allowed; that is the job of `fsm_llm.policy`.

## How it works

```text
              Python function (type hints, docstring)
                              │
                              ▼
                ┌───────────────────────────┐
                │ @tool / register_function │
                │ infers the JSON schema    │
                └───────────────────────────┘
                              │ ToolDefinition
                              ▼
                ┌───────────────────────────┐
                │ ToolRegistry              │
                │ name -> ToolDefinition    │
                └───────────────────────────┘
                              │ execute(ToolCall)
                              ▼
                ┌───────────────────────────┐
                │ log tool/call if an event │     log write fails:
                │ log scope is bound        │     tool is not run
                └───────────────────────────┘
                              │
                              ▼
                ┌───────────────────────────┐
                │ bind arguments, call fn   │     timeout_seconds set:
                │ exactly once              │     wait in a thread
                └───────────────────────────┘
                              │
                              ▼
                ToolResult (success, failed or unknown)
```

The registry can also describe its tools for a model: as prompt text (`to_prompt_description`), as OpenAI function-calling schemas (`get_json_schemas`) or as a classification schema for picking a tool (`to_classification_schema`). `subset(names)` builds a narrower registry that shares the same tool definitions.

## Files

- `__init__.py` - the public import surface (a static `__all__`).
- `models.py` - `ToolDefinition`, `ToolCall`, `ToolResult`, `ToolAnnotations`, and `handler_tool` for private graph steps.
- `registry.py` - `ToolRegistry` (register, look up, execute, describe, subset) and `registry_from`.
- `decorator.py` - the `@tool` decorator.
- `schema.py` - infers a parameter schema and a pydantic args model from type hints; reads which parameters are required.
- `hints.py` - signature and type-hint helpers shared by the schema code and the argument binder.
- `arguments.py` - binds what a model sent to a function's parameters; `redact_secret_entries`.
- `timeouts.py` - `call_with_timeout`, `check_timeout`, `ToolTimedOut` and `call_abandoned`.
- `memory.py` - the four memory tools (remember, recall, forget, list_memories) over a `WorkingMemory`.
- `truncation.py` - `smart_truncate`, which keeps the head and the tail of a long text.
- `limits.py` - `require_int_limit` and `bounded_repr`.
- `errors.py` - `ToolExecutionError`, `ToolArgumentError`, `ToolNotFoundError`.
- `constants.py` - defaults, message templates, tool statuses, and the metaclass that keeps constants shared with `fsm_llm.agents` and `fsm_llm.policy` in sync.

## How to use it

```python
from typing import Annotated

from fsm_llm.tools import ToolCall, ToolRegistry, tool


@tool(timeout_seconds=5)
def add(a: Annotated[int, "first number"], b: int = 1) -> int:
    """Add two integers."""
    return a + b


registry = ToolRegistry().register(add._tool_definition)
print(registry.to_prompt_description())
# Available tools:
# - add: Add two integers.
#   Parameters: a [REQUIRED] (integer): first number, b [optional] (integer):

result = registry.execute(ToolCall(tool_name="add", parameters={"a": 2, "b": 3}))
print(result.success, result.result, result.status)
# True 5 success

result = registry.execute(ToolCall(tool_name="missing"))
print(result.success, result.error, result.error_code.value)
# False Tool 'missing' not found in registry unknown_tool
```

## Things to know

- `ToolRegistry.execute` returns a failed `ToolResult` when the tool raises an `Exception`. Check `success`; do not expect an exception.
- A timeout does not stop the function. Python threads cannot be killed, so the tool keeps running and may still take effect. The result has `timed_out=True` and status `unknown`.
- `requires_approval=True` is only a flag here. The registry runs a flagged tool like any other; asking a human happens above this package.
- Tool names must be 1 to 64 ASCII letters, digits, `_` or `-`. The name `none` is reserved.
- Registering a name that is already taken raises `NameCollisionError`; pass `replace=True` to replace it on purpose.
- A function with a single positional `dict` (or unannotated) parameter is called with the whole argument dict.
- `redact_secret_entries` is for display. The tool itself receives the real values.
- A result longer than 2000 characters is cut in `ToolResult.summary` and `ToolResult.observation`; `ToolResult.result` keeps the full value.
- `import fsm_llm` does not load this package. Import it by name.
