# agents/fsm_definitions

Python helpers that sit beside some of the agent pattern files of `fsm_llm.agents` (in `src/fsm_llm/agents/fsm_definitions/`). They build the prompt texts, run options and prompt key lists that those files need at run time.

## What it is for

An agent pattern (debate, maker-checker, native function calling, ...) is a finite state machine stored as a JSON file in `src/fsm_llm/agents/patterns/`. Most of the pattern is data in that file. A few parts depend on the caller: personas, instructions, the tools available now, a system policy. This package computes those parts. It does not build any state machine itself.

It also holds the reasons behind several rules of those JSON files, as `# DECISION` comments, because JSON cannot hold comments.

## How it works

```text
      caller options, personas, tools, task
                       │
                       ▼
          ┌─────────────────────────┐
          │ fsm_definitions         │
          │ texts, options, seed    │
          └─────────────────────────┘
                       │
                       ▼
          ┌─────────────────────────┐
          │ agents.Agent and        │
          │ agents/pattern_inputs   │
          └─────────────────────────┘
                       │  fills in patterns/<name>.json
                       ▼
          ┌─────────────────────────┐
          │ FSM run by the core     │
          │ engine                  │
          └─────────────────────────┘
```

## Files

- `__init__.py` - re-exports the one public name, `loop_field_context_keys`.
- `_loop.py` - the list of context keys a typed-field prompt may see, a helper that builds one typed field, and a helper that reads the field names of a pydantic output schema.
- `debate.py` - default personas and the six text variables of `patterns/debate.json`, plus the rules of that file.
- `maker_checker.py` - the five text variables of `patterns/maker_checker.json`, plus the rules of that file.
- `native_fc.py` - system message, step ceiling, initial transcript and per-run options (`native_fc_options`, `native_run_inputs`) of `patterns/native_fc.json` (the agent that uses the model provider's own tool calling). If the forced final tool names no given tool, the run is built without the forced state and nothing is raised.

## How to use it

Normally you do not import this package; `fsm_llm.agents.Agent` does. To see what it produces:

```bash
.venv/bin/python -c "
from fsm_llm.agents.fsm_definitions import loop_field_context_keys
from fsm_llm.agents.fsm_definitions.native_fc import native_step_ceiling
print(loop_field_context_keys(['draft_output']))
print(native_step_ceiling(10))
"
```

```text
['task', 'observations', 'draft_output']
(24, '2 x max_iterations 10 + 4 post-loop steps')
```

## Things to know

- "Context keys" are the names of values in the conversation's data that a prompt is allowed to read. `loop_field_context_keys` always starts with `task` and `observations`, and raises `ValueError` for `agent_trace` or an internal key (one with a prefix such as `_`).
- `native_seed` edits the context dict it is given. It deletes `agent_trace` and writes the transcript from the task alone, so a transcript supplied by the caller is not used.
- Nothing here calls a model.
- Read the `# DECISION` comments before changing a function or the JSON file it belongs to. Many record a bug or a measurement.
