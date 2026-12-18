# fsm_llm.agents.constants

The shared names and default values of the agents package (`src/fsm_llm/agents/constants/`): context keys, limits, state ids, stop reasons, handler names and message templates.

## What it is for

An agent in this repo is a finite state machine (FSM) run by an LLM. Its pattern files, prompts, handlers, tools and result code all read and write the same context dictionary, so they must agree on every key name. This package holds those names in one place. It also holds the default limits (iterations, timeouts, sizes) and the closed list of reasons a run can end. There is almost no logic here: it is classes of constants, a few frozen sets and one enum.

## How it works

Each file owns one group of names. `__init__.py` re-exports all of them, so callers import from `fsm_llm.agents.constants`.

Some values are owned by a lower package (`fsm_llm.tools` or `fsm_llm.policy`). The agents classes assign those values from the lower class of the same name and link the two with a metaclass called `MirroredConstants`. If code overrides a shared attribute on either class, the other class changes too. At class creation the metaclass checks that both classes hold the very same object under each shared name, and raises `ValueError` if they do not.

```text
   fsm_llm.tools.constants          fsm_llm.policy.constants
   (tool keys, limits, messages)    (approval limits, messages)
              │                                │
              └────────────────┬───────────────┘
                               ▼
                    ┌─────────────────────┐
                    │ core.py             │
                    │ mirrors shared      │
                    │ attributes          │
                    └─────────────────────┘
                               │
                               ▼
                    ┌─────────────────────┐
                    │ __init__.py         │
                    │ one import surface  │
                    └─────────────────────┘
                               │
                               ▼
              fsm_llm.agents modules, fsm_llm.meta
```

## Files

- `__init__.py` - re-exports every public name, plus `ToolRunStatus`, `ToolObservationPrefix` and `OBSERVATION_ENTRY` from `fsm_llm.tools.constants`.
- `core.py` - `ContextKeys`, `Defaults`, `ErrorMessages`, `LogMessages`.
- `handler_names.py` - `HandlerNames` and `HandlerPriorities` for the handlers an agent registers.
- `keys.py` - sets of special context keys (run outputs, framework-only keys, keys dropped from results), sets of refused constructor keywords, and `ReasoningIntegrationKeys`.
- `outcomes.py` - `StopReason` (why a run ended) and `FORCED_STOP_REASONS`.
- `states.py` - state ids for the patterns that have a class here, plus the context keys and loop-end values of native function calling.

## How to use it

```python
from fsm_llm.agents.constants import ContextKeys, Defaults, StopReason

print(ContextKeys.OBSERVATIONS)                   # observations
print(Defaults.MAX_ITERATIONS)                    # 10
print(StopReason.from_string("stalled").value)    # stalled
```

Run it with the project virtualenv (`.venv/bin/python`).

## Things to know

- Most of these strings are wire or persisted values (context keys, `StopReason` values). Renaming a value is a breaking change, even if the Python name stays.
- `StopReason` is a `str` enum. Use `.value` when putting it into a message or a dict. `str(member)` and f-strings do not give the plain string.
- Only `answered` and `evidence` map to a successful run. The mapping is `status_of_stop_reason` in `src/fsm_llm/core/codes.py`, so a new stop reason needs an entry there too.
- The key sets in `keys.py` are part of a trust boundary: they stop a caller or a model from planting values such as `observations` or `forced_stop_reason`. Read the `# DECISION` comments before removing a key.
- Not every pattern has a states class. Patterns defined as JSON files name their states in the file.
