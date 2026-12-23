# fsm_llm

`fsm_llm` is the Python package of FSM-LLM. It runs chatbots, agents and workflows described as finite state machines: a JSON graph of states and rules holds the control, and a large language model (LLM) does the language work.

Every user message is one turn. Pass 1 asks the model to extract data from the message into the context. Rules over the context (JsonLogic) then pick the transition; the model is asked only when two targets tie. Pass 2 asks the model to write the reply from the state the turn landed in.

## Layout

| Folder or file | Holds |
| --- | --- |
| `core/` | The FSM definition models, the loader and validator, JsonLogic, diagrams, the libraries of saved files |
| `llm/` | `LLMInterface` and its litellm implementation; the only place that calls a provider |
| `runtime/` | The durable event log, off by default: resume after a crash, fork from an earlier turn |
| `context/`, `handlers/` | Context filters and prompt builders; your own functions run at fixed points of a turn |
| `tools/`, `policy/` | `@tool` and `ToolRegistry`; `HumanInTheLoop`, which asks a person before a tool call runs |
| `engine/` | `API`, the class you normally use, the turn pipeline, sessions and the runner of executables |
| `okf/`, `skills/` | Open Knowledge Format bundles and Agent Skills folders: read, check, edit |
| `simulation/` | Scripted users played against an FSM, and pass-rate statistics |
| `agents/`, `reasoning/`, `workflows/` | Agent patterns and reasoning strategies as JSON files; a builder that writes a workflow as an FSM |
| `synthesis/`, `meta/` | A model writes an FSM at run time, behind checks; an FSM built from a description or a chat |
| `monitor/`, `eval/`, `testing/` | The web dashboard; example scoring and conversation evals; test doubles and assertions |
| `security/` | Which context keys are internal or look like secrets; path confinement |
| `aio.py`, `constants.py`, `env.py`, `fileio.py`, `frontmatter.py`, `logging.py`, `memory.py`, `text.py`, `cli_support.py` | Shared helpers: the sync and async seam, defaults and limits, `.env` loading, atomic writes, YAML frontmatter, logging, `WorkingMemory`, text cleaning, CLI plumbing |
| `__main__.py`, `runner.py`, `run_cli.py` | The commands `fsm-llm` and `fsm-llm-run` |
| `__version__.py` | The package version (0.16.0, shared by all subpackages) |

## Usage

Install with `pip install llm-fsm` (`fsm-llm` on PyPI is a different project). Python 3.11 or newer.

```python
from fsm_llm import API

GREETER = {
    "name": "Greeter",
    "description": "Learns the user's name, then says goodbye",
    "initial_state": "greeting",
    "states": {
        "greeting": {
            "id": "greeting",
            "description": "Ask for the user's name",
            "purpose": "Collect the name",
            "extraction_instructions": "Extract the user's name as `name`",
            "response_instructions": "Greet the user and ask for their name",
            "transitions": [
                {"target_state": "farewell", "description": "The name is known",
                 "conditions": [{"description": "name is set",
                                 "requires_context_keys": ["name"],
                                 "logic": {"has_context": "name"}}]}
            ],
        },
        "farewell": {
            "id": "farewell",
            "description": "End of the conversation",
            "purpose": "Say goodbye",
            "response_instructions": "Say goodbye, using the name",
        },
    },
}

api = API.from_definition(GREETER, model="openai/gpt-4o-mini")  # any litellm model id
conversation_id, reply = api.start_conversation()
print(reply)
print(api.converse("Hi, I'm Alice", conversation_id))
print(api.get_data(conversation_id))  # for example {'name': 'Alice'}
api.end_conversation(conversation_id)
```

The same definition as a JSON file runs from the shell: `fsm-llm --fsm greeter.json --model openai/gpt-4o-mini`. `fsm-llm-validate --fsm greeter.json` checks the file and `fsm-llm-visualize --fsm greeter.json` draws it.

## Things to know

- There is no default model: pass `model=`, set `LLM_MODEL`, or pass your own `llm_interface=`. Without one you get `ModelNotConfiguredError`.
- `import fsm_llm` loads the core only: import a subpackage by name, for example `from fsm_llm.agents import create_agent`.
- Importing `fsm_llm` reads no `.env` file and logs nothing. Call `fsm_llm.load_env()` or pass `--env-file PATH` to a command; call `setup_logging()` or `enable_debug_logging()` for logs.
- A state with no transitions is terminal. `required_context_keys` only says what to extract; to hold a transition back, add a condition with `logic`.
- Context keys that start with `_`, `system_`, `internal_` or `__` are internal and hidden from `get_data()`. Entries that look like passwords, tokens or API keys are kept out of prompts; that filter is a heuristic.
- One conversation takes one message at a time: a second concurrent turn raises instead of waiting. Async code uses the `a` twins, for example `await api.aconverse(...)`.
- A failed, cancelled or interrupted turn is undone as a whole. Side effects of your handlers that already ran are not.
- Session files and event logs hold conversation text: keep their directories private.
