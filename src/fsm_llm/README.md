# fsm_llm

`fsm_llm` is the Python package of FSM-LLM, at `src/fsm_llm/` in the repository. It runs chatbots and agents described as finite state machines: JSON states and rules decide the flow, and a large language model (LLM) reads the user's messages and writes the replies.

## What it is for

A plain LLM chat can skip steps, forget what it asked or wander off topic. A finite state machine (FSM) is a fixed set of named states, each with its own job, plus rules for moving from one state to the next. This package combines the two. You describe the conversation as states, the model does the language work, and plain Python rules decide when the state changes. The same engine also runs tool-using agents, multi-step reasoning and workflows, and the package ships a web dashboard, evaluation tools and test helpers for all of it.

## How it works

Every user message is one turn with two passes:

```text
                     user message (str)
                             │
                             ▼
                 ┌──────────────────────┐
                 │ Pass 1: extract      │
                 │ LLM pulls values out │
                 │ into the context     │
                 └──────────────────────┘
                             │
                             ▼
                 ┌──────────────────────┐
                 │ evaluate transitions │     several tie:
                 │ JsonLogic rules on   │     the LLM picks one
                 │ the context          │     none pass: stay
                 └──────────────────────┘
                             │
                             ▼
                 ┌──────────────────────┐
                 │ Pass 2: reply        │     no response_instructions:
                 │ LLM answers from the │     no call, reply is ""
                 │ state we are now in  │
                 └──────────────────────┘
                             │
                             ▼
                        reply (str)
```

The context is a dict of everything collected so far. JsonLogic is a small JSON rule language, for example `{">=": [{"var": "age"}, 18]}`. Of the transitions whose conditions pass, the one with the lowest `priority` number wins. If two or more different targets tie at that number, a classifier call to the model picks one.

A state can also do other things than talk: make one tool-calling model call (`llm`), run a tool or a child FSM (`call`), run several at once (`parallel`), or wait for an outside event (`wait`). These work in two steps: during the turn the state only writes a record of what should happen, and the real work runs after the turn has committed, so a failed turn leaves no tool call behind.

The code is split into layers. A layer imports only the layers below it:

```text
 ┌─────────────────────────────────────────────────────┐
 │ monitor   eval                                      │  dashboard, evals
 ├─────────────────────────────────────────────────────┤
 │ meta                                                │  builds FSMs for you
 ├─────────────────────────────────────────────────────┤
 │ agents   synthesis   workflows   reasoning          │  built on the engine
 ├─────────────────────────────────────────────────────┤
 │ simulation                                          │  scripted runs
 ├─────────────────────────────────────────────────────┤
 │ engine                                              │  API, turns, stacks
 ├─────────────────────────────────────────────────────┤
 │ handlers                                            │  your hooks
 ├─────────────────────────────────────────────────────┤
 │ policy                                              │  human approval
 ├─────────────────────────────────────────────────────┤
 │ context   okf   skills   tools                      │  prompts, tools
 ├─────────────────────────────────────────────────────┤
 │ runtime                                             │  opt-in event log
 ├─────────────────────────────────────────────────────┤
 │ llm                                                 │  model calls
 ├─────────────────────────────────────────────────────┤
 │ core                                                │  rules, checks
 └─────────────────────────────────────────────────────┘
   kernel modules at the side: security, constants, logging, ...

   testing: test doubles for your code; no library module imports it
```

Modules on one row do not import each other. The repository enforces this with import contracts (`make lint-imports`).

## Folders

- `core/` - what an FSM definition is, the loader, the validator, JsonLogic, the transition rule, diagrams, plain-file libraries of saved FSMs and executables. No model calls. Commands `fsm-llm-validate` and `fsm-llm-visualize`.
- `llm/` - `LLMInterface` and its litellm implementation (OpenAI, Anthropic, Ollama and others), reply parsing, usage counters. The only place that imports litellm.
- `runtime/` - the durable event log, off by default. With it a conversation can be resumed after a crash or forked from an earlier turn.
- `context/` - cleaning and filtering of conversation data, history compaction and the prompt builders.
- `tools/` - `@tool` and `ToolRegistry`: Python functions as named tools with a JSON schema.
- `okf/` - read, check, search and edit Open Knowledge Format bundles (folders of markdown files with YAML headers). Command `fsm-llm-okf`.
- `skills/` - read and edit Agent Skills folders (folders with a `SKILL.md`). Command `fsm-llm-skills`.
- `policy/` - `HumanInTheLoop`: ask a person before a sensitive tool call runs.
- `handlers/` - your own functions run at fixed points of a conversation (before a turn, on a transition, on error, ...).
- `engine/` - `API`, the class you normally use, plus the turn pipeline, FSM stacking, sessions, the classifier and the runner of executables (runnable documents with an id).
- `simulation/` - plays scripted user messages against an FSM and computes pass rates.
- `agents/` - agent patterns (ReAct, ReWOO, Reflexion, debate and more) as JSON files that one `Agent` class runs; MCP and HTTP integration.
- `reasoning/` - `solve(problem)`: picks one of nine reasoning strategies and works the problem through.
- `workflows/` - a `Workflow` builder that writes a series of Python steps as an ordinary FSM.
- `synthesis/` - a model writes a child FSM for a goal at run time; static checks judge it before it runs.
- `meta/` - builds an FSM, workflow or agent from a description or a chat. Command `fsm-llm-meta`.
- `monitor/` - web dashboard to launch, watch and talk to FSMs and agents, design them in a Builder (chat, or a form of agent steps), and edit knowledge files. Command `fsm-llm-monitor`.
- `eval/` - scores the repository examples and runs conversation test cases over several trials. Command `fsm-llm-eval`.
- `testing/` - fake LLM interfaces, a scripted user and assertions for testing code built on this package.
- `security/` - the one place that decides which context keys are internal or look like secrets, plus path confinement and the API-key check.

## Files

- `__init__.py` - the public names of `import fsm_llm`. It loads the core layers only; subpackages are imported by name.
- `__main__.py` - the `fsm-llm` command: run, validate or visualize an FSM file, or work from a library of named FSMs.
- `runner.py` - the interactive chat behind `fsm-llm`.
- `run_cli.py` - the `fsm-llm-run` command: run an agent preset, a strategy or a saved document by id, optionally hosted over an event log so it can wait and be continued.
- `aio.py` - helpers that let one `async def` body serve both the sync and the async form of a method.
- `cli_support.py` - shared command-line plumbing: exit codes, `--env-file`, safe output.
- `constants.py` - defaults, limits, environment variable names, the JsonLogic operator allow-list.
- `env.py` - `load_env`, the only place a `.env` file is read, and only when asked.
- `fileio.py` - the shared atomic file write and bounded file read.
- `frontmatter.py` - the one YAML frontmatter reader, used by `okf/` and `skills/`.
- `logging.py` - loguru setup. Library logging is off until you turn it on.
- `memory.py` - `WorkingMemory`, named buffers for scratch and agent data.
- `text.py` - cleaning and capping of untrusted text before it is printed or shown to a model.
- `__version__.py` - the package version (0.16.0, shared by all subpackages).
- `py.typed` - marks the package as typed.

## How to use it

Install with `pip install llm-fsm` (`fsm-llm` on PyPI is a different project). Python 3.11 or newer.

Save this as `greeter.json`:

```json
{
  "name": "Greeter",
  "description": "Greets the user, learns their name, then says goodbye",
  "initial_state": "greeting",
  "persona": "A friendly assistant",
  "states": {
    "greeting": {
      "id": "greeting",
      "description": "Welcome the user and collect their name",
      "purpose": "Welcome and ask their name",
      "extraction_instructions": "Extract the user's name if provided",
      "response_instructions": "Greet warmly, ask for name if not given",
      "transitions": [
        {
          "target_state": "farewell",
          "description": "User has given their name",
          "conditions": [
            {
              "description": "Name is available",
              "requires_context_keys": ["name"],
              "logic": {"has_context": "name"}
            }
          ]
        }
      ]
    },
    "farewell": {
      "id": "farewell",
      "description": "Thank the user and end the conversation",
      "purpose": "Thank the user and end conversation",
      "response_instructions": "Say a personalized goodbye using their name",
      "transitions": []
    }
  }
}
```

Run it from Python:

```python
from fsm_llm import API

api = API.from_file("greeter.json", model="ollama_chat/qwen3.5:4b")
conversation_id, reply = api.start_conversation()
print(reply)
print(api.converse("Hi, I'm Alice", conversation_id))
print(api.get_data(conversation_id))  # for example {'name': 'Alice'}
print(api.has_conversation_ended(conversation_id))
api.end_conversation(conversation_id)
```

Run code at a point in the flow with a handler:

```python
from fsm_llm import HandlerTiming, create_handler

api.register_handler(
    create_handler("audit")
    .at(HandlerTiming.POST_TRANSITION)
    .on_state("farewell")
    .do(lambda ctx: {"finished": True})
)
```

Or use the commands:

```bash
export LLM_MODEL=ollama_chat/qwen3.5:4b
fsm-llm --fsm greeter.json                        # chat
fsm-llm-validate --fsm greeter.json               # check the file
fsm-llm-visualize --fsm greeter.json              # draw it
fsm-llm-run --list --library ./library            # saved executables
fsm-llm-meta --output my_bot.json                 # design an FSM by chatting
fsm-llm-monitor                                   # dashboard, needs llm-fsm[monitor]
fsm-llm-eval examples --category basic            # from the repository root
fsm-llm-okf validate ./my_bundle
fsm-llm-skills validate ./skills
python -m fsm_llm.reasoning "What is 15% of 240?"
```

## How to work on it

From the repository root, with the project virtualenv in `.venv`:

```bash
make install-dev     # editable install with all extras
make test            # pytest
make lint            # ruff
make type-check      # mypy
make lint-imports    # the layer rules above, from .importlinter
make build           # wheel and sdist
```

Tests live in `tests/`, one folder per subpackage (`tests/test_fsm_llm/` for the core layers, `tests/test_fsm_llm_agents/` for agents, and so on). The default tests make no model call.

## Things to know

- There is no default model. Pass `model=`, set `LLM_MODEL`, or pass your own `llm_interface=`. Without one of these you get `ModelNotConfiguredError`.
- Importing `fsm_llm` reads no `.env` file. Call `fsm_llm.load_env()` or pass `--env-file PATH` to a command that calls a model. The process environment wins over the file.
- A state with no transitions is terminal: the conversation ends there.
- `required_context_keys` only says what to extract. To hold a transition back until data exists, add a condition with `logic`.
- Context keys starting with `_`, `system_`, `internal_` or `__` are internal and hidden from `get_data()`. Entries that look like passwords, tokens or API keys are kept out of prompts. The secret filter is heuristic.
- One conversation processes one message at a time. A second concurrent turn on it raises instead of waiting. Async code uses the `a` twins: `await api.aconverse(...)`.
- A failure in Pass 2, a cancel or a `KeyboardInterrupt` undoes the whole turn. Side effects of your handlers that already ran are not undone.
- Session files and event logs hold conversation text and data. Keep their directories private.
- The library logs nothing until you call `setup_logging()` or `enable_debug_logging()`.
- Most of the framework's own errors derive from `FSMError`, but `except FSMError` does not catch everything. For example `aio.SuspendedInSyncModeError` is a `RuntimeError`, the monitor's `RoleConnectionError` is a `ValueError`, and a bad argument can raise a plain `ValueError`.
- Do not put `src/fsm_llm/` itself on `sys.path`: it holds `logging.py`, which would shadow the standard library module.
