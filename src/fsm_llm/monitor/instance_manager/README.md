# instance_manager

This package (`src/fsm_llm/monitor/instance_manager/`) is the backend object of the FSM-LLM web dashboard. It launches FSM chatbots, LLM agents and saved Steps pipelines, keeps track of them while they run, and answers the dashboard's questions about them.

## What it is for

FSM-LLM runs conversations driven by a finite state machine (a JSON graph of states) and by agents (an LLM that works on a task, optionally with tools). A dashboard needs to run many of these at once and watch them from HTTP requests. `InstanceManager` is the one object that does this. It gives each launched thing an id, collects its events, hides secrets from what is shown, caps how many can exist, and cleans them up. It has no HTTP code; the web server in `monitor/server/` calls into it.

## How it works

```text
        launch_fsm(...)       launch_agent(...)      run_pipeline(...)
              │                      │                       │
              ▼                      ▼                       ▼
      ┌───────────────┐      ┌───────────────┐       ┌───────────────┐
      │ fsm.py        │      │ agent.py      │       │ pipeline.py   │
      │ builds an API │      │ picks a       │       │ builds an API │
      │ for the FSM   │      │ registry row  │       │ from a saved  │
      └───────────────┘      └───────────────┘       │ pipeline      │
              │                      │               └───────────────┘
              └──────────────────────┼───────────────────────┘
                                     ▼
                        ┌─────────────────────────┐
                        │ lifecycle.py            │
                        │ make room, check caps,  │  no room: the launch
                        │ register the instance   │  is refused
                        └─────────────────────────┘
                                     │
              ┌──────────────────────┴───────────────────────┐
              ▼                                              ▼
      ┌───────────────┐                              ┌───────────────┐
      │ ManagedFSM    │                              │ ManagedAgent  │
      │ chats on      │                              │ runs in a     │
      │ request, or   │                              │ daemon thread │
      │ runs a        │                              └───────────────┘
      │ pipeline in a │                                      │
      │ daemon thread │                                      │
      └───────────────┘                                      │
              │                                              │
              └──────────────────────┬───────────────────────┘
                                     ▼
                        ┌─────────────────────────┐
                        │ handlers.py             │
                        │ observer handlers feed  │
                        │ event collectors        │
                        └─────────────────────────┘
                                     │
                                     ▼
                        ┌─────────────────────────┐
                        │ snapshots.py, manager.py│
                        │ conversations, activity,│
                        │ metrics, token usage    │
                        └─────────────────────────┘
```

An FSM instance holds an `API` object and can have several conversations. It counts as `completed` once all its conversations have ended. An agent instance runs one task and ends as `completed`, `failed` or `cancelled`. A Steps pipeline run is an FSM instance whose single conversation is driven to the end by a background thread; its progress is read with `pipeline_status`.

Every instance has its own event collector, and there is one global collector for the whole dashboard. Log records from loguru also go into the global one.

## Files

- `__init__.py` - re-exports the public names.
- `manager.py` - `InstanceManager` itself: constructor, `attach_*` methods, metrics, usage totals, `close()`.
- `fsm.py` - launching FSMs, starting and ending conversations, sending messages.
- `pipeline.py` - saving, opening and running Steps pipelines (a chain of agent steps stored in the library), and reading their status or cancelling them.
- `agent.py` - which agents can be launched, launching them in a thread, status, result, cancel.
- `lifecycle.py` - registering and ending instances, evicting old finished ones.
- `snapshots.py` - conversation snapshots, the cache of ended conversations, the activity list.
- `handlers.py` - observe-only handlers that turn engine events into monitor events.
- `managed.py` - the `ManagedFSM`, `ManagedAgent` and `PipelineRun` records and the token usage readers.
- `examples.py` - finds and safely reads the FSM presets in the repository's `examples/` folder.
- `registry.py` - builds the registry of executables (agent patterns) from built-ins, directories and a library.
- `roles.py` - builds a role catalog from a JSON role file, and the error texts for roles the monitor cannot serve.
- `surface.py` - type declarations so mypy can check the mixin classes. Does nothing at run time.

## How to use it

From a source checkout, with a model configured (needs a reachable LLM):

```python
from fsm_llm.monitor.instance_manager import InstanceManager

manager = InstanceManager()
fsm = manager.launch_fsm(
    preset_id="basic/simple_greeting/fsm.json",
    model="ollama_chat/qwen3.5:4b",
)
conversation_id, greeting = manager.start_conversation(fsm.instance_id)
reply = manager.send_message(fsm.instance_id, conversation_id, "Hi there")
print(reply["response"], reply["current_state"], reply["is_terminal"])
manager.close()
```

To show an `API` you created yourself, call `manager.attach_api(api)`. That API stays yours: the manager never closes it.

Steps pipelines need a library: call `manager.attach_library(path)` first, then `save_pipeline`, `run_pipeline` and `pipeline_status`. These read the executable registry, so call them from a worker thread, not an event loop.

## Things to know

- There is no default model. Pass `model=` or set `LLM_MODEL`.
- Limits come from `MonitorConfig`: `max_instances` and `max_running_agents`. At the instance limit, the oldest finished instance is evicted; if none is finished, the launch raises `MonitorCapacityError`. A running pipeline counts toward `max_running_agents`.
- Cancelling an agent only sets a flag. A run already in progress is not interrupted, and its thread may keep working after the instance is removed. A pipeline run is cancelled the same way: the flag is read between steps, so a model or tool call in flight finishes first.
- The tools this package gives an agent are stubs that return a fixed text: the tools supplied through the launch form, plus a stub for each tool name the agent's pattern file lists. Not every tool of a launched agent is a stub: the `reasoning_react` pattern adds its own real `reason` tool, which makes model calls (`fsm_llm/agents/reasoning_tool.py`), unless a tool named `reason` was already supplied.
- Agents served from a `--library` directory are given no stub tools, and are launchable only if they need no tools.
- The `orchestrator` agent pattern is deliberately not launchable.
- An FSM with a `call` state or a `synthesize` state (which is loaded as `call` states) launches only if a library or an executables registry was given, and is refused when neither was. A `call` target that does not resolve to something the monitor can run is refused by name at launch. Only a library makes the monitor build the synthesis registry that compiles a `synthesize` state. With executables and no library such an FSM still launches, but it gets the executables registry as its targets and no synthesis registry.
- An FSM whose roles name a model connection, a tool or an approval needs a role catalog (`--roles FILE` or `attach_roles`).
- Presets come from `examples/` in a source checkout. A wheel install has none.
- Conversation snapshots drop secret-looking context entries, and drop internal keys unless `MonitorConfig.show_internal_keys` is true.
- After `close()` the manager has no log sink and should not be used again.
