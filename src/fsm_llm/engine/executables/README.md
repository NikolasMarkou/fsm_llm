# engine/executables

This is the package `fsm_llm.engine.executables`, located at `src/fsm_llm/engine/executables/`. It serves "executables" (things that can be run by id) and hosts runs that can stop, wait and be continued later.

## What it is for

fsm_llm runs conversations from finite state machine (FSM) definitions. An executable wraps such a definition, or a piece of Python code, behind one interface: an id, a contract (which inputs it takes, which outputs it gives) and a `run` method that returns a `RunResult`. A registry loads executables from JSON files, from code and from other packages, and hands them out by id. With an event log (a durable record of what a run did), a run that has to wait for a message, a notice or an approval can be detached and resumed later, even after a restart. The `Runner` class manages many such runs, including runs that start child runs of their own.

## How it works

```text
    JSON documents          Python objects          package sources
          │                       │                       │
          └───────────────────────┼───────────────────────┘
                                  ▼
                     ┌────────────────────────┐
                     │ ExecutableRegistry     │
                     │ executables by id,     │
                     │ versions, aliases      │
                     └────────────────────────┘
                                  │ get(id)
              ┌───────────────────┴────────────────────┐
              ▼                                        ▼
  ┌────────────────────────┐              ┌────────────────────────┐
  │ GraphExecutable        │              │ CodeBackedExecutable   │
  │ body is an FSM         │              │ body is Python code    │
  │ can be resumed         │              │ cannot be resumed      │
  └────────────────────────┘              └────────────────────────┘
              │                                        │
              └───────────────────┬────────────────────┘
                                  ▼
                     RunResult (status, reason,
                     outputs, answer, handle)
                                  │
                                  │ status "running": the run waits
                                  ▼
                     ┌────────────────────────┐
                     │ Runner                 │
                     │ resume, notify,        │
                     │ publish, expire, load  │
                     └────────────────────────┘
```

A run of an FSM body goes like this:

1. The caller's inputs are checked against the contract. An undeclared input is a `ValueError`; a missing one gives the result `failed/inputs_missing`.
2. A fresh `API` is built for the run and a conversation is started on it.
3. The conversation is stepped without user messages until it reaches a terminal state, stops to wait, or hits a budget, a cancel or a provider failure.
4. The outcome becomes a `RunResult`, and the conversation is ended. If the run keeps a continuation in the event log, the conversation is detached instead and the result carries a `handle` to resume it with.

## Files

- `__init__.py` - the public names of the package.
- `protocol.py` - the `Executable` and `Instance` interfaces, the error classes, shared input checks.
- `adapters.py` - `GraphExecutable` and `FsmInstance`, which run FSM bodies and resume them.
- `run_outcome.py` - turns a finished run into a `RunResult`; writes and reads the run's marks in the event log; `RunHeldError`.
- `code_backed.py` - `CodeBackedExecutable`, the base class for executables whose body is Python code.
- `primitives.py` - `ToolExecutable` and `ToolMount`, which make the tools of a `ToolRegistry` reachable by id.
- `registry.py` - `ExecutableRegistry`: lookup, atomic reload, bounded retention of templates.
- `reading.py` - reading and validating JSON files and source factories for the registry, including presets that extend another document.
- `resolution.py` - how the registry answers a `call` state that names a target, plus alias resolution.
- `aliases.py` - weighted aliases: one name served by several versions, chosen deterministically.
- `namespaces.py` - the two name registries for adapters (`EXECUTABLE_KINDS`) and sources (`EXECUTABLE_SOURCES`).
- `directory.py` - loads one or more directories of documents beside a set of built-ins (the `--executables DIR` flag of the CLIs).
- `runner.py` - `Runner`, the host of resumable runs: start, resume, notify, publish, expire, load.
- `runner_table.py` - the shared, lock-protected state of a `Runner`.
- `runner_children.py` - hosting of spawned child runs (thread or asyncio task) and the `call_done` notice they owe their parent.
- `runner_sites.py` - how a child run is spawned, including inline graphs and roles read from the parent's definition.
- `runner_ends.py` - ending the child runs of a run that ended or was cancelled.
- `runner_trees.py` - `TreePolicy`: which tree of runs a run belongs to.
- `team.py` - `Runner(team=True)`: the `team_*` tools and the memory shared by one tree of runs.

## How to use it

This runs as is and makes no model call, because both states reply with static text (`say`). A model interface is still required to build the run.

```python
from fsm_llm import LiteLLMInterface
from fsm_llm.engine.context import RunContext
from fsm_llm.engine.executables import ExecutableRegistry

document = {
    "schema": "fsm-llm/executable",
    "schema_version": "2.0",
    "id": "hello",
    "contract": {"inputs": ["name"], "outputs": ["greeted"]},
    "body": {
        "fsm": {
            "name": "hello",
            "description": "Marks a name as greeted",
            "initial_state": "start",
            "states": {
                "start": {
                    "id": "start",
                    "description": "Entry",
                    "purpose": "Record the greeting",
                    "say": "Hello",
                    "set": {"greeted": {"var": "name"}},
                    "transitions": [{"target_state": "done", "description": "always"}],
                },
                "done": {"id": "done", "description": "End", "purpose": "Finish", "say": "Bye"},
            },
        }
    },
}

registry = ExecutableRegistry()
registry.add_document(document)
context = RunContext(llm_interface=LiteLLMInterface(model="ollama_chat/qwen3.5:4b"))
result = registry.get("hello").run({"name": "Ada"}, context=context)
print(result.status.value, result.outputs, result.answer)
# ok {'greeted': 'Ada'} Bye
```

To host runs that wait, give a `Runner` a context with an event log:

```python
from fsm_llm.engine.executables import Runner

runner = Runner(registry, context=RunContext(llm_interface=..., event_log="runs/"))
result = runner.start("some-id", {"key": "value"})
runner.list_waiting()                        # what each open run waits for
runner.notify(result.handle, "approved_order", {"id": 7})
runner.close()
```

## Things to know

- `import fsm_llm` does not load this package. Import it by name.
- Executables have `run`/`arun` and `resume`/`aresume`. The `Runner` has sync and async pairs for `start`, `resume`, `notify`, `publish`, `expire`, `load` and `drain` (`astart`, `aresume`, and so on); in these the sync name runs the async one.
- Not everything has a twin. `Runner.close` and `Runner.aclose` are two separate implementations. `Runner.list_waiting`, `Runner.take_result`, `Runner.drop_runs` and all `ExecutableRegistry` methods are sync only. `Runner.aspawn` and `Runner.aspawn_all` are async only.
- Only an FSM-body executable can be resumed. A code-backed executable refuses `resume` with `ExecutableError`.
- A `Runner` needs an event log that stores values. A log at privacy level `shape` holds no state to resume from.
- One caller holds a run at a time. A second `notify` or `resume` of a held run raises `RunHeldError`; retry later.
- The `Runner` has no timer. A wait with a deadline ends when something touches the run or when the host calls `runner.expire()`.
- A spawned child run does not outlive its parent. When the parent ends, its open children end `aborted/cancelled`.
- A tool mounted as an executable is refused by `run` if it requires approval. Approval is handled only inside a `call` state.
- A registered executable (such as a built-in) wins over a file with the same id and version. A file with the same id and a greater numeric version is accepted, and `get(id)` then serves the file.
- Documents loaded from a directory are treated as operator configuration. That directory is as trusted as the command line.
