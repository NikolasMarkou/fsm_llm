# fsm_llm.workflows

A small builder that writes a workflow as an ordinary FSM. There is no workflow engine: `API` runs the graph, as it runs any other.

## Using it

```python
from fsm_llm.workflows import Workflow

flow = (
    Workflow("order")
    .step("check", check_order, takes=["order_id"], gives=["total"],
          when=[({">": [{"var": "total"}, 100]}, "review")], next="ship")
    .step("review", review, takes=["total"], gives=["approved"], next="ship")
    .step("ship", ship, takes=["order_id"], gives=["tracking"], retries=2)
)
result = flow.run({"order_id": "A1"})
print(result.status.value, result.outputs["tracking"])
```

A step is a plain or `async` Python function. `takes` are the context keys it is called with (they are its parameter names) and `gives` the keys of the dict it returns. It reads and writes nothing else. A flow that asks no model needs none.

| Method | What it adds |
|---|---|
| `step` | a function; `when` branches, `on_error` route, `retries`, `timeout_seconds`, `requires_approval` |
| `branch`, `switch` | a choice by JsonLogic, with no call |
| `assign` | keys set from JsonLogic expressions |
| `parallel` | several functions at once, their keys merged |
| `wait` | suspends until `API.notify`; `timeout_seconds` and `on_timeout` send it to a step when the time is spent |
| `call` | an executable of `API(targets=)`: a graph, or an agent (`Agent.as_executable`) |
| `state` | any FSM state written by hand, such as an extraction by the model |

`after=` on the steps orders the flow by dependency and runs what is ready together. A step in such a wave takes no `next`, `when`, `on_error`, `retries` or `requires_approval` (build refuses it), and a part of `parallel(...)` may carry a fifth item, its `timeout_seconds`. `run(max_seconds=)` is read between steps and interrupts none, so a step that blocks needs its own `timeout_seconds`. `run(tools=)` and `api(tools=)` join the tools of the flow; the model is `model=` or `LLM_MODEL` like every entry point, and a flow no state of which asks one needs none. A `wait` correlation key is handler-only: no step gives it, an `assign` copies it first. `build()` returns the definition and the tool registry; `api()` returns an `API` for a flow that waits.

## What is not here

Timers, scripted conversations and a retry delay do not exist. A `wait(..., timeout_seconds=, on_timeout=)` is a deadline, not a timer: it is checked when the run is touched (a notify, a run loop, `Runner.expire()`) and sends the flow to the step `on_timeout` once it passed. A `workflow` document of an earlier version is converted by `fsm-llm-validate --upgrade` when its steps each run one executable, and refused otherwise.

See [AGENTS.md](AGENTS.md) for the rules of the module.
