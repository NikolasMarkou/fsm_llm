# fsm_llm.workflows

A small Python builder that turns a list of steps into a finite state machine (FSM: named states joined by conditional transitions). It is the `workflows` subpackage of the `fsm_llm` package, in `src/fsm_llm/workflows/`.

## What it is for

Many jobs are a fixed series of Python functions: check an order, maybe review it, ship it. Writing that as FSM JSON by hand is long and easy to get wrong. `Workflow` lets you declare the steps, branches, retries and waits in Python. It then writes the FSM and registers your functions as tools. There is no workflow engine here: the normal `fsm_llm.API` runs the result, as it runs any other FSM.

## How it works

```text
         Workflow(...).step(...).step(...)
                       │
                       ▼
             ┌───────────────────┐
             │ build()           │
             │ writes states,    │
             │ edges, validates  │
             └───────────────────┘
                       │  (definition dict, ToolRegistry)
                       ▼
             ┌───────────────────┐
             │ api(**kwargs)     │       use this for a flow
             │ returns an API    │       that waits for a notice
             └───────────────────┘
                       │
                       ▼
             ┌───────────────────┐
             │ run(context)      │
             │ start, step to    │
             │ the end, close    │
             └───────────────────┘
                       │
                       ▼
        RunResult(status, reason, outputs)
```

- A function step becomes a `call` state (a state that runs one named target) over a tool named `step_<id>`.
- `takes` are the context keys the function is called with (its parameter names). `gives` are the keys read from the dict it returns. Context is the conversation's shared key-value data.
- A step with no `next` goes to the step declared after it. The last one goes to the terminal state `end`. A step that fails goes to `on_error`, which defaults to the terminal state `failed`.

## Files

- `builder.py` - the `Workflow` class, `END`, `FAILED`, and all graph writing and running code.
- `exceptions.py` - `WorkflowError` and its subclass `WorkflowDefinitionError`.
- `__init__.py` - re-exports the public names.
- `__version__.py` - re-exports the version of the `fsm_llm` package.

## How to use it

This runs as is, with no model and no API key.

```python
from fsm_llm.workflows import Workflow


def check_order(order_id):
    return {"total": 150}


def review(total):
    return {"approved": True}


def ship(order_id):
    return {"tracking": "T-" + order_id}


flow = (
    Workflow("order")
    .step("check", check_order, takes=["order_id"], gives=["total"],
          when=[({">": [{"var": "total"}, 100]}, "review")], next="ship")
    .step("review", review, takes=["total"], gives=["approved"], next="ship")
    .step("ship", ship, takes=["order_id"], gives=["tracking"], retries=2)
)
result = flow.run({"order_id": "A1"})
print(result.status.value, result.outputs["tracking"])  # ok T-A1
```

Conditions such as `{">": [{"var": "total"}, 100]}` are JsonLogic, a JSON format for expressions. `var` reads a context key.

The builder methods:

| Method | What it adds |
| --- | --- |
| `step` | a sync or `async` function, with optional `when`, `on_error`, `retries`, `timeout_seconds`, `requires_approval` |
| `branch` | a choice between targets by JsonLogic, with no call |
| `switch` | a choice by the value of one context key |
| `assign` | context keys set from JsonLogic expressions |
| `parallel` | several functions at once, their keys merged |
| `wait` | a pause until `API.notify` delivers a notice, with an optional deadline |
| `call` | a call to an executable from `API(targets=)` or a tool from `API(tools=)` |
| `state` | any FSM state written by hand as a dict, such as an extraction by the model |

To look at the result without running it, call `flow.build()`. It returns the FSM definition as a dict and the `ToolRegistry` holding the step functions, and it raises `WorkflowDefinitionError` if the flow is not valid.

## Things to know

- `retries` has no delay between attempts. The count starts again each time the step is entered from elsewhere.
- `run(max_seconds=)` is checked between steps and interrupts none. A step that can block needs its own `timeout_seconds`. `run` also stops after `max_steps` steps (default 1000).
- `run` closes its `API` when it returns. A flow with a `wait` returns status `running`; to notify and continue such a flow, create the `API` yourself with `flow.api()`.
- A `wait` deadline (`timeout_seconds` plus `on_timeout`) is not a timer. It is checked when the run is touched: a notify, a run loop, or `Runner.expire()`.
- A `wait` `correlation_key` cannot be written by a step's `gives`. Give another key and copy it with `assign`.
- `after=` orders steps by dependency. Steps that are ready together run as one parallel state, and such a step cannot use `next`, `when`, `on_error`, `retries` or `requires_approval`.
- `outputs` is the final context without internal keys and secret-looking entries. It includes the builder's bookkeeping keys, such as `check_result` and `ship_tries`.
- A flow with no state that asks a model runs with no model configured. A state written with `state(...)` counts as asking unless its `response_instructions` is `""` (or it has `say`) and it has no extraction fields. One that asks needs `model=`, `LLM_MODEL` or an `llm_interface=`.
- A `step` or `parallel` call that raises adds nothing to the flow. Declaring two function steps with the same id, or two parallel parts with the same id, raises `WorkflowDefinitionError` as the second is added.
