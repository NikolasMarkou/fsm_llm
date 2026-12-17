# simulation

`fsm_llm.simulation` (directory `src/fsm_llm/simulation/`) plays scripted user messages against a finite state machine (FSM) and reports what happened. It is the shared simulator of the FSM-LLM package, used by runtime synthesis, conversation evals and the meta-builder's "try a draft" feature.

## What it is for

An FSM here is a JSON graph of conversation states that an LLM walks through. To know whether one works, you run it: start a conversation, send some user messages, and look at the states, replies and data that come out. This package does that run. It also asks a model to write test scenarios, stops a run when a time or call limit is spent, and computes pass rates. It never decides whether a run passed. That judgement belongs to the caller.

## How it works

```text
     definition + initial context + user turns (list of str)
                              │
                              ▼
                  ┌──────────────────────┐
                  │ Simulator.trial      │     budget already spent:
                  │ checks the Budget,   │     return None
                  │ builds a fresh API   │
                  └──────────────────────┘
                              │
                              ▼
                  ┌──────────────────────┐
                  │ play                 │◄──┐ next turn, unless the
                  │ start, then one      │   │ conversation ended or
                  │ converse() per turn  │───┘ stop() said so
                  └──────────────────────┘
                              │
                              ▼
                  ┌──────────────────────┐
                  │ Trial                │     cut by the budget:
                  │ replies, states,     │     dropped, return None
                  │ context, error       │
                  └──────────────────────┘
```

`play` works on its own when you can build the `API` yourself. `Simulator` adds the time and call limits and a second model, the judge, which writes scenarios through `write_scenarios`.

## Files

- `__init__.py` - the public names of the package.
- `driver.py` - `play`, the turn loop, and `Trial`, the record of one conversation.
- `simulator.py` - `Simulator`, which runs trials on one LLM interface, and `Budget`, the time and call limits.
- `scenarios.py` - `write_scenarios`, one model call that returns cleaned `{"kind", "turns"}` scenarios.
- `roles.py` - `Roles` (which models compiled, ran and judged) and the rule that the judge must be a different model.
- `exceptions.py` - `SimulationError` and its code `CODE_JUDGE_NOT_DISTINCT`.
- `stats.py` - `wilson_ci`, `pass_rate` and `below_percent`, binomial statistics with the standard library only.

## How to use it

This runs offline with the test double from `fsm_llm.testing`:

```python
from fsm_llm import API
from fsm_llm.simulation import pass_rate, play
from fsm_llm.testing import MockLLM2Interface

definition = {
    "name": "Greeter",
    "description": "Greets, then says goodbye",
    "initial_state": "start",
    "states": {
        "start": {
            "id": "start",
            "description": "Greet",
            "purpose": "Greet the user",
            "response_instructions": "Say hello",
            "transitions": [{"target_state": "end", "description": "Always"}],
        },
        "end": {
            "id": "end",
            "description": "Terminal",
            "purpose": "Wrap up",
            "response_instructions": "Say goodbye",
        },
    },
}

trial = play(
    lambda: API.from_definition(definition, llm_interface=MockLLM2Interface()),
    {},
    ["hi"],
)
print(trial.error, trial.visited_states, trial.ended)
# None ['start', 'end'] True
print(pass_rate(int(trial.final_state == "end"), 1))
# {'k': 1, 'n': 1, 'rate': 1.0, 'wilson_ci': [0.20654329147389294, 1.0]}
```

## Things to know

- `play` does not raise on an ordinary failure. An `Exception` ends up as text in `trial.error` (or `trial.close_error` if closing the API failed). Check both.
- `Simulator(executor)` with no `judge` uses the executor as the judge, which is refused. Pass a judge with a different model name, or `allow_same_model=True`.
- The judge check compares model names (ignoring case and the provider prefix before the last `/`). It catches the obvious mistake and is not proof that two models differ. A model with no name is refused.
- The `Simulator` executor must have a `usage()` method, because the call limit is read from it.
- Limits are checked between turns. A trial can run one turn past them, and a trial cut by a limit is dropped (`None`), not counted as a failure.
- `write_scenarios` returns `[]` when the call fails or the reply is cut off or unreadable. It does not retry or repair.
