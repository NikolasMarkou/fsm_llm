# fsm_llm.synthesis

A subpackage of the `llm-fsm` package (folder `src/fsm_llm/synthesis`). It lets a model write a conversation procedure at run time: the model turns a goal into a finite state machine (FSM, a conversation described as states and the transitions between them), checks decide whether the result may run, and a library on disk keeps it for next time.

## What it is for

Some conversations cannot be written ahead of time, because what has to be collected depends on a goal that only appears at run time. This package lets a host conversation ask for a procedure by goal. A strong model writes the FSM as JSON. That JSON is not trusted: it goes through static checks, an optional simulation and an optional human approval before anything runs. A procedure that passes is stored by content hash, so a later request it fits can reuse it instead of compiling again. The host then runs it as a child conversation and gets back only the keys it asked for.

## How it works

```text
          goal text + input names + return key names
                              │
                              ▼
                 ┌─────────────────────────┐
                 │ search the library      │  stored match that
                 │ keys first, then goal   │  still passes ────────┐
                 └─────────────────────────┘                       │
                              │ no match                           │
                              ▼                                    │
                 ┌─────────────────────────┐                       │
            ┌──▶ │ strong model writes     │                       │
            │    │ the FSM as JSON         │                       │
            │    └─────────────────────────┘                       │
            │                 │                                    │
            │                 ▼                                    │
            │    ┌─────────────────────────┐                       │
   failures │    │ G1 to G5 and G6a        │                       │
   go back, │    │ no model call           │                       │
   max 3    │    └─────────────────────────┘                       │
   retries  │                 │                                    │
            │                 ▼                                    │
            │    ┌─────────────────────────┐                       │
            └─── │ G6b simulation          │                       │
                 │ only with a simulator   │                       │
                 └─────────────────────────┘                       │
                              │ pass                               │
                              ▼                                    │
                 ┌─────────────────────────┐                       │
                 │ G7 approval if needed,  │                       │
                 │ then store as verified  │                       │
                 └─────────────────────────┘                       │
                              │                                    │
                              ▼                                    │
                 ┌─────────────────────────┐                       │
                 │ run it as a child,      │ ◀─────────────────────┘
                 │ merge the return keys   │
                 └─────────────────────────┘
                              │
                              ▼
            {status, procedure_id, version, reason}
```

The checks are called gates:

- G1: the JSON loads as an FSM definition.
- G2: the FSM validator reports no error.
- G3: data flow. A key that a transition reads is collected earlier or is an input, and every return key is collected by the end.
- G4: liveness. No trap, no loop without an exit, no path longer than the turn limit.
- G5: policy. Size limits, no persona, no model settings, no regex, no secret-looking or reserved key names, tools only from an allow-list, and a `call` state only to an executable id the policy lists (none by default; `parallel`, `wait` and special `call` forms are always refused).
- G6a: dead edges. A small set of values is tried through the real transition evaluator to find transitions that can never fire.
- G6b: simulation. Scripted users talk to the procedure: one happy path built from the definition and a few scenarios written by a model (missing info, correction, off topic, adversarial).
- G7: approval. Needed when the policy asks for it or the procedure lists tools. A reviewer function must return exactly `True`.

The compile is itself an FSM, written in `documents/compile.json`. It runs on the normal engine with a set of private tools.

A stored procedure has a lifecycle: `draft`, `verified`, `trusted`, `deprecated`. A compile is stored as `verified`. A person can move it to `trusted` with `FSMLibrary.approve`, or a success count can, if `trust_after_successes` is set. Nothing leaves `deprecated`.

## Files

- `host.py` - `SynthesisRegistry`, the main entry point, and `Obtained`, what `obtain` returns.
- `documents/compile.json` - the compile as an FSM (a template filled from the policy): reuse, prompt, write, judge, repair, simulate, review, approve, store.
- `compile_primitives.py` - the private tools that document calls.
- `prompts.py` - the prompt for the strong model, the fence around the goal, and a worked example FSM.
- `reply.py` - reads one model reply, fixes a wrong closing bracket, and runs the gates on it.
- `policy.py` - `SynthesisPolicy` (every limit) and `check_policy` (G5).
- `gates.py` - `run_gates` and `verify_stored`: G1 to G5 and G6a in one report.
- `dryrun.py` - G6a, the dead-edge check.
- `simulation.py` - G6b, the simulation, including how the happy path is built.
- `library.py` - `FSMLibrary`, the on-disk store with lifecycle and run counts.
- `procedures.py` - the one check a procedure must pass to be stored or served, and `procedure_source` for an executable registry.
- `primitives.py` - `create_graph_tools`: six tools a host FSM can call (`graph_check`, `graph_patch`, `graph_simulate`, `library_search`, `library_get`, `library_put`).
- `primitive_support.py` - argument checks and result helpers for those tools.
- `results.py` - `synthesis_run_result`, which reads a synthesis result dict as a `RunResult`.
- `constants.py` - lifecycle names, size caps, untrusted-text labels.
- `exceptions.py` - `SynthesisError`, `SynthesisRefusedError`, `LibraryError`.
- `__init__.py`, `__version__.py` - public exports, and the version (the same as `fsm_llm`).

## How to use it

Import it by name; `import fsm_llm` does not load it. This runs offline, with a scripted stand-in for the strong model (a real one is `SynthesisRegistry(model="...")`):

```python
import json, tempfile
from fsm_llm.core.definitions import CompletionResponse
from fsm_llm.llm import LLMInterface
from fsm_llm.synthesis import FSMLibrary, SynthesisRegistry
from fsm_llm.synthesis.prompts import EXAMPLE_FSM

class ScriptedStrong(LLMInterface):
    calls = 0
    def complete(self, request):
        self.calls += 1
        return CompletionResponse(kind="final", text=json.dumps(EXAMPLE_FSM))
    def generate_response(self, request):
        raise NotImplementedError

strong = ScriptedStrong()
with tempfile.TemporaryDirectory() as root:
    registry = SynthesisRegistry(strong, library=FSMLibrary(root))
    goal = "Book a table: ask the party size and the date."
    keys = ["party_size", "visit_date"]
    first = registry.obtain(goal, inputs=["venue"], return_keys=keys)
    again = registry.obtain(goal, inputs=["venue"], return_keys=keys)
    print(registry.library.get_record(first.digest).lifecycle)  # verified
    print(again.digest == first.digest)                         # True
    print(strong.calls)                                         # 1: the second was a reuse
```

Inside a host conversation, a state asks for a procedure with the `synthesize` field. Its transitions read `synthesis_result.status`, which is `ok`, `failed` or `aborted`:

```json
{
  "name": "Concierge", "description": "Books a table", "initial_state": "greet",
  "states": {
    "greet": {"id": "greet", "description": "greet", "purpose": "greet",
      "response_instructions": "Welcome the guest.",
      "transitions": [{"target_state": "gather", "description": "go"}]},
    "gather": {"id": "gather", "description": "run the procedure", "purpose": "collect",
      "response_instructions": "",
      "synthesize": {"goal": "Book a table: ask the party size and the date.",
        "inputs": ["venue"], "return_keys": ["party_size", "visit_date"],
        "on_failure": "sorry"},
      "transitions": [
        {"target_state": "done", "description": "ok", "priority": 1,
         "conditions": [{"description": "ok", "requires_context_keys": ["synthesis_result"],
           "logic": {"==": [{"var": "synthesis_result.status"}, "ok"]}}]},
        {"target_state": "sorry", "description": "failed", "priority": 2,
         "conditions": [{"description": "failed", "requires_context_keys": ["synthesis_result"],
           "logic": {"in": [{"var": "synthesis_result.status"}, ["failed", "aborted"]]}}]}]},
    "done": {"id": "done", "description": "done", "purpose": "done",
      "response_instructions": "Confirm."},
    "sorry": {"id": "sorry", "description": "sorry", "purpose": "sorry",
      "response_instructions": "Apologise."}
  }
}
```

Give the host's `API` what those states need with `registry.api_options()`:

```python
from fsm_llm import API

api = API.from_definition(
    host_definition,          # the JSON above as a dict
    llm_interface=cheap_llm,  # the host's own LLMInterface
    **registry.api_options(),
)
conv_id, _ = api.start_conversation({"venue": "Luna"})
api.run_until_terminal(conv_id, max_steps=120)
# With a user in the loop, call this after each message instead:
#   api.converse("four people, Friday", conv_id); registry.drive(api, conv_id)
```

## Things to know

- `verified` means the gates passed. It is not a proof that the procedure is correct. A comparison bench of this package was inconclusive, so do not assume a compiled procedure beats a hand-written FSM or an agent.
- Without an embedder, only the exact same goal (ignoring case and spacing) is reused. With one, a stored goal is reused at a cosine similarity of `policy.reuse_min_score` (default 0.8) or more.
- Key names do not have to be identical for a reuse. A stored procedure is a candidate when every input it requires is available in the request and its return keys cover all the requested ones, so a request with extra inputs or fewer return keys can reuse it. It must also pass the admission check under its stored keys and under the requested keys.
- A stored procedure that fails that key-name test (for example, a renamed return key) is not reused. It may be shown to the strong model as an example for the new compile.
- Approval fails closed. If approval is needed and there is no `reviewer`, or the reviewer raises or returns anything but `True`, the procedure is refused.
- A procedure may not contain `llm`, `call`, `parallel` or `wait` states. One that does is refused when it is stored or served (reason `completion_unsupported`), even if G5 let a listed `call` through.
- The child gets only the declared inputs and returns only the declared return keys. The `synthesize` form runs it with a limit of 40 steps.
- The goal is treated as untrusted text: cut to 2000 characters, control characters stripped, and fenced before the model sees it.
- A provider outage in the strong model's call that writes the FSM is raised to the caller, with no retry (`obtain` raises `SynthesisError`). An outage in the simulation step is not raised: if the scenario writer fails, only the happy path is played, and if every trial fails to run, the compile ends failed with reason `not_simulated`.
- The library directory holds `definitions/<sha256>.json` and `records/<sha256>.json`. A corrupt file raises `LibraryError` and is never overwritten. Two processes sharing one directory can lose run counts.
- A simulator's judge model must be different from the model that compiles, unless the simulator was built with `allow_same_model=True`.
