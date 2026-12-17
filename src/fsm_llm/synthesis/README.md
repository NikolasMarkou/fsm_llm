# fsm_llm.synthesis

Runtime FSM synthesis, shipped inside the `llm-fsm` package as the subpackage `fsm_llm.synthesis` (folder `src/fsm_llm/synthesis`). A model compiles a goal into a finite state machine (FSM, a conversation described as states and transitions), a stack of checks decides whether the result may run, a file-backed library stores it, and the engine runs it as an evaluated graph inside a host conversation. The compile is itself a document; `SynthesisRegistry` serves it to the host.

## What it is for

Some conversations cannot be written ahead of time: "collect what this particular visa form needs" depends on a goal that only shows up at run time. This package lets a host conversation ask for a procedure by goal. A strong model writes the FSM as JSON. The package does not trust that JSON. It runs it through gates (static checks, a dead-edge check and a bounded simulation), optionally asks a human to approve it, and stores it by content hash so the same goal is not compiled twice. Then the host's `API`, on the host's own (usually cheaper) model, pushes the procedure as a child conversation, runs it without user messages or with them, pops it and hands back only the declared return keys.

## How it works

```mermaid
flowchart TD
    G[goal text, input names, return key names] --> L{library search: signature filter, then goal score}
    L -- hit that passes re-verification --> R
    L -- miss --> M[strong model writes FSM JSON, one request per round]
    M --> V[G1 to G5 and G6a on the raw JSON, then G6b if a simulator is given]
    V -- failures as text, at most 3 repair rounds --> M
    V -- pass --> A[G7 approval if required, store as verified]
    A --> R[call with eval: push child, run, pop, merge return keys on status ok]
    R --> O[synthesis_result: status, procedure_id, version, reason]
```

The gates, in the order they run on a compile:

- G1: the JSON loads as a core `FSMDefinition`, the same load `API` does.
- G2: the core `FSMValidator` reports no error (its warnings never fail a compile).
- G3: data flow (`fsm_llm.core.verify.flow`). A key an edge reads must be extracted earlier on every path or be an input; each return key must be guaranteed at the end.
- G4: liveness (`fsm_llm.core.verify.flow`). No trap, no loop without a firing exit, no edge hidden by an unconditional edge of lower priority number, no permanent tie, no path longer than `max_turns`.
- G5: the policy (`policy.check_policy`). Limits on states, edges, fields and text, reserved names, no persona, no secret-looking or internal key names, no model settings on a classification entry, no regex in a validation rule, completion tools only from an allow-list, no `synthesize` state inside a procedure.
- G6a: dead edges (`dryrun.py`). It tries a small pool of values per key through the real `TransitionEvaluator` and reports an edge no assignment can fire. No model call.
- G6b: simulation (`simulation.py`, `run_g6b` over a `fsm_llm.simulation.Simulator`). The simulator plays scripted users against the procedure on the interface it was given: a happy path built from the definition, plus scenarios of several kinds written by one model call (missing info, correction, off topic, adversarial). It passes when the happy-path rate and the overall pass rate both reach `policy.min_pass_rate` (default 0.5) and the happy path moves past the first state. For an edge outside the dead-edge fragment (arithmetic, one key against another) the happy path looks for a value with a bounded search through the real evaluator, so a valid compile gated on `a + b > 10` is no longer rejected for a happy path that could not fire it.
- G7: approval. Required when `policy.require_approval` is set or an `llm` state lists tools. A reviewer callable must return exactly `True`.

When all pass, the procedure is stored as it is. There is no abort path: the engine bounds the child (40 turns, the `max_steps` of the emitted call). A procedure an older version stored with the removed `abort` state fails G5 on its priority 0 edge, so it is skipped with a warning and the goal is compiled again (plan b437dce8 D-005).

The library is a directory keyed by the sha256 of the canonical definition. Each record has a lifecycle: `draft`, `verified`, `trusted`, `deprecated`. A compile is stored `verified`. A human moves it to `trusted` (`FSMLibrary.approve`), or a run count does when `trust_after_successes` is set. Nothing leaves `deprecated`: a compile that reproduces a deprecated digest is refused with `lifecycle_too_low`, one that reproduces a `draft` returns it `verified`.

Reuse: the search first filters on the signature (every required input available, return keys covered, tools allowed, lifecycle high enough), then scores the survivors against the stored goal. With no embedder the score is 1.0 only for the same goal after lowercasing and whitespace normalising (punctuation counts), and at most 0.5 otherwise, so only an exact match is reused. With an embedder (a function from texts to vectors) the score is a cosine, reused at or above `policy.reuse_min_score` (default 0.8). A hit is re-verified (G1 to G6a on the stored form) before it runs.

A compile after a miss may carry one near miss in its request: the stored procedure that only its key names refuse, scored as a reuse would be, as a fenced block of untrusted data (`FSMLibrary.near_misses`). It is never reused or remapped; the new compile passes every gate.

## Files

- `host.py` - `SynthesisRegistry` (the public entry point: the `targets=` and `tools=` of a host `API`, `obtain`, `drive`) and `Obtained`.
- `documents/compile.json` - the compile as an FSM document: reuse, ask, judge, repair, simulate, approve, store.
- `compile_primitives.py` - the private tools of that document.
- `reply.py` - the reply judge: `_judge`, `normalise_extraction`, `_repair_brackets`.
- `policy.py` - `SynthesisPolicy` (every limit), `check_policy` (G5), `needs_approval`.
- `gates.py` - `run_gates`, `verify_stored`, `GateReport`, `GateFinding`; composes G1 to G5 and G6a.
- `dryrun.py` - `analyze_dryrun` (G6a).
- `simulation.py` - `run_g6b`, `SimulationReport`, `happy_path` (G6b; the generic `Simulator` is `fsm_llm.simulation`).
- `prompts.py` - the compile prompts, the goal fence, a worked example FSM.
- `library.py` - `FSMLibrary`, `LibraryRecord`, `LibraryMatch`, `digest_of`.
- `procedures.py` - `admission` (the one refusal a procedure meets before it is stored or served) and `procedure_source` (the `ExecutableRegistry` source that offers the runnable stored procedures).
- `primitives.py`, `primitive_support.py` - `create_graph_tools`: the six tools `graph_check`, `graph_patch`, `graph_simulate`, `library_search`, `library_get` and `library_put` that a `call` state applies in place (shells over the gates, `apply_json_patch`, `run_g6b` and `FSMLibrary`; plan b437dce8 step 22). A put is a `draft` unless the host passes `approve_put=True` or `verified_put=True`, and stored procedure text comes back under `PROCEDURE_UNTRUSTED_LABEL`.
- `constants.py` - reserved names, status and reason codes, lifecycle names, caps.
- `exceptions.py` - the `SynthesisError` family.
- `__init__.py`, `__version__.py` - public exports and the version (the same as `fsm_llm`).

## How to use it

The package ships with `llm-fsm`; the `synthesis` extra adds no dependency. Import it by name, because `import fsm_llm` loads no synthesis module. Compile and reuse, offline, with a scripted strong model (a real one is `SynthesisRegistry(model="...")`):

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

A host FSM names a procedure with the `synthesize` state field. The loader expands the state into `call` states, and its edges read `synthesis_result.status` (`ok`, `failed`, `aborted`):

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

A `SynthesisRegistry` gives the `API` what the expanded states name; the core loops drive it:

```python
from fsm_llm import API

api = API.from_definition(
    host_definition,                                    # the JSON above as a dict
    llm_interface=cheap_llm,
    **registry.api_options(),
)
conv_id, _ = api.start_conversation({"venue": "Luna"})
api.run_until_terminal(conv_id, max_steps=120)          # message-free
# or, with a user in the loop, after each message:
#   api.converse("four people, Friday", conv_id); registry.drive(api, conv_id)
```


## Things to know

- `verified` means the gates passed. G6a is a coarse check, and G6b is a model-driven simulation judged by a scripted happy path and a few generated scenarios, so a passing procedure is not proven correct, and a simulation run on the same model that wrote the procedure is a weak signal.
- The goal is untrusted caller text. It reaches the strong model only inside a fenced block (`GOAL BEGIN` and `GOAL END` lines), cut to 2000 characters, control characters stripped, and the characters `[ ] < >` replaced so it cannot spell a marker. Generated text shown to a human or an agent carries a fixed untrusted label as its first line. Key names must be plain identifiers.
- A compile may not set a persona (the run speaks with the host's persona), may not use the reserved name `synthesis_result` and may not write a regex. The model is told these rules, and G5 enforces them.
- Approval fails closed. A reviewer that raises, returns something other than `True`, or is missing when approval is required refuses the procedure. A compile that lists `llm` tools needs approval, and a procedure with an `llm` state is refused all the same (`completion_unsupported`).
- The child runs with its own context: only the declared inputs go in, and only the return keys come back, and only when every one is present and the child was not aborted. A child that spends its 40 turns in total (counted by the engine over the life of its frame, whoever drives them, a hand-run `API.advance` included) ends as `aborted` with reason `budget_spent` and nothing merges.
- One turn per conversation at a time, like `API.converse`: the compile and the run are turns of the conversation, so every async twin of the `API` drives them. `SynthesisRegistry.aobtain` is the async body of `obtain`.
- A synthesize state entered again obtains again (a reuse, when the library holds the procedure).
- Failures are reported as fixed reason codes in the result (`inputs_missing`, `return_keys_missing`, `library_error`, `compile_failed`, `push_failed`, `unknown_target`, `approval_required`, `approval_denied`, `completion_unsupported`, `lifecycle_too_low`, `not_simulated`, `run_lost`, `budget_spent`), never exception text. A run that ended `aborted` counts no run in the library.
- Library layout under its root: `definitions/<sha256>.json`, `records/<sha256>.json`. Every write goes to a temp file, is synced, then replaced into place. A corrupt file raises `LibraryError` and is never overwritten. A symlink is refused. Two processes on one directory are last writer wins on the run counters.
- A provider outage during a compile raises to the host, with no retry (`obtain` raises `SynthesisError` chained from `LLMResponseError`).
- Layering: this package imports core, the layer packages `fsm_llm.tools`, `fsm_llm.policy`, `fsm_llm.okf`, `fsm_llm.llm`, `fsm_llm.engine` and `fsm_llm.runtime`, and the kernel; it imports no `fsm_llm.agents` module (`EmbedTextsFn` and `cosine_similarity` are `fsm_llm.llm` names; `import fsm_llm.synthesis` loads no agents module) and imports no `fsm_llm.eval` module (the simulator and the statistics are `fsm_llm.simulation`); none of `agents`, `eval` or the layers import it. It makes no provider call of its own: every request goes through an `LLMInterface`.
- Bench: the pre-registered comparison (compiled FSM against an in-context ReAct agent, with a hand-written FSM as a harness check) ran blocks `s0`, `s1` and `s2`; all three verdicts are INCONCLUSIVE. Its script and rows were deleted and live in git history (plan baa37f40 D-012); the results and their limits are in `docs/synthesis.md`. Every role and every arm used the same model, so there is no strong and cheap split.
