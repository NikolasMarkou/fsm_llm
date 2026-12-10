# fsm_llm.synthesis

Runtime FSM synthesis, shipped inside the `llm-fsm` package as the subpackage `fsm_llm.synthesis` (folder `src/fsm_llm/synthesis`). A model compiles a goal into a finite state machine (FSM, a conversation described as states and transitions), a stack of checks decides whether the result may run, a file-backed library stores it, and a `SynthesizeExecutor` runs it as a pushed child of a host conversation.

## What it is for

Some conversations cannot be written ahead of time: "collect what this particular visa form needs" depends on a goal that only shows up at run time. This package lets a host conversation ask for a procedure by goal. A strong model writes the FSM as JSON. The package does not trust that JSON. It runs it through gates (static checks, a dead-edge check and a bounded simulation), adds a safe abort path, optionally asks a human to approve it, and stores it by content hash so the same goal is not compiled twice. Then a `SynthesizeExecutor` on the host's `API`, on the host's own (usually cheaper) model, pushes the procedure as a child conversation, runs it without user messages or with them, pops it and hands back only the declared return keys.

It also covers the afterlife of a procedure: run traces that hold no values, a diagnosis of why runs failed, and a repair loop that asks the model for a small patch and promotes it only after re-checking and replaying it.

## How it works

```mermaid
flowchart TD
    G[goal text, input names, return key names] --> L{library search: signature filter, then goal score}
    L -- hit that passes re-verification --> R
    L -- miss --> M[strong model writes FSM JSON, one request per round]
    M --> V[G1 to G5 and G6a on the raw JSON, then G6b if a simulator is given]
    V -- failures as text, at most 3 repair rounds --> M
    V -- pass --> A[G7 approval if required, store as verified]
    A --> R[SynthesizeExecutor and settle: push child, run, pop, merge return keys on status ok]
    R --> O[synthesis_result: status, procedure_id, version, reason]
```

The gates, in the order they run on a compile:

- G1: the JSON loads as a core `FSMDefinition`, the same load `API` does.
- G2: the core `FSMValidator` reports no error (its warnings never fail a compile).
- G3: data flow (`fsm_llm.core.verify.flow`). A key an edge reads must be extracted earlier on every path or be an input; each return key must be guaranteed at the end.
- G4: liveness (`fsm_llm.core.verify.flow`). No trap, no loop without a firing exit, no edge hidden by an unconditional edge of lower priority number, no permanent tie, no path longer than `max_turns`.
- G5: the policy (`policy.check_policy`). Limits on states, edges, fields and text, reserved names, no persona, no secret-looking or internal key names, no model settings on a classification entry, no regex in a validation rule, completion tools only from an allow-list, no nested `synthesize` at depth 1.
- G6a: dead edges (`dryrun.py`). It tries a small pool of values per key through the real `TransitionEvaluator` and reports an edge no assignment can fire. No model call.
- G6b: simulation (`simulation.py`, `run_g6b` over a `fsm_llm.simulation.Simulator`). The simulator plays scripted users against the procedure on the interface it was given: a happy path built from the definition, plus scenarios of several kinds written by one model call (missing info, correction, off topic, adversarial). It passes when the happy-path rate and the overall pass rate both reach `policy.min_pass_rate` (default 0.5) and the happy path moves past the first state. For an edge outside the dead-edge fragment (arithmetic, one key against another) the happy path looks for a value with a bounded search through the real evaluator, so a valid compile gated on `a + b > 10` is no longer rejected for a happy path that could not fire it.
- G7: approval. Required when `policy.require_approval` is set or a `completion` state lists tools. A reviewer callable must return exactly `True`.

When all pass, an abort path is injected: a silent `abort` terminal state and a priority 0 edge to it on every non-terminal state, gated on the handler-only key `procedure_abort`. Nothing sets that key any more: the engine bounds the child (`max_steps=policy.max_turns` at the push), so the edge never fires. It stays, with `inject_abort`, `strip_abort` and the reserved names, as shipped: removing it would change the digest of every stored procedure, so it was left out of the E3 work (plan baa37f40 D-042) and waits for an owner decision about the library format.

The library is a directory keyed by the sha256 of the canonical definition. Each record has a lifecycle: `draft`, `verified`, `trusted`, `deprecated`. A compile is stored `verified`. A human moves it to `trusted` (`FSMLibrary.approve`), or a run count does when `trust_after_successes` is set. Nothing leaves `deprecated`: a compile that reproduces a deprecated digest is refused with `lifecycle_too_low`, one that reproduces a `draft` returns it `verified`.

Reuse: the search first filters on the signature (every required input available, return keys covered, tools allowed, lifecycle high enough), then scores the survivors against the stored goal. With no embedder the score is 1.0 only for the same goal after lowercasing and whitespace normalising (punctuation counts), and at most 0.5 otherwise, so only an exact match is reused. With an embedder (a function from texts to vectors) the score is a cosine, reused at or above `policy.reuse_min_score` (default 0.8). A hit is re-verified (G1 to G6a on the stored form) before it runs.

A compile after a miss may carry one near miss in its request: the stored procedure that only its key names refuse, scored as a reuse would be, as a fenced block of untrusted data (`FSMLibrary.near_misses`). It is never reused or remapped; the new compile passes every gate.

## Files

- `synthesizer.py` - `FSMSynthesizer` (`compile`, `obtain`, `approval`), `Procedure`, `CompileResult`, `ProcedureApprovalRequest`, `reviewer_from_hitl`.
- `reply.py` - the reply judge: `_judge`, `normalise_extraction`, `_repair_brackets`.
- `policy.py` - `SynthesisPolicy` (every limit), `check_policy` (G5), `needs_approval`, `inject_abort`, `strip_abort`.
- `gates.py` - `run_gates`, `verify_stored`, `GateReport`, `GateFinding`; composes G1 to G5 and G6a.
- `dryrun.py` - `analyze_dryrun` (G6a).
- `simulation.py` - `run_g6b`, `replay_g6b`, `SimulationReport`, `happy_path` (G6b; the generic `Simulator` is `fsm_llm.simulation`).
- `prompts.py` - the compile and patch prompts, the goal fence, a worked example FSM.
- `library.py` - `FSMLibrary`, `LibraryRecord`, `LibraryMatch`, `digest_of`.
- `executor.py` - `SynthesizeExecutor`: the `synthesize` state run on the engine (`API(executors=...)`), the only driver; a bare `API` refuses the state with `MissingExecutorError` (plan baa37f40, steps 20 and 22; `ProcedureRunner` is gone).
- `executor_trace.py` - the trace emitters of the executor, split out of `executor.py`.
- `procedures.py` - the pure helpers of a run: `runnable_reason`, `reason_of`, the result record and the round strings.
- `tools.py` - `create_procedure_tools`: the agent tools `obtain_procedure` and `run_procedure`.
- `traces.py` - `RunTrace` (with the event-log evidence fields `failures`, `misses`, `scopes`, `bad_extractions`), `TraceRecorder`.
- `diagnose.py` - `diagnose`, `Diagnosis`: the outage precheck, `malformed-extraction`, `intent-out-of-scope`, the observed `extraction-miss` (these read the event log, so they are inert with the log off) and the older rules.
- `patch.py` - `apply_patch`: the state scope around `fsm_llm.core.definitions.apply_json_patch`, the RFC 6902 subset (`add`, `remove`, `replace`, `test`).
- `repair.py` - `propose_patch`, `repair_procedure`, `PromotionResult`.
- `constants.py` - reserved names, status and reason codes, lifecycle names, caps.
- `exceptions.py` - the `SynthesisError` family.
- `__init__.py`, `__version__.py` - public exports and the version (the same as `fsm_llm`).

## How to use it

The package ships with `llm-fsm`; the `synthesis` extra adds no dependency. Import it by name, because `import fsm_llm` loads no synthesis module. Compile and reuse, offline, with a scripted strong model (a real one is `FSMSynthesizer(model="...")`):

```python
import json, tempfile
from fsm_llm.core.definitions import CompletionResponse
from fsm_llm.llm import LLMInterface
from fsm_llm.synthesis import FSMLibrary, FSMSynthesizer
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
    synth = FSMSynthesizer(strong, library=FSMLibrary(root))
    goal = "Book a table: ask the party size and the date."
    keys = ["party_size", "visit_date"]
    first = synth.obtain(goal, inputs=["venue"], return_keys=keys)
    again = synth.obtain(goal, inputs=["venue"], return_keys=keys)
    print(first.source, first.record.lifecycle)        # compiled verified
    print(again.source, again.digest == first.digest)  # library True
    print(strong.calls)                                # 1
```

A host FSM names a procedure with the `synthesize` state field. The state is silent, and its edges read `synthesis_result.status` (`ok`, `failed`, `aborted`; `running` while it works):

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

A `SynthesizeExecutor` registered on the `API` gives the state its meaning; the core loops drive it. `api` is an `fsm_llm.API` built from that definition on the host's model:

```python
from fsm_llm import API
from fsm_llm.synthesis import SynthesizeExecutor

api = API.from_definition(
    host_definition,                                    # the JSON above as a dict
    llm_interface=cheap_llm,
    executors={"synthesize": SynthesizeExecutor(synth)},
)
conv_id, _ = api.start_conversation({"venue": "Luna"})
api.run_until_terminal(conv_id, max_steps=40)           # message-free
# or, with a user in the loop: api.converse("four people, Friday", conv_id)
# streaming forms: api.run_until_terminal_stream(conv_id, max_steps=40), api.converse_stream(message, conv_id)
```

Agent tools: `create_procedure_tools(synth, runner_llm=cheap_llm)` returns a `ToolRegistry` with `obtain_procedure(goal, return_keys, inputs)` and `run_procedure(procedure_id, inputs)`. Pass it to an agent such as `create_agent("react", registry)`.

Traces and repair: `TraceRecorder(library.add_trace)` is a `trace_sink` for `SynthesizeExecutor(..., trace_sink=...)`. Later, `diagnose(traces, definition, policy, return_keys=...)` names the fault, `propose_patch(...)` asks the model for ops, and `repair_procedure(parent_digest, ops, library=..., synthesizer=..., simulator=...)` judges them and writes nothing unless you pass `write=True`.

## Things to know

- `verified` means the gates passed. G6a is a coarse check, and G6b is a model-driven simulation judged by a scripted happy path and a few generated scenarios, so a passing procedure is not proven correct, and a simulation run on the same model that wrote the procedure is a weak signal.
- The goal is untrusted caller text. It reaches the strong model only inside a fenced block (`GOAL BEGIN` and `GOAL END` lines), cut to 2000 characters, control characters stripped, and the characters `[ ] < >` replaced so it cannot spell a marker. Generated text shown to a human or an agent carries a fixed untrusted label as its first line. Key names must be plain identifiers.
- A compile may not set a persona (the host's persona is injected at push), may not use reserved names (`abort`, `procedure_abort`, `synthesis_result`) and may not write a regex. The model is told these rules, and G5 enforces them.
- Approval fails closed. A reviewer that raises, returns something other than `True`, or is missing when approval is required refuses the procedure. A compile that lists `completion` tools needs approval, but `SynthesizeExecutor` and `run_procedure` refuse any procedure with a `completion` state (`completion_unsupported`).
- The child runs with its own context: only the declared inputs go in, and only the return keys come back, and only when every one is present and the child was not aborted. A child that spends `policy.max_turns` turns in total (counted by the engine over the life of its frame, whoever drives them, a hand-run `API.advance` included) ends as `aborted` with reason `budget_spent` and nothing merges.
- One turn per conversation at a time, like `API.converse` (the engine's turn gate): the executor holds no lock of its own, and the compile runs inside the turn.
- `FSMSynthesizer` has async twins `acompile`, `aobtain` and `aapproval` (the sync names are thin wrappers): the strong model is awaited, a simulator, the library search and the reviewer run on worker threads, and a cancel stores and approves nothing. A cancelled await returns at once while a reviewer or simulator already running keeps going to its end and its late result is dropped. `Simulator` and `repair_procedure` have no async twin yet; the executor runs on the engine's async turn body.
- The result key is skip-if-set: a state that should run again on re-entry must clear `synthesis_result` on entry (core `clear_keys_on_entry`).
- Failures are reported as fixed reason codes in the result (`inputs_missing`, `return_keys_missing`, `provider_error`, `library_error`, `compile_failed`, `push_failed`, `approval_required`, `approval_denied`, `reviewer_error`, `depth_refused`, `completion_unsupported`, `lifecycle_too_low`, `not_simulated`, `budget_spent`, `unexpected_error`), never exception text. The tools reply `failed: <code>` the same way, plus `bad_arguments` and `needs_user_input`. A run that stalled on a provider outage counts no run in the library, in the runner and in the tools alike.
- Library layout under its root: `definitions/<sha256>.json`, `records/<sha256>.json`, `traces/<sha256>.jsonl`, `scenarios/<sha256>.json`, `patches/<sha256>.json` (named by the child that the patch produced). Every write goes to a temp file, is synced, then replaced into place. A corrupt file raises `LibraryError` and is never overwritten. A symlink is refused. Two processes on one directory are last writer wins on the run counters.
- Traces hold names, type names, state ids, codes and counts and no value, user text or reply. Only a run that failed for the procedure's own reasons (`budget_spent`, `return_keys_missing`) can justify a patch; an outage or a refusal never does.
- Repair is propose-only by default. A repaired child is stored `verified`, never `trusted`, and only after it passes G1 to G6b and a replay against the parent. A trusted parent is never deprecated.
- A provider outage during a compile raises `SynthesisError` chained from `LLMResponseError`, with no retry and no provider text.
- Layering: this package imports core, the layer packages `fsm_llm.tools`, `fsm_llm.policy`, `fsm_llm.okf`, `fsm_llm.llm`, `fsm_llm.engine` and `fsm_llm.runtime` (the engine's settle step reads `fsm_llm.runtime.usage` for the outage position on behalf of the executor), and the kernel; it imports no `fsm_llm.agents` module (`EmbedTextsFn` and `cosine_similarity` are `fsm_llm.llm` names; `import fsm_llm.synthesis` loads no agents module) and imports no `fsm_llm.eval` module (the simulator and the statistics are `fsm_llm.simulation`); none of `agents`, `eval` or the layers import it. It makes no provider call of its own: every request goes through an `LLMInterface`.
- Bench: the pre-registered comparison (compiled FSM against an in-context ReAct agent, with a hand-written FSM as a harness check) ran blocks `s0`, `s1` and `s2`; all three verdicts are INCONCLUSIVE. Its script and rows were deleted and live in git history (plan baa37f40 D-012); the results and their limits are in `docs/synthesis.md`. Every role and every arm used the same model, so there is no strong and cheap split.
