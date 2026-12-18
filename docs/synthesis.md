# Runtime FSM Synthesis

> Covers FSM-LLM v0.16.0

Some conversations cannot be written ahead of time. "Collect what this visa form needs" depends on a goal that only shows up at run time. `fsm_llm.synthesis` lets a host conversation ask for a procedure by goal: a model writes a finite state machine (FSM) for it, a stack of checks decides whether that FSM may run, a library stores it, and the engine runs it as a child of the host conversation. The compile is itself an FSM document and the run is a `call` with `eval`; a `SynthesisRegistry` gives an `API` what both need.

**Status of the evidence.** The code is tested offline with scripted models. The pre-registered live comparison (a compiled FSM against an in-context ReAct agent, with a hand-written FSM as a harness check; its script and rows were deleted and live in git history) ran three blocks, `s0`, `s1` and `s2`, and every verdict is INCONCLUSIVE. Every role and every arm used the same model, `ollama_chat/bonsai-2:27b` (Q2_0, 2-bit): there is NO strong/cheap split, so no strong-compile/cheap-run cost asymmetry was tested. No result in these docs says a compiled procedure helps; see "Live results" below.

## When to use it

Use it when the shape of a sub-conversation is known only at run time and you want the host's own, usually cheaper, model to run it with guardrails. Do not use it when you can write the FSM yourself: a hand-written FSM is cheaper, easier to review and is what the bench will compare against. A procedure cannot call tools (a compile that holds an `llm` state may not run), cannot set a persona and cannot be longer than the policy allows (12 states by default).

`import fsm_llm` loads no synthesis code. Import it by name:

```python
from fsm_llm.synthesis import FSMLibrary, SynthesisRegistry
```

The `synthesis` extra adds no dependency and there is no console script or command line: compile from Python or from a `synthesize` state. Importing `fsm_llm.synthesis` loads no agents, reasoning or eval module (a test pins it) and nothing in core imports it back.

## A host with a synthesize state

A host FSM names a procedure with a `synthesize` state. The state is silent (no `response_instructions`), carries the goal and the key names, and routes on `synthesis_result.status`. Save this as `concierge.json`:

```json
{
  "name": "Concierge",
  "description": "Greets a guest and books a table with a procedure written on demand",
  "initial_state": "greet",
  "persona": "A calm, friendly concierge",
  "states": {
    "greet": {
      "id": "greet",
      "description": "Welcome the guest",
      "purpose": "Greet the guest",
      "response_instructions": "Welcome the guest to the venue.",
      "transitions": [{"target_state": "gather", "description": "Always continue"}]
    },
    "gather": {
      "id": "gather",
      "description": "Run the booking procedure",
      "purpose": "Collect the party size and the date",
      "response_instructions": "",
      "synthesize": {
        "goal": "Book a table: ask the party size and the date.",
        "inputs": ["venue"],
        "return_keys": ["party_size", "visit_date"],
        "on_failure": "sorry"
      },
      "transitions": [
        {
          "target_state": "done",
          "description": "The procedure returned the booking",
          "priority": 1,
          "conditions": [{
            "description": "The procedure finished",
            "requires_context_keys": ["synthesis_result"],
            "logic": {"==": [{"var": "synthesis_result.status"}, "ok"]}
          }]
        },
        {
          "target_state": "sorry",
          "description": "The procedure failed or was stopped",
          "priority": 2,
          "conditions": [{
            "description": "The procedure did not finish",
            "requires_context_keys": ["synthesis_result"],
            "logic": {"in": [{"var": "synthesis_result.status"}, ["failed", "aborted"]]}
          }]
        }
      ]
    },
    "done": {
      "id": "done",
      "description": "Booking confirmed",
      "purpose": "Confirm the booking",
      "response_instructions": "Confirm the booking using party_size and visit_date."
    },
    "sorry": {
      "id": "sorry",
      "description": "Booking failed",
      "purpose": "Apologise",
      "response_instructions": "Apologise and say the booking could not be made."
    }
  }
}
```

The loader checks a synthesize state against the real transition evaluator, so a wrong edge fails at load, not in production:

- Every edge of the state must read `synthesis_result` (or a `handler_only_keys` entry), or it would fire before a result was written.
- No edge may pass while the result is absent or `running`.
- The edge to `on_failure` must pass for `status` `failed` AND for `aborted`. Write it as `status in [failed, aborted]`. A bare `== "failed"` is refused, because an aborted procedure would otherwise strand the host.
- That edge must also WIN at both samples: it is the unique winner of the real ranking (the lowest `priority` number among the passing edges). An edge with a lower number that also passes, or a tie at the lowest number, is refused (a tie would go to the classifier model on the failure path). The failure edge reads the result key only; a retry gate belongs on a retry edge with a LOWER number. For the same reason a separate edge for `aborted` (`status == aborted` to another state, ahead of the failure edge) is refused: make `on_failure` a router state whose own edges read `synthesis_result.status` and branch on `aborted` and on `failed` (a snippet is in the synthesize section of [fsm_design.md](./fsm_design.md)). The router costs one turn: it is silent and a transition runs on the turn after the state is entered, so after a failure the conversation stops in the router and the next turn, a user message or an `advance`, gets an empty reply before it moves on to the route. The single failure edge `status in [failed, aborted]` straight to a reply state has no such turn, and it sends both outcomes to one state.
- A synthesize state declares no extraction, no `llm` and no `call`, wears no role, and `on_failure` must be one of its own transition targets.

`synthesize` is a derived form: the loader expands the state into `call` states before the definition is validated. A state `gather` becomes four:

| State | What it does |
| --- | --- |
| `gather` | applies the executable `synthesis.compile` with the goal and the key names; a missing input ends it before any model call |
| `gather__run` | runs the graph the compile returned (`call.eval`, an empty allow-list) with the declared inputs, under a budget of 40 turns, and merges the declared return keys |
| `gather__count` | writes `{status, procedure_id, version, reason}` to `synthesis_result` and applies the tool `synthesis_record_run` (the run counters of the library); a compile that gave no procedure comes here too |
| `gather__done` | drops the keys the form wrote for itself and carries the transitions the author wrote |

The keys `synthesis_result_graph`, `_id`, `_version`, `_compile`, `_run` and `_count` (the result key plus a suffix) belong to the form and exist only while it runs: after it, only `synthesis_result` and the return keys are left in the context and in later prompts. A state id the form needs may not exist in the definition.

A `SynthesisRegistry` serves the executable and the tool: pass `**registry.api_options()` to the `API`. This runs offline with scripted interfaces (`Strong` stands in for the strong model, `Host` for the host's cheap model); with real models you pass `SynthesisRegistry(model="...")` and an `API` built the usual way:

```python
import json
import tempfile

from fsm_llm import API
from fsm_llm.core.definitions import (
    CompletionResponse,
    FieldExtractionResponse,
    ResponseGenerationResponse,
)
from fsm_llm.llm import LLMInterface
from fsm_llm.synthesis import FSMLibrary, SynthesisRegistry
from fsm_llm.synthesis.prompts import EXAMPLE_FSM

with open("concierge.json", encoding="utf-8") as f:
    host = json.load(f)


class Strong(LLMInterface):  # the compiler: returns a ready FSM as JSON text
    calls = 0

    def complete(self, request):
        self.calls += 1
        return CompletionResponse(kind="final", text=json.dumps(EXAMPLE_FSM))

    def generate_response(self, request):
        raise NotImplementedError


class Host(LLMInterface):  # the cheap model that runs the host and the child
    answers = {"party_size": 4, "visit_date": "Friday"}

    def generate_response(self, request):
        return ResponseGenerationResponse(message="ok", message_type="response", reasoning="")

    def extract_field(self, request):
        value = self.answers.get(request.field_name)
        return FieldExtractionResponse(
            field_name=request.field_name, value=value, is_valid=value is not None,
            confidence=1.0 if value is not None else 0.0, reasoning="",
        )

    def complete(self, request):
        raise NotImplementedError


strong = Strong()
with tempfile.TemporaryDirectory() as root:
    registry = SynthesisRegistry(strong, library=FSMLibrary(root))
    api = API.from_definition(host, llm_interface=Host(), **registry.api_options())
    for _ in range(2):
        conv_id, _ = api.start_conversation({"venue": "Luna"})
        api.run_until_terminal(conv_id, max_steps=120)  # message-free
        print(api.get_current_state(conv_id), api.get_data(conv_id)["synthesis_result"]["status"])
    print(strong.calls)                            # 1: the second booking reused the stored procedure
```

The output is `done ok` twice, then `1`. An `API` with no `targets=` refuses the definition with `MissingExecutorError`.

## The compile

`SynthesisRegistry(llm=None, *, model=None, policy=None, library=None, reviewer=None, embed=None, simulator=None, targets=None, tools=None)` is the host side. `llm` (anything implementing `complete`) or `model` (it builds a `LiteLLMInterface`) is the strong model; with neither, a compile speaks on the host `API`'s interface. `targets` is the host's own resolver for its other call targets and `tools` its own `ToolRegistry`.

The compile is the document `fsm_llm/synthesis/documents/compile.json`, run as a frame with private tools: look in the library, build the request, ask the strong model for FSM JSON, run the gates and, when they fail, send the failures back as text for up to `policy.max_repair_rounds` more rounds, ask for approval, store. A reply cut at `max_tokens` is a failed round and is never parsed. A provider outage is raised to the host, with no retry.

`registry.obtain(goal, *, inputs=(), return_keys, min_lifecycle="verified") -> Obtained` runs the same document with no host conversation (`aobtain` is its async body; it needs `llm` or `model`). `Obtained` has `digest`, `data`, `definition`, `version` and `rounds` (the failure codes of each round that did not pass). It raises `ValueError` for a bad goal or key name before any call, `SynthesisRefusedError` with a reason `code` for a refusal and `SynthesisError` for a compile that never passed (`details["rounds"]`) or an outage (chained from `LLMResponseError`).

### The gates

Every compile runs these checks, in this order, and reports all failures, not just the first:

1. **G1, loads.** The JSON loads as a core `FSMDefinition`, exactly as `API` would load it.
2. **G2, structure.** The core `FSMValidator` reports no error. Its warnings never fail a compile, and G2 is never stricter than the loader.
3. **G3, data flow** (`fsm_llm.core.verify.flow`). A key an edge reads must be extracted earlier on every path, or be a declared input. Each return key must be guaranteed when the procedure ends.
4. **G4, liveness** (`fsm_llm.core.verify.flow`). No trap, no loop without an exit that can fire, no edge hidden behind an unconditional edge of lower priority number, no permanent tie, no path longer than `policy.max_turns`.
5. **G5, policy** (`policy.check_policy`). Limits on states, edges, fields and text; reserved names; no persona; no `roles` table and no state `role` (`roles-set`, `role-set`: a role names a connection, tools and an approval object of the host, so a compile may not write one, not even a persona-only role; an empty table passes); no secret-looking or internal key names; no model setting on a classification entry; no regular expression in a validation rule; completion tools only from `policy.allowed_tools`; no `synthesize` state inside a procedure; no `call` state in a procedure at any depth (`call-state`: a compile may name an executable only through a `call` state and only one `SynthesisPolicy.allowed_executables` lists (default: none), and `parallel`, `wait` and a `call` that evaluates, spawns or hands over history stay refused: `call-setting`, `call-key`). It is an allow-list of fields, so a field nobody thought of is refused.
6. **G6a, dead edges** (`dryrun.py`). It tries a small pool of values per key through the real evaluator and reports an edge no assignment can fire. No model call. It is coarse on purpose: anything outside the fragment it understands counts as possibly firing, so it never rejects a good procedure for what it cannot read. One syntactic refusal sits beside the search: `!` or `!!` with more than one operand (`negation-operands`), because `!` reads only the first operand (and `!!` is always false with more than one), and the pool holds falsy values (0, `False`) for which such an edge passes, so a wrong edge such as `{"!": [{"var": "urgency"}, "high"]}` for "low or medium" looked fireable and reached `verified` (live, 9b); write `!=` or one operand.
7. **G6b, simulation** (`simulation.py`), only when a `fsm_llm.simulation.Simulator` is given. A scripted happy path built from the definition, plus scenarios written by one model call (`missing_info`, `correction`, `off_topic`, `adversarial`), are played against the procedure on the simulator's interface. It passes when the happy path and the overall pass rate both reach `policy.min_pass_rate` (default 0.5) and the happy path moves past the first state. For an edge outside the dead-edge fragment (arithmetic such as `a + b > 10`, one key against another) the happy path searches for a value through the real evaluator, a bounded best effort that never changes a G6a verdict; a dotted read keeps the filler. `require_simulation=True` makes it mandatory.

   The simulator is the generic `fsm_llm.simulation.Simulator(executor, judge=None, *, allow_same_model=False)`; G6b is the function `run_g6b(simulator, definition, ...)`, and the verdict (the pass rates and the happy path) is code owned by the gate, never read from a model. The `judge` is the interface that writes the scenarios (default: the executor). Roles: a judge that is the same object as the executor or the compiler, has an equal model name (`interface_model`, compared as the part after the last `/`, case folded, zero width characters removed: `Bonsai-2:27b`, `ollama/bonsai-2:27b` and `bonsai-2:27b` are one name), or whose model has no name is refused (`SimulationError` at the simulator, `SynthesisRefusedError` with code `judge_not_distinct` at `SynthesisRegistry(llm, simulator=...)`), and a compiler equal to the executor is allowed. The check fails closed on a double or interface with no `model`, so give each model a name or pass `allow_same_model=True` once; the single-model local setup does that and `SimulationReport.roles.same_model_allowed` then says so. It compares names only (in that form): a deeper alias, such as a deployment name of the same model, or two servers behind one name, pass, so it is a guard against the default and not a proof of independence. The names ride `SimulationReport.roles`, never `LibraryRecord.provenance`. The model that writes the scenarios does not judge the outcome of a run: no judge call exists yet.
8. **G7, approval.** Required when `policy.require_approval` is set or an `llm` state lists tools. See Approval below.

Classification states: `SynthesisPolicy(allow_classification=True)` adds one rule to the compile prompt that tells the model it may route on what the user means with `classification_extractions` (at least two intents, a fallback, never `model` or `prompt_config`). It is off by default and G5 is unchanged either way; turn it on only when the interface that runs the procedures implements `complete` (a classifying state on one that does not fails G6b and its run).

There is no abort path: the engine bounds the child with the lifetime turn budget of its frame (40 turns). An older version injected a silent `abort` terminal state with a priority 0 edge on every non-terminal state; it was removed (plan b437dce8 D-005), so a procedure stored with it fails G5 on that edge, is skipped with a warning and the goal is compiled again. The name `synthesis_result` is reserved: a compile may not declare, read or write it.

### What `verified` means

A compiled procedure that is admitted is stored as `verified`. That means the gates above passed: static checks, a dead-edge check and, if you passed a simulator, a bounded simulation over scenarios that a model wrote. It does not mean the procedure is correct. If the simulator runs on the same model that wrote the procedure, a passing simulation is partly the model agreeing with itself, which is a weaker signal than a separate judge. Review what matters before you trust it (see Approval).

## The library

`FSMLibrary(path)` is a directory. Each procedure is stored under the sha256 of its canonical definition: `definitions/<sha256>.json` and `records/<sha256>.json`, with nothing else beside them. Every write goes to a temp file, is synced, then replaced into place; a corrupt file raises `LibraryError` and is never overwritten, and a symlink is refused. Two processes on one directory are last writer wins on the run counters.

A record has a lifecycle: `draft`, `verified`, `trusted`, `deprecated`. A compile that passes the admission check is stored `verified`; one it refuses (a state of a kind a procedure may not hold, a failed re-verification, a missing approval) is not stored. A human moves it to `trusted` with `library.approve(digest, by)`, or run counts do when `policy.trust_after_successes` is set (never for a record whose provenance names a `repair`, an old library may hold one). Nothing leaves `deprecated`: a compile that reproduces a deprecated digest is refused with `lifecycle_too_low` (the compile is spent), and one that reproduces a `draft` digest returns it `verified`. A synthesize state's `min_lifecycle` (`verified` or `trusted`) says which stored procedures it will run.

### Reuse

`search` first filters on the signature (every required input available, the return keys covered, the tools allowed, the lifecycle high enough), then scores the survivors against the stored goal:

- With no embedder, only an identical goal reuses (lowercased, whitespace normalised; punctuation counts).
- With an embedder (a function from a list of texts to vectors, `embed=`), the score is a cosine and a stored procedure is reused at or above `policy.reuse_min_score` (default 0.8). That is a similarity claim: cosine ignores negation, so "book a table" and "do not book a table" can match. For exact reuse, leave `embed=None` or set `reuse_min_score=1.0`.

A hit is re-verified (G1 to G6a on the stored form) before it runs. A hit that fails, or that admission refuses for another reason (a state of a kind a procedure may not hold, a lifecycle below `min_lifecycle`, no G6b record under `require_simulation`, no approver where the policy needs one), is skipped with a warning and a compile follows.

The procedures that may run are also executables: `fsm_llm.synthesis.procedure_source(library, policy=None)` is a source factory for an `ExecutableRegistry` (register it in the registry's `sources` namespace). It offers each `verified` or `trusted` record that a compile's reuse would run, under the id `procedure.<first 12 of the digest>`, and never a `draft`, a `deprecated` record or one that needs an approval it does not have.

A compile after a miss may be shown a near miss: a stored procedure with the same lifecycle and tools filter and the same goal score (the reuse threshold of the same scale), refused only because its input or return key names differ. Its definition, if it passes G5, goes into the compile request as one fenced block under the untrusted procedure label, as data; it is never reused or remapped, and the new compile goes through every gate and approval as any other. A library that cannot give one does not fail the compile.

## Graph and library primitives

A graph that builds or repairs another graph can apply the gates, the patch applier, the simulator and the library as steps. `fsm_llm.synthesis.create_graph_tools(*, library, policy=None, simulator=None, embed=None, approve_put=False, verified_put=False)` returns six `ToolDefinition`s; register them on the `ToolRegistry` of `API(tools=)` and name them as `call` targets. The names use an underscore because a tool name allows no dot (`graph_check`, not `graph.check`). They are thin shells over `run_gates` and `check_fsm`, `apply_json_patch`, `run_g6b` and `FSMLibrary`; the library, policy, simulator and embedder are the host's and no call input names one.

| Tool | Arguments | Result |
| --- | --- | --- |
| `graph_check` | `definition`, `inputs`, `return_keys` | `{ok, findings, more}`: a finding is `{source, code, state, message, repair_text}`, `source` a gate id or `check`, at most 20 rows |
| `graph_patch` | `definition`, `patch` (RFC 6902: `add`, `remove`, `replace`, `test`) | `{status: ok, definition}`, or `failed/malformed_output` with the patch `code` and the `op` index |
| `graph_simulate` | `definition`, `goal`, `inputs`, `return_keys` | `{status, reason, findings, happy, overall, generated, calls}`; no simulator, or one whose judge is not a different model, is `failed/not_simulated`, a spent `policy.max_simulation_rounds` is `failed/budget_spent`, an outage `failed/provider_error` |
| `library_search` | `goal`, `inputs_available`, `return_keys`, `min_lifecycle`, `top_k` | `{status: ok, matches}`: digest, name, version, lifecycle, score, signature; the signature filter runs first, tools stay within `policy.allowed_tools` and `min_lifecycle` is `verified` or `trusted` |
| `library_get` | `digest` | `{status: ok, definition, digest, name, version, lifecycle}` or `failed/library_error` |
| `library_put` | `definition`, `goal`, `inputs_required`, `return_keys` | `{status: ok, digest, name, version, lifecycle}`, or `failed/compile_failed` with the findings (nothing stored) |

A definition passed in is untrusted: `graph_check`, `graph_simulate` and `library_put` run the gates at the model origin (G5 refuses a `call` state, a persona, a `roles` table), and a definition over 200,000 characters of JSON is refused. A definition in a result is never edited: if an internal-prefixed or secret-looking entry would be redacted, the call ends `failed/malformed_output` instead. A failure is a value, so a `returns` of a field it lacks ends the call `failed/return_keys_missing`; a malformed argument (a blank goal, a list of the wrong shape) raises. The gates do not judge that a definition fits the goal its caller names, so `library_put` stores a `draft`: no search and no compile's reuse serves it. It stores `verified` only when the host said so: `approve_put=True` flags the tool, so a human grants each put, and `verified_put=True` leaves it unflagged, for a host whose only caller of the put is its own gated compile document. There is no lifecycle argument, so a call never chooses `verified` and a primitive never sets `trusted`.

Stored procedure text leaves the library under the untrusted procedure label: the `definition` of `library_get` is an object with one key, the label, whose value is the definition (so a prompt that renders the result, or a `returns` of it, shows the label first), and a stored `goal` or `name` in a result starts with the label. `graph_check`, `graph_patch`, `graph_simulate` and `library_put` take the labelled form back as it is, and a patch of it stays labelled. Build one factory result per run: the simulation counter lives in it.

## Running a procedure

The compile and the steps around the run are turns of the conversation. `api.run_until_terminal(conversation_id, *, max_steps)` needs nothing more (leave room in `max_steps`: a compile is about ten steps, more with repair rounds). A host that answers one user message per turn calls `registry.drive(api, conversation_id)` after each message: it advances while a synthesize state is at work and no procedure waits for the user, and returns the replies of those steps.

The child gets only the declared `inputs`, speaks with the host's persona and runs on the host's own interface. When it ends, only the declared `return_keys` come back, and only if every one is present and the child was not stopped. The result `synthesis_result` is `{status, procedure_id, version, reason}`: `status` is `ok`, `failed` or `aborted`, and `reason` is a fixed code or `None`, never exception text. A compile that gave no procedure is `failed` with `inputs_missing`, `compile_failed`, `library_error`, `approval_required`, `approval_denied`, `completion_unsupported`, `lifecycle_too_low`, `not_simulated`, `run_lost` (a restart, resume or fork in the middle of the compile: its private tools are memory only) or `push_failed`, or `aborted` with `budget_spent` (`policy.max_synthesis_seconds`). A run that failed carries the reason of its call: `return_keys_missing`, `push_failed`, `unknown_target` (the graph names something off the empty allow-list) or `budget_spent` for a child that spent its turns. Branch on the code, not on any message.

The graph the compile returned is a public context value until it runs, so two things happen before it does. The registry is asked whether the value may run (`admits_graph_value`): under `require_approval` only the graph it handed out as the approved procedure may, and any other value ends `failed/run_lost` (so does a value compiled before a restart, and any value under a resolver that cannot answer). Then the `eval` gate judges the value, whatever put it into the context. A run that ended `ok` or `failed` is counted in the library once, and only for a procedure this registry handed out and only for the value it handed out; an `aborted` run and a lost one are not counted.

The monitor runs such a host too, under `fsm-llm-monitor --library DIR` only: it builds the registry in server code (the launch's model, a library at `DIR/synthesis`, the default policy with `max_synthesis_seconds` 90, no reviewer, no simulator) and drives the synthesize states after each message. A `call` state of the host's own stays refused there.

## Approval

A compile needs approval when `policy.require_approval` is set or it lists a tool. The compile document then calls the flagged tool `approve_procedure`, and the registry's `reviewer` answers it: a callback that takes an `ApprovalRequest` and approves only by returning `True`. `request.parameters["review"]` holds what to show (a Mermaid diagram of the procedure, the gate verdicts, the goal and a size summary, under a fixed untrusted label) and `request.parameters["digest"]` the digest. It fails closed: no reviewer and a reviewer that raises are `approval_required`, any other answer than `True` is `approval_denied`, and nothing is stored. The `approver` of the host `API` is never asked for a procedure. A stored procedure that the current policy needs approved and whose record has no approver is not reused; an approved one is reused without asking again.

```python
from fsm_llm.synthesis import SynthesisPolicy, SynthesisRegistry

registry = SynthesisRegistry(
    strong,
    library=library,
    policy=SynthesisPolicy(require_approval=True),
    reviewer=lambda request: input(request.parameters["review"] + "\nrun it? ") == "yes",
)
```

Approval records that the reviewer approved (`approved_by`) as provenance. It does NOT make the record `trusted`: that needs `library.approve(digest, by)`, a separate human edge.

## Limits

`SynthesisPolicy` is a frozen dataclass; a bad value raises `SynthesisError` at construction and is never clamped. The ones to know:

- Size of a procedure: `max_states` 12, `max_transitions_per_state` 6, `max_fields_per_state` 10, `max_text_chars` 600.
- Compile: `max_repair_rounds` 3, `max_compile_tokens` 8192, `max_synthesis_seconds` 300.
- Run: the child has 40 turns in total (the `max_steps` of the emitted `call`); `max_turns` 40 bounds the longest path G4 accepts.
- Simulation: `max_sim_turns` 12, `sim_trials` 2, `min_pass_rate` 0.5, `max_simulation_calls` 400.

## Live results

Three blocks of the comparison ran against `ollama_chat/bonsai-2:27b` on a local Ollama server (bench id `synthesis`; the script, rows, summaries, reports and pre-registrations were deleted from the tree and live in git history). The compiler, scenario writer, the bench's own runner of the time (the harness that drove a compiled procedure, since replaced by the executor of this page), ReAct agent and hand-written arm are ONE model: there is no strong/cheap split, a G6b pass is partly the model agreeing with itself, and no cost saving from a cheaper runner could appear. 16 judge-free tasks in four families (collect, route, branch, retry), 3 trials each; the primary unit is the first trial of each task. The verdict rule (SUPPORTED needs S above R with Fisher p under 0.05) is byte-identical in all three blocks.

| Block | S first trial (Wilson 95%) | H first trial | R first trial | All trials S / H / R of 48 | pass^3 S / H / R | S first-trial failures | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- |
| s0 | 6 of 16 (0.18 to 0.61) | 8 of 16 | 14 of 16 | 27 / 26 / 40 | 6 / 8 / 12 | 10 (8 compile) | INCONCLUSIVE (h = 8 of 16, below 10) |
| s1 | 15 of 16 (0.72 to 0.99) | 15 of 16 | 16 of 16 | 45 / 45 / 45 | 14 / 15 / 14 | 1 (compile) | INCONCLUSIVE (ceiling: s = 15 and r = 16) |
| s2 | 15 of 16 (0.72 to 0.99) | 16 of 16 | 16 of 16 | 47 / 47 / 46 | 15 / 15 / 15 | 1 (compile) | INCONCLUSIVE (ceiling: s = 15 and r = 16) |

Cost per block (prompt plus completion tokens over all 144 rows, wall time of the arm):

| Block | S tokens | S wall | H tokens | H wall | R tokens | R wall |
| --- | --- | --- | --- | --- | --- | --- |
| s0 | 826,182 + 186,111 | 5,433 s | 183,186 + 27,663 | 945 s | 536,759 + 92,680 | 2,869 s |
| s1 | 616,130 + 133,987 | 3,923 s | 175,211 + 26,435 | 869 s | 536,759 + 93,411 | 2,848 s |
| s2 | 613,642 + 130,506 | 3,991 s | 157,326 + 23,863 | 822 s | 536,759 + 92,601 | 2,902 s |

How to read this:

- No block shows a compiled procedure beating the ReAct agent. In s1 and s2 the three arms are within one task of each other on 16 tasks that this model has saturated, so the ceiling clause fires and the data cannot separate them. S is also the most expensive arm here: it pays a compile call and a bounded simulation (over 1,000 simulation calls per block), and with one model a reused procedure saves no cheaper-model cost. Reuse itself worked: 31 of 48 S rows in s1 and s2 made no compile call.
- s0 to s1 to s2 are NOT independent tests. After each block the failures were read in the raw calls and fixed, and the next block ran on the same 16 tasks. The gain of S from 6 to 15 of 16 shows the diagnosed defects were real and fixed on those tasks; it does not show the approach generalises.
- The hand-written arm and the ReAct arm are not comparable across blocks: the grader (s1) and two hand-written hints (s1, s2) changed between blocks, each disclosed in the pre-registration of the block that first used it.
- Single trials of this model are noisy: S r2 passed trial 1 and failed trials 2 and 3 of s1 on the same stored procedure; the ReAct arm (r1, two trials) and the hand-written arm (y2, one trial) ran out of turns re-asking in s2.

What each round changed (generic changes under `src/fsm_llm/synthesis/`, no task text there; a hygiene test checks it):

- s0 to s1 (D-091 to D-105): a compile-time instruction that names the key a gated state extracts; deterministic repair of a mismatched closing bracket in a compile reply; the loader's allowed JsonLogic operators in the compile prompt and in plain ASCII in the repair text; a note on what a key name is when a gate reads a computed one. Harness v2 (one grader for all arms, hand-written branch detail from the state's own question).
- s1 to s2 (D-106, D-107): a compile prompt rule that a key the goal says to decide needs a value gate over the allowed values; the hand-written route hint says to pick the label that fits the need.
- After s2 (D-108, D-109), NOT covered by any registered block: the compile prompt says `missing` is true only when a key is absent; a dead-edge repair line says the same once, and a failing happy-path repair line says that a key chosen from a list needs an `in` gate. They were checked by short smokes only (y2 passed without a repair; y3 passed after one round; S r4 failed twice before the second note existed; the smoke meant to check that second note was stopped at close before it ran a trial, so D-109 has no live check at all). No fourth block was run, so their effect is unmeasured.

Which rows predate which fix: every s0 row predates all of the above; s1 rows predate D-106 to D-109; s2 rows predate D-108 and D-109. The manifests of a block pin the source it ran against, so after later source edits `report <block>` refuses by design and the committed `REPORT_<block>.txt` is the record.

## Safety model

1. The goal is untrusted caller text. It reaches the strong model only inside a fenced block, cut to 2,000 characters, control characters stripped and the characters `[ ] < >` replaced, so it cannot spell a marker. It is never a setting or an instruction. System prompts are built from the policy alone.
2. Model-written text never becomes a setting. G5 is an allow-list, and the persona, model, prompt settings and regular expressions of a compile are refused. Text from a compile, a receipt or an approval request reaches a model or a person under a fixed untrusted label.
3. Return keys are the only way data leaves a child, and only on success. No goal, compile text, reply or provider text goes into an exception message, a finding or a result.
4. A compiled edge needs priority 1 or more, and the procedure ends only at a terminal state or at the budget of its frame.

## Known limits

- The live comparison is inconclusive: three blocks, one model for every role and arm, 16 tasks the model has saturated, the later two in-sample after fixes made from earlier failures, and no fourth block. There is no measured claim that a compiled procedure beats a ReAct agent or saves anything; see "Live results".
- Open defects seen live: a G6b false rejection when a label-restricted extraction instruction meets an edge with no value gate (the gate feeds the filler "sample"; D-106 and D-109 push the model toward an `in` gate, unmeasured); G6b passes some compiles that fail at run time; the 2-bit compiler repeats a dead edge when a repair line gives no reason; the ReAct and hand-written arms sometimes re-ask past `max_iterations`; G6a has an over-cap residual and the outage detection has blind spots (see above).
- `verified` is not proof of correctness (see above). G6a is coarse and G6b is only as good as the scenarios a model wrote.
- A procedure may hold a `call` to an executable `SynthesisPolicy.allowed_executables` lists: the `call` is admitted and the procedure runs (the store, a reuse and `procedure_source` all pass it). `llm`, `parallel` and `wait` states stay refused as `completion_unsupported`; a compile may list `llm` tools, but a procedure holding an `llm` state is refused and never runs.
- A corrupt library file blocks retrieval for the whole library until a human fixes it. `procedure_source` leaves that one record out, with a warning, and offers the others.
- A `call` state (not a `synthesize` state) whose target resolves to a `procedure` executable runs it with no provenance check and no lifecycle check but `deprecated` (refused, `failed/unknown_target`): the call kind trusts the ids its author or its closed `choose` list names. Do not list a model-written procedure in a `choose` list that an untrusted value can reach; a `synthesize` state judges `min_lifecycle` when it obtains the procedure and the `eval` gate judges the graph when it runs.
- A provider outage raises to the host, in the compile and inside the run of a procedure alike, and leaves the frame open: the next step after the outage continues it. No edge fires for an outage. Only a spent frame budget is `aborted/budget_spent`, which is never counted.
- The `eval` gate runs the loader, the validator and the flow analyses on the thread that settles the call, the event loop's for an async host. A graph near the size limit takes 0.3 to 0.8 s the first time it is seen (the verdict is cached by digest), so a loop that yields a new value each pass pays it each time.
- `import fsm_llm.synthesis` loads no `fsm_llm.agents`, `fsm_llm.reasoning`, `fsm_llm.workflows` or `fsm_llm.monitor` module (`tests/test_fsm_llm_regression/test_import_laziness.py`, one fresh process; the embedding helpers it reads are `fsm_llm.llm` names) and imports no `fsm_llm.eval` module (the layers contract of `.importlinter`, which names no ignore line for `synthesis`); it loads the layer package `fsm_llm.simulation`.

See `src/fsm_llm/synthesis/README.md` and `src/fsm_llm/synthesis/AGENTS.md` for the file list and the contracts.

## Next steps

- The [FSM Design Guide](fsm_design.md) covers the host machine around a `synthesize` state.
- [Testing](testing.md) shows how to test a host conversation with scripted models.
