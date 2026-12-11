# Runtime FSM Synthesis

> Covers FSM-LLM v0.15.0

Some conversations cannot be written ahead of time. "Collect what this visa form needs" depends on a goal that only shows up at run time. `fsm_llm.synthesis` lets a host conversation ask for a procedure by goal: a model writes a finite state machine (FSM) for it, a stack of checks decides whether that FSM may run, a library stores it, and the engine runs it as a child of the host conversation through a `SynthesizeExecutor` registered on the `API`.

**Status of the evidence.** The code is tested offline with scripted models. The pre-registered live comparison (a compiled FSM against an in-context ReAct agent, with a hand-written FSM as a harness check; its script and rows were deleted and live in git history) ran three blocks, `s0`, `s1` and `s2`, and every verdict is INCONCLUSIVE. Every role and every arm used the same model, `ollama_chat/bonsai-2:27b` (Q2_0, 2-bit): there is NO strong/cheap split, so no strong-compile/cheap-run cost asymmetry was tested. No result in these docs says a compiled procedure helps; see "Live results" below.

## When to use it

Use it when the shape of a sub-conversation is known only at run time and you want the host's own, usually cheaper, model to run it with guardrails. Do not use it when you can write the FSM yourself: a hand-written FSM is cheaper, easier to review and is what the bench will compare against. A procedure cannot call tools (the executor refuses a `completion` state), cannot set a persona and cannot be longer than the policy allows (12 states by default).

`import fsm_llm` loads no synthesis code. Import it by name:

```python
from fsm_llm.synthesis import FSMLibrary, FSMSynthesizer, SynthesizeExecutor
```

The `synthesis` extra adds no dependency and there is no console script: the command line is `python -m fsm_llm.synthesis` (see [The command line](#the-command-line)). Importing `fsm_llm.synthesis` loads no agents, reasoning or eval module (a test pins it) and nothing in core imports it back.

## The concierge pattern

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
- A synthesize state declares no extraction and no `completion`, and `on_failure` must be one of its own transition targets.

A `SynthesizeExecutor` registered on the `API` gives the state its meaning. This runs offline with scripted interfaces (`Strong` stands in for the strong model, `Host` for the host's cheap model); with real models you pass `FSMSynthesizer(model="...")` and an `API` built the usual way:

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
from fsm_llm.synthesis import FSMLibrary, FSMSynthesizer, SynthesizeExecutor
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
    synth = FSMSynthesizer(strong, library=FSMLibrary(root))
    api = API.from_definition(
        host, llm_interface=Host(), executors={"synthesize": SynthesizeExecutor(synth)}
    )
    for _ in range(2):
        conv_id, _ = api.start_conversation({"venue": "Luna"})
        api.run_until_terminal(conv_id, max_steps=40)  # message-free; or api.converse("four, Friday", conv_id)
        print(api.get_current_state(conv_id), api.get_data(conv_id)["synthesis_result"]["status"])
    print(strong.calls)                            # 1: the second booking reused the stored procedure
```

The output is `done ok` twice, then `1`. Register the executor: a bare `API` with no executor for the `synthesize` kind refuses the definition with `MissingExecutorError` (the state would have no meaning), and the host drives the run with the core loops (`run_until_terminal`, `converse`, `advance`).

## The synthesizer

`FSMSynthesizer(llm=None, *, model=None, policy=None, library=None, reviewer=None, embed=None, simulator=None)` takes exactly one of `llm` (anything implementing `complete`) or `model` (it builds a `LiteLLMInterface`). Two methods matter:

- `compile(goal, *, inputs=(), return_keys) -> CompileResult` asks the strong model for FSM JSON, runs the gates and, when they fail, sends the failures back as text for up to `policy.max_repair_rounds` more rounds. It raises `SynthesisError` when no round passes. A provider outage raises it too, chained from `LLMResponseError`, with no retry. A reply cut at `max_tokens` is a failed round and is never parsed.
- `obtain(goal, *, inputs=(), return_keys, min_lifecycle="verified") -> Procedure` searches the library first and compiles on a miss. `Procedure.source` is `library` or `compiled`.

### The gates

Every compile runs these checks, in this order, and reports all failures, not just the first:

1. **G1, loads.** The JSON loads as a core `FSMDefinition`, exactly as `API` would load it.
2. **G2, structure.** The core `FSMValidator` reports no error. Its warnings never fail a compile, and G2 is never stricter than the loader.
3. **G3, data flow** (`fsm_llm.core.verify.flow`). A key an edge reads must be extracted earlier on every path, or be a declared input. Each return key must be guaranteed when the procedure ends.
4. **G4, liveness** (`fsm_llm.core.verify.flow`). No trap, no loop without an exit that can fire, no edge hidden behind an unconditional edge of lower priority number, no permanent tie, no path longer than `policy.max_turns`.
5. **G5, policy** (`policy.check_policy`). Limits on states, edges, fields and text; reserved names; no persona; no `roles` table and no state `role` (`roles-set`, `role-set`: a role names a connection, tools and an approval object of the host, so a compile may not write one, not even a persona-only role; an empty table passes); no secret-looking or internal key names; no model setting on a classification entry; no regular expression in a validation rule; completion tools only from `policy.allowed_tools`; no `synthesize` state inside a procedure unless `max_synthesis_depth` is above 1 (the default is 1); no `call` state in a procedure at any depth (`call-state`: the policy has no allow-list of executables to judge a target against, so a compile may not name one). It is an allow-list of fields, so a field nobody thought of is refused.
6. **G6a, dead edges** (`dryrun.py`). It tries a small pool of values per key through the real evaluator and reports an edge no assignment can fire. No model call. It is coarse on purpose: anything outside the fragment it understands counts as possibly firing, so it never rejects a good procedure for what it cannot read. One syntactic refusal sits beside the search: `!` or `!!` with more than one operand (`negation-operands`), because `!` reads only the first operand (and `!!` is always false with more than one), and the pool holds falsy values (0, `False`) for which such an edge passes, so a wrong edge such as `{"!": [{"var": "urgency"}, "high"]}` for "low or medium" looked fireable and reached `verified` (live, 9b); write `!=` or one operand.
7. **G6b, simulation** (`simulation.py`), only when a `fsm_llm.simulation.Simulator` is given. A scripted happy path built from the definition, plus scenarios written by one model call (`missing_info`, `correction`, `off_topic`, `adversarial`), are played against the procedure on the simulator's interface. It passes when the happy path and the overall pass rate both reach `policy.min_pass_rate` (default 0.5) and the happy path moves past the first state. For an edge outside the dead-edge fragment (arithmetic such as `a + b > 10`, one key against another) the happy path searches for a value through the real evaluator, a bounded best effort that never changes a G6a verdict; a dotted read keeps the filler. `require_simulation=True` makes it mandatory.

   The simulator is the generic `fsm_llm.simulation.Simulator(executor, judge=None, *, allow_same_model=False)`; G6b is the function `run_g6b(simulator, definition, ...)`, and the verdict (the pass rates and the happy path) is code owned by the gate, never read from a model. The `judge` is the interface that writes the scenarios (default: the executor). Roles: a judge that is the same object as the executor or the compiler, has an equal model name (`interface_model`, compared as the part after the last `/`, case folded, zero width characters removed: `Bonsai-2:27b`, `ollama/bonsai-2:27b` and `bonsai-2:27b` are one name), or whose model has no name is refused (`SimulationError` at the simulator, `SynthesisRefusedError` with code `judge_not_distinct` at `FSMSynthesizer(simulator=...)` and at the top of `repair_procedure`), and a compiler equal to the executor is allowed. The check fails closed on a double or interface with no `model`, so give each model a name or pass `allow_same_model=True` once; the single-model local setup does that and `SimulationReport.roles.same_model_allowed` then says so. It compares names only (in that form): a deeper alias, such as a deployment name of the same model, or two servers behind one name, pass, so it is a guard against the default and not a proof of independence. The names ride `SimulationReport.roles` (executor and judge), `CompileResult.roles` and `Procedure.roles` (compiler, executor and judge) and the `obtain_procedure` receipt of a compile that ran a simulator, never `LibraryRecord.provenance`. The model that writes the scenarios does not judge the outcome of a run: no judge call exists yet.
8. **G7, approval.** Required when `policy.require_approval` is set or a `completion` state lists tools. See Approval below.

Classification states: `SynthesisPolicy(allow_classification=True)` adds one rule to the compile prompt that tells the model it may route on what the user means with `classification_extractions` (at least two intents, a fallback, never `model` or `prompt_config`). It is off by default and G5 is unchanged either way; turn it on only when the interface that runs the procedures implements `complete` (a classifying state on one that does not fails G6b and `run_procedure` with `push_failed`).

When the gates pass, an abort path is injected: a silent `abort` terminal state and a priority 0 edge to it from every non-terminal state, gated on the handler-only key `procedure_abort`. Nothing sets that key any more: the engine bounds the child with the lifetime turn budget of its frame (`max_steps=policy.max_turns`), so the injected edge never fires. It stays as shipped: removing it would change the digest of every stored procedure, so the removal was left out of the E3 work (plan baa37f40 D-042) and waits for an owner decision about the library format. G1 and G2 run again on the injected form. The names `abort`, `procedure_abort` and `synthesis_result` are reserved: a compile may not declare, read or write them.

### What `verified` means

A compiled procedure is stored as `verified`. That means the gates above passed: static checks, a dead-edge check and, if you passed a simulator, a bounded simulation over scenarios that a model wrote. It does not mean the procedure is correct. If the simulator runs on the same model that wrote the procedure, a passing simulation is partly the model agreeing with itself, which is a weaker signal than a separate judge. Review what matters before you trust it (see Approval).

## The library

`FSMLibrary(path)` is a directory. Each procedure is stored under the sha256 of its canonical definition: `definitions/<sha256>.json` and `records/<sha256>.json`, with `traces/`, `scenarios/` and `patches/` beside them. Every write goes to a temp file, is synced, then replaced into place; a corrupt file raises `LibraryError` and is never overwritten, and a symlink is refused. Two processes on one directory are last writer wins on the run counters.

A record has a lifecycle: `draft`, `verified`, `trusted`, `deprecated`. A compile is stored `verified`. A human moves it to `trusted` with `library.approve(digest, by)`, or run counts do when `policy.trust_after_successes` is set (never for a repaired child). Nothing leaves `deprecated`: a compile that reproduces a deprecated digest raises `SynthesisRefusedError` with `lifecycle_too_low` (the compile is spent), and one that reproduces a `draft` digest returns it `verified`. A synthesize state's `min_lifecycle` (`verified` or `trusted`) says which stored procedures it will run.

### Reuse

`search` first filters on the signature (every required input available, the return keys covered, the tools allowed, the lifecycle high enough), then scores the survivors against the stored goal:

- With no embedder, only an identical goal reuses (lowercased, whitespace normalised; punctuation counts).
- With an embedder (a function from a list of texts to vectors, `embed=`), the score is a cosine and a stored procedure is reused at or above `policy.reuse_min_score` (default 0.8). That is a similarity claim: cosine ignores negation, so "book a table" and "do not book a table" can match. For exact reuse, leave `embed=None` or set `reuse_min_score=1.0`.

A hit is re-verified (G1 to G6a on the stored form) before it runs. A hit that fails is skipped with a warning and a compile follows.

A compile after a miss may be shown a near miss: a stored procedure with the same lifecycle and tools filter and the same goal score (the reuse threshold of the same scale), refused only because its input or return key names differ. Its definition, without the abort path, goes into the compile request as one fenced block under the untrusted procedure label, as data; it is never reused or remapped, and the new compile goes through every gate and approval as any other. A library that cannot give one does not fail the compile.

## The command line

`python -m fsm_llm.synthesis` compiles a goal from a shell, with the gates, and prints one JSON
object; the full option list is in [the command line page](cli.md#python-m-fsm_llmsynthesis).

```bash
export LLM_MODEL=ollama_chat/NAME
python -m fsm_llm.synthesis --goal "ask for a full name and an email, then confirm both" \
    --return-key full_name --return-key email \
    --library ./synth --save-fsm contact --fsm-library ./library
fsm-llm --library ./library --name contact      # chat with the saved plain FSM
```

`--library DIR` is the synthesis library of this page (a stored, re-verified procedure that matches
the goal is served with no model call). `--save-fsm` writes the procedure to the core FSM library
only as the plain FSM: the abort path is stripped, every state must be a conversation state and
`check_fsm` must find no error; the warnings come back in the report. The CLI has no reviewer and no
simulator, so it never approves and never runs G6b: a procedure it prints is labelled
`verified, not approved, not proven correct`.

Live runs on a local `bonsai-2:9b` and `bonsai-2:27b` (the server is near-deterministic and shared, so
each run is one sample and no interval is claimed). Goal "ask for a full name and email, then confirm
both": it compiled on the first round on both models. A first run had the 27b FSM store `confirmed` as
false after "yes" (2 of 2 runs, the FSM went back to its first state; the gates and the check do not
see that); the cause was the reading of a yes/no field in the extraction prompt, now fixed for every
FSM (a bool field says true on yes, false on no or "not yet", null when the message does not answer),
and the same saved FSM then passed in 24 of 24 cells. The 9b `contact` FSMs end in a silent state that
never reads the details back, which `check_fsm` reports as a warning. On the final tree, three compiles
per goal per model, the CLI then a scripted `fsm-llm` conversation, and the same goals as a host FSM with
a `synthesize` state in the monitor: the 27b passed the whole script 6 of 6 times in both arms (six
different compiles in the CLI arm), and the 9b 4 of 6 in both. The 9b failures are all the branching
goal (high urgency asks for a phone number, otherwise an email), which fails its gates in 2 of 3 runs
(`return-key-not-guaranteed`, `edge-unfireable`, `negation-operands`: exit 1, the codes, nothing saved,
and a host takes its `on_failure` edge); the one 9b compile that passed the gates had a duplicate key and
kept asking about symptoms. The 27b wrote a phone state and an email state in all three runs and
collected the right contact, with the same duplicate key; an earlier 27b run wrote one state whose reply
text carries the branch, so no edge tests the urgency. A `verified` procedure is a procedure that passed the gates, not a correct one.

## Running a procedure

The `synthesize` field gets its meaning from an executor, and an `API` that holds a definition with such a state must be given one: `SynthesizeExecutor(synthesizer, *, trace_sink=None)` is registered on the `API` (`API(executors={"synthesize": SynthesizeExecutor(synth)})`, or `executors=[SynthesizeExecutor(synth)]`). A bare `API`, `FSMManager` or `MessagePipeline` with none raises `MissingExecutorError` at construction, at `push_fsm` and at the frames of `fork` and `resume` (a bare manager at its first turn); loading and validating the definition needs no executor. The state obtains and checks the procedure in its own turn (so a refusal takes the `on_failure` edge in that same turn), the engine pushes the child after the turn and pops it when it ends, and `run_until_terminal`, `converse` or `advance` drive it, with their streams and async twins. What it does not do: it runs no parent turn after the pop and starts nothing for a child whose first state is itself a synthesize state, so a host that wants one `converse` to go on calls `advance` after it; and the compile (`obtain`) runs inside the turn, under the conversation's turn gate, for up to `max_synthesis_seconds` (a reader on a sibling task gets `ConversationBusyError`). A cancel during it stores and counts nothing; an interrupt writes no record and the next turn obtains again.

Per conversation the engine settles these as the host runs (the `settle` step after each turn, `docs/architecture.md`): it pops an ended child, aborts a child whose frame spent `policy.max_turns` turns (the engine's lifetime count: the executor keeps none, writes `{status: aborted, reason: budget_spent}` and ends the child without a merge), and starts a pending synthesize state (obtain, check that the procedure may run, push it as a child with no inherited context). Closing a stream early pops nothing and starts nothing: the next entry does.

- `api.run_until_terminal(conversation_id, *, max_steps, max_seconds=None)` runs message-free. A spent budget raises `RunBudgetExceededError`, and a run that stands still for three steps returns early with its last result marked `suspended` (`dwell_steps`); a step taken while the top is a synthesized child with its own turn budget does not count (the engine pops that child at its end or budget stop).
- `api.converse(message, conversation_id) -> str` is one user turn. A start refused before any push (`inputs_missing`, `compile_failed`, `approval_denied`, `push_failed` and the other refusals) takes the `on_failure` edge in that same turn, so the reply of that turn is the failure state's reply.
- `api.end_conversation(conversation_id)` ends the conversation; the executor keeps no per-conversation state beyond bounded tables it drops at each pop.

The child gets only the declared `inputs` and runs on the host's own interface. When it ends, only the declared `return_keys` come back, and only if every one is present and the child was not aborted. The result `synthesis_result` is `{status, procedure_id, version, reason}`: `status` is `ok`, `failed`, `aborted` or `running`, and `reason` is a fixed code or `None`, never exception text. The codes are `inputs_missing`, `return_keys_missing`, `provider_error`, `library_error`, `compile_failed`, `push_failed`, `approval_required`, `approval_denied`, `reviewer_error`, `depth_refused`, `completion_unsupported`, `lifecycle_too_low`, `not_simulated`, `budget_spent` and `unexpected_error`. Branch on the code, not on any message.

The monitor runs such a host too, under `fsm-llm-monitor --library DIR` only: it builds the executor in server code (the launch's model, a library at `DIR/synthesis`, the default policy with `max_synthesis_seconds` 90 so a compile ends under the 120 second bound of a route, no reviewer, no simulator), and after each message it advances a host that sits on a settled synthesize state, as the note above asks of a host. A `call` state stays refused there ([API reference](./api_reference.md), monitor section).

Things to know when you run one:

- The result key is skip-if-set: a state that must run again on re-entry has to clear `synthesis_result` on entry (core `clear_keys_on_entry`). A child FSM you push yourself with `API.push_fsm` does not inherit the parent's value of its own synthesize `result_key` (the child's edges, which must read it, would route on the stale result before any run wrote one); pass it in `context_to_pass` if you want it.
- One turn per conversation at a time (per thread and per task), like `API.converse`: a concurrent call is refused, never waited for. The executor runs on the engine's turn body, so `aconverse`, `aadvance` and `arun_until_terminal` work and `obtain` is awaited through its async twin; a sync caller drives the same body with no event loop. `FSMSynthesizer` has async twins (`acompile`, `aobtain`, `aapproval`): the strong model is awaited on the loop, while a simulator, the library search and the reviewer run on worker threads, so an awaiting task is never blocked by a human reviewer; a cancel stores and approves nothing, and a reviewer or simulator already running is not stopped (its late result is dropped). A patch or subclass override of the sync `compile`, `obtain` or `approval` intercepts the sync call only: an async caller reaches the base twin, so a stricter `approval` is skipped under `aobtain` (the class statement of such a subclass warns with a `RuntimeWarning`, and the base approval still requires a reviewer that says exactly `True`); override `aapproval` to tighten the async path.
- A nested synthesize state (depth 2) works only for a procedure that returns one of its inputs.
- `policy.max_turns` is the child's turn bound, and the engine enforces it: it is the `max_steps` of the child frame's turn budget (core turn budgets, `API.push_fsm(max_steps=)`), counted over the frame's whole life and not per run call. A host can bound its own conversation the same way with `API(max_steps=)`.
- Two interfaces are metered separately: the strong one inside the synthesizer, the cheap one on the host `API`.

## Agent tools

`create_procedure_tools(synthesizer, *, runner_llm, registry=None, max_obtains=20) -> ToolRegistry` gives an agent these tools, for example `create_agent("react", registry)`:

- `obtain_procedure(goal, return_keys, inputs=[])` compiles or reuses and replies with a receipt: `procedure_id`, `version`, `lifecycle`, `source`, `states`, `gates`.
- `run_procedure(procedure_id, inputs={})` runs a stored procedure on `runner_llm` with no user messages and replies with its values, or `failed: <code>`. A procedure that needs a user answer replies `failed: needs_user_input` (the dwell rule of the run loop, `run_until_terminal(dwell_steps=policy.dwell_threshold)`, stops a run that leaves the state and the data unchanged for `policy.dwell_threshold` steps in a row (the rule counts the visit counter only for a definition that reads `visits`, which a compile cannot): it spends no further calls and counts no run; a spent turn budget counts one failed run); a run that stalled on a provider outage replies `failed: provider_error` and counts no run, and a procedure whose sub-conversation cannot be built on `runner_llm` replies `failed: push_failed`.

Both replies start with a fixed untrusted label, are capped and control-stripped, and carry codes, ids and defanged values only. The tool descriptions are module constants, never built from a goal or a record. Neither tool is flagged `requires_approval`: that flag makes the agent patterns without human approval refuse the registry, so approval happens inside the synthesizer instead. `max_obtains` caps compiles per registry, because a compile is the slow, costly call.

## Approval

A reviewer is a callable `reviewer(request: ProcedureApprovalRequest) -> bool`. It is asked on a compile only, never for a library hit, and it fails closed: a missing reviewer when approval is required, a reviewer that raises, and a result that is not exactly `True` all refuse the procedure, which is then not stored. `request.text()` shows a Mermaid diagram of the procedure, the gate verdicts, the goal and a size summary, and starts with a fixed untrusted label. `reviewer_from_hitl(hitl)` adapts a `fsm_llm.agents.HumanInTheLoop`.

```python
from fsm_llm.synthesis import FSMSynthesizer, SynthesisPolicy

synth = FSMSynthesizer(
    strong,
    library=library,
    policy=SynthesisPolicy(require_approval=True),
    reviewer=lambda request: input(request.text() + "\nrun it? ") == "yes",
)
```

Approval records who approved (`approved_by`) as provenance. It does NOT make the record `trusted`: that needs `library.approve(digest, by)`, a separate human edge.

## Traces, diagnosis and repair

Procedures that fail in use can be improved, and the loop is built so that a user cannot talk it into weakening a shared procedure.

- **Traces.** `TraceRecorder(library.add_trace)` is the `trace_sink` of `SynthesizeExecutor(synth, trace_sink=...)`. A `RunTrace` holds names, type names, state ids, counts and codes, never a value, user text or reply. `library.read_traces(digest)` returns `(traces, skipped)`; a torn or hostile line is skipped and counted, and the file keeps the last 200 traces per procedure.
- **Diagnosis.** `diagnose(traces, definition, policy, *, return_keys=())` applies its rules to each trace in the order of `DIAGNOSIS_CODES` (the outage precheck `not-procedure-fault`, `malformed-extraction`, `intent-out-of-scope`, `extraction-miss`, `type-mismatch`, `value-gate-unmet`, `tie-loop`, `cycle`, `path-too-long`, `return-keys-missing`; the cross-trace `abandonment-concentration` comes last) and returns `Diagnosis` objects with a code, the state, the keys and the share of runs. Only a run that failed for the procedure's own reasons (`budget_spent`, `return_keys_missing`) can justify a rewrite; an outage (any recorded provider failure code) or a refusal is `not-procedure-fault` and is never patched, even when the same trace holds clean evidence. With the event log on, a trace also carries what the log saw (misses, out-of-scope intents, failed or cut extractions of a state) and the rules `malformed-extraction`, `intent-out-of-scope` and an observed `extraction-miss` use it at `dwell_threshold` or more; with the log off, after a restart or a fork, those rules are inert.
- **Patch.** `propose_patch(diagnoses, definition, policy, llm)` asks the model for RFC 6902 operations (`add`, `remove`, `replace`, `test` only), scoped to `/states/<diagnosed state>/...`, never the abort state, `initial_state`, `persona` or the handler-only list. `apply_patch` applies them to a copy and checks bounds before it walks anything.
- **Repair.** `repair_procedure(parent_digest, ops, *, library, synthesizer, simulator, replay_scripts=None, write=False)` re-runs G1 to G6b on the patched child (and asks the approval reviewer again if the child now needs it), replays the parent's stored failing scenarios on parent and child (an empty replay set is refused as `no-replay-set` before the reviewer is asked and before G6b runs), and returns a `PromotionResult` with the decision and the counts: `promote`, `regressed` or `no-improvement`, or a refusal code. By default it writes nothing. Only `write=True` with a `promote` verdict stores the child, as `verified`, never `trusted`, never with the parent's approver, and a `trusted` parent is never deprecated. Replay scripts come from the parent's stored scenarios plus the ones you pass; production traces are never used as scripts.

## Limits

`SynthesisPolicy` is a frozen dataclass; a bad value raises `SynthesisError` at construction and is never clamped. The defaults are in `docs/api_reference.md` (Synthesis). The ones to know:

- Size of a procedure: `max_states` 12, `max_transitions_per_state` 6, `max_fields_per_state` 10, `max_text_chars` 600.
- Compile: `max_repair_rounds` 3, `max_compile_tokens` 8192, `max_synthesis_seconds` 300.
- Run: `max_turns` 40 turns of the child in total (the engine's lifetime count of its frame).
- Simulation: `max_sim_turns` 12, `sim_trials` 2, `min_pass_rate` 0.5, `max_simulation_calls` 400.
- Repair: `repair_min_failures` 3, `max_repairs_per_lineage` 3 (counted over the whole tree from the root).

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
3. Return keys are the only way data leaves a child, and only on success. No goal, compile text, reply or provider text goes into an exception message, a finding, a result or a trace.
4. The abort path hangs on a key no extraction can write.
5. Repair needs positive evidence, a replay and, if asked, an approval; it is propose-only by default.

## Known limits

- The live comparison is inconclusive: three blocks, one model for every role and arm, 16 tasks the model has saturated, the later two in-sample after fixes made from earlier failures, and no fourth block. There is no measured claim that a compiled procedure beats a ReAct agent or saves anything; see "Live results".
- Open defects seen live: a G6b false rejection when a label-restricted extraction instruction meets an edge with no value gate (the gate feeds the filler "sample"; D-106 and D-109 push the model toward an `in` gate, unmeasured); G6b passes some compiles that fail at run time; the 2-bit compiler repeats a dead edge when a repair line gives no reason; the ReAct and hand-written arms sometimes re-ask past `max_iterations`; G6a has an over-cap residual and the outage detection has blind spots (see above).
- `verified` is not proof of correctness (see above). G6a is coarse and G6b is only as good as the scenarios a model wrote.
- Procedures cannot call tools. A compile may list `completion` tools (and then needs approval), but the executor and `run_procedure` refuse to run one.
- A corrupt library file blocks retrieval for the whole library until a human fixes it.
- A `call` state (not a `synthesize` state) whose target resolves to a `procedure` executable runs it with no provenance check and no lifecycle check but `deprecated` (refused, `failed/unknown_target`): the call kind trusts the ids its author or its closed `choose` list names. Do not list a model-written procedure in a `choose` list that an untrusted value can reach; a `synthesize` state judges `min_lifecycle` and the gates again before it pushes.
- A procedure the executor finds through the library (after a restart, after its in-memory table of 256 dropped it, or named by a forged running record) is judged again like an `obtain` hit: its stored goal must be the state's goal and it needs an approver when `policy.require_approval` (or a tool it lists) asks for one, else the run ends `failed/approval_required` or `failed/push_failed`. A procedure `obtain` matched by embedder similarity to a different goal is therefore refused if it must be re-found, and the parent obtains again on its next run.
- The signals behind `malformed-extraction`, `intent-out-of-scope` and the observed `extraction-miss` come from the event log (`fsm_llm.runtime.signals.frame_signals`, read once when a synthesized child ends) and only from turns that ended without a rollback and saw no provider error (a count is a number of such turns: a turn counts once per state and key however many events it wrote, so `dwell_threshold` means turns); out-of-scope evidence is an `intent/out_of_scope` event with `low_confidence` true (a discarded intent, or a fallback below the extraction threshold: an honest fallback counts nothing); a malformed extraction means an `extraction_failed` result or a reply cut at `max_tokens` (an empty reply is not logged as a provider error and a garbled tool call, `malformed_response`, is a different thing). With the event log off (the default; `run_procedure` builds a sub-API with no log), after a restart or a fork, or for a state or key whose name is not an ASCII identifier of at most 80 characters (such an event is not recorded, so a model-written field named like the wire format forges nothing), the evidence is empty and those rules are inert: the usage ledger and meter fallbacks of the outage mark below stay for that reason. Absence of evidence proves nothing and diagnoses nothing. This is checked on seeded defects driven through real child runs at both privacy levels (`tests/test_fsm_llm_synthesis/test_diagnose_signals.py`), not against a live model.
- The executor marks a provider outage from a position it takes when it pushes the child: the event log of the host `API` when it has one (the errors of the child's frame after that position, so `reset_usage()` mid-run and an interface with no meter do not hide it), else the interface ledger (a position that survives `reset_usage()`), else the interface's own `usage().errors`, else 0. A host interface with no meter and no event log gets an outage recorded as `budget_spent`, which `diagnose` reads as a procedure fault. With only the ledger, a shared interface can give a false outage mark, which fails closed.
- `import fsm_llm.synthesis` loads no `fsm_llm.agents`, `fsm_llm.reasoning`, `fsm_llm.workflows` or `fsm_llm.monitor` module (`tests/test_fsm_llm_regression/test_import_laziness.py`, one fresh process; the embedding helpers it reads are `fsm_llm.llm` names) and imports no `fsm_llm.eval` module (the layers contract of `.importlinter`, which names no ignore line for `synthesis`); it loads the layer package `fsm_llm.simulation`.

See `src/fsm_llm/synthesis/README.md` and `src/fsm_llm/synthesis/AGENTS.md` for the file list and the contracts, and `docs/api_reference.md` for signatures.

## Next steps

- The [API Reference](api_reference.md) lists the synthesis names with their signatures.
- The [FSM Design Guide](fsm_design.md) covers the host machine around a `synthesize` state.
- [Testing](testing.md) shows how to test a host conversation with scripted models.
