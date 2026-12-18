# Architecture Deep Dive

> Covers FSM-LLM v0.16.0

Technical overview of the FSM-LLM architecture and how components work together.

## System Overview

FSM-LLM uses a **2-pass architecture** that separates data extraction, transition evaluation, and response generation:

1. **Pass 1 -- Analysis & Transition**: Data extraction from user input, transition evaluation via JsonLogic rules (with LLM classification fallback for ambiguous cases), state transition.
2. **Pass 2 -- Response Generation**: Response generated from the new state's context, ensuring the response always reflects the correct state.

```
┌──────────────────────────────────────────────────────┐
│                    User Application                   │
├──────────────────────────────────────────────────────┤
│                     API Layer                         │
├──────────────────────────────────────────────────────┤
│   FSM Manager  │  Handler System  │  LLM Interface   │
├──────────────────────────────────────────────────────┤
│              MessagePipeline (2-pass)                 │
├──────────────────────────────────────────────────────┤
│  Prompt Builders  │  Context Manager  │  Evaluator   │
├──────────────────────────────────────────────────────┤
│   Storage: In-Memory Dicts (+ optional SessionStore)  │
└──────────────────────────────────────────────────────┘
```

Conversation state lives in in-memory dicts by default. Attaching a `SessionStore`
(e.g. `FileSessionStore`) adds durable, cross-restart persistence -- state is saved after each
`converse()` and restored via `restore_session()`. A snapshot holds the root frame only; with
the opt-in event log (`API(event_log=)`), `API.fork` and `API.resume` rebuild a whole pushed FSM stack
from the log (see the `runtime` row of Package Layout).

## Core Components

### API (`engine/api/`)

User-facing entry point. Manages FSM definition processing, component wiring, conversation lifecycle, and FSM stacking. Every turn entry has an async twin (`aconverse`, `aadvance`, `astart_conversation`, `aconverse_stream`, `aadvance_stream`, `arun_until_terminal`, `arun_until_terminal_stream`): the turn is one `async def` body in the engine and the sync names (`converse`, `advance`, ...) are thin `run_sync` or `iterate_sync` wrappers over it, so a sync caller needs no event loop (`engine/api/turn_entries.py`, `engine/api/run.py`). `fork` and `resume` (`engine/api/forks.py`) rebuild a conversation tree from the event log; `max_steps` and `max_seconds` give the root and each pushed frame a lifetime turn budget. A run can stop without ending: `get_suspension` names why, `notify` sends the notice a `wait` state takes (`engine/api/notices.py`) and `detach` lets go of a conversation so that its event log keeps the continuation (`engine/api/lifecycle.py`).

### FSMManager (`engine/fsm/`) + MessagePipeline (`engine/turn/`)

FSMManager handles FSM instance lifecycle with a per-conversation `TurnGate` (`engine/fsm/gate.py`) and an LRU FSM cache. The gate is owned by a ticket kept in a ContextVar, not by a thread, so it also holds between tasks of one event loop: a second turn on a conversation whose turn is in flight is refused with `FSMError` and never waits, and a reader called from a sibling task during an async turn raises `ConversationBusyError` at once. It also owns the optional lifetime turn budget (`engine/fsm/budget.py`): one private record per manager conversation id (the root and every pushed frame), charged on the turn entry before any model call, outside the context, the metadata and the rollback snapshot, so no handler, extraction or rollback can reset it; a spent frame raises `RunBudgetExceededError` on its next turn and the engine never pops it (one exception: the frame a `call` state pushed, which `settle` pops at its child's end or budget stop). MessagePipeline implements the 2-pass processing:

```
Pass 1: PRE_PROCESSING handlers → LLM extract data → CONTEXT_UPDATE handlers
      → Evaluate transitions → PRE_TRANSITION → State change → POST_TRANSITION

Pass 2: POST_PROCESSING handlers → LLM generate response → Return
```

### Prompt Builders (`context/layout/`)

The prompt builders produce structured XML-like prompts, plus the Pass-1 builder slot:
- `DataExtractionPromptBuilder` -- the Pass-1 slot of `FSMManager`/`MessagePipeline`; the pipeline builds the bulk extraction prompt inline and uses this builder only for the shared sanitizer
- `ResponseGenerationPromptBuilder` -- Pass 2: user-facing response generation
- `FieldExtractionPromptBuilder` -- Targeted single-field extraction

Security: XML tag sanitization, CDATA wrapping for JSON, token budget management.

### Handler System (`handlers/`)

Plugin architecture with a timing point for each stage of a turn. Handlers self-determine execution via state/context conditions, execute in priority order, with configurable error isolation (`"continue"` or `"raise"`). Critical handlers always raise on error.

### LLM Interface (`llm/`)

`LLMInterface` ABC with the methods:
- `generate_response(request)` -- Generate user-facing response (Pass 2)
- `extract_field(request)` -- Extract a targeted field from input (Pass 1)
- `generate_response_stream(request)` -- Stream the Pass-2 response token-by-token
- `extract_bulk_data(request)` -- Bulk extraction for states with `extraction_instructions`
- `complete(request: CompletionRequest) -> CompletionResponse` -- The one primitive for tool calling, plain and structured completion (classifier, llm states). Not abstract: the base method raises `NotImplementedError`

Every method has an async twin named with an `a` prefix (`acomplete`, `agenerate_response`, `agenerate_response_stream`, `aextract_field`, `aextract_bulk_data`), none abstract. The default runs the sync method on a worker thread, so a sync-only interface works from async code; `LiteLLMInterface` implements the twins natively over `acompletion` and its sync names are thin `run_sync` wrappers over them (`fsm_llm.aio`, a kernel module), so a sync caller needs no event loop and a patch of `llm` still intercepts the sync names.

`LiteLLMInterface` provides the built-in implementation supporting every provider litellm supports. It is the one place a provider request is built (`_build_call_params`) and sent (one send path that counts every call on the instance: `usage()`), for every call kind; `LiteLLMEmbedder` is the one embedding path. `litellm` is imported in exactly one module, `llm/providers/litellm.py`; nothing else in the package (agents, reasoning, meta-builder) calls a provider by itself. The classifier of a conversation sends its `complete` requests through the conversation's own `llm_interface`. Request models carry `user_message: str | None`; the request builder sends `None` (no user message) as the fixed `NEUTRAL_USER_TURN` and an empty or whitespace message as `EMPTY_USER_MESSAGE_TURN`, so the provider never sees an empty user turn and never reads an empty message as an instruction.

### TransitionEvaluator (`core/transition_evaluator.py`)

Three-outcome evaluation:
- **DETERMINISTIC** -- One passing transition, or a unique lowest `priority` value among several passing ones, proceed automatically
- **AMBIGUOUS** -- Two or more passing transitions tied at the lowest priority; only the tied group is delegated to LLM classification
- **BLOCKED** -- No matches, stay in current state

Uses JsonLogic conditions (`core/expressions/`) and required context key checks.

### Executables, results, names and patches (`core/`)

These core modules are imported by name. `import fsm_llm` loads only `core/names.py` and, through `fsm_llm.core.definitions`, the patch applier:

- `core/definitions/executable.py` is the executable envelope 2.0 (a header around a graph body, the label read off the shape, the variable rules; a 1.x document is refused, and `core/verify/upgrade.py` is the one converter, behind `fsm-llm-validate --upgrade`) and `core/verify/executable.py` is its load sequence, `load_executable`. `fsm-llm-validate` imports the loader inside a function, only for a file whose header says it is an executable. See [Executables](executables.md).
- `core/definitions/executable_pattern.py` is the graph body (the FSM or `extends`, the options subset, variants, the `agent` block, the strategy declaration), `core/definitions/executable_preset.py` resolves a preset (`extends`) to its flat document, and `core/verify/executable_pattern.py` holds the pattern checks of the load sequence (instances, names, the `hitl` rule, template syntax, the model-origin rule). All three are lazy modules like the envelope.
- `core/results.py` is the `RunResult` and `Identity` envelope; `core/codes.py` holds the closed vocabularies (`Status`, `Reason`, `Lifecycle`, `MessageSource`, `CompletionKind`).
- `core/names.py` is `NameRegistry`. The engine builds its state-kind table from it at import, which is why it is loaded with the package.
- `core/definitions/patch.py` is the JSON patch applier, re-exported by `fsm_llm.core.definitions`.

See [Runs, results and names](results_and_names.md) for the rules of each.

### Executables run (`engine/`)

`engine/context.py` and `engine/executables/` sit above the `API` and are imported by name. The engine packages below them (`engine.api`, `engine.fsm`, `engine.turn`, `engine.kinds` and the others) import neither, an import contract in `.importlinter`, so `import fsm_llm` never loads them and a turn never depends on a registry.

- `engine/context.py` is `RunContext`, `CancelToken` and `RunBudget`: the frozen value a runner takes for one run (interface or factory, event log, limits, cancel token, a shared ledger of steps and seconds, the host objects a code-backed executable needs, the asking run). One `context.step_hook()` is what every runner runs before each step: it checks the token, then charges the ledger once per step. `Agent`, `reasoning.solve` and every executable take the context as `context=`; `API` takes one by attribute (the engine packages below still import nothing of the module). A stop is read between steps and interrupts no model call in flight.
- `engine/executables/` holds the `Executable` protocol, `GraphExecutable` (one adapter for the labels `fsm`, `strategy` and `procedure`: it owns a fresh `API` per run and drives the body with the message-free step loop), `CodeBackedExecutable` (the base of an executable whose body is code), `ExecutableRegistry` (serve by id, reload atomically, retain templates only, weighted aliases), the loader of a directory beside a set of built-ins (`directory.py`) and the namespaces `executable_kinds` and `executable_sources`, both in `namespaces.py`.
- `engine/executables/runner.py` is the `Runner`, the one host of resumable runs: the only place where runs that stopped to wait are kept, woken and found again (One Graph Law 2: no package outside `engine` loops over states, holds a stack or starts a thread for a run). It holds a registry, a run context with an event log and an index of the open runs; every run it drives is `Executable.arun` or `aresume` of the registry entry, a notice reaches a run through `API.notify` on an `API` that took the run back from the log with no step, and the index is rebuilt from the log (`run/start` with no `run/end`) by `load`. The engine starts no background task, thread, poll or timer and each leg runs in the caller of the method that needs it, with one exception that is the Runner's own: it hosts each run a `call` state or a `parallel` branch spawns on a task (async caller) or a daemon thread (sync caller) of its own.
- The engine imports no extension package. A package declares its built-ins by registering lazy sources in `executable_sources` (`fsm_llm.agents` registers `agents`, `fsm_llm.reasoning` registers `reasoning` and `fsm_llm.meta` registers `meta`, when they are imported; the last two are also entry points of the group) and its `pattern` adapter in `executable_kinds`, and the registry calls the sources it is asked to load. The `pattern` label is served by `fsm_llm.agents`: a pattern file is instantiated and run by an `Agent` on the engine body; `agents` imports no `reasoning` module (`Agent("reasoning_react")` runs `reasoning.solve` by name through an `ExecutableRegistry`).
- `fsm_llm.workflows` is a builder, not an engine: `Workflow` writes an FSM and the tools its states apply, and `API` runs the graph. A step that runs an executable is a `call` state, so what a `call` can target (a graph executable, a self-contained built-in pattern, a configured agent registered with `Agent.as_executable`, see `agents/frames.py`) can be a step.

See [Executables](executables.md) for the behaviour and its limits.

## Data Flow

### Message Processing

```
User Message → API.converse()
  → FSMManager.process_message() [acquires per-conversation lock]
    → MessagePipeline.process()
      → PRE_PROCESSING handlers
      → LLM: extract data from user input
      → Update context (merge extracted data)
      → CONTEXT_UPDATE handlers (if keys changed)
      → TransitionEvaluator: evaluate transitions
      → If transitioning: PRE_TRANSITION → state change → POST_TRANSITION
      → POST_PROCESSING handlers
      → LLM: generate response from NEW state
    → Return response
```

### Steps Without a User Message (`API.advance`, `API.run_until_terminal`)

```
API.advance(conversation_id)
  → FSMManager.advance() [same per-conversation lock and turn guard]
    → MessagePipeline.advance() → the same turn body as process(), user_message=None
      → no user exchange appended to history
      → Pass 1 prompts in their no-message wording (bulk prompt built from the
        scoped, security-filtered context; fills unset keys only)
      → transition evaluation and Pass 2 exactly as for a message
    → Return AdvanceResult(state_before, state_after, transition_outcome, response, ended,
                           result, suspended)

API.run_until_terminal(conversation_id, *, max_steps, max_seconds=None, before_step=None,
                       seconds_exempt_states=(), dwell_steps=3)
  → per round: ended? → waits on a record? → seconds budget → steps budget → dwell rule
    → before_step(n) → advance()
  → an ended PUSHED FSM on top: a call state's child is popped by settle first; any other:
    before_step(n) once (not a step) so the hook can pop it;
    the run then continues on the parent, or returns if nothing was popped
  → RunBudgetExceededError when a budget is spent; a conversation closed mid-run ends it normally
  → before both budgets: a top that waits on a record of its own (a wait state's running
    record, or a call state whose approver answered pending) gets one settle (a queued notice
    is taken, or the approver is asked once more) and the run returns if it still waits, the
    last AdvanceResult stamped suspended=awaiting_notice or awaiting_approval
    (get_suspension tells it after ())
  → after both budgets: dwell_steps (3 by default) rounds in a row with the top unchanged
    return early, the last AdvanceResult stamped suspended=needs_user_input; a step taken on a
    child that settle pops at its own budget does not count; dwell_steps=None turns it off
```

This is how the agents, the reasoning engine and any program that drives an FSM by itself run a conversation: no synthetic user message is ever sent. The reasoning engine runs one orchestrator run whose `execute_reasoning` state is a `call` state: the engine pushes the chosen strategy FSM as a frame and pops it when it ends or spends its 30 steps. `advance_stream` and `run_until_terminal_stream` are the streaming forms (reply text only).

### LLM States (tool calling and structured output)

```
State with "llm": {tools | functions | response_format_key | plain, tool_choice,
                          instructions, messages_key, result_key, max_tokens, say}
  Pass 1 → one LLMInterface.complete() over [system(instructions)] + context[messages_key]
         → context[result_key] = {kind: calls | final | malformed, text, calls: [{id, name, arguments}],
                                 status, state, reason?, value?}   # the uniform form record
  transitions read <result_key>.kind; a handler runs the calls, appends
  tool_exchange(content, calls, results) to the transcript and clears result_key
```

The transcript is a context list the consumer owns (an internal key), never the conversation history. Core runs no tool, adds no prompt text and no history, and refuses an unpaired transcript with `LLMResponseError` before sending (the turn rolls back). The `native_fc` pattern (tool loop, forced final tool, repair turn) and the meta-builder's build call are llm states.

### Synthesize States (procedures written on demand)

```
State S with "synthesize": {goal, inputs, return_keys, on_failure, result_key, min_lifecycle}
  is a derived form: the loader expands it, before validation, into four states
    S         → call of the executable synthesis.compile (a program frame: library hit, or
                compile + gates G1 to G7 + approval); returns the graph and its digest
    S__run    → call with eval on that graph (empty allow-list, a frame budget of 40 turns),
                only if the target resolver admits the value (admits_graph_value);
                merges the declared return_keys
    S__count  → set context[result_key] = {status: ok | failed | aborted, procedure_id, version,
                reason} on arrival; call of the tool synthesis_record_run
    S__done   → clear the helper keys of the form; the author's transitions
  transitions read <result_key>.status
```

Core expands the field and checks the author's edges with the real evaluator (every edge reads the result, none fires before a result was written, the failure edge wins for `failed` and `aborted`). Nothing else is special: the four states run as `call` states, and `fsm_llm.synthesis.SynthesisRegistry` is the `targets=` resolver and the `tools=` source that serves them (`API(**registry.api_options())`). An `API` with no resolver refuses the definition with `MissingExecutorError`. See [synthesis.md](./synthesis.md).

### Call States (a named target run as a frame)

```
State with "call": {target | choose, inputs, returns, on_failure, result_key, max_steps, max_seconds}
  CallExecutor (the module table, no model call), Pass 1 on arrival or when a turn begins in the state:
    resolve → the target id (`target`, or the `choose.key` value if in the closed list, else `fallback`)
              through the TargetResolver of API(targets=)
    write   → context[result_key] = {status: running, state, target, template_identity,
              instance_identity, mode: frame, request {target, inputs, max_steps, max_seconds}}
              (handler-only; a refusal is the FINAL record {status: failed, reason, ...} in the same turn:
              unknown_target, inputs_missing)
  settle(api, root_id), after the turn (start and end of aconverse and aadvance, start and normal end of a stream):
    push    → apush_fsm(inherit_context=False): the child gets only the declared inputs,
              the call's max_steps/max_seconds as its frame budget
    pop     → when the child ended or spent its frame budget: ONE pop_fsm merge of the declared
              returns and the final record {status: ok | failed | aborted, reason, identities}
  transitions read <result_key>.status
```

The executor only decides; the stack belongs to `API`, so `settle` (`engine/api/calls.py`, a module-level `async def`; its push side is `engine/api/call_push.py`) runs in the turn entries after the manager released the conversation lock. It is idempotent, never waits (a second driver on the same root is refused with `FSMError`) and never trusts the record: the target, inputs and budgets are read again from the parent frame's own definition and context, so a forged public `call_result` cannot make it push a target the state does not declare. A cancel during the push or the end settle is never swallowed; the turn stays committed with the request `running`, which the next entry pushes. The resolver is a `TargetResolver` (`engine/kinds/targets.py`); `ExecutableRegistry.resolve_target` answers for the kinds `fsm`, `strategy` and `procedure` and the engine layers below `engine.executables` never import a registry. The kind sets `requires_targets`: an `API` that holds a call state and has no resolver is refused with `MissingExecutorError`. `run_until_terminal` pops an ended call child itself, so a pop whose end the manager refused is retried instead of stranding the run. A target with a body runs in frame mode, or a tool of `API(tools=)` is applied in place (primitive mode). A target that is code with no frame program (a pattern that needs a tool or a host object) is refused in Pass 1 with `failed/push_failed`: delegated mode was removed (plan 984b4c50, D-003), and such an executable runs through `Executable.run`, `fsm-llm-run` or an agent, or is registered with `Agent.as_executable` to become a frame.

The reasoning orchestrator is the first user: its `execute_reasoning` state is a `call` with `choose` on the handler-written `classified_problem_type`.

A `wait` state settles the same way with no frame: its executor (`engine/kinds/wait.py`) writes the `running` record on arrival, and `settle` (`engine/api/notices.py`, `settle_wait`) takes the first matching notice of the conversation's inbox after the turn committed, writes the final record and the `returns` in one `update_context` and only then removes the notice. `API.notify` fills the inbox (a leaf lock, bounded) and settles only the waiting record (no push, pop or tool, so no greeting is lost). A settle that finds the root's mark held by another entry is refused, except for the END settle of a turn, `notify` and the run loop's probe, which instead wake the holder: it reads the wake and releases the mark in one `_stack_lock` hold and looks again when woken, so a notice that came while the mark was held is never left behind.

### Spawned runs, notices and teams

The coordination forms add no state kind. They are fields of `call`, `parallel` and `wait` and one host object, the `Runner`:

- A `call` state with `spawn` starts its graph target as a root run of its own: its own conversation tree and event log. The parent's record is final as soon as the Runner accepted the child, so the parent's edges are those of any call state.
- A run's end reaches its spawner as the notice `call_done`, delivered at least once and rebuilt from the logs after a restart. A `wait` joins it; a `parallel` state whose branches are runs joins them itself.
- A notice carries a source. One from another run is data: it is labelled untrusted when a wait takes it, and it never answers an approval or stands in for a user message. A wait's deadline is read when the run is touched; there is no timer.
- `call` with `eval` is the one place where a value becomes a graph, behind one gate and a closed allow-list.
- `Runner(team=True)` gives the runs of one tree a shared working memory, kept in the event log, and the `team_*` tools.

The behaviour is in [FSM Design](fsm_design.md#running-a-target-in-the-background-spawn) and [Executables](executables.md#the-runner).

### State Kinds and Executors

A state has exactly one kind, derived from the config it carries: `conversation` (the default: field, bulk and classification extraction, then a reply), `llm` (an `llm` config), `call` (a `call` config; a `synthesize` state is a derived form over it), `parallel` (a `parallel` config: several tool calls applied at once in `settle`, or several spawned runs joined by their `call_done` notices, one record either way, `docs/fsm_design.md`, "Applying Several Tools At Once") or `wait` (a `wait` config: the run waits for a notice from outside, `docs/fsm_design.md`, "Waiting for a Notice"). `State.kind` returns the name. It is a plain read-only property, not a field: it is absent from `model_dump`, `model_fields` and the JSON schema, so a definition cannot declare it and no `fsm_id` or library digest moves.

The extension point has two halves, and a new kind needs both:

- **Declaration** (core). A frozen `KindSpec` in `fsm_llm.core.state_kinds` names the kind, the `State` field that carries its config (`config_field`) and the rules the rest of core reads: `result_key`, `inherits_result_on_push`, `forbidden_declarations`, `check_state`, `check_definition` and `edge_rule` (the loader; `sample_results` is derived from `edge_rule`), `dryrun_judged`, `mentioned_keys` and `typed_keys` (gate G6a), `minted_keys` and `produced_keys` (the pipeline, G3 and G4), `read_keys` (G3: what the state reads on arrival), `requires_executor` and `requires_targets` (what an engine must be given before it may hold such a state), `lint_raw` and `raw_result_key` (the validator, which reads raw dicts), `declared_tools`, `raw_declared_tools` and `supported_in_procedure` (synthesis). The registry (`KINDS`, `kind_of`, `get_kind`) is static and process-wide; `fsm_llm.core.state_kinds` is a leaf that imports only the standard library.
- **Execution** (engine). A `StateExecutor` in `fsm_llm.engine.kinds` says what the kind does in Pass 1: `extract(...)` produces the turn's extraction result, `cleans_extracted` says whether the data goes through `clean_context_keys`, and `after_transition(...)` runs when a transition lands in a state of the kind. The pipeline picks the executor with `executor_for(state, executors)` at the one Pass-1 seam that the sync and the stream path share. The executor table is per instance: `API(..., executors={kind_name: executor})`, passed down to `FSMManager` and `MessagePipeline`, is validated, copied read-only and visible to that `API` only. A kind with no executor and no `requires_executor` flag (a runtime kind nobody registered) runs as conversation, resolved through that `API`'s own `conversation` entry first and the module's second, so an `executors={"conversation": X}` override covers it too. A kind that sets the flag (`wait`) has no such fallback (`call` has an executor in the module table and needs a resolver instead): with no executor of its own name `executor_for` raises `MissingExecutorError`, and `API` construction, `push_fsm` and the frames of `fork` and `resume` check it once per definition. `executors=` also takes a list of executors, each registered under its `kind` attribute.

What the engine guarantees to an executor: `process()` takes the one snapshot of the turn and restores it on a failure (see Turn atomicity in `src/fsm_llm/AGENTS.md`), so an executor takes none of its own; handler-only keys (a kind's `result_key`) are never minted as extraction targets; Pass 2 stays shared and kind-agnostic. What it does not: the conversation Pass-1 methods (`_extract_after_transition`, `_execute_data_extraction` and their field, bulk and classification helpers) still live on `MessagePipeline` and the conversation executor calls them; they move with the module layout split (roadmap 0.4), they were not deleted. A test-only kind registered at runtime runs a full conversation with no edit in core (`tests/test_fsm_llm/test_executor_map.py`).

The module-level table of registered executors is a `NameRegistry` named `state_kinds` (`engine/kinds/registry.py`, see [Runs, results and names](results_and_names.md#name-registries)): `register_executor` replaces an entry on purpose, one executor instance cannot serve two kind names, and the registry declares no entry-point group yet.

Nothing here is public yet: `fsm_llm/__init__.py` exports neither module, and the entry-point group for third-party kinds arrives with the plugin work (roadmap C10, row 5.5). Until then both packages (`core.state_kinds` and `engine.kinds`) are internal. The `executors` keyword of `API`, `FSMManager` and `MessagePipeline` shows in the API snapshot fixture (`tests/fixtures/api_snapshot.txt`) as `ExecutorsArg | None` (a mapping or a list of executors): `StateExecutor` is imported from `fsm_llm.engine.kinds` (not from `fsm_llm`) and is internal until the kind registry is exported, so the annotation names a class the package does not export, on purpose.

### Roles per Phase

A role is a property of a state, not a state kind: `State.role` names an entry of `FSMDefinition.roles` (definition version 4.4), and the kind decides what the role means through `KindSpec.role_fields`, a data tuple read through `kind_of` (never a `state.<field>` test). Core holds only names and operator text (`core/definitions/role.py`); the objects behind the names are the host's, in a `RoleCatalog` (`engine/roles.py`: connections as interfaces or lazy factories, a `ToolRegistry`, approvals by name) given as `API(roles=)`, `FSMManager(roles=)` or `MessagePipeline(roles=)`. Core reads a catalog only through its plain-data `facts()` and imports nothing above it, so the same rules (`core/verify/roles.py`) serve a live catalog, the names-only `RoleFacts` of the monitor and the builders, and the data-only role file (`core/verify/role_file.py`).

- **Where a definition is judged.** `API` refuses a definition whose roles the catalog cannot serve with `MissingExecutorError` where it enters (construction, `push_fsm`, the frames of `fork` and `resume`); `check_fsm(catalog=)`, `check_executable(catalog=)` and `save_fsm(catalog=)` report the same rules statically.
- **Tier A, the conversation overlay.** The pipeline asks two questions per state, `role_for` (the role of the state, read from the instance's own definition) and `llm_for` (the conversation's interface, or the catalog connection the role names). Extraction, the Pass 2 reply, its stream and the greeting use `llm_for`; the classifier and the tie-break never do. The role text is a section of the Pass 2 prompt after the state context, and the role's `context_scope` narrows the state's in the one scoping helper.
- **Tier B, a delegated call as a role: removed** with delegated mode (plan 984b4c50), and **role frames: built** (plan b437dce8 step 12). A role on a `call` state whose target is a frame runs as the ambient role of the pushed frame (persona and instructions, the default connection, a narrowed tool set, the approver of its flagged tools, a narrower budget), and a role on a spawning call or on a `parallel` branch that is a run is worn by that run. A role on a call to a TOOL is served: its `tools` bound the name (off the list is `failed/unknown_target`) and its `approval` is asked in addition to the API's approver (persona, instructions, model and `max_seconds` give a tool nothing, it makes no model call). `API` construction refuses a declared target that resolves as a `pattern` (`MissingExecutorError`, `missing="role_target"`).
- **Tier C is designed and not built**; see [Agents in an FSM](agents_in_fsm.md).
- **Observability.** `llm/request` carries the role name under a `role_scope` (a label, never an input), `executable/resolve` carries the role and a one-way digest, and the usage folds by role from the log.
- **Module placement.** The roles work moved four blocks out of modules near the size cap, each a pure move: `engine/api/pop_outcome.py`, `engine/api/push_support.py`, `core/kind_hooks.py` and `engine/kinds/call_records.py`.

### Conversation Start

```
API.start_conversation(initial_context)
  → FSMManager: create FSM instance
  → START_CONVERSATION handlers
  → MessagePipeline: generate initial response from initial state
  → Return (conversation_id, response)
```

### Streaming (`API.converse_stream`)

```
API.converse_stream() → MessagePipeline.process_stream()
  → Pass 1 runs fully (extract → transition), identical to the synchronous path
  → Pass 2 streams the response token-by-token via LLMInterface.generate_response_stream()
  → yields str chunks to the caller
```

States with an empty `response_instructions` skip Pass 2 entirely: no LLM call, the empty
reply (`""` from `start_conversation`/`converse`, no chunk from a stream, `response=None`
from `advance`) and nothing added to the history. This is the common shape for
intermediate agent/tool-dispatch states.

## Context Handling

```python
class FSMContext:
    data: dict           # User-defined context (extracted data, handler outputs)
    conversation: Conversation  # Message history with max_history_size
    metadata: dict       # System metadata
    working_memory: WorkingMemory  # Named buffers (core, scratch, environment, reasoning)
```

`get_user_visible_data()` (which merges the non-hidden buffers into `data`, minus internal keys and secret-looking entries; the one key policy lives in `security/`, so a key named exactly `system` is an ordinary visible key, unlike `system_*`) enters the Pass-1 per-field extraction prompt (`_aexecute_field_extractions`, when a field's `context_keys` is left at its default) and both classifier call sites. The Pass-2 sites (`_execute_response_generation_pass`, `_stream_response_generation_pass`, and `generate_initial_response` when a greeting is generated) build the `<current_context>` block from `get_merged_data()`, scoped by `read_keys`; the prompt is the only context channel, since `ResponseGenerationRequest` carries no context field. `update_context`/handlers write `data` only; a value that must reach the shipped response prompt belongs in `data`. `working_memory` is also `exclude=True`, so `FSMContext.model_dump()` omits it (sessions persist it through `WorkingMemory.to_dict()`).

Special keys (prefixed with `_`): `_conversation_id`, `_conversation_start`, `_fsm_id`, `_timestamp`, and, once a transition has happened, `_current_state`, `_previous_state`, `_transition_timestamp`. ERROR handlers additionally see `_error` and `_traceback`. Formats: `_conversation_start` is naive local-time ISO text (`datetime.now().isoformat()`), `_timestamp` and `_transition_timestamp` are epoch seconds (floats), and none of the three is persisted by `save_session` (UTC-aware values are carried, not built). The raw user message is not in the context, so handlers see extracted keys only.

### Context in Stacked FSMs

On `push_fsm`: parent context optionally inherited/passed to child.
On `pop_fsm`: only what was declared is merged back into the parent, the child's other keys are dropped: the child's values for `shared_context_keys`, plus the `return_context` given to `push_fsm` and the `context_to_return` given to `pop_fsm`. The merge strategy only decides collisions on those keys:
- **UPDATE** -- Returned value overwrites the parent's
- **PRESERVE** -- Only keys the parent does not have yet are added

## Handler Execution Pipeline

```
START_CONVERSATION → [per message: PRE_PROCESSING → extract → CONTEXT_UPDATE
→ evaluate → PRE_TRANSITION → transition → POST_TRANSITION → POST_PROCESSING
→ generate response] → END_CONVERSATION. ERROR on an exception raised while processing a message (`converse` / `converse_stream`; not for a failure inside `start_conversation`).
```

Priority ordering (lower first). Error modes: `"continue"` (log + skip) or `"raise"` (propagate). Critical handlers always raise.

## Security

- **Prompt injection prevention**: XML tag sanitization on all user input
- **Context isolation**: Per-conversation isolated state, no cross-conversation access
- **Input validation**: Length limits, sanitization
- **Forbidden patterns**: Regex filtering for passwords, secrets, API keys, tokens
- **Internal key prefixes**: `_`, `system_`, `internal_`, `__` stripped from user-facing context

## Performance

- **Conversation history limits**: `max_history_size` (default 5) is the number of exchanges stored per conversation and also the number of messages the extraction and response prompts show (the last N, passed unchanged to the default prompt builders, so the unit of the shown window is messages); the history token budget (default 3000) can cut the window below N, so at most N messages are shown. `max_message_length` (default 1000)
- **FSM definition caching**: LRU cache (max 64) for loaded definitions
- **Handler pre-filtering**: Only check handlers matching current timing
- **Concurrency**: Per-conversation `TurnGate`s in FSMManager (one turn per conversation, per thread and per task; a second turn is refused). One loop serves many conversations: while a model call is suspended other tasks run. Handlers run inline on the loop. A cancelled turn is rolled back whole (Pass 1 included) and runs no ERROR handler. With the event log on, the boundary writes of an async turn (turn start and end, the model request and its reply or error, the first writer open) run as one job each on a lane thread of the log (`runtime/lanes.py`, inline when there is no loop), so a scripted `astart_conversation` and `aconverse` do no blocking log I/O on the loop; the joined reply of a streamed call and the push of an awaited `apush_fsm` are queued on the lane too (no await is added), the log keeps at most `max_open_writers` idle writers open, and the writes of a pop, an `update_context` and of a tool, approval or handler body that runs inline still happen on the loop (named limits)

## Package Layout

The library is one import package, `fsm_llm`, in `src/fsm_llm/`. Beneath the extension subpackages sit layer packages that ship with every install, and a layer imports only the layers below it. The rule is enforced by `.importlinter` (`make lint-imports`, and the test `tests/test_fsm_llm_regression/test_import_contract.py`), and no module is over 800 lines.

| Layer (top to bottom) | Packages | What it holds |
|---|---|---|
| Subpackages | `monitor`, `eval`; `meta` (above `agents`); `agents`, `synthesis`, `workflows`, `reasoning`; `testing` | One extra each, imported by name, never by `import fsm_llm` |
| `simulation` | `fsm_llm.simulation` | The generic simulator: `Simulator`, the turn loop `play` and `Trial`, `write_scenarios`, `Roles` with the distinct-judge rule, and the statistics (`pass_rate`, `wilson_ci`). It sits above `engine` and below the consumers (`eval`, `synthesis`), imports no consumer, and `import fsm_llm` does not load it |
| `engine` | `fsm_llm.engine` | `API` (`engine.api`), `FSMManager` (`engine.fsm`), the 2-pass `MessagePipeline` (`engine.turn`), the state-kind executors (`engine.kinds`), the host `RoleCatalog` (`engine.roles`), `Classifier`, the session store, the plain-FSM OKF handler (`engine.okf_bridge`), and, above the API, the run context (`engine.context`) and the executables (`engine.executables`, with the `Runner`), both loaded by name only |
| `handlers` | `fsm_llm.handlers` | The handler system, `HandlerBuilder`, `create_handler` |
| `policy` | `fsm_llm.policy` | Approval types and the human-in-the-loop manager; imports `tools` and none of `context`, `okf`, `skills` (the contract `policy-imports-no-sibling-layer`: the row sits above the siblings, so only the contract keeps it off them) |
| Independent siblings | `context`, `okf`, `skills`, `tools` | Context compaction and prompt builders (`context.layout`); Open Knowledge Format; Agent Skills; the tool registry and tool models |
| `runtime` | `fsm_llm.runtime` | The opt-in durable event log: `EventLog` (`runtime/log.py`), the JSONL store (`runtime/stores/jsonl.py`), `BlobStore` (`runtime/blobs.py`), the format (`runtime/events.py`), the turn scope (`runtime/scope.py`, which also carries the tool and approval seam of `core/tool_observer.py`), the recorder of one engine model call (`runtime/calls.py`), the lane threads of the boundary writes (`runtime/lanes.py`), the session and stack projections (`runtime/stores/session.py`, `runtime/stores/stack.py`: the folds `restore_session`, `API.fork` and `API.resume` read), privacy levels and the redaction hook (`runtime/privacy.py`), explicit retention (`runtime/retention.py`) and the usage fold (`runtime/usage.py`); imports `core`, `llm` and the kernel only; the log directory is as private as a session directory |
| `llm` | `fsm_llm.llm` | `LLMInterface`, `LiteLLMInterface` (the one litellm import), the embedder, reply parsing |
| `core` | `fsm_llm.core` | Pydantic FSM models (`core.definitions`), JsonLogic (`core.expressions`), `core.transition_evaluator`, `core.state_kinds`, `core.verify` (validator, data-flow and liveness analyses, the executable load sequence, the role rules and the role file), the role model (`core.definitions.role`), `core.visualize`, `core.results`, `core.names`, `core.codes`, the executable envelope and the JSON patch applier in `core.definitions` |
| Kernel | `constants`, `logging`, `security`, `text`, `env`, `fileio`, `frontmatter`, `memory`, `cli_support` | Small modules any layer may import; they import no layer |

`import fsm_llm` loads the `core`, `engine`, `handlers`, `context`, `llm`, `runtime` and `security` packages and a few kernel modules, and nothing else: no subpackage and none of `okf`, `skills`, `tools` or `policy` (pinned by `tests/test_fsm_llm_regression/test_import_laziness.py`). A few edges break the order on purpose and are named in `.importlinter`: `agents` has no edge to `reasoning` any more (`Agent("reasoning_react")` runs `reasoning.solve` by name through an `ExecutableRegistry`, which reads the entry point `fsm_llm.executable_sources`), `synthesis` has none either (the simulator and its statistics are in `fsm_llm.simulation`, the embedding helpers are `fsm_llm.llm` names), so `import fsm_llm.synthesis` loads no agents module.

## Extension Integration

```
fsm_llm (core, includes classification)
├── fsm_llm.reasoning  -- Uses API run_until_terminal; its execute_reasoning call state pushes/pops strategy FSMs
├── fsm_llm.workflows  -- A builder: writes an FSM and its tools, run by API; no engine
├── fsm_llm.agents     -- Uses API (one Agent instantiates a pattern file and drives it on the engine
│                          body with run_until_terminal); most patterns are JSON files;
│                          native_fc and the meta-builder use llm states
├── fsm_llm.monitor    -- Uses API + handlers (observer callbacks at priority 9999)
├── fsm_llm.eval       -- Runs example scripts as subprocesses; drives scripted conversations
│                          through API (one instance per trial) and checks the outcome
├── fsm_llm.synthesis  -- A `SynthesisRegistry`: the `targets=` and `tools=` of the `call` states a `synthesize`
│                          state is loaded as; imports tools, policy and simulation; core expands the
│                          field and runs the data-flow and liveness analyses (`core/verify/flow.py`)
└── fsm_llm.testing    -- Public test doubles, scripted user and assertions; imports core only
```

The extensions are subpackages of `fsm_llm`. Core never imports them at package
import time; each one imports core (`from fsm_llm import API`). Their place among the
layers is in Package Layout above.

| Package | Integration | Key Mechanism |
|---------|------------|---------------|
| Classification | Built into core | Structured `complete` call through the conversation's `llm_interface` |
| Reasoning | One message-free run + a `call` state | `run_until_terminal` on the orchestrator; call states push the classifier and a strategy FSM as frames and apply private primitives (`choose` on `classified_problem_type`, set from the choosing primitive's record, fallback `reasoning.analytical`); no handler; a strategy over its 30 steps ends `aborted/budget_spent` and the solve still answers; a spent 180-step budget raises `ReasoningExecutionError` |
| Workflows | A builder over `call`, `parallel` and `wait` states | `Workflow` writes an FSM of silent states and the tools they apply; `API` runs it, `API.notify` resumes a wait |
| Agents | Pattern files run by one `Agent` on the engine body, driven by core `run_until_terminal` | every pattern is a JSON file under `agents/patterns/` that an `Agent` instantiates and runs, some with private tools bound by code; tools run in `call` states of the engine; core owns the step and time budgets; no synthetic message is sent. `native_fc` runs on core llm states (native tool calls); the meta-builder is an FSM driven with `converse`/`advance`. Also covers MCP tools, A2A remote agents, and semantic tool retrieval |
| Monitor | Observer handlers + loguru sink + core graph data | Registers observer handlers (priority 9999; not POST_TRANSITION), never modifies state; FSM graphs come from `build_fsm_graph` |
| Eval | Subprocesses + public API only | `fsm-llm-eval examples` scores example output with a 0-4 heuristic; `fsm-llm-eval run` sends each case's turns through a fresh `API`, reads `get_current_state`/`get_data`/`has_conversation_ended`, and checks declared expectations over N trials. No handlers, no core changes |
| Synthesis | A silent `synthesize` state (a derived form over `call`) + a `SynthesisRegistry` | A model compiles a goal into an FSM, gates G1 to G7 judge it, a content-addressed library stores it, and a `call` with `eval` runs it as a child (no inherited context) on the host model and merges back only the declared return keys. Core adds the expansion, the loader checks of the author's edges and `core/verify/flow.py`; no handler and no second engine |

## Extension Points

### Custom LLM Interface

```python
from fsm_llm.constants import NEUTRAL_USER_TURN

class CustomLLM(LLMInterface):
    def generate_response(self, request: ResponseGenerationRequest) -> ResponseGenerationResponse:
        # user_message is None when there is no user message (a message-free
        # step, a greeting); "" or any string is what the user sent. A silent
        # state (empty response_instructions) never reaches this method.
        user_turn = request.user_message if request.user_message is not None else NEUTRAL_USER_TURN
        response = your_api(request.system_prompt, user_turn)
        return ResponseGenerationResponse(message=response)

    def extract_field(self, request: FieldExtractionRequest) -> FieldExtractionResponse:
        ...

    def extract_bulk_data(self, request: BulkExtractionRequest) -> DataExtractionResponse:
        ...  # needed by states with extraction_instructions; the base class raises NotImplementedError

    def complete(self, request: CompletionRequest) -> CompletionResponse:
        ...  # needed by classification and llm states; API refuses a definition with
             # classification_extractions when this is not implemented
```

### Custom Handlers

```python
class DatabaseHandler(BaseHandler):
    def should_execute(self, timing, current_state, target_state, context, updated_keys):
        return timing == HandlerTiming.POST_TRANSITION

    def execute(self, context):
        database.save(context["_conversation_id"], context)
        return {"saved_to_db": True}
```

### State Kinds (internal)

A new state kind is a `KindSpec` in `fsm_llm.core.state_kinds` plus a `StateExecutor` supplied with `executors={kind_name: executor}` on `API`, `FSMManager` or `MessagePipeline`; see State Kinds and Executors above. It is not a public extension point yet: no export from `fsm_llm`, no entry-point group before roadmap row 5.5.

## Next steps

- [Concepts](concepts.md) is the shorter tour of the same ideas.
- [Handler Development](handlers.md) covers the extension points of a turn.
- [Runtime FSM synthesis](synthesis.md) covers the `synthesize` derived form.
- [Executables](executables.md) and [Runs, results and names](results_and_names.md) cover the core contracts above.
