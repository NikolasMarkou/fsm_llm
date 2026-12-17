# One Graph v4: a Lisp of graphs and executables

Plan for Claude Code. Repository: `NikolasMarkou/fsm_llm`, measured at commit `4fdb3bb` (2026-12-06, release v0.15.0). This file replaces every earlier version completely.

Owner decisions (2026-12-05): one graph, clean break of the Python API, the meta-builder and synthesis stay and are rebuilt on the new model, tests are deleted with the code they cover, no compatibility with the past; and design it like a Lisp, where the program is a graph and the function is an executable.

Read `AGENTS.md`, `src/fsm_llm/AGENTS.md`, `CONTRIBUTING.md` ("Plans, decisions and findings"), `docs/agents_in_fsm.md` and `docs/2026_roadmap.md` (Sections 2, 3, 6.5, 7, 13, 14) first. Section 11 of this plan says, row by row, what it does to the roadmap.

The design in one line: four forms instead of seven kinds, tools and executables in one namespace, `synthesize` and `conversation` as derived forms, graphs as values a graph can build, check and run, and synthesis and the meta-builder written in the language instead of driving it. A feature audit against the code placed what that design first missed: background runs (`spawn`), concurrency for sync callers, broadcast and buffered notices, dependency waves and rich branches in `parallel`, agent results and settings (3.1), and a converter for saved 1.x documents (2.9).

Folded in from v0.15.0 and the roadmap: roles as the capability scope of a state or a frame (2.10), with Tier B re-based on frames; a `say` field for the roadmap's planned `reply` kind; definition schema 5.0 and envelope 2.0; the roadmap alignment of Section 11; execution in place on main with a freeze (rule 3).

What v4 adds: **coordination** (2.11 and Phase 3B), so that swarms and teams of agents need no fifth form. It was written against the code, and three things from the earlier sketch changed because the repository already has them:

- The shared budget exists: `RunBudget` is one ledger for a whole tree of runs. v4 adds one count to it, not a new pool.
- Shared state exists: `WorkingMemory` with its tools. v4 puts one on the run context, not a new store.
- The existing swarm is a loop that runs one member at a time, so no tail call is needed. That extension is dropped.

v4 also repairs the deletion order of Phases 2 and 3. Earlier versions deleted `agents/base/` and delegated mode in Phase 2 while two patterns that need `parallel` still depended on them. Now everything that needs only `call` moves in Phase 2 (reasoning included, moved up from Phase 4), and `agents/base/` and delegated mode are deleted in Phase 3 with their last users.

One word changed everywhere: what a `wait` waits for is a **notice**, sent with `notify` or `publish`. The word signal is taken by `runtime/signals.py` (the diagnostic signals of a frame, roadmap row P7.3).

---

## 1. The idea

A Lisp is small because it has one data structure, a handful of special forms, one `eval` and one `apply`, and everything else is a library written in the language. The same cut here:

| Lisp | Here | Today in the repo |
|---|---|---|
| S-expression (code is data) | A graph: a JSON document of states and transitions | `FSMDefinition` |
| Atom and pure function | A JsonLogic expression | `core/expressions`, the closed operator list |
| Special form | A state form the evaluator knows: `llm`, `call`, `parallel`, `wait` | Kinds `completion`, `call`, plus three engines |
| `cond` | Transitions | Transitions |
| `let` | `set` on a state | Handlers that move data |
| Function | An executable: a name, a contract, a body | `Executable` and, separately, a tool |
| Primitive function | An executable whose body is Python | `ToolDefinition` |
| Compound function | An executable whose body is a graph | `fsm`, `strategy`, `procedure`, `pattern`, `workflow` |
| `apply` | The `call` form: run the primitive, or push a frame for the graph | `call` state, `tool_executor` handler, `ExecutableStep`, `AgentStep` |
| `eval` | `call` with a graph value as target, behind the policy gate | `synthesize` kind and `SynthesizeExecutor` |
| Environment | The context of a frame, explicit inputs in and returns out | Context, `inputs`, `returns` |
| Dynamic scope, capability | A role: who speaks, on which connection, with which executables, behind which approval, inside which budget | `roles`, `State.role`, `RoleCatalog` (0.15.0) |
| Global environment | The registry and the host catalog | `ExecutableRegistry`, `ToolRegistry`, `RoleCatalog` |
| Macro | A template or derived form, expanded before checking | Holes, variants, generators, presets, pattern builders, workflow DSL |
| Partial application | A preset: `extends` plus bound options | Presets |
| Continuation | A handle: the stack and its contexts in the event log | `fork`, `resume`, the workflow instance |
| Message passing | A notice: `notify`, `publish`, received by `wait` | `WorkflowEngine.process_event` |
| Shared store | One `WorkingMemory` for a tree of runs | `WorkingMemory`, per frame |
| The standard library | `agents`, `workflows`, `reasoning`, `synthesis`, `meta` as documents and primitives | Five packages with their own runners |
| REPL | `fsm-llm-run` and the design chat | `fsm-llm-run`, `fsm-llm-meta --chat` |

## 2. The kernel

### 2.1 Values and expressions

- Every value is JSON. A graph is JSON, so a graph is a value: it can sit in a context key, be passed as an input, be returned, be patched and be run.
- Expressions are JsonLogic, pure and bounded, evaluated by the existing evaluator. Add the standard array operators the library needs (`map`, `filter`, `reduce`, `merge`, `all`, `some`, `none`) to `ALLOWED_JSONLOGIC_OPERATIONS`, each with a size bound. No operator has an effect, reads a clock or calls anything.

### 2.2 The state

Every state has the same shape:

| Field | Meaning |
|---|---|
| `id` | Name |
| `set` | `{key: expression}`, bound on entry, in order |
| `clear` | Keys dropped on entry |
| `role` | Name of an entry of the definition's `roles` table (2.10) |
| `say` | An expression or template rendered to the user with no model call, appended to the history. An `llm` state with `say: true` writes to the same channel |
| one form, or none | `llm`, `call`, `parallel` or `wait`. A state with no form is pure: it only binds and routes |
| `transitions` | The `cond`: ordered, conditions are expressions |
| `result` | Terminal states only: `{status, reason}`, default `ok` |
| `origin` | Written by the expander, never by an author (2.6) |

The evaluator keeps a visit counter per state, readable by expressions as `visits.<state_id>`, never extractable and never in a prompt.

Every form writes one handler-only record `{status, reason, value, state}` under its `result_key`, declares `on_failure`, and may map fields of `value` to keys with `returns`. Failure is a value that a transition routes, never an exception across states.

### 2.3 The four forms

**`llm`**: one model call. It is today's `completion` kind (`messages_key`, `instructions`, `tools`, `tool_choice`, `response_format_key`, `result_key`), widened by three things: `extract` (declared fields the reply fills, what `field_extractions` and `classification_extractions` do now), `say` (the text is the reply to the user: history and stream), and `functions` (names of executables offered to the model as native tool calls, schemas taken from their contracts; a closed list, or an expression that selects from a closed list at run time, which is what semantic tool retrieval needs). The final field list is a Phase 1 design task with one constraint: Phase 6 must be able to express a conversation state with it at equal request bytes.

**`call`**: apply an executable.

```json
"call": {
  "target": "search",
  "choose": {"key": "function", "targets": ["search", "billing_flow"], "fallback": null},
  "eval": {"var": "procedure"},
  "inputs": {"query": {"var": "topic"}},
  "returns": {"answer": "final_answer"},
  "result_key": "call_result",
  "on_failure": "recover",
  "max_steps": 50, "max_seconds": 60
}
```

- Exactly one of `target` (a name), `choose` (a name read from a key, in a closed list) and `eval` (a graph value, 2.5). `inputs` maps parameters to expressions; the existing list form stays as shorthand for same-name keys.
- A primitive executable runs in place. A compound executable is pushed as a frame with only the declared inputs and popped with one merge of the declared returns. There is no thread host: delegated mode, `RunHost` and the code-backed adapter are deleted.
- `spawn: true` is the background run that delegated mode gave. The compound target starts as a child conversation of the same tree, run by the `Runner`; the form writes a `running` record with the child's handle and the parent moves on, so a parent conversation keeps answering. Completion is delivered as the notice `call_done`, correlated by the handle, which a later `wait` joins and maps with `returns`. `as` gives the child a member name in the roster (2.11). The child is an ordinary conversation in the event log: it has a derived budget, it is cancelled with its parent, and it resumes after a restart instead of ending `run_lost`. A run with no `Runner` refuses a `spawn` with a code.
- `inbox` pre-loads the child's inbox (2.7), for example scripted messages for a conversational child. This is what `ConversationStep.auto_messages` did.
- `preserve_history` starts the callee with the caller's conversation history. It is the option of the same name on `push_fsm`, and it is what a conversational handoff needs.
- Approval is enforced here and nowhere else. An executable flagged `requires_approval`, primitive or compound, runs only after the policy approver grants that exact call. No approver means refused.

**`parallel`**: apply many, join once. `branches` (a fixed list) or `map` (`over` a list, `item_input`, `collect`, `max_concurrency`), `join` (`all`, `any`, `{"quorum": n}`). Each child is its own conversation in the same tree and event log, with a derived budget. First version: no `wait` inside a branch; an unfinished `parallel` after a restart ends `failed/run_lost`.

- A branch names a `target`, or holds an inline `graph`: an anonymous sub-graph that belongs to the document, is checked with it and has its origin. This carries the arbitrary child steps of `ParallelStep`.
- `map` takes one `target`, or a `choose` read from each item (`{key, targets}` with the item's own inputs). This carries several different tool calls from one model reply (`native_fc`, `parallel_react`).
- `aggregate` names a primitive applied to the list of branch records; without it the returns are merged per branch. This carries `aggregation_function`.
- Branches run concurrently for sync callers too. In sync mode the form runs its branches on a private event loop that the engine owns and joins before the form returns; it is never detached and never shares the caller's context variables. `SelfConsistencyAgent` and `ParallelReactAgent` give sync callers this through threads today.

**`wait`**: suspend until a notice or a deadline. `notice`, `correlation_key`, `timeout_seconds`, `returns`, `on_timeout`. `API.notify(conversation_id, notice, payload=None, *, correlation=None)` delivers the value; the form evaluates to the payload. A user message, an external event, a timer, an out-of-band approval and the end of a spawned call are all notices. For several notices at once see 2.11.

A fifth form needs an owner decision and a written argument that no combination of the four with a primitive executable does the job.

### 2.4 Executables: one namespace

- Anything callable is an executable: `{id, version, contract, requires_approval, body}`. The body is Python (primitive) or a graph or template (compound).
- One registry resolves every name. `ToolRegistry` stays as the store and invoker of primitives in the `tools` layer and is mounted into `ExecutableRegistry` as a source; a name present in both is a `NameCollisionError`.
- One contract shape serves the checker, the model (tool schemas) and the caller. One allow-list covers both sorts. MCP tools, remote A2A agents, skills and memory tools are primitives from sources.
- Consequences: an agent's tool list is a list of names, so a model in a loop can pick a workflow or another agent with no bridge; `ToolRegistry.register_agent`, `ExecutableStep`, `AgentStep`, `ConversationStep` and the `callables` namespace have no reason to exist.
- The host side stays as 0.15.0 built it: `API(roles=RoleCatalog)` holds the connections, the superset of tools and the approvals. The catalog's tool registry is the primitives source of the run, and `ToolRegistry.subset` is the one narrowing operation, extended through the registry to names of compound executables.
- Event types stay as they are (tool events for primitives, run events for frames).

### 2.5 `eval`: graphs as values

`call` with `eval` runs a graph that is a value. This is the one place data becomes code, and it is gated:

1. The value is expanded with derived forms only (no template operators).
2. It is checked under a policy: allowed forms, allowed derived forms, allowed executable names, maximum eval depth, budgets. The policy check is the merge of today's V7 (model origin) and synthesis gate G5.
3. It runs as a frame with origin `model` and lifecycle `draft`. The record holds its digest; a resume re-reads the value and refuses a digest that differs (`failed/run_lost`).

Any graph that did not come from the registry is origin `model`. A checked digest is cached, so a loop does not recheck.

### 2.6 Macros

Macros run at load, before the checker. The checker, the identity digest, the drawer and the evaluator see only core graphs: the four forms and pure states.

**Templates** (the user-level macro, for a whole document): a document declares `options_schema` and `options`; its body may hold unquotes. `{"$hole": name}` exists today and is widened to `{"$": expression over the options}`; `{"$each": {"in": expression, "as": name, "do": fragment}}` splices a list. `variants` (RFC 6902 patches) and `extends` (partial application) stay. Expansion is pure, deterministic and bounded in nodes and depth. This replaces the Python generator of `prompt_chain` and every per-pattern FSM builder function. The `generators` namespace is removed if no pattern still needs it after Phase 2.

**Derived forms** (state-level, a closed set registered in Python, each a pure function from one state to a few core states):

| Derived form | Expands to |
|---|---|
| `synthesize` | `call synthesis.compile`, then `call` with `eval` on what it returned |
| `retry` | The wrapped `call`, a visit bound, a `wait` timer for backoff |
| `conversation` | `llm` with `say`, `wait` for a message, `llm` with `extract`, then the transitions (Phase 6) |

Reuse by authors is `call` (a function, isolated environment), not a new derived form. The Python sugar (`create_agent`, the workflow builder) only writes documents.

**Source maps**: the expander stamps `origin` (source state id, macro) on every state it emits. `current_state`, events, check findings and drawings report the source state by default.

The pipeline is always: read (parse, loader refusals, upgrade of old files) → expand → check → eval.

### 2.7 Continuations

- A run can stop without ending: `AdvanceResult.suspended` carries a reason: `awaiting_notice` and `awaiting_approval` (new members of `Reason`) and `needs_user_input` (the existing member, now also used with status `running`) and the run loop returns instead of spending the step budget.
- An executable run then returns `RunResult(status=running, reason=..., handle=...)`. The handle is the continuation: the stack and its contexts, held by the event log.
- `Executable.resume(handle, *, context)` continues it after a notice or a process restart. `API.fork` copies one.
- `Runner` (`engine/executables/runner.py`, target under 400 lines, not the kernel entry module `fsm_llm/runner.py`) holds an `API`, starts and resumes runs, runs spawned children, wakes timers and routes notices. It caps the live runs of one tree; a start over the cap ends `failed/push_failed`, as a full `RunHost` does today. The evaluator starts no background task.
- Notice routing: `Runner.notify(handle, notice, payload)` targets one run; `Runner.publish(notice, payload, *, correlation=None)` is a broadcast to every waiting run whose notice and correlation match, and one run's failure never blocks delivery to the others. A targeted notice that arrives before its `wait` is kept in a bounded per-run inbox and consumed when the run reaches the `wait`. Every notice is two events, `notice/send` and `notice/deliver`, with names and sizes only at the shape privacy level. The index of waiting runs is rebuilt from the event log when a `Runner` starts. This is what `WorkflowEngine.process_event` does today.

### 2.8 One evaluator

`engine` holds the only loop over states, the only stack and the only place a run starts. Deleted outright: `BaseAgent` and `PatternAgent` runs, `WorkflowEngine`, `ReasoningEngine`, `AgentGraph`, `SwarmAgent`, `RunHost`, every `ThreadPoolExecutor` in `agents`, the handler library with `HandlerContext` and `run.hooks`, the body formats `pattern` and `workflow` with their verifiers and adapters. `HandlerSystem` stays as a host API of `API`; no shipped document binds a handler.

Definition schema 5.0 (4.4 is taken by roles; the roadmap reserves 5.0 for the first breaking change and this is it). Every `fsm_id` and library digest moves once; `fsm-llm-validate --upgrade` rewrites 4.x files, and sessions, logs and library entries keyed on an old id need the upgrade first. Envelope `schema_version` 2.0: no `kind`, one body (a graph or a template). `strategy` is a capability, `procedure` provenance is metadata. Old FSM definition files load through an upgrade step in the reader (`completion` becomes `llm`, kinds become derived forms); there is no second path in the evaluator.

### 2.9 The converter for saved 1.x documents

The loader refuses a 1.x envelope and its message names the command. `fsm-llm-validate --upgrade` converts once, on disk, and is not a runtime path:

| Saved document | Result |
|---|---|
| `fsm`, `strategy`, `procedure` envelope | 2.0 envelope, body upgraded as a plain FSM file |
| Preset (`extends` a shipped pattern) | A preset over the template of the same id, options carried over |
| `workflow` of executable steps (everything the meta-builder writes) | A graph of `call` states with the same inputs and returns |
| A 4.4 file with roles | Roles kept as written; a role on a delegated `call` becomes a role on a frame call (2.10) |
| Design session file (`<library>/design/NAME.json`) | Upgraded with its artifact, versions kept |
| A hand-written `pattern` with handler bindings, or a `workflow` whose steps name host callables | Refused with one finding per name that must be registered as a primitive first |

Every converted document must pass the checker; a document that does not is left untouched and reported. Fixtures: `tests/fixtures/meta_builds/` and `tests/fixtures/design/`.

### 2.10 Roles: the capability scope

A role stays what 0.15.0 made it: names and operator text on a definition (`roles`) worn by a state (`role`). It is a claim and never authorizes anything; the `RoleCatalog` is host code and is where authority lives. Nothing below changes that.

What each form takes (`KindSpec.role_fields`):

| Field | On an `llm` state | On a `call` state |
|---|---|---|
| `persona`, `instructions` | The role section of the prompt, placed as Tier A places it | The instruction prefix of the callee frame (`RunContext.instructions`, appended, never replacing) |
| `model` | The connection that serves the call | The default connection of the callee frame |
| `tools` | The executables the model may be offered: `functions` intersected with the role | The names the callee frame can resolve (`subset`); omitted keeps the host binding, `[]` gives none |
| `approval` | Refused | The approval that gates flagged executables inside the callee; an approval with no `tools` stays refused |
| `context_scope` | Intersected with the state's own | Refused: inputs are explicit |
| `max_seconds` | Refused | Narrows the budget, never widens it |

- A branch of `parallel` may wear a role, with the `call` column. This is the fan-out over roles that the design record left to a later row.
- `wait` and pure states take no role.
- **The ambient role.** A `call` that wears a role pushes its callee with an ambient role. A state inside the callee that wears a role of the callee's own table speaks with its own persona, instructions, connection and scope; its tools, approval and budget can only narrow the ambient role. A child never reads the parent's `roles` table.
- **`eval`.** A graph of origin `model` carries no `roles` table and no `role` (G5 `roles-set` and `role-set`, V7, unchanged). It runs inside the ambient role of the `call` that evaluates it, and the gate's allow-list is the intersection of the policy and that role's `tools`.
- The role is re-read from the parent's own call state at every site. The call record is evidence, never an instruction.

**Tier B becomes frames.** Tier B runs a pattern as a role through delegated mode (`serves_roles`, the launcher, `RunHost`), which this plan deletes. A role on a `call` therefore runs as a frame: this is Tier C (proposed row E4.9), and its design record is the checklist:

| Tier C design item | Here |
|---|---|
| Handler scope (tagged wrapper, `unregister_handler`) | Not needed: no shipped document binds a handler |
| Lazy environment on the resolved target | The ambient role of the frame, kept beside the turn budgets, dropped in the one cleanup funnel |
| Terminal result projector | Terminal `result` and `contract.answer_key` (2.2) |
| Frame HITL guard | Approval enforced in the `call` form (2.3); it re-reads the cancel token after the ask |
| Autonomous drive in `settle`, continuation rule | The run loop drives a frame to its next suspension (2.7); who is asked follows from the suspension reason, not from a claim |
| Cancel rule | As designed: a cancel leaves the child pushed and the record `running`; the next entry resumes it |
| Restore by re-derivation | As designed: re-resolve from the parent's call state, accept only an equal digest |

Three known limits of Tier B close: a cancel after a human approved no longer runs the tool, a blocked approval holds no run slot (it suspends), and a role phase resumes after a crash. `tests/test_fsm_llm/test_call_delegated_roles_hitl.py` pins the CURRENT behaviour of each; those rows are rewritten together with `docs/agents_in_fsm.md`.

What lifts: a role on the former `completion` kind (now `llm`), on workflow targets and on frame targets. What stays exactly as built: `RoleCatalog`, `RoleFacts`, the role file and its trust rules, `check_fsm(catalog=)` and the role rules, the log label and `by_role`, the monitor's `--roles`, the builder gates, and byte identity of every definition with no role.

### 2.11 Coordination: teams of runs

A team is a tree of runs that share a budget, a memory and a roster, and that exchange notices. It needs no fifth form: two extensions to existing forms, a few primitives, and three small additions to objects the repository already has.

**What exists and is reused.**

| Need | Exists today | Change |
|---|---|---|
| One budget for the tree | `RunBudget`: one ledger shared by reference through `RunContext.derive`, counting steps and seconds | Add `max_runs`: one charge per child started by `call`, `parallel` or `spawn`, under the same leaf lock. A refused start ends its state `failed/budget_spent` with detail `{"shared_budget": "runs"}`, beside the existing `steps` and `seconds`. Token budgets wait for the token meter (roadmap 2.1) |
| A depth limit | `DEFAULT_MAX_STACK_DEPTH` (10) bounds one stack. Nothing bounds a tree of conversations | `RunContext` gains `depth`, set by `derive`. A start over the cap ends `failed/depth_refused`, the existing reason |
| Cancel | `CancelToken`: shared by `derive(cancel=None)`, or separate with `derive(cancel=token)` | A token may name a parent token and reads as cancelled when it or an ancestor is set. Each child of `parallel` and `spawn` gets a linked token: one cancel still reaches the whole tree, and one child can be stopped alone. It is checked between steps, as today; a model call in flight is not interrupted |
| Shared state | `WorkingMemory`: named buffers under one lock, with a hidden `metadata` buffer for orchestration data. Per frame today. Tools from `create_memory_tools`: `remember`, `recall`, `forget`, `list_memories` | `RunContext` gains `memory`, one `WorkingMemory` shared by reference through `derive`, as `budget` is. `WorkingMemory` gains `set_if(buffer, key, expected, value)` under its lock. `memory.py` is at 786 lines, inside the headroom rule: split it first in a pure-move commit |
| Provenance | `MessageSource` (`user`, `run`, `remote_client`, `simulator`), recorded and read by nothing | Read by the kernel for notices (rules below) |
| Untrusted text | `OKF_UNTRUSTED_LABEL`, `SKILL_UNTRUSTED_LABEL`, `PROCEDURE_UNTRUSTED_LABEL` | One more constant in `constants.py` for text written by another run |
| Peer data reaching a side effect | The `role-taint` warning over `open_world` tools | `team.recall` and a received notice are `open_world`, so the existing rule covers them |
| Filtering what a run is handed | `strip_caller_context(run_keys=)` in `agents/base/helpers.py` | Moves to the engine in Phase 2 as the one filter on every frame input |
| Provider pacing | Nothing (roadmap row 1.6, open) | Not built here. `parallel.max_concurrency` and the `Runner` cap on live runs bound a fan-out |

**Two extensions to forms.**

- `wait` for several notices: `notices` (a list) with `mode` `any`, `all` or `{"count": n}`. The record lists what arrived, in arrival order. On a timeout the partial list is kept and `on_timeout` is taken.
- `parallel` cancels its losers: with `join` `any` or a quorum, the remaining branches are cancelled through their linked tokens and recorded `aborted/cancelled`. The record always holds one entry per branch, and a failed or dropped branch lowers the status of the whole (the acceptance of roadmap row 4.5).

**The roster.** A `spawn` with `as` writes `{member name: handle}` into the hidden `metadata` buffer of the team memory. A model never sees or supplies a handle: it names a member, and the name must be in the closed list the document declares, exactly as `choose.targets` works.

**The primitives.** They are ordinary executables, so they are logged as tool events, a role's `tools` decides who may use them, and a model-written graph reaches them only through the allow-list.

| Primitive | Does |
|---|---|
| `team.notify(to, notice, payload)` | Sends to a roster member or to `parent`. The source is `run`, with the sender's handle |
| `team.publish(notice, payload)` | Sends to every run of the same tree that waits for it. It never crosses trees |
| `team.remember`, `team.recall`, `team.forget`, `team.list_memories` | The existing memory tools, bound to the team memory |
| `team.claim(key)`, `team.update_if(key, expected, value)` | Atomic take and compare-and-set over `set_if`. Enough for a task queue, a lock, a todo list and a shared goal; roadmap row 4.6 builds its goal and todo on these |
| `team.status(member)`, `team.cancel(member)` | Reads or cancels a child by roster name |
| `agents.vote`, `agents.rank` | Pure aggregation, for `parallel.aggregate` and reduce steps |

**Rules held in the kernel, not in documents.**

- A notice whose source is `run` never satisfies a `wait` for approval and never counts as the user's message. This is the `run` half of roadmap row 1.17 ("a parent model cannot answer a child's approval").
- The payload of a `run` notice and the output of `team.recall` reach a prompt only under the run-untrusted label.
- `publish` stays inside one tree. `notify` reaches roster members and the parent, nothing else.
- The team memory is saved with the root conversation's session projection, by the rules that already govern context values, and is never rebuilt from tool events. Its `metadata` buffer never reaches a model, as today.
- A graph of origin `model` uses `team.*` and `spawn` only when the policy and the ambient role allow it; `max_runs` and the depth cap are the backstop.
- `spawn` and multi-run coordination need a `Runner`. A run without one refuses them with a code.

**The existing swarm, kept exactly.** `SwarmAgent` is a loop that runs one member to its end, reads `next_agent`, and runs the next. The template `agents.swarm` is that loop:

| `SwarmAgent` today | Template `agents.swarm` |
|---|---|
| `agents={name: agent}`, `entry_agent` | Options `members: {name: {target, role}}` and `entry` |
| Run a member, read `next_agent`, run the next | A `call` with `choose` over the member names, in a loop. Each member frame pops before the next is pushed, so the stack never grows |
| Every member works on the original `task`; `handoff_message` (default: the previous answer), `previous_agent` and `previous_answer` travel with it | Declared inputs of every member call: `task`, `handoff_message`, `previous_agent`, `previous_answer`, `handoff_context` |
| Routing keys are never forwarded, and an echoed `handoff_message` is not a new one (D-045 of plan 06a5ec0a) | Routing keys are declared outputs, read once and dropped by `clear` on each hop. A frame returns only declared outputs, so nothing can echo |
| `handoff_context` is model-written and filtered so it cannot seed run outputs or the approval grant (D-002) | The same filter, now on every frame input. It arrives as one input value and is never spread into keys (a recorded change) |
| `max_handoffs` handoffs are allowed; one more is a forced stop | A visit bound on the call state, and a terminal `result` that is `failed` with the mapped reason |
| An unknown `next_agent` ends with no result | `choose` over a closed list ends `failed/unknown_target` and takes `on_failure` |
| Members own their models and tools, so a role cannot reach a swarm | Each member wears a role: connection, tools, approval, budget |
| `memory` receives `current_agent` and `handoff_count` in `metadata` | The same two keys, in the `metadata` buffer of the team memory (in `detail` between Phase 2 and Phase 3B) |
| `_swarm_handoff_chain`, `_swarm_traces`, `_swarm_elapsed_seconds` in `final_context` | `detail` of the `RunResult` |
| No shipped pattern writes `next_agent`; transfer tools were deferred (D-018) | The member's concluding `llm` state extracts `next_agent` from the closed member list. D-018 closes |

The loop needs only `call`, so it is ported in Phase 2 with the other such patterns; Phase 3B finishes it. The other coordination patterns that exist keep their meaning too: `agent_graph` is a graph of calls and gets failure routing from `on_failure`; `orchestrator` is a `parallel` `map` whose dropped subtasks lower the status; `debate` is a panel of branches and a judge; `self_consistency` is a `map` with `agents.vote`.

**One new document.** `agents.team`: a supervisor that spawns named members, shares a todo list through `team.claim`, collects `call_done` with a multi-notice `wait`, and cancels stragglers. It is the proof that the primitives suffice. A blackboard and a contract-net ship as examples, not as built-in ids.

**Limits.**

- The `Runner` is one process. A team across processes needs notices and the team memory on a shared store, which waits for roadmap rows 1.2 and P7.2.
- A `parallel` branch still cannot hold a `wait`, so members that wait for each other are spawned.
- No token budget (roadmap 2.1) and no provider pacing (roadmap 1.6).
- A cancel lands between steps.

## 3. The standard library, written in the language

Each package holds documents, primitive executables and thin sugar. None holds a runner.

| Package | Documents | Primitives | Sugar |
|---|---|---|---|
| `agents` | The patterns as templates (`react`, `reflexion`, `rewoo`, `plan_execute`, `prompt_chain`, `debate`, `maker_checker`, `evaluator_optimizer`, `orchestrator`, `self_consistency`, `swarm`, `adapt`, ...) and presets | Plan parsing, vote counting, judge scoring, memory, MCP, A2A, OKF, skills | `create_agent`, one `Agent` class returning `RunResult` |
| `workflows` | None | None | A builder that writes a graph: sequences, switches, `depends_on` compiled into waves of `parallel` states (what `DependencyResolver` does), nested branches hoisted into inline graphs |
| `reasoning` | The strategies, the classifier, `reasoning.solve` | Their calculators | `solve()` |
| `synthesis` | `synthesis.compile`, `synthesis.repair` | `graph.check`, `graph.patch`, `graph.simulate`, `library.search`, `library.get`, `library.put` | Policy object, CLI |
| `meta` | `meta.build` | Uses the `graph.*` and `library.*` primitives | Design session, CLI |

Sketch of `react` as a template (field names follow the existing loader where one exists):

```json
{
  "id": "agents.react", "version": "2.0.0",
  "contract": {"inputs": ["task"], "outputs": ["final_answer"], "answer_key": "final_answer"},
  "options_schema": {"functions": {"type": "array", "items": {"type": "string"}}, "max_iterations": {"type": "integer", "minimum": 1}},
  "options": {"max_iterations": 10},
  "body": {
    "initial_state": "think",
    "states": {
      "think": {
        "set": {"observations": {"merge": [{"var": "observations"}, {"var": "observation.value"}]}},
        "clear": ["observation"],
        "llm": {"instructions": "...", "extract": ["function", "args", "should_terminate"]},
        "transitions": [
          {"target_state": "conclude", "conditions": [{"logic": {"or": [{"var": "should_terminate"}, {">=": [{"var": "visits.think"}, {"$": {"var": "max_iterations"}}]}]}}]},
          {"target_state": "act"}
        ]
      },
      "act": {
        "call": {"choose": {"key": "function", "targets": {"$": {"var": "functions"}}}, "inputs": {"var": "args"}, "result_key": "observation", "on_failure": "think"},
        "transitions": [{"target_state": "think"}]
      },
      "conclude": {"llm": {"instructions": "...", "extract": ["final_answer"]}, "transitions": []}
    }
  }
}
```

`functions` may name a search tool, a workflow and another agent alike.

### 3.1 Where agent results and settings go

`Agent.run` returns `RunResult`. Nothing below is dropped silently; a field the inventory decides to drop is recorded as a decision.

| Today | Target |
|---|---|
| `AgentResult.answer`, `status`, `reason`, `stop_reason` | `RunResult.answer` (`contract.answer_key`), `status`, `reason` from the terminal `result`; every stop reason maps to a `Reason` code |
| `final_context` | `RunResult.outputs` holds the declared keys; the full context is read through the handle |
| `trace` | The event log by handle; the sugar builds the step and call summary into `detail.trace` |
| `structured_output`, `AgentConfig.output_schema` | The sugar turns the pydantic class into a schema option; the concluding `llm` state extracts against it, a primitive validates, a visit-bounded edge retries; `Agent.parsed(result)` returns the model instance |
| `verification_fn` | A primitive called by a verify state with a retry edge |
| `reflect_every_n`, `auto_summarize_after` | An `llm` state gated by an expression over `visits` or the context length |
| `force_final_tool` | A template option: the conclusion routes through a `call` to that executable |
| `max_iterations`, `timeout_seconds` | The visit bound of the loop, `max_seconds` of the run |
| `model`, `temperature`, `max_tokens`, `max_history_size`, `enable_prompt_cache`, `transition_config` | Run settings on `RunContext`, with optional overrides on an `llm` state |
| `HumanInTheLoop` (policy, callback, escalation) | The policy of the run: `call` enforces approval, an escalation is a `wait` or a primitive |
| Python callables passed as arguments (`evaluation_fn`, `worker_factory`, edge conditions) | The sugar registers each as a primitive under a generated name in the agent's registry and passes the name |
| `ConversationStep` switches (`max_turns`, `require_completion`, the `ended` flag) | `max_steps`, `on_failure`, and a decision in the inventory on what a child that still awaits a message returns |

**Synthesis as a program.** `synthesis.compile` is a graph: `call library.search`; on a hit `call graph.check` on the stored form; on a miss an `llm` state writes a graph, `call graph.check` returns findings as data, a transition loops back to the writer with the findings while `visits` is under the repair limit, then `call graph.simulate`, an approval, `call library.put`, and the graph is the return value. `synthesis.repair` is the same shape around `graph.patch`. The Python that remains is the primitives (today's `gates.py`, `dryrun.py`, `simulation.py`, `patch.py`, `library.py`), the policy and the prompts. `synthesizer.py`, `executor.py` and `executor_trace.py` become documents. The compile target is any graph the policy allows, so a synthesized procedure can be a tool loop or a workflow; roadmap rows E6.3 and E6.4 close. A verified procedure is a registry entry, callable by name and offered to a model like any executable; `run_procedure` is deleted.

**The meta-builder as a program.** `meta.build` is the same loop with a conversation in it: collect, write, `graph.check`, show, then one change per message applied as `graph.patch` operations (the op lane, now for every form). `--type fsm|workflow|agent` are profiles: a starting template and the forms the model may use. One artifact, one builder, one checker, one edit lane; `FSMBuilder`, `WorkflowBuilder`, `AgentBuilder`, the three artifact schemas and the `refine` lane are deleted. The package moves from `agents` to `fsm_llm.meta`. Because it is an executable, any graph can `call meta.build` and get the artifact through `returns`. The operator gate for roles stays as built (`--allow-roles`, `--role-catalog FILE`, the monitor's `--roles`; never a request field), the four role operations join the op lane, and a role written by the builder still fails the gate at model origin.

**Libraries.** `core/fsm_library.py`, `core/executable_library.py` and the synthesis library become one store behind one registry source, with the lifecycle (`draft`, `verified`, `trusted`, `deprecated`) kept.

## 4. Laws

1. Four forms. See 2.3 for what a fifth costs.
2. One evaluator. No package outside `engine` loops over states, holds a stack or starts a thread for a run.
3. One namespace. A model, a graph and a host see the same names, contracts and allow-lists.
4. Code is data, and data becomes code only through the policy gate.
5. Macros run before the check and never at run time.
6. Effects live only in forms and primitives. Expressions and macros are pure and bounded.
7. The library is written in the language.
8. Every form returns one record, and failure is a value.
9. Nothing is added to the language without deleting what it replaces in the same phase.

Security invariants, to hold at every commit:

- The approval grant is made only by the driver, bound to one exact call, and checked in the `call` form. No document, option, context seed or caller input can set it.
- Caller input is data, never document or instruction text.
- A role is a claim. No document, option, context seed or caller input turns one into authority, and a role only narrows.
- A notice from another run is data: it never answers an approval, never stands in for the user, and reaches a prompt only under the run-untrusted label. A model addresses peers by roster name, never by handle.
- A graph of origin `model` passes the policy gate before anything runs it, at every eval depth.
- Form result keys are handler-only and closed to extraction and classification.
- Internal prefixes and secret-looking entries go only through `has_internal_prefix` and `is_forbidden_context_entry`.
- OKF, skill, procedure and approval text reach a model only under their untrusted labels.
- A missing registry, primitive, executor or approver fails closed with a code.
- `tests/test_fsm_llm_agents/test_hitl*.py`, `test_trust_boundary.py` and the role suites (`tests/test_fsm_llm/test_role_*.py`, `test_call_delegated_roles*.py`) are ported, never dropped.
- Every field this plan adds is listed as allowed or refused for model origin in `tests/test_fsm_llm_synthesis/test_policy.py` (`test_every_field_is_classified`, `test_the_allow_list_names_every_field_of_the_core_model`); those tests fail on a field they do not list, and must keep doing so.

## 5. Rules for the work

1. Follow the repository plan protocol: a directory `plans/plan-<YYYY-MM-DD>T<HHMMSS>-<8 hex>/` with `plan.md` (this file), `decisions.md`, `findings.md`, `progress.md`, `state.md`; one step per commit; the commit tag `[plan-YYYY-MM-DD-<8 hex>/iter-N/step-M] <type>(<scope>): <summary>`; `scripts/gate.sh step` before each commit.
2. Seed `decisions.md` before the first code change:
   - D-001: states and steps share one graph. Supersedes roadmap 6.5.1 and 6.5.5.
   - D-002: the engine runs primitives through `call`. Supersedes "core runs no tool" for `engine`; the `core` package still runs none.
   - D-003: tools and executables are one namespace.
   - D-004: `synthesize` and `conversation` are derived forms; `completion` is renamed `llm`; the planned `reply` kind is the `say` field.
   - D-005: a graph value is evaluated only through the policy gate; G5 and V7 are one check.
   - D-006: delegated mode is removed, not finished.
   - D-007: the E0.1 structure fixtures are regenerated per phase; the invariant is 6.1.
   - D-008: one `**BREAKING:**` bullet per phase listing every removed public name and its replacement.
   - D-009: the language is frozen at four forms and three derived forms for this plan.
   - D-010: background runs are `spawn` plus a join by `wait`, run by the `Runner`; no polling and no thread host.
   - D-011: 1.x envelopes are converted once by `fsm-llm-validate --upgrade`; the loader never reads them.
   - D-012: definition schema 5.0 and envelope 2.0 are the recorded first breaking change. Supersedes the schema rows of roadmap Section 13.
   - D-013: a role on a `call` runs as a frame. Supersedes the delegated role path of plan 32019baf and closes the proposed row E4.9.
   - D-014: the plan runs in place on main (rule 3). A long-lived branch was considered and not chosen.
   - D-015: coordination adds no form. `wait` takes several notices and `parallel` cancels its losers; everything else is a primitive.
   - D-016: the state a team shares is a `WorkingMemory` on `RunContext`, and its budget is the existing `RunBudget` with a `runs` count. No new store, no new pool.
   - D-017: a `run` notice never answers an approval and never counts as a user message. Closes the `run` half of roadmap row 1.17.
   - D-018: peers are addressed by roster name from a closed list, never by handle.
   - D-019: the word is notice (`notify`, `publish`, the inbox). Signal stays the word of `runtime/signals.py`.
3. In place, strangler order: build the new path, port onto it, prove parity, delete the old path in the same phase. No phase ends with two live implementations of one thing. The reason for staying on main: 0.15.0 changed 358 files in two days while this plan was being drafted, a branch would have had to re-port all of it, and the repository's own rule is to close gaps in core instead of building a parallel system. The condition: a freeze. While this plan runs, no other plan adds a runner, a state kind, a body format, a handler binding or anything on delegated mode.
4. Delete, do not shim. A removed module leaves nothing at its path; its tests, fixtures, import contracts, docs and examples go or are ported in the same commit.
5. Keep the gates and update their inputs: `.importlinter`, `tests/fixtures/api_snapshot.txt` (`make api-snapshot`), `module_path_map.json`, the anchor multiset (`--write --reason TEXT`), `tests/test_packaging.py`, the 800-line module cap, no emoji, no em dash.
6. New and rewritten modules document the contract only, with no plan history in docstrings. A `# DECISION` anchor is written only for a live "do not" rule.
7. A behaviour change needs a test that fails on the parent commit. Default tests make no network or model call.
8. Stop and ask the owner when: a phase exit cannot be met, something needs a fifth form or a handler, a security invariant needs a new rule, or an eval score drops beyond 6.2.

## 6. Safety net

### 6.1 Model-visible requests are the invariant

`tests/test_fsm_llm_agents/test_pattern_request_bytes.py`, `tests/pattern_runs.py` and `tests/fixtures/executables/pattern_request_bytes.json` hold the requests the model saw and the outcome for 25 scripted pattern runs. A port reproduces `requests` byte for byte and an equivalent outcome. A request that must change is reviewed and recorded as a decision. Before Phase 1 extend the corpus to the reasoning strategies and `reasoning.solve`, the two monitor workflow presets, one workflow per step type, a meta-builder build of each profile, a synthesis compile with one repair round, and (for Phase 6) every file of the kind corpus and the conversation examples. The role corpus (`tests/test_fsm_llm/role_overlay_corpus.py`) and the three role examples are part of the invariant: a definition with no role stays byte-identical in its requests, and a role moves only the bytes 0.15.0 says it moves.

### 6.2 Evaluation

Record `fsm-llm-eval examples` on the parent commit with the owner's model as the baseline. Rerun at the end of Phases 2, 3, 4, 6 and 7 with the same settings. A drop of more than 2 points in a category is a stop.

### 6.3 Size ledger

Record `wc -l` per package in `progress.md` at the end of each phase. Targets are estimates from reading, corrected after Phase 1. `Now` is the measurement this plan was written against; `Before` and `After` are the tracked Python files of `src/fsm_llm` at `36e07fd6` (release 0.16.0, the phases of Section 7 done) and at the end of plan d2ba974a (see the note below):

| Package | Now | Before | After | Target |
|---|---|---|---|---|
| `agents` (without meta) | 19,963 | 14,865 | 14,663 | 5,800 |
| `meta` | 16,638 | 14,689 | 14,745 | 8,500 |
| `workflows` | 6,599 | 706 | 703 | 500 |
| `reasoning` | 4,010 | 2,328 | 2,307 | 1,000 |
| `synthesis` | 6,808 | 4,944 | 4,937 | 4,000 |
| `engine` | 20,977 | 29,579 | 29,453 | 16,000 (12,000 if Phase 6 lands) |
| `core` | 18,381 | 22,189 | 22,081 | 15,500 |
| `monitor` | 10,425 | 9,511 | 9,489 | 9,000 |
| All other packages | 31,541 | 32,082 | 32,286 | 31,500 |
| Total | 135,342 | 130,893 | 130,664 | about 92,000 (88,000 with Phase 6) |

Tests are 348,466 lines today; no target is set for them, the ledger records them.

Built 2026-12-17 (plan d2ba974a): redundant and dead code only, at the owner's call. No feature, page or route was removed and the public API snapshot lost no name; the targets above are not met by it. Measured over the tracked files of `src/fsm_llm` against `36e07fd6`, the net is 229 fewer lines of Python, 36 fewer of JavaScript (7,406 to 7,370) and 8 fewer of CSS (3,354 to 3,346); it includes the bug fixes, the new kernel module and what the review fixes gave back.

- Merged, one definition of each rule: the Pass 1 and arrival body of `call`, `parallel` and `wait`; the error arms of the locked turn and the locked stream; small pairs in `core`, `runtime`, `agents`, `meta`, `synthesis` and the monitor (Python and JS); the atomic file saves (the event log keeps its own blob writer), the Windows replace retry and the bounded regular-file read in the new kernel module `fsm_llm.fileio` (it counts under "All other packages"; `frontmatter.read_bytes` stays as a wrapper over it, and the synthesis library reads a file of any size); what the OKF and Agent Skills file editors refuse alike; the mapping of a stopped run to its status and reason; the lists of constants the agents classes share with the tool and policy layers.
- Deleted: a helper module with one user (folded into it), an unread private constant and unused CSS rules. Public names that had been removed as dead or moved (`LlmCall.stream`, `runtime.scoped_iter`, two reasoning `ContextKeys`, `frontmatter.read_bytes`) were restored after review, and `apush_fsm` keeps its signature for a host that overrides it.
- Bugs that two copies of one rule had drifted into, each fixed with a test that failed before: `Workflow.run` outputs and the declared outputs of a graph executable returned secret-named entries (now left out, as is a value under a neutral `*_key` name that starts like a published vendor credential; other values under public names come back); `EventLogSessionStore.load` lost what a popped frame returned; a FIFO under a name a library, store or listing reads blocked forever; `SemanticMemoryStore` stopped persisting after a `datetime` in metadata; the solve of `reasoning_react` ignored the agent's `temperature` and `max_tokens`; a reserved OKF file that is not UTF-8 lost its reason; the Skills editor created a lookalike of an existing file; some atomic saves had no Windows retry. A closed `aconverse` coroutine now rolls its turn back, and its `turn/end` is queued behind the turn's log writes.
- Closed as not mergeable, on evidence: `reasoning.solve` as a plain `FsmInstance` run (it counts no child run against the run ledger and its result detail differs) and one class object for the agents and tool-layer constants (its `vars()` would change or depend on import order). Kept apart because the copies follow different rules or a recorded decision holds them: the turn and stream bodies themselves, the sync and async send paths, the redaction and filter walks, the four settle paths, G5 and V7, the two tool-description defaults. Attempted or planned and not taken: the tool-definition builder, the Pass 2 reply tail and the manager's two drop-records paths (no net reduction), the design kinds tuple (the imports replace the deleted lines), the pattern and strategy file loaders (a test pins the read inside `strategy_files.py`), and the three registry constructions of `fsm-llm`, `fsm-llm-run` and the monitor (their refusals differ).

---

## 7. Phases

### Phase 0: setup

- 0.1 Plan directory and the decisions of rule 2.
- 0.2 Extend the request corpus (6.1), record the eval baseline (6.2).
- 0.3 Inventory in `findings.md`: for every pattern id, preset, reasoning file, workflow preset, synthesis stage and meta-builder stage, list each handler, hook, callable, thread and Python-object argument, and its target: a form, `set`, a visit bound, a primitive, a template operator or a derived form. Add one row per public field of `AgentResult`, `AgentConfig` and `WorkflowInstance` and per option of every step class, checked against 3.1; a row is a target or a recorded drop. Add one row per role field per form (2.10) and one per site that reads `serves_roles` (five modules today). No row may read unknown.

Exit: corpus green on the parent commit, baseline recorded, inventory complete.

### Phase 1: the kernel, proven on `react` (go or no-go)

- 1.1 State shape (2.2): `set`, `clear`, `say`, the visit counter, terminal `result`, the uniform result record. The array operators of 2.1. Every new field is registered at definition version 5.0 in `FIELD_VERSIONS` and classified in the model-origin tests.
- 1.2 One namespace (2.4): primitives mounted from `ToolRegistry`; `tools=` reaches `API`, `FSMManager`, `MessagePipeline` and `RunContext` as part of the registry, and the tool registry of a `RoleCatalog` given as `roles=` is the same source.
- 1.3 `call` applies primitives in place: `inputs` as expressions, `choose` over names of both sorts, the grant check moved from `agents/handlers/executor.py` and `agents/handlers/approval.py` into the form and `policy`. The form re-reads the cancel token after the ask. Port the HITL and trust-boundary suites onto a bare `API`.
- 1.4 `completion` becomes `llm` with `extract` and `functions` (list or bounded expression) and takes the role fields of 2.10; the reader upgrades old files; `fsm-llm-validate --upgrade` rewrites plain FSM files on disk.
- 1.5 `react` (with its approval variant) and the pattern the inventory marks hardest run as plain graphs through `FsmBodyExecutable`, with no handler, at equal request bytes.

Exit: both patterns pass their corpus rows handler-free; HITL suites pass on the new path; the role suites of Tier A pass unchanged; the old path still passes. Record the measured cost and correct 6.3. If a pattern needs something Section 2 cannot express, stop and report.

### Phase 2: macros and the agents library

- 2.1 The expand stage (2.6): template operators `$` and `$each`, variants, `extends`, bounds, source maps, the pipeline read → expand → check → eval with both digests.
- 2.2 Envelope 2.0 with one body; `FsmBodyExecutable` becomes `GraphExecutable`; delete the `pattern` body model and verifier, `agents/executables.py`, `agents/pattern_agent.py`, `agents/pattern_files.py`, `agents/pattern_inputs.py`.
- 2.3 Port every remaining file pattern and preset as a template, and the code-backed patterns that need only `call`: `adapt` (a recursive call under the stack depth limit), `agent_graph` (a graph of calls with `on_failure` routing), `swarm` (the loop of 2.11; its two metadata keys go to `detail` until Phase 3B) and `orchestrator` (its workers already run one after another). Python-object arguments (`evaluation_fn`, `worker_factory`, `ChainStep.validation_fn`) become an executable name or an expression.
- 2.3a The frame input filter in the engine: the rule of `strip_caller_context` (internal prefixes, forbidden entries, the callee's declared outputs as its run keys) applied to every frame input. It must land before `BaseAgent._init_context`, its caller today, stops being the entry of an agent run.
- 2.3b Reasoning: strategy primitives replace `reasoning/handlers.py` and `engine_handlers.py`; `reasoning.solve`, today the whole `ReasoningEngine` as one code-backed executable, becomes the orchestrator document; `solve()` runs it; delete `ReasoningEngine` and `reasoning/executables.py`. `reasoning_react` becomes a pattern whose `reason` function is `reasoning.solve`; remove the `agents.reasoning_react -> reasoning` lines from `.importlinter`.
- 2.4 `Agent` and `create_agent`, with every row of 3.1: the result mapping, the settings, the structured output path, automatic registration of callables. Delete `agents/handlers/`, `agents/fsm_definitions/`, the modules of every ported pattern, `agents/builders.py` and `agents/composition.py`. Two patterns wait for `parallel`: `self_consistency` and `parallel_react`. They keep `agents/base/`, `AgentResult`, `AgentConfig`, the code-backed adapter and delegated mode alive until step 3.5, and `create_agent` returns the old class for those two ids until then.
- 2.5 Role frames (2.10): the ambient role, resolved from the parent's call state at every site; the Tier B suites and `examples/agents/research_write_send` ported from delegated runs to frames. A role on one of the two ids that are still code-backed keeps the delegated path until step 3.5. `docs/agents_in_fsm.md` rewritten so Tier B and Tier C are one built section.
- 2.6 The converter (2.9) for `fsm`, `strategy`, `procedure` envelopes, presets and 4.4 files with roles.
- 2.7 `examples/agents/`, the agents docs, the monitor agent launch.

Exit: no shipped document binds a handler; no module under `src` names `PatternAgent`, `HandlerContext`, `ReasoningEngine` or the `HANDLERS` namespace, and `BaseAgent` is imported only by `self_consistency.py` and `parallel_react.py`; a role phase on a graph target with an approved tool survives a restart and honours a cancel that lands during the ask; the swarm suite (`tests/test_fsm_llm_agents/test_swarm_graph.py`) and the reasoning rows pass on the new path; corpus and eval hold.

Built 2026-12-14 (plan 2a69a4ad): a shipped pattern is a `call` target through a configured `Agent` that host code registers (`Agent.as_executable`, `docs/agents_in_fsm.md`). A document cannot yet name a built-in id with its tools: that needs 2.5 role frames or a host binding.

Built 2026-12-15 (plan 156336e1, what Phase 2 left behind): `build_native_fc_fsm` is deleted (`Agent("native_fc")` builds from `patterns/native_fc.json` through `pattern_fsm`); the `pattern_agents` namespace (`PATTERN_AGENTS`) and `AgentExecutable` are gone, and one `PatternExecutable` is both a pattern file and a configured agent as a frame target (`Agent.as_executable(id)` unchanged), with `preset_executables` and the `agent_presets` source folded into the one source `agents`; `meta_builder` has its own small executable, `MetaBuilderExecutable` (`agents/meta_executable.py`); `agents/pattern_callables.py` is deleted, so `evaluation_fn=` and `ChainStep(validation_fn=)` are removed and the host's evaluator and gate are named tools of the registry given as `tools=` (`agents/host_tools.py`, options `evaluator` and `ChainStep.gate`); V7 and G5 share one set of model-origin predicates in `core/verify/executable_model.py`. Kept on purpose: `CodeBackedExecutable` (D-013 of the plan: after the fold it has three subclasses, `PatternExecutable`, `MetaBuilderExecutable` and `ToolExecutable`, and deleting it would copy its run checks into each); the Python derivation of the `prompt_chain` graph (D-015: the spike showed no integer successor id in the expander, the field text lives in core `typed_field_extraction` and the placeholder machinery keeps step text out of error messages); `worker_factory=` of `orchestrator` (D-016: a worker run through the registry swallows a run-ending stop into an error string, and that stop is a budget rule). The `evaluator_optimizer` and `prompt_chain` request bytes did not move.

### Phase 3: continuations, `wait`, `parallel`, workflows

- 3.1 Suspension alone (2.7): `AdvanceResult.suspended`, the three reasons, the run loop, `RunResult(status=running)`, `Executable.resume`, `API.notify` and the two notice events.
- 3.2 `wait` and `Runner`: targeted notices, `publish`, the inbox, the waiting index rebuilt from the log, the cap on live runs. Out-of-band approval suspends through the same path.
- 3.3 `spawn` and `inbox` on `call`; the `call_done` notice; cancel of spawned children with the parent.
- 3.4 `parallel`: child conversations, derived budgets, one merge in `settle`, inline `graph` branches, `choose` per item, `aggregate`, a role per branch, the private loop for sync callers; extend `test_fsm_lock_order.py` and `test_turn_gate.py` first.
- 3.5 Port `self_consistency` and `parallel_react`, and give `orchestrator` a `parallel` `map`. Then delete what they kept alive: their modules, `agents/base/`, `AgentResult`, `AgentConfig`, the code-backed adapter (`engine/executables/code_backed.py`), delegated mode (`engine/api/delegated.py`, `engine/executables/runs.py` and the delegated halves of `engine/kinds/call.py`, `engine/kinds/targets.py`, `engine/api/calls.py`) and the `serves_roles` marker with its five readers.
- 3.6 The `retry` derived form. `fsm_llm.workflows` becomes the builder, with `depends_on` waves and hoisted branches. The converter (2.9) for `workflow` envelopes. Port the monitor presets and `examples/workflows/`. Delete `workflows/engine/`, `workflows/steps/`, `models.py`, `definitions.py`, `loader.py`, `executable.py`, `dependency_resolver.py`, the `workflow` body model and verifier, `monitor/static/flows.json`.

Exit, each as a test:

- An agent calls a workflow that fans out to two agents, waits for a notice and returns, and survives a process restart at the wait.
- A parent conversation answers two user messages while a spawned agent runs, then joins it and reads its returns; the same after a restart in the middle.
- One published notice wakes two waiting runs; a notice sent before its `wait` is consumed on arrival.
- A sync caller of a two-branch `parallel` over slow test doubles finishes in about the time of one branch.
- A workflow declared with `depends_on` runs its independent steps in one wave.
- A panel of three branches, each wearing a role on its own scripted connection, records one request per connection and one usage bucket per role.
- No `ThreadPoolExecutor` in `agents`; no module under `src` names `BaseAgent`, `RunHost` or `serves_roles`; `workflows` holds only the builder.

Built 2026-12-15 (plan f5f132be, 3.6): `fsm_llm.workflows.Workflow` is the builder (steps, branch, switch, assign, parallel, retry, wait, call, hand-written states, dependency waves by `after=`); the engine, the `workflow` body kind with its verifier and adapter, the monitor's workflow routes, pages and presets and `SwarmAgent` are deleted, every `call` target has the output `answer`, and `fsm-llm-validate --upgrade` converts a saved workflow of executable steps to a graph of `call` states. `workflows` is 546 lines against the target of 500. Left out: timers, a timeout on a wait, `parallel` over frames, `spawn` and `inbox` (3.3), hoisted sub-flows, scripted conversation steps, and dependency waves that run together only plain function steps.

Built 2026-12-15 (plan 156336e1, what 3.5 left behind): `self_consistency`, `parallel_react`, `adapt` and `orchestrator` run as graph templates with private tools (plan e2f26d0e); the code-backed adapter stays for three users (D-013 above), and delegated mode is gone (plan 984b4c50). `spawn` and `inbox` (3.3) are not built.

Built 2026-12-16 (plan b437dce8), what 3.3, 3.4 and 3.5 still lacked. `call` takes `spawn`, `inbox`, `as` and `handle_key`: a spawned child is a root run of its own with its own event log, hosted by the `Runner` that started its parent, and its end is the notice `call_done` (`docs/fsm_design.md`, "Running a target in the background"). `parallel` takes `join`, `aggregate`, branches that are runs (a graph executable or an inline `graph`) and a role per run branch. A role on a `call` whose target is a frame is the ambient role of the frame. The exit list is pinned by `tests/test_fsm_llm/test_one_graph_phase3_exit.py` and the tests it names. Where the result differs from the text above: a compound branch of a `parallel` is a spawned run and not a child conversation of the parent's tree (the stack fold of the event log stays single-stack), so it needs a parent that a `Runner` holds; the `Runner` owns a task or a daemon thread per spawned child, which is the one exception to "no thread" (the engine still starts none); a pushed child frame stays non-resumable. Recorded no-go: the ports of `orchestrator`, `adapt`, `self_consistency` and `parallel_react` onto branches that are runs, because a run branch needs a `Runner` and a plain `Agent.run` has none; the four private tool modules stay (evidence: `tests/test_fsm_llm_agents/test_pattern_ports.py`, which turns red when that constraint goes away). Not taken: the replacement of the `vote` state of `self_consistency` by `aggregate` (more identity fixtures to re-record than lines saved).

### Phase 3B: coordination (2.11)

- 3B.1 The tree objects. A pure-move split of `memory.py` first. Then `WorkingMemory.set_if`; `RunBudget.max_runs` with the `runs` detail; `RunContext.depth` and `RunContext.memory`, both carried by `derive`; a `CancelToken` that names a parent. Each with tests that fail on the parent commit; the decision anchor D-004 of plan 7efd5cb4 on the ledger is kept (one ledger, one leaf lock, no lock held across a hook or a log write).
- 3B.2 The form extensions: `wait` with `notices` and `mode`; `parallel` cancelling its losers and recording every branch; `preserve_history` and `as` on `call`. Their `KindSpec` hooks, and their rows in the model-origin field tests.
- 3B.3 The roster and the primitives: `team.notify`, `team.publish`, the four memory tools under `team.`, `team.claim`, `team.update_if`, `team.status`, `team.cancel`, `agents.vote`, `agents.rank`. The run-untrusted label; the `open_world` annotations; the two kernel refusals of a `run` notice (approval, user message).
- 3B.4 The team memory in the session projection of the root conversation; restore and fork.
- 3B.5 Checks in `check_fsm` and `check_executable`: a `team.notify` to a name outside the declared members is an error; a `wait` for a notice that nothing in the document or its declared members can send is a warning; a `spawn` with no later join or cancel is a warning.
- 3B.6 Finish `swarm`: its two metadata keys move from `detail` to the `metadata` buffer of the team memory. Check `agent_graph`, `orchestrator`, `debate` and `self_consistency` against the acceptance of roadmap row 4.5. Add `agents.team`, and the blackboard and contract-net examples.

Exit, each as a test:

- A swarm of three members, each wearing a role on its own scripted connection, hands off twice and returns with one request per connection; a handoff past `max_handoffs` is a forced stop; an unknown member ends `failed/unknown_target`; `current_agent` and `handoff_count` are in the team memory and in no prompt.
- A `handoff_context` that names a run output or an internal key reaches the next member without it.
- `agents.team` spawns three members that claim five todo entries with no entry taken twice, joins them with one `wait`, and survives a restart while two members are still running.
- A `parallel` with `join: any` cancels its two losers, and both are recorded `aborted/cancelled`.
- A member's `team.notify` to a peer's approval `wait` is refused and logged; the same notice sent as a user message is refused.
- A `team.recall` of text another member wrote appears in the next request under the run-untrusted label, and `check_fsm` reports `role-taint` when that text flows to a role holding a side-effecting tool.
- A run that starts one child more than `max_runs`, or one level deeper than the depth cap, ends that state `failed` with `budget_spent` or `depth_refused` and takes `on_failure`.
- A model-written graph that calls `team.publish` without the allow-list entry is refused by the gate (run after Phase 4 lands; until then the test is marked as waiting on 4.1).

Built 2026-12-16 (plan b437dce8). 3B.1: `WorkingMemory.set_if`, `RunBudget.max_runs`, `RunContext.depth`, `memory` and `runner`, `CancelToken(parent=)`. 3B.2: `wait` with `notices` and `mode`, and with `timeout_seconds` and `on_timeout` (a wall-clock deadline read when the run is touched or when the host calls `Runner.expire()`; there is no timer); `call.preserve_history`. 3B.3 and 3B.4: `Runner(team=True)` with the team tools, the roster and the team memory, and `notify(source=)` with the run-untrusted label and the two refusals of a `run` notice. 3B.5: the three checks. 3B.6: the `swarm` pattern, `agents.team`, and the examples `examples/agents/team_blackboard` and `examples/agents/team_contract_net`. Where the result differs from the text above: the primitives are spelled with `_` (`team_notify`, `agents_vote`), because a tool name is a provider function name and allows no dot; the team memory is kept in a stream of its own in the event log (`team-<root handle>`) and not in the session projection of the root, because children of other roots write it, so a fork copies the current memory and not the memory at the fork turn; `swarm` emits one `call` state per member and not one `call` with `choose`, because a role sits on a state and each member may wear its own; `agents.team` joins with one `wait` state that is entered again once per member and not with one `wait` in mode `all`, because `mode` collects distinct notice names and every member ends with the same `call_done`.

### Phase 4: `eval` and synthesis as programs

- 4.1 The `eval` target and the policy gate (2.5): one check replacing V7 and G5, origin tracking, the digest cache, the depth bound, the ambient role as the outer limit of the allow-list (2.10).
- 4.2 The primitives `graph.check`, `graph.patch`, `graph.simulate`, `library.search`, `library.get`, `library.put` over the existing gate, patch, simulation and library code. The new forms fill their `KindSpec` hooks so G3, G4 and G6a cover them.
- 4.3 `synthesis.compile` and `synthesis.repair` as documents; the `synthesize` derived form; delete `synthesizer.py`, `executor.py`, `executor_trace.py`, `tools.py` as Python; keep the `synthesis_result` wire shape.
- 4.4 One library store and registry source (Section 3).

Exit: the synthesis suite and the 16 reference tasks (`tests/test_fsm_llm_synthesis/reference_tasks.py`) pass; a synthesized graph holding a `call` to a primitive and a `call` to a workflow passes its gates and runs; a graph naming anything off the allow-list is refused at every depth; an evaluated graph cannot reach an executable outside the role of the `call` that evaluated it.

Built 2026-12-15 (plan 156336e1, part of Phase 4 as deletions, not as documents): `synthesis/tools.py` (`create_procedure_tools`, `obtain_procedure`, `run_procedure`), the repair evidence stack (`repair_procedure`, `propose_patch`, `diagnose`, `RunTrace`, `TraceRecorder`, `apply_patch`, `executor_trace`, six `SynthesisPolicy` fields, `apply_json_patch(check_path=)`), `python -m fsm_llm.synthesis` and the event-log signals reader (`runtime.signals`, `watch_frame_signals`, `ChildView.signals`) are deleted at the owner's call: nothing in `src` called the tools and the repair stack waits for a document that replaces it. `synthesizer.py`, `executor.py`, the library and the gates stay Python: 4.1 to 4.4 are not built.

Built 2026-12-16 (plan b437dce8). 4.1: `call` with `eval` and one gate in core (`docs/fsm_design.md`, "A graph that is a value as the target"); G5 stays synthesis's own stricter compile gate and shares the model-origin predicates with V7, the two entry points are not merged. 4.2: `fsm_llm.synthesis.create_graph_tools` (`graph_check`, `graph_patch`, `graph_simulate`, `library_search`, `library_get`, `library_put`, spelled with `_`); a put is a `draft` unless the host says otherwise. 4.3: the compile is the document `fsm_llm/synthesis/documents/compile.json` (its repair rounds are a loop of that document, there is no separate `synthesis.repair`), a `synthesize` state is a derived form over `call` and `call` with `eval`, `synthesizer.py` and `executor.py` are deleted and the `synthesis_result` wire shape is kept; the `llm` form gained `plain`, `max_tokens` and `purpose` to make the compile request byte for byte. One behaviour differs: a provider outage of the compile raises to the host, as in any frame. 4.4: the three libraries share one store helper, stored procedures are served to a registry by `procedure_source`, and no on-disk layout changed. The inert `abort` path was removed first.

### Phase 5: the meta-builder as a program

- 5.1 Move to `fsm_llm.meta` (extra, `_EXPECTED_SUBPACKAGES`, a layer row above `agents | synthesis | workflows | reasoning` and below `monitor | eval`, console script `fsm-llm-meta = "fsm_llm.meta.cli:main_cli"`).
- 5.2 `meta.build` as a document using the Phase 4 primitives; profiles replace artifact types; the role gate and the four role operations carried over with their byte-identity tests (roles off means the old prompts and schemas, byte for byte); delete the three builders, the three schemas, `meta_builders/executables.py`.
- 5.3 The converter (2.9) for design session files.
- 5.4 The design session keeps what is session and interface (history, diff, store, chat, try, progress) and drops what the document now does (the `refine` lane, the second decompiler path).

Exit: the meta corpus rows pass; `--chat`, `--edit`, `--resume` and `--request` work for the three profiles; a parent graph calls `meta.build` and reads the artifact from `returns`.

Built 2026-12-15 (plan 156336e1, part of Phase 5 inside `agents`): the three artifact types are profiles of ONE builder path (`ArtifactType` is the caller's profile, default `fsm`; nothing classifies or switches it; `WorkflowArtifactBuilder`, `AgentArtifactBuilder` and `ArtifactBuilder` are deleted), the design chat has ONE edit lane for the three kinds (the op lane with the three field ops of `ops_documents.py`; `refine` and `adopt` are deleted), and `/suggest more`, `/apply N`, `/ask` and `/try auto` are deleted with their monitor routes. The move to `fsm_llm.meta`, `meta.build` as a document and the converter for design session files (5.1 to 5.3) are not built; the quality of a workflow or agent edit through the new ops on a small model is not measured (D-019).

Built 2026-12-16 (plan b437dce8). 5.1: the meta-builder is the subpackage `fsm_llm.meta`, above `agents`, with no shim at the old paths. The exit's parent graph calls the primitive `meta_build`; there is no `meta.build` id (a tool name allows no dot, and a second executable id would serve no caller that `meta_builder` does not). 5.2 as a document is not taken: the compact-spec builder is a measured design and a port would save nothing. 5.3 is moot: the format of a design session file does not change.

### Phase 6: `conversation` as a derived form (go or no-go)

- 6.1 Spike: expand one conversation state to `llm` with `say`, `wait` for a message, `llm` with `extract`, and run the kind corpus and the conversation examples at equal request bytes. `converse(message)` is `notify` plus a run to the next suspension. The eight host handler timings must fire at the same moments, with the same context, as on the native path; add corpus rows that record them. The Tier A behaviour is part of the spike: the role section after the final state context, the per-state interface for extraction, reply, stream and greeting, the intersected read scope.
- 6.2 If the spike holds for the whole corpus (extraction retries, classification, confidence thresholds, hollow states, streaming and its rollback, the cache prefix, handler timings), make it the only path and delete what `engine/turn/` no longer needs.
- 6.3 If it does not hold, keep `conversation` as a native form, record why in `decisions.md`, and close the phase. Nothing else in the plan depends on it.

Exit: either one path with equal bytes, or a recorded no-go.

Built 2026-12-16 (plan b437dce8): recorded no-go per 6.3. `conversation` stays a native form. The spike expands states of the kind corpus into `llm`, `wait` and `llm` on the real code and asserts each difference: most corpus rows call an interface method an `llm` state never calls, and history, typed extraction, the handler moments, streaming and the Tier A role overlay are features the `llm` form does not have, so closing the gap would move the native code under another name (evidence: `tests/test_fsm_llm/test_conversation_derived_spike.py`; a row that turns red reopens the question).

### Phase 7: consumers and release

- 7.1 Monitor: one launch path and one drawing path by executable name; suspended runs, notices, the roster and the team memory (without its `metadata` buffer) shown; `--roles` unchanged; a `call` state runs in the chat entry points, because a frame now suspends for the user instead of taking the chat over.
- 7.2 `fsm-llm-run` runs, suspends, notifies and resumes any name. Eval and simulation drive executables through the protocol.
- 7.3 Examples, `README.md`, `docs/` (rewrite `executables.md`, `architecture.md`, `concepts.md`; `agents_in_fsm.md`; the roadmap edits of 11.4), every `AGENTS.md`, `CHANGELOG.md`.
- 7.4 Final eval, size ledger, API snapshot review, version bump.

Exit: all gates green on the CI matrix; no inventory row left unported; the ledger filled in.

Built 2026-12-16 (plan b437dce8). 7.1: with `--event-log DIR` the monitor shows the runs of the log read-only (what each waits for, spawned runs, notices, roster names and team memory key names, never a value; there is no notify or resume button), and a `call` state runs in the chat of `fsm-llm` and of the monitor when a registry is given (`--executables` or `--library`). 7.2: `fsm-llm-run --event-log DIR` runs, suspends, notifies, resumes and sweeps deadlines, and a dataset case of `fsm-llm-eval run` may run an executable through the protocol; `fsm_llm.simulation` stays driven by an `API`. 7.3: the pages, the READMEs and the `AGENTS.md` files describe this state. 7.4 is the release work and is recorded in `CHANGELOG.md` and `EVALUATE.md` when it is done. The size targets of 6.3 are not met by these phases: they add code.

---

## 8. Risks

| Risk | Handling |
|---|---|
| The language grows into an inner platform: more operators, more forms, more macro features | Law 9, D-009, and the stop rule. Templates get two operators, derived forms are a closed set of three |
| Logic that does not reduce to `set`, visits and primitives returns as handlers under another name | Phase 0.3 inventory and Phase 1.5. Primitives are the allowed escape, hooks are not |
| `eval` widens the attack surface | One gate, checked at every depth, allow-lists by name, origin tracked, digest re-read on resume, security suites ported first |
| `spawn` brings back the complexity of delegated mode | The child is an ordinary logged conversation run by the `Runner`; the parent holds a handle and joins by `wait`; there is no poll, no thread host and no second record format |
| A saved document converts to something that behaves differently | The converter output must pass the checker; fixtures of real meta-builder builds and design sessions; anything it cannot map is refused, not guessed |
| Main keeps moving under the plan, as 0.15.0 did | The freeze of rule 3; each phase starts by re-reading the changelog since the last one |
| The role approval path moves from the worker's agent gate into the `call` form and loses a guarantee on the way | Phase 1.3 ports the HITL suites before any pattern moves; Phase 2.6 ports the role HITL rows; the model-origin field tests stay closed |
| Coordination grows into a second runtime: mailboxes, schedulers, a store | D-015 and D-016: no form, no store, no pool; every addition of 2.11 is a field or a method on an object that exists |
| A team loops or forks without bound | `max_runs`, the depth cap, the `Runner` cap on live runs, visit bounds on every loop; all four are checked in the Phase 3B exit |
| Peer text steers an agent (injection between members) | The run-untrusted label, `open_world` on `team.recall` and on notices, and the existing `role-taint` rule |
| Expanded graphs are hard to debug | Source maps on every emitted state; public state ids are source ids |
| `parallel` and suspension break assumptions of `settle`, the turn gate and the lock order | Suspension lands alone first; the lock and gate tests are extended before `parallel` |
| Synthesis and meta-builder quality depends on prompts that move from Python into documents | Their corpus rows at equal request bytes, and the eval per phase |
| Phase 6 touches the oldest and most tested code | It is last, optional and decided by a byte-equality spike |
| Size targets are estimates | Corrected after Phase 1 from measured numbers |

## 9. Out of scope

The LLM layer, the event log format (apart from the two notice events and child-run records), context and prompt layout, OKF, Agent Skills, security, eval scoring, and the open roadmap work this plan does not close: retrieval (Phase 3), the context phase (Phase 2), Workstream O, the policy object, the sandbox and code as action (4.1, 4.2, 4.4), serving (Phase 5) and the benchmark phase. Section 11.3 says how each of them lands on the kernel so that none is built on something this plan deletes.

## 10. Owner inputs before Phase 1

1. The model and settings for the eval baseline.
2. Whether rule 6 may also be applied to modules this plan does not otherwise touch.
3. The release version. The roadmap maps 1.0 to serving plus a registered benchmark, so this is 0.16 or 0.17 unless you decide otherwise.
4. Whether Phase 6 is wanted at all, or `conversation` stays a native form.
5. Whether user-written 1.x documents exist outside this repository; if none, 2.9 may shrink to the fixtures and the meta-builder shapes.
6. Acceptance of the freeze of rule 3, or the branch alternative instead of D-014.
7. Acceptance of the roadmap edits of 11.4, including the two proposed rows E4.8 and E4.9.

---

## 11. Roadmap alignment

`docs/2026_roadmap.md` is unchanged between `ba47de25` and v0.15.0, so it does not know about roles or about this plan. This section is the bridge.

### 11.1 Principles and contracts

| Roadmap | Effect of this plan |
|---|---|
| Principle 8: one IR, one file format | Kept and made literal: one body behind the envelope |
| Principle 9: JSON names, Python implements | Kept. The names a document may hold shrink to executables and state forms; handlers and callables leave the list |
| Principle 11 and contract rules 7 and 8: one contract per concept, no parallel runner | This plan is how rule 8 becomes true |
| C1 Definition IR | Schema 5.0; the reader upgrades 4.x |
| C2 State kinds | Four forms and three derived forms. The planned kinds are mapped in 11.3 |
| C3 Context namespaces | Unchanged; every form writes one handler-only record |
| C4 Event log | Two new event types, `notice/send` and `notice/deliver`; the source of a notice is one of the existing `MessageSource` values |
| C8 Codes | Two new `Reason` members, `awaiting_notice` and `awaiting_approval`. Everything else reuses a member: `needs_user_input`, `depth_refused`, `budget_spent`, `cancelled`, `unknown_target`, `push_failed`, `run_lost` |
| C6 Verifier | One path: V1 to V7 with the body-specific checks gone, G5 and V7 one check, G3, G4 and G6a over the four forms |
| C7 Simulator | One adapter, so one driver: row 6.6 loses its hardest part |
| C9 Policy | The policy gate of `eval`, the approval in `call` and the role approvals are the consumers the one policy object (row 4.1) must serve. Build them on today's `policy` package and leave the object to 4.1 |
| C10 Names | `handlers`, `callables`, `executable_kinds` and `pattern_agents` are removed; `generators` if no pattern needs it |
| C11 Executable | Envelope 2.0, one adapter, and `resume` on the protocol |
| C12 Run context | Every run takes one because there is one runner. It gains `depth` and `memory`; `RunBudget` gains `max_runs`; `CancelToken` gains a parent |
| C13 Result envelope | `AgentResult` and the workflow outcome stop projecting onto `RunResult` and are replaced by it |

### 11.2 Rows

| Row | Effect | Phase here |
|---|---|---|
| 0.16 one result envelope | Closes | 2 to 4 |
| 0.17 handler library and callables on the name registry | Superseded: both namespaces go | 2, 3 |
| 1.8 workflow instances on the log | Closes | 3 |
| 1.14 a run context in every runner | Closes | 2 to 4 |
| E1.1 discriminated union on `kind` | Superseded: one body | 2 |
| E2.4 built-ins on today's runners | Superseded | 2, 3 |
| E3.2 delegated executor | Superseded: removed with its last users | 3 |
| E4.1 handler library, E4.4 composition hooks | Superseded: removed | 2 |
| E4.2 every pattern a file | Closes: the remaining code-backed ids become templates | 2, 3 |
| E4.6 the meta-builder emits envelopes | Closes | 5 |
| E4.7 frame-scoped handler bindings | Moot | 2 |
| E4.8 roles per phase (proposed in `agents_in_fsm.md`) | Built in 0.15.0; its Tier B is re-based on frames | 2 |
| E4.9 frame-bound role agents (proposed) | Closes | 2, 3 |
| E5.1 `callables`, E5.2 `ExecutableStep` | Superseded | 3 |
| E5.3 resume and persisted instances | Closes | 3 |
| E6.2 library as a registry source | Closes | 4 |
| E6.3, E6.4 compile targets | Close: there is one target | 4 |
| E7.1, E7.2 `arun` everywhere, parallel agents and the swarm on asyncio | Close; cancellation reaches every branch through linked tokens | 3, 3B |
| E7.3 concurrent G6b trials | Unblocked by `parallel` | later |
| P7.5 tool-using procedures | Closes except the sandbox of 4.2 | 4 |
| 4.5 subagent tree: identity, depth limit, cancellation, delivery to caller or parent, `AgentGraph` failure routing, dropped subtasks | Closes: roster name, handle and depth; the depth cap; linked tokens; `returns` and `team.notify` to `parent`; `on_failure`; one record per branch | 3, 3B |
| 1.17 message provenance | The `run` half closes: a `run` notice answers no approval and carries the untrusted label. The `remote_client` half still waits for serving | 3B |
| 4.6 durable goal, todo tool, plan mode | Unblocked: goal and todo are keys of the team memory under `team.update_if` and `team.claim`; plan mode is a `wait` for approval | later |
| 4.8 cancellation | One token path for every run | 2, 3 |
| Open decision 7: meta-builder as a file or a class | A file | 5 |

Untouched: 1.1, 1.2, 1.6, 1.9 to 1.12, 1.18, Phase 2, Phase 3, O1 to O5, 4.1 to 4.4, 4.7, Phase 5, Phase 6, E2.2, E6.1, P7.2, P7.3, P7.6 to P7.9. Two of them bound what 2.11 can do: 1.6 (provider pacing for a large team) and 1.2 with P7.2 (a shared store, for a team across processes).

### 11.3 How planned roadmap work lands on the kernel

| Planned | On the kernel |
|---|---|
| `reply` kind (O2) | A pure state with `say` |
| `codeact` kind (4.4) | A `call` to a sandboxed primitive; no new form, and model-written code still runs only in the sandbox |
| Retrieval as a state attribute, `retrieval_result` (3.4, 3.5) | A `call` to a retrieval primitive that the `conversation` derived form places before the reply; routing reads its record |
| `decision_result`, `on_low_confidence` (3.9) | Fields of the `llm` extract record and a transition |
| Workstream O, `fsm_llm.oo` | One more reader: a class compiles to a graph; `@state(call=...)` and `@tool` map to `call` and a primitive |
| Serve jobs (5.1 to 5.3): `start_run`, `send_message`, `get_job`, `cancel_job` | `Runner` start, notify, handle and cancel token; job state is a projection of run events; the worker pool of slice A is not needed |
| 5.7 cron for persisted workflows | A timer source of the `Runner` |
| 5.6 A2A | A remote agent is an executable from a source, so it can be a swarm member or a branch. Notices and the team memory do not cross the wire |
| 4.6 plan mode with a human review gate | A `wait` for approval |
| 2.3 prompt layout registry, 2.4 cache-valid transcripts | The `llm` form is their one consumer. Whichever of 2.3 and Phase 6 here runs second inherits the other's corpus |
| P7.2 library on the runtime store | It moves the one library store that Phase 4 leaves |
| E6.1 policy and gate pipeline as data | The policy gate of 2.5 reads it |

### 11.4 Roadmap text to change

The roadmap is the owner's file. Each edit is made in the last step of the phase that makes it true, never earlier.

- Section 2, Principle 9: the list of things a definition names.
- Section 3: C2 (forms and derived forms), C4 (the notice events), C8 (the two reasons), C10 (namespaces), C11 (one body, schema 2.0), C12 (depth, memory, runs, linked tokens).
- Sections 4.3 and 4.5: how the packages run, and the gaps this plan closes.
- Section 6.1 (add `meta`; the `agents`, `workflows`, `reasoning` and `synthesis` lines) and Section 6.5 in full.
- Section 7, Workstream E: every row of 11.2; add E4.8 as done with the frame re-base and fold E4.9 into it. Rows 1.17, 4.5 and E7.2 as 11.2 states them.
- Section 13: definition schema 5.0, envelope 2.0, the list of packages that keep re-exporting names, the deprecation line, and the version map (0.15 was used by roles).
- Section 14: remove "One graph mixing FSM states and workflow steps"; replace "A delegated child that talks to the user", since no delegated mode remains.
- Section 15: close decision 7.

### 11.5 Roadmap rules this plan keeps

- Principles 1, 2, 6, 10, 13, 14 and 15, unchanged.
- Section 14: no Python inside JSON beyond JsonLogic (the template operators are JsonLogic over options, evaluated at load), routing stays JsonLogic, gates stay code, no in-process execution of model-written code, no definition files inside the installed package, no model choosing bindings.
- Section 13: event and session formats keep loading; wire strings (`call_result`, `synthesis_result`, status and reason codes, the role label) change only as a recorded breaking change, and this plan plans none.