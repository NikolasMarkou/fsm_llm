# fsm_llm Roadmap 2026, version 2: one kernel, state in the runtime

| | |
|---|---|
| Document version | 2.0 |
| Date | 2026-12-07 |
| Measured against | fsm_llm `4fdb3bb` (release v0.15.0) |
| Planning basis | Dependency order only. No effort or calendar estimates |
| Row identifiers | Stable: code and import contracts cite them. A row is done, open or retired into another row, never renumbered. Appendix A resolves every identifier ever used |
| Status cells | `Done`, `Partial` (what remains is stated) or `Open`, as last measured. The plan that closes a row keeps its cell true |

## Contents

1. Summary
2. Principles
3. Contracts
4. Baseline
5. Target architecture
6. Work plan
7. Runtime synthesis
8. Sequencing
9. Success metrics
10. Risks
11. Compatibility and release policy
12. Out of scope
13. Open decisions

Appendix A: row index. Appendix B: migration tables. Appendix C: references.

---

## 1. Summary

**Positioning.** fsm_llm is the framework for deterministic, durable, auditable agents and conversations: rules decide control flow, the model extracts, decides within closed choices and talks, and every definition is checked before it runs. Other harnesses run an open model loop or a model-written program; none offers rule-based, statically checkable, replayable control. That is the moat. Every row below widens it or removes a reason not to adopt the library.

**The problem.** Capability is not the gap; consistency is. Conversations, agents, reasoning, workflows and synthesized procedures each grew a runner, a definition format and a result shape. Budgets, approval, resume, logging, verification and serving are therefore wired once per runner or not at all, and every new feature adds code in several places.

**The answer.** One kernel. Every runnable thing is a graph whose states each use one of four forms, run by one evaluator on one stack, named in one registry, logged in one event log, returning one result. Agents, workflows, reasoning strategies, synthesis and the meta-builder become documents and primitives written in that language. The model decides; the runtime keeps the state.

### 1.1 Six rules that order the work

| # | Rule | What it means here | Where |
|---|---|---|---|
| 1 | Get the loop right first | Model call, call, observation, repeat, as three states of a graph on one evaluator. If a feature cannot be placed on the drawing of 1.2, it is too clever | Track K, Section 5.1 to 5.6 |
| 2 | Move state out of the transcript | Task state is the context, the stack and the event log. The prompt is a projection of that state, not a growing transcript. A killed process resumes from stored state. Code as action keeps its namespace as runtime state | Phase 1, K3, Phase 2, row 4.4 |
| 3 | Memory starts dumb | The append-only event log, full-text search over it and read-only SQL come first. Summaries, consolidation and vectors are added only with a measured latency or cost reason | Rows 3.10 to 3.12 |
| 4 | Containment before autonomy | One policy, a real sandbox, tripwires that end a run on read, least-privilege credentials and egress rules land before any row that gives a model more freedom | Rows 4.1, 4.2, 4.9 to 4.11; the gate of Section 8.2 |
| 5 | Evals that look like the job | Replay real traces, score end state, and report cost per solved task, not cost per token or a leaderboard position | Phase 6 |
| 6 | Serving awareness | Agents are bursty and reuse long prefixes. Prompts keep a stable prefix, a conversation tree carries a routing key, fan-out is admitted, and time to first token and cached share are measured | Rows 2.3, 2.4, 2.8, 1.6, Phase 5 |

### 1.2 The one drawing

```text
          function + inputs
 ┌───────────────┐ ────────► ┌───────────────┐
 │ think  (llm)  │           │ act   (call)  │        other forms: parallel (many calls, one join)
 └───────┬───────┘ ◄──────── └───────────────┘                     wait     (suspend until a notice)
         │ done     observation = one result record
         ▼
 ┌───────────────┐
 │ conclude (llm)│ ───► RunResult
 └───────────────┘

 The evaluator: enter state → bind `set` → run the form → write one record → evaluate transitions → next state.
 The runtime keeps: context, stack, budgets, roles, the event log. The model sees: a projection of that state.
```

A conversation, a workflow and a team of agents are the same loop with different states.

### 1.3 Moves, in order

| # | Move | Rows |
|---|---|---|
| 1 | Build the kernel and prove it on `react`; port agents and reasoning onto it | K0 to K2 |
| 2 | Make state durable: suspension, `wait`, `parallel`, workflows as graphs; the event log as the default | K3, Phase 1 |
| 3 | Make the prompt a projection: value references, stable prefix, epochs, serving-aware requests | Phase 2 |
| 4 | Memory from the log: full-text search and read-only SQL | 3.10 to 3.12 |
| 5 | Containment: policy, sandbox, tripwires, credentials, egress | 4.1, 4.2, 4.9 to 4.11 |
| 6 | Autonomy, behind the containment gate: teams, model-written graphs with tools, code as action | K4, K5, 4.4, P7.5 |
| 7 | Evaluation that gates everything else: trace replay, end-state scoring, cost per solved task | Phase 6, from K0 on |
| 8 | Serve the registry: MCP first, then Open Responses, A2A, AG-UI | Phase 5 |
| 9 | Author graphs as typed Python classes | Workstream O |
| 10 | Harden runtime synthesis and run the experiment that can falsify it | Phase 7 |

---

## 2. Principles

1. **Model-visible means logged.** Every input a model sees is an event; every prompt can be rebuilt from the log.
2. **The runtime keeps the state.** Context, stack, budgets and open work live in the runtime and the log. The model sees a projection and never has to reread a transcript to learn what holds now.
3. **Fail closed.** A missing approver, an unknown outcome, an unresolved name, an unverified generated graph: stop and report a code.
4. **Verify the world, not the self-report.** Tests and evals check end state: the state reached, the context, side effects and result codes.
5. **Model proposes, Python disposes.** Every model-produced value (an extraction, a choice, a generated graph, a code result) is typed and checked by deterministic code before it takes effect.
6. **One loop, four forms.** One evaluator, one stack, one registry, one log, one result. A new behaviour is a document or a primitive, not a new form and not a new runner.
7. **Code is data, behind a gate.** A graph is a value. It becomes a running program only through the checker, under a policy.
8. **JSON names, Python implements.** A document names executables, roles and forms; each name resolves to something Python registered. A new combination needs no code; a new primitive does.
9. **Containment before autonomy.** No row that widens what a model may do ships before the containment rows it depends on.
10. **Security boundaries stay in code.** The approval grant, the mandatory gates, tripwires and untrusted labels hold whatever a document, a policy file or a caller says. A role is a claim, never authority.
11. **Caller input is data.** What a caller, a user, a parent run or a peer supplies enters as a declared input. It never becomes instruction text and never changes the identity of what runs.
12. **Provenance travels with every message.** Each message records whether a human, a run, a remote client or the simulator sent it. Only a policy approver answers an approval.
13. **Pass by reference, keep prefixes stable.** Large values stay out of prompts behind bounded previews; prompts grow only at the end.
14. **Start dumb, add machinery on evidence.** The log and a query over it come before any derived store. A summary, an index or a vector store needs a recorded measurement that justifies it.
15. **Shape by default, values by opt-in.** Shared stores keep names, types, codes and counts; values need an explicit setting.
16. **Integrate, do not reimplement.** Protocols come from their official SDKs; heavy retrieval comes from an optional backend; fsm_llm owns control flow.
17. **Optional heavy dependencies.** Core installs with a few small packages; providers, retrieval, serving and telemetry are extras.
18. **Registries are values.** Every API, runner and server takes the registry it uses; the module default is built once and can be frozen.

---

## 3. Contracts

Every row builds on these. A feature that needs something outside them extends a contract with a recorded schema or format version, or it is out of scope.

| ID | Contract | Definition | Status |
|---|---|---|---|
| C1 | Definition | `FSMDefinition` is the one program. JSON files, templates, Python classes, the meta-builder and the synthesizer are front ends. Every field is registered with the schema version that introduced it. Identity is `definition_digest` of the expanded graph; `fsm_id` is a display name | Partial: fields versioned to 5.0; the front ends of Workstream O are open |
| C2 | Forms | A state has at most one form: `llm`, `call`, `parallel`, `wait`. Each form declares its config, its handler-only result key, its read and write sets, its liveness rule, sample values and an executor. Derived forms (`conversation`, `synthesize`, `retry`) expand to these before checking | Done: the four forms exist, `synthesize` is a derived form over `call`, `retry` is written by the workflow builder; `conversation` stays a native form (recorded no-go, K7.1) |
| C3 | Context namespaces | Public keys are extractable and typed. Handler-only keys are written only by forms and host handlers. Internal keys are never shown to a model. Every fact routing reads is a public key or a handler-only result record | Partial: enforced for today's kinds |
| C4 | Event log | Append-only, versioned, one log per conversation tree. Every model-visible input is an event; large payloads are content-addressed blobs. Every message records its source. Two privacy levels, `shape` and `values`. Sessions, monitor, usage, telemetry, traces, jobs and memory search are projections | Partial: opt-in; the default flip is row 1.1 |
| C5 | LLM interface | One `LLMInterface` with sync methods and async twins. Every request declares a purpose; every failure carries a closed code. Retry and admission wrap the interface. Usage is a projection of events | Partial: retry and admission (1.6) and native providers (5.4) open |
| C6 | Checker | One module runs the gates of Section 5.10 over the expanded graph and returns one report type | Partial: G1 to G6a in core; one path arrives with K2 and K5 |
| C7 | Simulator | One goal- and persona-driven user simulator with a judge distinct from executor and compiler, driving any executable through the protocol | Partial: row 6.6 |
| C8 | Codes | Closed `str` enums for status, reason, LLM failure, tool error and completion kind. Wire values change only as a recorded breaking change. Callers branch on codes, never on text | Partial: the suspension reasons exist; 4.9 adds reasons |
| C9 | Policy | One policy object: approval mode, allow-list of executables, sandbox profile, budgets, egress and tripwires. Approvers return a coded outcome; a missing approver fails closed. The grant check lives in the `call` form | Partial: approval and HITL exist; the object is row 4.1 |
| C10 | Names | One `NameRegistry` primitive with namespaces, freezing and lazy entry points. Namespaces: `executable_sources`, `tools`, `generators`, `gates`, `providers`, `stores`, `approvers` | Partial: K2 removes the namespaces the kernel no longer needs |
| C11 | Executable | One envelope with one body; one protocol (`instantiate`, `run`, `arun`, `resume`); one registry with sources, atomic reload, template retention and weighted aliases. Primitives and graphs share the namespace | Done: envelope 2.0, `resume`, one namespace for primitives and graphs |
| C12 | Run context | One frozen value for every run: interface or factory, event log, policy, budget ledger, registry, cancel token, parent, depth, team memory, privacy level. A child derives its context from its parent | Partial: depth, memory, the run count and linked tokens exist; the policy object is row 4.1 |
| C13 | Result | `RunResult`: `status`, `reason`, `outputs` (declared keys only), `answer`, `detail`, `identity`, `handle`. Every form record is a projection of it | Partial: the one result type arrives with K2 and K3 |
| C14 | Roles | A role names who speaks: persona, instructions, connection, visible executables, approval, read scope, time budget. The host catalog holds the real connections, tools and approvals | Done for conversation states, frames and spawned runs; delegated calls are gone |

**Rules that follow.**

1. Routing reads only public keys and handler-only result records.
2. A new behaviour is a document, a primitive or a derived form. A fifth form needs an owner decision and a written argument that the four cannot do it.
3. A new runtime fact is an event first and a projection second. No subsystem keeps a private counter or a private store.
4. A new result is a `RunResult` with closed codes.
5. A new field is registered with its schema version before it can load, and classified as allowed or refused for model-written graphs.
6. A new name is registered in a namespace. No package keeps a private name table.
7. No package outside `engine` loops over states, holds a stack or starts a thread for a run.
8. Nothing is added to the language without deleting what it replaces in the same phase.
9. A row that would push a module over 800 lines splits it first in a pure-move commit.

---

## 4. Baseline

**What exists at v0.15.0.**

| Area | State |
|---|---|
| Distribution | PyPI `llm-fsm`, import `fsm_llm`, CI on Linux and Windows, trusted publishing with attestations and an SBOM |
| Engineering gates | Import contracts, the 800-line module cap, decision anchors, changelog check, public API snapshot, coverage ratchet, supply-chain audits |
| Core | Definitions with a schema registry, JsonLogic transitions, the two-pass conversation turn, state kinds `conversation`, `completion`, `call`, `synthesize`, the checker gates G1 to G6a |
| Runtime | Opt-in event log with blobs, privacy levels and retention; fork and resume; turn and frame budgets; usage from events; async twins of the LLM layer and the core turn; a shared budget ledger and cancel token in `RunContext` |
| Executables | One envelope with five kinds, a registry with reload and weighted aliases, a `call` state in frame mode (FSM bodies) and delegated mode (a thread polled across turns) |
| Agents | Patterns partly as files and partly as classes, a handler library, HITL approval, MCP and A2A clients, Agent Skills, OKF, working memory and semantic memory |
| Roles | A role per state: persona, instructions, connection, tools, approval, scope, time budget; a host `RoleCatalog`; role checks in `check_fsm` |
| Workflows | An async engine of its own with typed steps, events, timers and a loader |
| Reasoning | The strategies, a classifier and an orchestrator as files; an engine class around them |
| Synthesis | A compiler with gates, a content-addressed library with a lifecycle, simulation and trace-driven repair |
| Meta-builder | Three builders and a design session with versioned history |
| Monitor, eval | A dashboard that browses the log and launches by id; live runs, cases and statistics |

**Strengths to preserve.** Deterministic control. Verification in core. One LLM layer. The security posture (internal prefixes and secret-looking values stay out of prompts, the approval grant cannot be forged, handler-only keys cannot be extracted, untrusted labels on generated and retrieved text). Evaluation honesty (pre-registered blocks, intervals, inconclusive verdicts reported as such). The engineering gates. A test suite that runs without a model.

**Gaps.**

| Gap | Closed by |
|---|---|
| Several run loops, body formats and result types; two call modes; a thread host for delegated runs | K1 to K3 |
| No resume for agents and workflows; workflow instances live in memory | K3 |
| Parallel agents run on threads; no cancel of a single branch; no depth limit for a tree of runs | K3, K4 |
| The meta-builder's workflow and agent artifacts have their own schemas and no shared loader | K6 |
| The event log is opt-in; fork and resume need it | 1.1 |
| A redacted value restores as a placeholder | 1.11 |
| No retry policy or admission control beyond the provider SDK | 1.6 |
| The history window slides, so the prompt prefix changes every turn once it is full; observations are cut at a fixed length | 2.2 to 2.4 |
| Memory is a JSON file searched by linear scan; the log cannot be searched by an agent | 3.10, 3.11 |
| No single policy object; no sandbox; no tripwires; credentials and egress are the host's problem | 4.1, 4.2, 4.9 to 4.11 |
| Message provenance is recorded and read by nothing | K4, 5.3 |
| No server; the MCP client speaks stdio and legacy SSE; A2A is a custom client | Phase 5 |
| Evaluation runs on one local model; scoring reads text; no cost per solved task | Phase 6 |
| The synthesis benchmark has not separated a synthesized graph from ReAct | P7.9 |
| No macOS CI leg; breaking entries link no upgrade guide | 0.2, 0.5 |

---

## 5. Target architecture

### 5.1 The language

| Concept | Here |
|---|---|
| Value | JSON. A graph is JSON, so a graph is a value: it can sit in a context key, be passed, returned, patched and run |
| Expression | JsonLogic: pure, bounded, evaluated by the one evaluator. The array operators `map`, `filter`, `reduce`, `merge`, `all`, `some`, `none` are allowed with size bounds |
| Graph | An `FSMDefinition`: states and transitions |
| Form | What a state does: `llm`, `call`, `parallel`, `wait`, or nothing |
| Executable | A named function with a contract. Primitive (Python) or compound (a graph) |
| Macro | A template or a derived form, expanded before the checker runs |
| Environment | The context of a frame: declared inputs in, declared returns out |
| Capability scope | A role |
| Continuation | A handle: the stack and its contexts, held by the event log |
| Message | A notice: sent with `notify` or `publish`, received by `wait` |

### 5.2 The state

| Field | Meaning |
|---|---|
| `id` | Name |
| `set` | `{key: expression}`, bound on entry, in order |
| `clear` | Keys dropped on entry |
| `say` | An expression or template rendered to the user with no model call |
| `role` | Name of an entry of the definition's `roles` table |
| one form, or none | A state with no form is pure: it binds and routes |
| `transitions` | Ordered; conditions are expressions |
| `result` | Terminal states only: `{status, reason}`, default `ok` |
| `origin` | Written by the expander: the source state and macro |

The evaluator keeps a visit count per state, readable as `visits.<state_id>`, never extractable, never in a prompt. Every form writes one handler-only record `{status, reason, value, state}` under its `result_key`, declares `on_failure`, and may map fields of `value` to keys with `returns`. Failure is a value a transition routes.

### 5.3 The four forms

**`llm`**: one model call. Instructions and messages, optional tools, a response format; `extract` (declared fields the reply fills); `say` (the text is the reply to the user: history and stream); `functions` (executables offered to the model, schemas from their contracts; a closed list or an expression that selects from one at run time).

**`call`**: apply an executable.

```json
"call": {
  "target": "search",
  "inputs": {"query": {"var": "topic"}},
  "returns": {"answer": "final_answer"},
  "result_key": "call_result",
  "on_failure": "recover",
  "max_steps": 50, "max_seconds": 60
}
```

- Exactly one of `target` (a name), `choose` (a name read from a key, from a closed list, with an optional fallback) and `eval` (a graph value, Section 5.5).
- A primitive runs in place. A graph is pushed as a frame with only the declared inputs, filtered (internal prefixes, forbidden entries, the callee's own outputs), and popped with one merge of the declared returns.
- Approval is enforced here and nowhere else: an executable flagged `requires_approval` runs only after the policy approver grants that exact call, and the cancel token is read again after the ask.
- `spawn: true` starts the graph as a child conversation run by the `Runner`, records its handle and moves on; completion arrives as the notice `call_done`, which a later `wait` joins. `as` gives the child a roster name.
- `inbox` pre-loads notices for the child. `preserve_history` starts the callee with the caller's conversation history.

**`parallel`**: apply many, join once. `branches` (a fixed list; each names a target or holds an inline graph) or `map` (`over` a list, one target or a `choose` per item, `item_input`, `collect`, `max_concurrency`); `join` is `all`, `any` or `{"quorum": n}`; `aggregate` names a primitive over the branch records. Each child is its own conversation in the tree with a derived budget and a linked cancel token. Losers of `any` and of a quorum are cancelled. The record holds one entry per branch, and a failed or dropped branch lowers the status. Branches run concurrently for sync callers too, on a private event loop the engine owns and joins. A branch may wear a role. A branch may not hold a `wait`; a `parallel` interrupted by a restart ends `failed/run_lost`.

**`wait`**: suspend until a notice or a deadline. `notice` (one) or `notices` with `mode` `any`, `all` or `{"count": n}`; `correlation_key`; `timeout_seconds` and `on_timeout`; `returns`. A user message, an external event, a timer, an out-of-band approval and the end of a spawned call are all notices.

### 5.4 Executables

- **One namespace.** Anything callable is an executable: `{id, version, contract, requires_approval, body}`. A tool is a primitive executable; `ToolRegistry` stores and invokes primitives and is mounted into `ExecutableRegistry` as a source. A name present twice is refused. MCP tools, remote A2A agents, skills and memory tools are primitives from sources. A model's tool list is a list of names, so it can pick a workflow or another agent with no bridge.
- **One envelope** (`schema_version` 2.0): `id`, `version`, `contract` (`inputs`, `outputs`, `answer_key`), `requires`, `capabilities`, `lifecycle`, `metadata`, and one `body`: a graph, or a template with `options_schema`, `options`, `variants` and `extends`.
- **One protocol**: `instantiate(options)`, `run`, `arun`, `resume(handle)`. One adapter, `GraphExecutable`.
- **One registry**: sources (package data, user directories, the synthesis library, a tool registry), atomic reload that keeps the previous version of a failing file, template retention with pins for unfinished runs, weighted aliases that are deterministic per conversation.
- **Two identities** on every run: the template (digest of the document) and the instance (digest of the expanded graph). A resumed run refuses a rebuilt instance whose digest differs.

### 5.5 `eval`: graphs as values

`call` with `eval` runs a graph that is a value. It is the one place data becomes code:

1. The value is expanded with derived forms only; template operators are refused.
2. It is checked under a policy: allowed forms, allowed derived forms, allowed executable names, eval depth, budgets. It carries no `roles` table and no `role`.
3. It runs as a frame of origin `model` and lifecycle `draft`, inside the role of the `call` that evaluates it; the allow-list is the intersection of the policy and that role's tools. The record holds its digest; a resume re-reads the value and refuses a different digest.

Any graph that did not come from the registry is origin `model`. A checked digest is cached.

### 5.6 Macros

Macros run at load. The checker, the digest, the drawer and the evaluator see only core graphs.

- **Templates** (for a whole document): `{"$": expression over the options}` and `{"$each": {"in": expression, "as": name, "do": fragment}}`, plus `variants` (RFC 6902 patches) and `extends` (a preset: partial application). Expansion is pure, deterministic and bounded.
- **Derived forms** (for one state; a closed set registered in Python):

| Derived form | Expands to |
|---|---|
| `conversation` | `llm` with `say`, `wait` for a message, `llm` with `extract`, then the transitions |
| `synthesize` | `call synthesis.compile`, then `call` with `eval` on what it returned |
| `retry` | The wrapped `call`, a visit bound, a `wait` timer for backoff |

- **Source maps**: every emitted state carries `origin`; `current_state`, events, findings and drawings report the source state.

The pipeline is always: read (parse, refuse, upgrade old files) → expand → check → evaluate.

### 5.7 Continuations

- A run can stop without ending. The step result carries a reason: `awaiting_notice`, `awaiting_approval` or `needs_user_input`. The run loop returns instead of spending its budget.
- The executable returns `RunResult(status=running, handle=...)`. `resume(handle)` continues after a notice or a process restart; `fork` copies a continuation.
- `Runner` (`engine/executables/runner.py`) holds an `API`, starts and resumes runs, runs spawned children, wakes timers, caps the live runs of a tree and routes notices. The evaluator starts no background task.
- `notify(handle, notice, payload)` targets one run. `publish(notice, payload, correlation=None)` reaches every waiting run of the tree that matches. A targeted notice that arrives early waits in a bounded inbox. The index of waiting runs is rebuilt from the log on start. Every notice is two events, `notice/send` and `notice/deliver`.
- `converse(message)` is `notify` with the user's message plus a run to the next suspension.

### 5.8 Roles

A role is a claim on a document; the host `RoleCatalog` is where authority lives (connections, the superset of tools, approvals).

| Field | On an `llm` state | On a `call` state or a `parallel` branch |
|---|---|---|
| `persona`, `instructions` | The role section of the prompt | The instruction prefix of the callee frame, appended, never replacing |
| `model` | The connection that serves the call | The default connection of the callee frame |
| `tools` | The executables the model may be offered | The names the callee can resolve; omitted keeps the host binding, `[]` gives none |
| `approval` | Refused | Gates flagged executables inside the callee |
| `context_scope` | Intersected with the state's own | Refused: inputs are explicit |
| `max_seconds` | Refused | Narrows the budget |

A `call` that wears a role pushes its callee with an ambient role. A state inside the callee speaks with its own persona, connection and scope; its tools, approval and budget can only narrow the ambient role. A child never reads its parent's `roles` table, and the role is re-read from the parent's call state at every site, never from a record. `wait` and pure states take no role. A definition with no role produces byte-identical requests.

### 5.9 Coordination

A team is a tree of runs that share a budget, a memory and a roster and exchange notices. It adds no form.

| Need | Object | Addition |
|---|---|---|
| One budget for the tree | `RunBudget`, one ledger shared through `derive` | A run count beside steps and seconds; a refused start ends `failed/budget_spent` |
| A depth limit | `RunContext` | `depth`, set by `derive`; over the cap ends `failed/depth_refused` |
| Cancel one child or all | `CancelToken` | A token may name a parent and reads as cancelled when it or an ancestor is set. Checked between steps |
| Shared state | `WorkingMemory` with its hidden `metadata` buffer | One instance on `RunContext`, shared through `derive`; an atomic `set_if` |
| Addressing | The roster | `spawn` with `as` records `{member: handle}` in `metadata`. A model names a member from a closed list and never sees a handle |

Primitives, all ordinary executables (logged as tool events, gated by a role's `tools`, allow-listed for model-written graphs): `team.notify(to, notice, payload)`, `team.publish(notice, payload)`, `team.remember`, `team.recall`, `team.forget`, `team.list_memories`, `team.claim(key)`, `team.update_if(key, expected, value)`, `team.status(member)`, `team.cancel(member)`, `agents.vote`, `agents.rank`.

Rules held in the kernel:

- A notice whose source is `run` never satisfies a `wait` for approval and never counts as the user's message.
- Text another run wrote (a notice payload, a `team.recall` result) reaches a prompt only under the run-untrusted label, and is annotated `open_world`, so the role taint check covers it.
- `publish` stays inside one tree; `notify` reaches roster members and the parent.
- The team memory is saved with the root conversation's session; its `metadata` buffer never reaches a model.

Limits: the `Runner` is one process (a team across processes waits for a shared store, rows 1.2 and P7.2); no token budget until row 2.1; no provider pacing until row 1.6.

### 5.10 The checker

One path over the expanded graph. Mandatory gates are ordered and cannot be dropped by an operator file.

| Gate | Check |
|---|---|
| G1 Loads | The document parses, every field is registered for its schema version, the graph loads exactly as `API` loads it |
| G2 Structure and names | The validator reports no error; every executable, role, connection and approval named resolves |
| G3 Data flow | Every key a transition or a form reads is produced earlier on every path or is a declared input; every declared output is guaranteed at the end |
| G4 Liveness | No trap, no loop without a firing exit, no permanent tie, no path over the turn limit; a `wait` has a sender or a timeout |
| G5 Policy | For origin `model`: allowed forms and derived forms, allow-listed executable names, limits, no roles, no template operators, no settings |
| G6a Dead edges | Sample values per key through the real evaluator; an edge no assignment can fire is reported |
| G6b Simulation | By policy: the simulator drives the executable with stubbed primitives; pass rate at or above the threshold |
| G7 Approval | By policy, and always when a model-written graph names an executable flagged for approval; fails closed |

### 5.11 The library, written in the language

Each package holds documents, primitives and thin sugar. None holds a runner.

| Package | Documents | Primitives | Sugar |
|---|---|---|---|
| `agents` | The patterns as templates and presets (`react`, `reflexion`, `rewoo`, `plan_execute`, `prompt_chain`, `debate`, `maker_checker`, `evaluator_optimizer`, `orchestrator`, `self_consistency`, `parallel_react`, `swarm`, `adapt`, `native_fc`, `team`, ...) | Plan parsing, voting, scoring, memory, MCP, A2A, OKF, skills | `create_agent`, one `Agent` class returning `RunResult` |
| `workflows` | None | None | A builder that writes a graph: sequences, switches, dependency waves as `parallel` states, nested branches as inline graphs |
| `reasoning` | The strategies, the classifier, `reasoning.solve` | Their calculators | `solve()` |
| `synthesis` | `synthesis.compile`, `synthesis.repair` | `graph.check`, `graph.patch`, `graph.simulate`, `library.search`, `library.get`, `library.put` | The policy object, a CLI |
| `meta` | `meta.build` | Uses `graph.*` and `library.*` | The design session, a CLI |

`synthesis.compile` is a graph: search the library; on a hit re-check the stored form; on a miss an `llm` state writes a graph, `graph.check` returns findings as data, a transition loops back to the writer while the visit count is under the repair limit, then simulation, approval and `library.put`. `meta.build` is the same loop with a conversation in it, where each user message becomes `graph.patch` operations. Its three artifact types are profiles: a starting template and the forms the model may use.

### 5.12 Packages and layers

```text
src/fsm_llm/
├── core/         # L0: definitions, schema registry, envelope, expander, JsonLogic, checker, codes, RunResult, names
├── llm/          # L1: LLMInterface and twins; providers; parsing; purposes and failure codes
├── runtime/      # L2: event log, blobs, privacy, retention, checkpoint, stores, usage, retry, admission, exporters
├── context/      # L3: value references and previews; prompt layout; state projection; compaction
├── retrieval/    # L3: history search, read-only SQL, knowledge search, optional backends
├── okf/ skills/  # L3: knowledge bundles, Agent Skills
├── tools/        # L3: ToolRegistry (primitives), workspace toolset, MCP client
├── policy/       # L3 above tools: Policy, approval, sandbox seam, tripwires, credentials, egress, operator files
├── handlers/     # L4 below engine: host handler system
├── engine/       # L4: API; the evaluator; forms; derived forms; RunContext; executables (registry, GraphExecutable, Runner)
├── simulation/   # L5: user simulator and judge
├── oo/           # L5: Python class front end
├── agents/  reasoning/  synthesis/  workflows/     # L6: documents, primitives, sugar
├── meta/         # above L6: meta-builder and design session
├── serve/  monitor/  eval/                          # L7
├── testing/      # outside the layers
└── (kernel)      # security, constants, logging, text, env, frontmatter, memory, cli_support, aio
```

A row imports only rows below it; peers in a row import nothing from each other and meet through executable names. The engine finds a package's built-ins through the `executable_sources` namespace, never by importing it. `serve` reaches agents and reasoning only through the registry.

### 5.13 Run and step lifecycle

```text
registry.resolve(name, conversation_id)   → event executable/resolve (name, version label, template identity)
executable.instantiate(options)           → expand; the document passed the checker at load
executable.run(inputs, context)           → event run/start (handle, both identities, inputs by reference, source)
  each step:  enter state → set, clear, say → form:
      llm       llm/request (purpose) → llm/response            (checkpoint first)
      call      primitive: tool/call → approval/* → tool/result (checkpoint first); graph: stack/push ... stack/pop
      parallel  run/start per child ... run/end per child, one merge
      wait      suspend; later notice/deliver
    → one result record → transitions → next state
→ RunResult                               → event run/end; outputs copied by declared returns only
projections: sessions, monitor, usage by purpose and by role, token meter, telemetry, traces, jobs, memory search
```

### 5.14 The prompt is a projection

| Segment | Content | Changes when |
|---|---|---|
| Prefix | Root persona, policy text, executable schemas (the union across states, in a deterministic order; per-state availability is enforced by the form, not by editing the list) | Never within a conversation |
| History | Turns, and runtime-context records for transitions, pushes, pops and compaction epochs | Appended only |
| Suffix | The state projection: the pass task, current state instructions, the role section, current context with value previews, and open work (pending waits, running children, unanswered approvals) | Every request |

History grows until the token meter crosses a threshold, then one compaction starts a new epoch. A value over a size threshold is a blob held in context as a typed reference with a bounded preview. Each request carries a stable routing key for its conversation tree where the provider or gateway accepts one, so a cache-aware router keeps the tree on a warm replica.

### 5.15 Memory

| Tier | What | Rule |
|---|---|---|
| 1 | The event log | The only source of truth. Nothing is compressed at write time |
| 2 | A full-text index and read-only SQL over the log, as primitives a model can call | A projection of tier 1, available on `values`-level logs. Results are value references under the untrusted label |
| 3 | Working memory per frame and per team | Explicit keys an agent or a document writes; bounded |
| 4 | Summaries, consolidation, vector stores | Added only through the evidence gate of row 3.12 |

Knowledge search over documents (OKF bundles, an optional backend) is separate from memory and feeds routing only as calibrated, handler-only facts.

### 5.16 Containment

| Layer | Mechanism |
|---|---|
| Decision | One policy object: approval mode, allow-list, budgets. Every gated call has a logged request and a coded outcome |
| Capability | Roles narrow what a state or a frame can name. Credentials are held by the host catalog per role and injected per call; they never enter context or a prompt |
| Isolation | A sandbox seam with real isolation backends (a container runtime with a user-space kernel, or a micro-VM), session-scoped writable directories, tool files run out of process |
| Network | Egress denied by default; a sandbox profile lists allowed hosts; an `open_world` primitive needs a rule |
| Tripwires | Random strings planted where a run has no reason to look. Every model request and every result entering context is scanned; a hit cancels the whole tree, writes a `tripwire/hit` event and ends the run `aborted/tripwire`. A tripwire is not a wall: it complements the sandbox and never replaces it |
| Text | Provenance on every message; untrusted labels on retrieved, generated and peer-written text; the taint check from open-world inputs to side effects |

---

## 6. Work plan

Every row has the same shape: what changes, what it depends on, its status, and a test that proves it done.

**Rules for the work.**

- In place on main, strangler order: build the new path, port onto it, prove parity, delete the old path in the same phase. No phase ends with two live implementations of one thing. While Track K runs, no other plan adds a runner, a form, a body format or a handler binding.
- **Model-visible requests are the invariant.** The scripted request corpus (`tests/pattern_runs.py`, `tests/fixtures/executables/pattern_request_bytes.json`, the role corpus) holds the requests a model saw and the outcome. A port reproduces them byte for byte; a request that must change is reviewed and recorded.
- **Evaluation gates each phase.** The examples evaluation, and the trace-replay evaluation once Phase 6 lands it, runs before K1 and after K2, K3, K5 and K7; a drop of more than two points in a category stops the phase.
- **Containment gate** and **evidence gate**: Section 8.2.
- Delete, do not shim. Tests go with the code they cover. The security suites (HITL, trust boundary, roles) are ported, never dropped.

### Track K: the kernel

**Goal:** Section 5 is the code.

| ID | Item | Depends on | Status | Done when |
|---|---|---|---|---|
| K0.1 | Extend the request corpus to the reasoning strategies and `reasoning.solve`, the monitor workflow presets, one workflow per step type, a meta-builder build per profile, a synthesis compile with one repair round, the conversation examples | none | Open | The corpus is green on the parent commit |
| K0.2 | Record the evaluation baseline with today's examples evaluation on the owner's model | none | Done; Run 011 of `EVALUATE.md`, taken before the envelope 2.0 slice | A baseline scorecard is stored |
| K0.3 | Inventory: every handler, hook, callable, thread and Python-object argument of every pattern, strategy, workflow preset, synthesis stage and builder stage, with its target (a form, `set`, a visit bound, a primitive, a template operator, a derived form); every public result and settings field (Appendix B) | none | Open | No row of the inventory reads unknown |
| K1.1 | State shape: `set`, `clear`, `say`, the visit counter, terminal `result`, the uniform result record, the array operators; definition schema 5.0 | K0 | Done | Loader, validator and model-origin tests cover every new field |
| K1.2 | One namespace: primitives mounted from `ToolRegistry`; the tools of a `RoleCatalog` are the same source | K1.1 | Done | One resolver finds a tool and a graph by name; a duplicate name is refused |
| K1.3 | `call` applies primitives in place: `inputs` as expressions, `choose` over both sorts, the approval grant in the form, the cancel token re-read after the ask | K1.2 | Done | The HITL and trust-boundary suites pass on a bare `API` |
| K1.4 | `llm` (today's `completion`) with `extract`, `functions` and the role fields; the reader upgrades old files; `fsm-llm-validate --upgrade` rewrites them | K1.1 | Partial: the `llm` form exists with the reader and `--upgrade`; `extract` and `functions` are not fields of it | Old files load; the role suites pass unchanged |
| K1.5 | `react` (with its approval variant) and the pattern the inventory marks hardest run as plain graphs with no handler. **Go or no-go for the track** | K1.3, K1.4 | Done | Both pass their corpus rows at equal request bytes |
| K2.1 | The expand stage: template operators, variants, `extends`, bounds, source maps, both digests | K1 | Partial: the expand stage exists; `origin` holds the template id only, so no finding or drawing names a source state | Expansion is deterministic; findings name source states |
| K2.2 | Envelope 2.0 with one body; `GraphExecutable`; the `pattern` body model, verifier and adapter deleted | K2.1 | Partial: envelope 2.0 and `GraphExecutable` exist; the `pattern` body model, its verifier and `PatternExecutable` remain | Every shipped document loads through one path |
| K2.3 | Port every file pattern and preset as a template, and the patterns that need only `call`: `adapt`, `agent_graph`, `swarm`, `orchestrator`. Python-object arguments become an executable name or an expression | K2.2 | Partial: every pattern file is a template and the swarm suite passes; `agent_graph` was deleted, not ported, and `worker_factory=` of `orchestrator` is still a Python object | Corpus rows pass; the swarm suite passes |
| K2.4 | The frame input filter in the engine, on every frame input | K1.3 | Done | A model-written input cannot seed a run output or an internal key |
| K2.5 | Reasoning: strategy primitives; `reasoning.solve` as the orchestrator document; `solve()`; the engine class deleted; `reasoning_react` as a pattern that offers `reasoning.solve` | K2.2 | Done | The reasoning rows pass; `agents` imports no `reasoning` |
| K2.6 | `Agent` and `create_agent` on the registry, with every row of Appendix B.1. The handler library, the pattern builders and the modules of ported patterns deleted. `self_consistency` and `parallel_react` keep the old base classes and delegated mode alive until K3.5 | K2.3 | Done; the private tool modules of the fan-out patterns stay (K3.5) | No shipped document binds a handler |
| K2.7 | Role frames (Section 5.8, Appendix B.4): a role on a `call` to a graph runs as a frame | K2.2 | Done | A role phase with an approved tool survives a restart and honours a cancel that lands during the ask |
| K2.8 | The converter for saved 1.x documents (Appendix B.3): `fsm`, `strategy`, `procedure`, presets, files with roles | K2.2 | Done; `fsm-llm-validate --upgrade` | Every converted document passes the checker; an unconvertible one is refused with a finding |
| K2.9 | Agents examples, docs and the monitor's agent launch | K2.6 | Done; evaluation in Run 012 and Run 015 of `EVALUATE.md` | Examples run; evaluation holds |
| K3.1 | Suspension alone: the suspended step result, the three reasons, the run loop, `RunResult(status=running)`, `resume`, `API.notify`, the notice events | K2 | Done | A run that needs a user message returns instead of spending its budget |
| K3.2 | `wait` and `Runner`: targeted notices, `publish`, the inbox, the waiting index from the log, timers, the cap on live runs; out-of-band approval through the same path | K3.1 | Done; a deadline is read when a run is touched or by `Runner.expire()`, there is no timer | One published notice wakes two runs; an early notice is consumed on arrival |
| K3.3 | `spawn`, `as` and `inbox` on `call`; `call_done` | K3.2 | Done | A parent conversation answers two user messages while a spawned agent runs, then joins it; the same after a restart |
| K3.4 | `parallel`: child conversations, derived budgets, linked tokens, one merge, inline graphs, `choose` per item, `aggregate`, roles per branch, the private loop for sync callers, loser cancel | K3.1 | Done; a compound branch is a spawned run under the `Runner`, not a child conversation of the parent's tree | A sync caller of two slow branches takes about the time of one; `join: any` cancels its losers; the lock-order and turn-gate tests pass |
| K3.5 | Port `self_consistency` and `parallel_react`; `orchestrator` gets a `map`. Then delete their modules, the old agent base classes and result types, the code-backed adapter and delegated mode with its thread host | K3.4 | Partial: the old base classes, result types and delegated mode are gone and the two patterns are graph templates; their ports onto branches that are runs are a recorded no-go and their private tools stay | No thread pool in `agents`; one call mode |
| K3.6 | The `retry` derived form. `workflows` becomes the builder. The converter for `workflow` documents. The workflow engine, steps, models and loader deleted | K3.2, K3.4 | Done | An agent calls a workflow that fans out to two agents, waits for a notice and returns, and survives a restart at the wait |
| K4.1 | The tree objects of Section 5.9: the run count, `depth`, team memory on the context, linked tokens, `set_if` (after a pure-move split of `memory.py`) | K3 | Done | A start over the run or depth cap ends that state with the right code and takes `on_failure` |
| K4.2 | `wait` for several notices; `preserve_history` on `call` | K3.2 | Done | A `wait` with `count` returns the arrivals in order and keeps a partial list on timeout |
| K4.3 | The roster and the `team.*` primitives, `agents.vote`, `agents.rank`; the run-untrusted label; the two kernel refusals of a `run` notice | K4.1, K4.2, 4.1, 4.9 | Done; the primitives are spelled with `_` (`team_notify`, `agents_vote`) | A peer's notice to an approval `wait` is refused and logged; recalled peer text appears under the label and trips the taint check |
| K4.4 | Team memory in the root conversation's session; restore and fork | K4.1 | Done; the team memory is a stream of its own in the event log, copied by a fork | A team survives a restart with its memory |
| K4.5 | Checks: a notify to a name outside the declared members is an error; a `wait` nobody can satisfy and a `spawn` never joined are warnings | K4.3 | Done | Each check has a failing fixture |
| K4.6 | Finish `swarm` (Appendix B.2); add `agents.team` (a supervisor with spawned members, a shared todo list, one join, stragglers cancelled); a blackboard and a contract-net as examples | K4.3 | Done | Three members claim five entries with none taken twice and survive a restart mid-run |
| K5.1 | The `eval` target and the policy gate of Section 5.5: origin tracking, the digest cache, the depth bound, the ambient role as the outer limit | K2 | Done | A graph naming anything off the allow-list is refused at every depth |
| K5.2 | The primitives `graph.check`, `graph.patch`, `graph.simulate`, `library.search`, `library.get`, `library.put` over the existing gate, patch, simulation and library code | K5.1 | Done; the primitives are spelled with `_` | Each returns findings or results as data |
| K5.3 | `synthesis.compile` and `synthesis.repair` as documents; the `synthesize` derived form; the synthesizer, executor and procedure tools deleted as Python; the result wire shape kept | K5.2 | Done; the repair rounds are a loop of the compile document | The synthesis suite and the reference tasks pass |
| K5.4 | One library store behind one registry source, lifecycle kept | K5.2 | Done | A verified procedure is callable by name and offered to a model like any executable |
| K6.1 | The meta-builder moves to `fsm_llm.meta` (its own extra, layer and console script) | K5 | Done | Import contracts hold |
| K6.2 | `meta.build` as a document; profiles replace artifact types; the three builders and their schemas deleted; the role gate and role operations carried over | K6.1 | Partial: a parent graph calls the primitive `meta_build`; the builder stays code and there is no `meta.build` id | Chat, edit, resume and request modes work for the three profiles; a parent graph calls `meta.build` and reads the artifact from `returns` |
| K6.3 | The converter for design session files; the session keeps history, diff, store, chat and try | K6.2 | Moot: the session file format did not change | A saved session opens after conversion with its versions |
| K7.1 | Spike: `conversation` as a derived form at equal request bytes over the whole conversation corpus, with the host handler timings and the role behaviour unchanged. **Go or no-go; nothing else depends on it** | K3 | Done: recorded no-go | Equal bytes, or a recorded no-go |
| K7.2 | If it holds: the only path, and the turn pipeline shrinks to what the forms need | K7.1 | Not taken: K7.1 is a no-go | One evaluator path for every state |
| K8.1 | Monitor: one launch path and one drawing path by name; suspended runs, notices, roster and team memory shown; `call` states run in the chat | K3, K4 | Partial: a read-only runs view over the log and `call` states in the chat; only patterns launch and draw by name | Every registered executable launches and draws |
| K8.2 | `fsm-llm-run` runs, suspends, notifies and resumes any name; evaluation and simulation drive executables through the protocol | K3 | Done; simulation stays driven by an `API` | One CLI covers every executable |
| K8.3 | Examples, docs, guides for every breaking change | all | Open | Docs build strict; every example runs |

**Exit:** one evaluator, one stack, one registry, one result; every shipped agent, strategy, workflow, procedure and builder is a document; nothing in the K0.3 inventory is left unported.

### Phase 0: foundation

| ID | Item | Depends on | Status | Done when |
|---|---|---|---|---|
| 0.2 | CI on three operating systems | none | Partial: no macOS leg | All legs green |
| 0.5 | Every `**BREAKING:**` entry links an upgrade guide: the change, who observes it, migration steps, how to verify | none | Partial: no guides | CI fails on a breaking entry without a guide |
| 0.10 | Supply chain: declared ranges equal tested pins; each refresh proposal merged or refused with a reason within one cycle | none | Partial: `mcp` and `litellm` proposals not landed | No stale proposal |
| 0.18 | Module headroom: a pure-move split before a row adds code to a module near the cap | none | Ongoing | The size guard never fails on a feature commit |

### Phase 1: durable runtime

**Goal:** every run is an append-only sequence of events and everything else is a projection.

| ID | Item | Depends on | Status | Done when |
|---|---|---|---|---|
| 1.1 | The event log as the default for every run, with a producer for every event type in product code and a read-only history query | K3 | Partial: opt-in; parity matrix passes; the flip waits on open decision 1 | Any past prompt rebuilds byte-identical; fork and resume work with no setup |
| 1.2 | Sessions as projections: JSONL and SQLite; versioned format with adjacent migrations | 1.1 | Partial: SQLite projection open | A migration test across format versions passes |
| 1.4 | Fork records its parent source; a time-travel view in the monitor | 1.1 | Partial: the view is open | A fork stays unchanged when its parent continues |
| 1.6 | Retry policy per provider, each attempt logged before backoff; admission control with shared pacing and overload cooldown, so a fan-out of a team or a `parallel` is admitted, not fired at once | 0.18 | Open | A load test against a rate-limited mock stays within limits; retries are visible in the log |
| 1.9 | Record and replay: fixtures keyed by a canonical request hash over the layout segments; replay fails on an unmatched request | 1.1, 2.3 | Open | The replay suite runs keyless in default CI |
| 1.10 | Telemetry spans generated from events; trace context propagated into MCP and A2A calls | 1.1 | Partial: the exporter reads its own collector | One trace per turn; a call into an MCP server joins it |
| 1.11 | A value redacted at write restores as absent, never as a placeholder | none | Partial | A `missing` gate after resume sees a redacted key as missing |
| 1.12 | ATIF trajectory export from events | 1.1 | Open | Exports validate with the reference validator |
| 1.16 | Tool outcome codes: `denied` and `sandbox_violation` get producers; diagnosis and analytics read codes only | 4.1, 4.2 | Partial | A denial and a sandbox violation are coded on `tool/result` |
| 1.17 | Provenance is read, not only recorded: `run` text is untrusted and answers no approval (K4.3); `remote_client` the same (5.3); trace-to-eval simulates only `user` turns (6.4) | K4.3, 5.3 | Partial: a `run` notice is labelled untrusted and answers no approval; `remote_client` waits for 5.3 | A parent model cannot answer a child's approval; sources are distinct in the log |
| 1.18 | Log I/O off the event loop and bounded | none | Partial: the remaining inline writes are listed in the row's plan | Blocking I/O per logged turn stays within the 6.5 budget |

**Exit:** the log is the default; crash-safe resume and keyless replay run in CI; a logged turn does not stall the loop.

### Phase 2: the prompt as a projection

**Goal:** the library knows what fills the window, keeps large values out of it, and keeps prompts cache-valid. Prevention (2.2 to 2.4) comes before cure (2.5).

| ID | Item | Depends on | Status | Done when |
|---|---|---|---|---|
| 2.1 | Token meter from events: pressure per layout segment and purpose; a model catalog with window, output limit and pricing, cached input included | 1.1 | Open | `api.measure(conversation_id)` returns a deterministic breakdown |
| 2.2 | Value references: a value over a threshold is a blob held as a typed reference; prompts render a bounded preview; `read_ref` reads more | 1.1 | Open | A large tool result never enters a prompt in full; a long skill is readable in a few calls |
| 2.3 | Prompt layout registry for Section 5.14: ordered sections; variables that fail the call when unresolved; schemas in a deterministic order; the state projection with open work. User, tool and retrieved text never enter instruction sections | K1 | Open | Prompt diffs are reviewable per section; the two passes of a conversation share a byte-identical prefix |
| 2.4 | Cache-valid transcripts: append-only history, runtime-context records, epochs in place of the sliding window, provider cache hints | 2.3 | Open | The prefix hash is constant across a long conversation with transitions, a push and a pop; cached share is reported per turn |
| 2.5 | Compaction as a fallback and a cache epoch, triggered only under pressure after 2.2 to 2.4; collapsed events stay readable | 2.1, 2.4 | Open | A long conversation survives near the window limit with at most one epoch per crossing |
| 2.6 | Advisory repeat-call reminder before the existing stalled stop | none | Open | A loop test escapes without a forced stop |
| 2.7 | Opt-in `AGENTS.md` instruction section with a byte budget and the untrusted label | 2.3 | Open | Budget and labelling tested |
| 2.8 | Serving-aware requests: a stable routing key per conversation tree passed where the provider or gateway accepts one; time to first token, decode time and cached tokens recorded on `llm/response` | 2.4 | Open | A replayed tree shows one routing key; the three measures are in the usage projection |

**Exit:** no silent truncation; no large value in a prompt in full; the prefix is stable within an epoch.

### Phase 3: memory and knowledge

**Goal:** an agent can find what happened, and a conversation can ground replies in evidence, with the least machinery that works.

| ID | Item | Depends on | Status | Done when |
|---|---|---|---|---|
| 3.10 | History search: a full-text index over the event log (a projection of 1.2, `values` level only) and a primitive that searches it; results are value references under the untrusted label | 1.2, 2.2 | Open | An agent finds a fact from an earlier session with one call; a `shape` log refuses with a code |
| 3.11 | Read-only SQL over the log projection as a primitive: `SELECT` only, row and time limits, a read-only connection | 3.10 | Open | A write, a pragma and an oversized result are refused; counting and filtering questions are answered from the log |
| 3.12 | The evidence gate: a summary store, consolidation or a vector store is added only with a recorded run of the trace-replay evals showing a latency or cost gain over 3.10 and 3.11 at equal success | 6.4, 6.9 | Open | Each heavier memory component cites its run |
| 3.4 | Retrieval before a reply: a `call` to a knowledge-search primitive writes a handler-only record (`status`, `top_score`, `coverage`, `calibrated`, passages by reference); capped, labelled passages enter the suffix | K1 | Open | An example answers from a bundle with citations |
| 3.5 | Evidence-aware routing on calibrated scores only; the checker refuses a numeric threshold when the store does not declare calibrated scores | 3.4 | Open | Routing tests run without a model; the refusal is tested |
| 3.9 | Decisions with confidence: the `llm` extract record carries `choice` and `confidence`; a state may declare a low-confidence edge, and G4 checks it exists | K1 | Open | A low-confidence choice routes to clarification |
| 3.8 | Retrieval hygiene: provenance and optional expiry on memory entries; retrieved text always labelled | 2.3 | Open | Retrieved instructions are not followed in the injection test |
| 3.2 | Behind 3.12: a store protocol with declared capabilities checked before any write; the existing semantic memory moves to `retrieval` | 3.12 | Open | A write the backend cannot perform is refused before any change |
| 3.1, 3.3, 3.6, 3.7 | Behind 3.12: the optional txtai backend, hybrid search for OKF bundles, ingestion of PDFs and HTML into bundles, an optional reranker with a retrieval eval | 3.2 | Open | Each ships with its measurement |

**Exit:** an agent recalls from its own log; a grounded example with evidence-gated routing passes offline tests and a live eval.

### Phase 4: containment, then capabilities

**Goal:** nothing touches the outside world except under one audited policy, inside real isolation.

| ID | Item | Depends on | Status | Done when |
|---|---|---|---|---|
| 4.1 | The policy object (C9): modes `ask`, `never`, `auto`; permission presets; coded outcomes; every request and outcome an event; operator files may tighten, never exceed the ceilings in code | K1.3 | Partial: approval and HITL exist; no object, no modes | Every gated call has an audited request and a coded outcome; a missing answerer fails closed |
| 4.2 | The sandbox seam with subprocess, container (a user-space kernel such as gVisor) and micro-VM (such as Firecracker) backends; session-scoped writable directories; profiles named by the policy; tool files run out of process | 4.1 | Open | Tool files run outside the host process; the escape suite passes on each backend |
| 4.9 | Tripwires (Section 5.16): planted tokens in sandbox directories, credential maps and host lists; a scan of every model request and every result entering context; a hit cancels the tree, logs `tripwire/hit` and ends `aborted/tripwire` | K3.4, 4.1 | Open | A run that lists a planted directory stops before its next model call; a clean run never trips |
| 4.10 | Least-privilege credentials: held by the host catalog per role, injected per call into the primitive or the sandbox, never in context, a prompt or the log; short-lived where the provider allows | 4.1, K2.7 | Open | A role without a credential cannot obtain it; a credential value never appears in a request or an event |
| 4.11 | Network egress rules: denied by default in every sandbox profile; an allow-list of hosts; an `open_world` primitive needs a rule | 4.2 | Open | A call to a host off the list is refused with `sandbox_violation` |
| 4.3 | Opt-in workspace toolset (read, write, edit, glob, grep, shell): read-only tools marked concurrency-safe; writes gated by 4.1; paths confined to the run's working directory | 4.1, 4.2 | Open | Path-escape, boundary, policy and parallel-read tests pass |
| 4.8 | Cancellation from the host: one call on the `Runner` or the handle sets the token of a run or a tree; a pattern reports a late cancellation | K3 | Partial: linked tokens reach spawned runs and `team_cancel` ends a member; no host method; the monitor does not use it | Each run stops at its next step; the session stays usable |
| 4.4 | Code as action, behind the containment gate: a `call` to a sandboxed Python primitive with two formats, a one-shot program and a persistent session. The session's namespace is runtime state: checkpointed, restored after a kill, and shown to the model as bounded previews, with every sub-call settled on the log | 2.2, 4.2, 4.9 to 4.11 | Open | On a multi-tool suite it beats `react` on success, or on cost at equal success; a killed session resumes with its values |
| 4.6 | A durable goal and a todo list as keys of the team memory under compare-and-set; plan mode as a `wait` for human review | K4 | Open | A goal survives a restart |
| 4.7 | Layered skill registry: several providers with precedence; read-only, untrusted | none | Open | Duplicate skill names resolve predictably |

**Exit:** no side effect without a logged policy decision; the containment gate of Section 8.2 is satisfied before 4.4, K4.6 and P7.5 ship.

### Phase 5: interop and serving

**Goal:** any registered executable is one config file away from a service.

| ID | Item | Depends on | Status | Done when |
|---|---|---|---|---|
| 5.1 | `app.yml`, validated with unknown keys refused: server, model, registry directories, named tool sources, policy and profiles. A profile binds an executable name, its options and its allow-list | 4.1, K2 | Open | One file boots the server; an unknown key, a path escape and a missing executable are refused at start |
| 5.3 | MCP server on the current stateless specification. Tools: `list_profiles`, `start_run`, `start_conversation`, `send_message`, `get_job`, `cancel_job`, `list_jobs`, `end_conversation`. Every call returns at once; a job is a `Runner` handle and its state is a projection of run events, so a restarted server lists its jobs | 5.1, K3, 4.8 | Open | An MCP host starts a run, polls it, holds a three-turn conversation and cancels a long run |
| 5.2 | HTTP: Open Responses with stateful continuation, then chat completions as a compatibility route | 5.1, 1.1 | Open | The compliance suite passes for the supported subset |
| 5.4 | Native providers for Open Responses and Anthropic Messages; litellm becomes an extra | 1.6 | Open | Core installs and runs without litellm |
| 5.5 | Entry-point plugins for providers, stores, approvers, gates and executable sources | none | Partial: no entry point wired or tested | A third-party package adds a provider and an executable source with no core edit |
| 5.9 | MCP client on the current specification: streamable HTTP, explicit handles, input-required answers, cached tool lists; legacy SSE removed | 0.10 | Partial: stdio and legacy SSE | A current server is driven over streamable HTTP |
| 5.6 | A2A on the official SDK; a remote agent is an executable from a source | 1.10 | Open | Interop test against the reference implementation |
| 5.7 | Schedules: a timer source of the `Runner` | K3.2 | Open | A scheduled run survives a restart |
| 5.8 | AG-UI event stream projected from the log | 1.1 | Open | A reference UI renders a live turn |

Serving rules: the caller picks a profile and sends a task or a message, and never sets the model, tools, budgets, instructions or code. Caller text is logged with source `remote_client` and is untrusted. Approval is operator policy only. Capacity limits refuse with a code and never queue without bound. The server binds loopback by default; any other bind needs a key; an `Origin` allow-list guards against rebinding. A failure returns a generic message and an error id.

### Phase 6: evaluation that looks like the job

**Goal:** every quality claim is a replayed real task, scored by its outcome, with its cost.

| ID | Item | Depends on | Status | Done when |
|---|---|---|---|---|
| 6.2 | Score end state, not text: the state reached, the context, the path, result codes and side effects; the text scorer retired | 1.1 | Open | Scores agree with manual review on a sample |
| 6.4 | Trace-to-eval: a logged session becomes a regression case with one command; deterministic parts replayed, `user` turns simulated, `run` and `remote_client` turns replayed as recorded | 1.11, 1.17, 6.6 | Open | A production trace is a test the same day |
| 6.6 | One simulator: personas, goals seeded from logged sessions, paired and repeated comparisons, a judge distinct from executor and compiler, driving any executable through the protocol | K2 | Partial: the package and the turn loop exist; no persona, no independent judge, definitions only | Simulated runs reproduce logged outcome rates within interval |
| 6.9 | Cost per solved task as the headline number: tokens and price from the usage projection, by purpose and by role, divided by tasks whose end state verified; reported per executable identity | 6.2, 2.1 | Open | Every eval report leads with it |
| 6.10 | State-mechanism ablation: the same tasks with the projection of Section 5.14 and with transcript replay, at equal success | 2.4, 6.9 | Open | The cost difference is reported with intervals |
| 6.5 | CI budgets on replay fixtures: model calls and tokens per turn, cached share, framework overhead, blocking log I/O | 1.9, 1.18, 2.4 | Open | A regression fails the build |
| 6.1 | A live matrix on three models (a hosted frontier model, a hosted mid-tier model, a small local model) under a budget cap | 5.4 | Open | Results published per run |
| 6.7 | Per-model capability tests: typed extraction, choice calibration, instruction following, compile success | 6.1 | Open | A capability table per model |
| 6.8 | Discipline: pre-registration with source pins; each claim names its block; held-out tasks never used for fixes; results grouped by identity | none | Partial: practice, no registered block | README claims cite a registered block on three models |
| 6.3 | A public conformance set with expected state paths. Optional, and never the headline | 6.2 | Open | Published with a hidden split |

**Exit:** README claims cite trace-replay results with cost per solved task on three models.

### Phase 7: synthesis hardening

Rows P7.x and E6.1 are in Section 7.

### Workstream O: graphs as Python classes

**Goal:** developers write a typed class and get the same document, so the checker, the drawer, the registry and synthesis work unchanged. **The rule:** routing compiles to JsonLogic. A guard outside the translatable subset is a compile error, never a runtime fallback.

```python
class VisaIntake(ConversationFSM):
    """You are a concise visa intake assistant."""          # persona
    passport_no: str | None = None                          # context_schema
    purpose: Literal["tourism", "business", "study"] | None = None

    @state(initial=True, extracts=["passport_no"])
    def ask_passport(self) -> None:
        """Ask for the passport number and nothing else."""  # a conversation state
        ...

    @transition(source="ask_passport", target="done")
    def passport_given(self) -> bool:
        return self.passport_no is not None                  # {"!==": [{"var": "passport_no"}, null]}

    @state(terminal=True)
    def done(self) -> str:
        return f"Recorded passport {self.passport_no}."      # a pure state with `say`
```

| ID | Item | Depends on | Status | Done when |
|---|---|---|---|---|
| O1 | Typed context: a `context_schema` field (JSON Schema); extraction validated against it with bounded retry; types feed G3 | K1.1 | Open | An invalid extraction is retried, then logged as a miss |
| O2 | The compiler: class docstring to persona, typed fields to schema and contract, `...` bodies to conversation states, string returns to `say`, `@state(call=...)` to `call`, `@tool` to a primitive, guards to JsonLogic | O1, K2 | Open | Representative examples rewritten as classes compile to documents equal to their JSON |
| O3 | Round trip: any document renders as a reviewable class and compiles back identically | O2 | Open | Property test over every example and stored procedure |
| O4 | The conversation as a typed object: start, resume, converse, typed reads, backed by the log | O2, Phase 1 | Open | Kill the process, resume, typed state intact |
| O5 | Optional interop extra with an object-agent framework, isolated behind environment markers | O4 | Open | Importing core never pulls it in |

---

## 7. Runtime synthesis

**Concept.** An agent acts as a compiler and the graph is a verified program. When a conversation needs a structured sub-flow that no registered executable covers, a strong model writes one, the gates check it, and the host's model runs it as a child frame. Verified procedures go to a library and are reused, so the expensive step is paid once per kind of task.

**In the kernel** it is the `synthesize` derived form over `synthesis.compile` and `eval` (Sections 5.5, 5.11). The compile target is any graph the policy allows, so a procedure can be a conversation, a tool loop or a workflow.

**Evidence so far.** Three registered blocks on one local model for every role, sixteen judge-free tasks, all inconclusive: no block shows a synthesized graph beating ReAct, and with one model no cost split could appear. Library reuse worked.

| ID | Item | Depends on | Status | Done when |
|---|---|---|---|---|
| E6.1 | The synthesis policy and the gate pipeline as operator data: mandatory gates present and in order, host gates by name after G6a, G6b and G7 by policy; a file may tighten, never exceed | 4.1 | Open | A file that drops or reorders a mandatory gate or exceeds a ceiling is refused |
| P7.2 | The library on the runtime store: records, counters, traces and scenarios as events and SQLite projections; atomic counters across processes; a corrupt record quarantined | 1.2, K5.4 | Open | Two processes keep exact counters |
| P7.3 | Diagnosis from events: provider error codes replace usage heuristics | 1.1 | Partial: inert with the log off | An outage is never diagnosed as a procedure fault |
| P7.5 | Tool-using procedures, behind the containment gate: a synthesized graph may call allow-listed executables under the policy and the sandbox; G5 and G7 stay mandatory | K5, 4.1, 4.2, 4.9 to 4.11 | Open | A procedure that calls an allow-listed tool runs with an audited approval |
| P7.6 | An independent judge for G6b and repair admission; a gate report names compiler, executor and judge | 6.6 | Partial: the roles are named and same-model use is refused by name only | Same-model judging is refused unless explicitly allowed |
| P7.7 | Typed procedures: compile output carries `context_schema`; approval requests show the graph as a Python class | O1, O3 | Open | The approval text includes the class rendering |
| P7.8 | Counterfactual routing replay on `values` logs: logged extractions through patched rules with no model call, exact only up to the first divergence [12] | 1.11 | Open | A seeded routing defect is found before any simulation |
| P7.9 | Experiment v2 (below) | P7.6, 6.1, 6.8 | Open | A registered block reports SUPPORTED or the falsifier fires |

**Repair.** Signals from the log point at defects: dwell in one state (a missing or unsatisfiable transition), a high extraction-miss rate on a field (vague instructions), frequent ties or low confidence (ambiguous priorities), abandonment in one state (poor step design), frequent out-of-scope intents (a missing branch), repeated failures of one call target (a wrong target or contract). A patch is admitted only after the gates pass on the patched child, the stored failing scenarios replay, and a paired simulated comparison shows no regression. Repair is propose-only by default, and a repaired child is never `trusted`.

**Security.** The goal is untrusted caller text and reaches the compiler only inside a fenced, length-capped block. Model-written text never becomes a setting. A model-written graph names only allow-listed executables, carries no roles and passes the same gate at every depth. Return keys are the only way data leaves a child, and only on success. Synthesis depth defaults to 1. Every executed graph is recorded by identity.

**Experiment v2.** Hypothesis: a small model running a frontier-compiled, verified graph matches frontier ReAct on structured conversational tasks at a fraction of the cost. Roles: a hosted frontier compiler, a small local executor, a third model as scenario writer and judge. Tasks: a fresh held-out set never used for fixes. Arms: small ReAct; small model with a hand-written graph; small model with an offline task-level graph; small model with a runtime-synthesized graph; frontier ReAct. Metric: cost per solved task including compile cost amortized over reuse, with pass^k, stuck conversations and policy violations. Falsifier: if the runtime-synthesized arm does not beat the offline arm on cost at equal success, the feature is scoped down to the checker and the library as developer tools.

**Novelty.** Runtime synthesis is not new as a concept: designing a state machine from a task [1], state machines as control for LLM task solving [2], per-query generated systems [3], static verification of generated workflows [4][5], plan caching for cheaper models [6], workflows induced from traces [7][8], gated self-repair [9][10] and dialogue logic from flow descriptions [11] are published. The open slice is the combination: synthesis inside a live multi-turn conversation with a typed return contract, a rule-driven executor, slot-level data-flow and liveness guarantees, and a frontier-compiles, small-model-runs split measured on dialogue. The first three are built; the fourth is P7.9. No public claim before it reports.

---

## 8. Sequencing

### 8.1 Order

```mermaid
flowchart LR
  K0[K0 corpus, baseline, inventory] --> K1[K1 kernel on react]
  K1 --> K2[K2 macros, agents, reasoning]
  K2 --> K3[K3 suspension, wait, parallel, workflows]
  K2 --> K5[K5 eval and synthesis as programs]
  K3 --> P1[Phase 1: log as default, replay]
  K1 --> P2[Phase 2: prompt as projection]
  P1 --> M[3.10 to 3.12 memory from the log]
  K1 --> C[4.1 policy] --> S[4.2 sandbox, 4.9 to 4.11]
  K3 --> K4[K4 coordination]
  C --> K4
  S --> A[4.4 code as action, P7.5, auto approval]
  K5 --> K6[K6 meta-builder]
  K3 --> K7[K7 conversation as a derived form]
  K3 --> V[Phase 5 serving]
  P1 --> E[Phase 6 evaluation]
  E --> X[P7.9 experiment]
  K2 --> O[Workstream O]
```

### 8.2 The two gates

- **Containment gate.** These rows ship only after 4.1, 4.2 and 4.9 to 4.11 are done: 4.4 (code as action), P7.5 (tool-using synthesized graphs), the `auto` approval mode for anything with a side effect. K4.6 (`agents.team`) and the `team.*` primitives need 4.1 and 4.9.
- **Evidence gate.** A summary store, consolidation, a vector store or any other derived memory ships only with a recorded trace-replay run showing a latency or cost gain at equal success (row 3.12).

### 8.3 Critical path and cut order

Critical path: K0 → K1 (go or no-go) → K2 → K3 → 1.1 → 6.2, 6.4, 6.9. The kernel and the log gate more rows than anything else; protect both from scope creep.

If capacity is short, defer in this order: 5.6 to 5.8, 6.3, O5, P7.8, 3.1, 3.3, 3.6, 3.7, 1.12, 4.7, K7, 4.6. Never defer K0, K1, the request corpus, 4.1, 4.9, 1.1, 6.2 or 6.9.

---

## 9. Success metrics

| Metric | Today | Target |
|---|---|---|
| Run loops outside the engine | Several (agents, workflows, reasoning, graph and swarm runners, a thread host) | None |
| Body formats behind the envelope | Five | One |
| Call modes | Two | One |
| Public result types | Several, projecting onto `RunResult` | `RunResult` |
| Shipped documents that bind a handler | The agent patterns and two strategies | None |
| Runs that resume after a kill | Conversations with a log | Every run, spawned children and teams included |
| Explaining the harness | Per package | The drawing of Section 1.2 |
| Event log | Opt-in | Default for every run |
| Prompt prefix | Changes every turn once the history window is full | Constant within an epoch |
| Large values in prompts | Cut at a fixed length | References with bounded previews |
| Cached share and time to first token | Not measured | Reported per turn and gated |
| Agent memory | A JSON file, linear scan | The log with full-text search and read-only SQL; heavier stores only through the evidence gate |
| Side effects under a logged policy decision | Approval requests logged as evidence | All |
| Isolation | Host process | Sandbox backends with an escape suite |
| Tripwire coverage | None | Every sandbox profile plants tokens; every request is scanned |
| Credential values in prompts or events | Not tested | Zero, by test |
| Headline quality number | Text score on one local model | Cost per solved task on three models from replayed traces |
| Synthesis evidence | Three inconclusive blocks | A registered v2 block: supported, or falsified and scoped down |
| Interop | MCP client (stdio, legacy SSE), custom A2A client, no server | MCP server and client on the current specification, Open Responses, A2A on the SDK, AG-UI |
| CI | Linux and Windows | Plus macOS |

---

## 10. Risks

| Risk | Mitigation |
|---|---|
| Some agent logic does not reduce to `set`, visit bounds and primitives, and handlers return under another name | The K0 inventory, the K1.5 hard-pattern port, and the go or no-go. Primitives are the allowed escape; hooks are not |
| The language grows into an inner platform | Rule 8 of Section 3; two template operators; three derived forms; a fifth form needs an owner decision |
| `parallel` and suspension break the turn gate, the lock order or rollback | Suspension lands alone first; the lock and gate tests are extended before `parallel` |
| A port changes a prompt by one character and quality drifts | The request corpus per port; evaluation per phase |
| The approval boundary moves into the `call` form and loses a guarantee | The HITL and role suites are ported before any pattern moves; the model-origin field tests stay closed |
| `eval` widens the attack surface | One gate at every depth, allow-lists by name, origin tracked, digest re-read on resume, the ambient role as the outer limit |
| Coordination grows into a second runtime | No form, no store, no pool: every addition is a field or a method on an object that exists |
| A team loops or forks without bound | The run count, the depth cap, the cap on live runs, visit bounds on every loop |
| Peer or retrieved text steers an agent | Untrusted labels, `open_world` annotations, the taint check, provenance read by the kernel |
| A tripwire is treated as the sandbox | It is one layer of Section 5.16; the containment gate requires the sandbox rows too |
| Tripwire false positives end good runs | Tokens are random and planted only where a run has no reason to look; a clean-run test per profile |
| Making the log the default costs latency or disk | Producers first, parity tests, row 1.18 before the flip, `shape` privacy for shared stores, retention |
| The new prompt layout changes model behaviour | The evaluation matrix before and after 2.3 and 2.4; the old layout behind a flag for one minor release |
| Memory from the log is too slow at scale | It is the baseline the evidence gate measures against; heavier stores are allowed once they win |
| A saved document converts to something that behaves differently | Converter output must pass the checker; fixtures of real builds; what cannot be mapped is refused |
| Code as action runs model-written code | Sandbox only, behind the containment gate; budgets per run; approval for side effects |
| The MCP server exposes agents on a network | Loopback default, a key for any other bind, an `Origin` allow-list, operator-only approval, generic errors |
| Making litellm optional loses provider coverage | It stays an extra; native adapters only for two dialects |
| Phase 7 does not beat the offline baseline | The falsifier of Section 7 |
| Same-model judging inflates results | An independent judge (P7.6); reports name every model |
| Benchmark overfitting | Held-out tasks never used for fixes; real traces as the main source |
| Main keeps moving under Track K | The freeze of Section 6; each phase starts by reading the changelog since the last |
| Maintainer bandwidth | Tracks are independent after K3; the cut order of 8.3 |

---

## 11. Compatibility and release policy

| Topic | Policy |
|---|---|
| Versioning | Semantic versioning. Default mapping by content: 0.16 = K0 to K2; 0.17 = K3 and the log as default; 0.18 = containment (4.1, 4.2, 4.9 to 4.11), K4 and K5; 0.19 = Phase 2, memory from the log, K6; 0.20 = serving and Workstream O; 1.0 = trace-replay evaluation with cost per solved task on three models, and a served registry |
| Breaking changes | Clean breaks, no shims. Every `**BREAKING:**` changelog entry names the old and the new form and links an upgrade guide. Moves are recorded in `tests/fixtures/module_path_map.json` |
| Definition schema | 5.0 with the kernel. The reader upgrades 4.x files on load and `fsm-llm-validate --upgrade` rewrites them. Every `fsm_id` and library digest moves once |
| Envelope schema | 2.0, one body. The loader refuses 1.x and names the converter |
| Event and session formats | Versioned with adjacent migrations; readers keep old formats loadable |
| Wire strings | Result keys, status and reason codes, event types, message sources and the role label change only as a recorded breaking change |
| Python | Add a CPython version within a month of its release; drop one at its end of life |
| Protocol targets | The current MCP specification, A2A on its SDK, Open Responses, AG-UI, ATIF, telemetry conventions pinned to a commit. A newer target is adopted with an upgrade guide |
| Benchmarks | A change to a pinned file voids re-reporting of the blocks that pin it; a test refuses a block whose pins name missing paths |

---

## 12. Out of scope

| Item | Why |
|---|---|
| A fifth form, or third-party forms | Extension is by executables, sources and derived forms the library owns |
| User-defined inline macros | Reuse is `call`; templates cover whole documents |
| Python methods as the routing layer; code inside JSON beyond JsonLogic | Routing stays checkable, drawable and synthesizable |
| In-process execution of model-written code | Syntax checks are not containment; code runs only in the sandbox |
| A model choosing roles, settings or bindings | Roles and settings come from operators and hosts |
| Teams across processes | Waits for a shared store (rows 1.2 and P7.2) |
| An own vector database | An optional backend, and only through the evidence gate |
| GUI, desktop, terminal and voice clients; browser and computer use | Product scope, not library scope |
| A plugin microkernel | Entry-point namespaces give extensibility at a fraction of the cost |
| Multi-tenant hosting, user management, billing | Belongs to applications built on the library |
| A TypeScript port | The HTTP and MCP surfaces cover non-Python callers |
| Gate code as JSON | Gates are code; their order, parameters and host gates are data |
| Definition files dropped into the installed package | User directories instead |
| Deprecated MCP features and transports | Removed by the current specification |

---

## 13. Open decisions

| # | Decision | Options | Default if undecided |
|---|---|---|---|
| 1 | When the event log becomes the default | With K3 at `shape` privacy for shared stores; or at 1.0 | With K3 |
| 2 | Whether K7 (`conversation` as a derived form) is wanted | Run the spike; or keep the native form | Closed 2026-12-16: the spike ran and the native form is kept |
| 3 | Release numbering | The mapping of Section 11; or 1.0 at the kernel | Section 11 |
| 4 | Whether saved 1.x documents exist outside the repository | Full converter; or fixtures and builder shapes only | Full converter |
| 5 | First sandbox backends | Subprocess and container first; or micro-VM first | Subprocess and container |
| 6 | What a tripwire hit stops | The whole tree; or the frame that read it | The whole tree |
| 7 | The measure for the evidence gate | Cost per solved task at equal success; or latency at equal success | Either, recorded with the run |
| 8 | MCP server authorization beyond a bearer token | OAuth in the second slice; or bearer behind a gateway | The second slice |
| 9 | Where full-text search runs | SQLite in the log projection; or the optional backend | SQLite |

---

## Appendix A: row index

Every identifier used by this roadmap or its predecessor, so a citation in code resolves.

| Rows | State |
|---|---|
| 0.1, 0.3, 0.4, 0.6 to 0.9, 0.11, 0.12, 0.15 | Done |
| 0.13, 0.16 | Retired into K2.6 and K3.5 (one result type, closed codes) |
| 0.14 | Retired: forms are closed (Section 12) |
| 0.17 | Retired into K2.2 and K6.2 (the namespaces the kernel keeps; the last private table goes with the builders) |
| 0.2, 0.5, 0.10, 0.18 | Section 6, Phase 0 |
| 1.3, 1.7, 1.13, 1.15 | Done |
| 1.5, 1.8, 1.14 | Retired into K3 (one async evaluator, persisted runs, one runner under a context) |
| 1.1, 1.2, 1.4, 1.6, 1.9 to 1.12, 1.16 to 1.18 | Section 6, Phase 1 |
| 2.1 to 2.8 | Section 6, Phase 2 |
| 3.1 to 3.12 | Section 6, Phase 3 |
| 4.1 to 4.4, 4.6 to 4.11 | Section 6, Phase 4 |
| 4.5 | Retired into K3.4, K4.1 and K4.3 (identity, depth, cancel, delivery, failure routing, dropped subtasks) |
| 5.1 to 5.9 | Section 6, Phase 5 |
| 6.1 to 6.10 | Section 6, Phase 6 |
| E0.1 to E0.3, E1.2, E3.1, E3.3 to E3.5, E4.3, E4.5, E4.8 | Done |
| E4.1, E4.4 | Done; what they built (the handler library, composition hooks) is removed by K2.6 |
| E1.1, E1.3, E2.1 to E2.4 | Retired into K2.1 and K2.2 (one body, one check path, one adapter, built-ins from sources) |
| E3.2, E4.7, E5.3 | Retired into K2.7 and K3 (frames only, resume) |
| E4.2 | Retired into K2.3 and K3.5 (every pattern a template) |
| E4.6 | Retired into K6.2 |
| E4.9 | Retired into K2.7 |
| E5.1, E5.2 | Retired into K3.6 |
| E6.1 | Section 7 |
| E6.2, E6.3, E6.4 | Retired into K5.3 and K5.4 (one compile target; the library as a source) |
| E7.1 to E7.3 | Retired into K3.4 and K3.5; concurrent simulation trials follow from `parallel` and row 1.6 |
| O1 to O5 | Section 6, Workstream O |
| P7.1, P7.4 | Done |
| P7.2, P7.3, P7.5 to P7.9 | Section 7 |
| K0.1 to K8.3 | Section 6, Track K |

---

## Appendix B: migration tables

### B.1 Agent results and settings

| Today | Target |
|---|---|
| `AgentResult.answer`, `status`, `reason`, `stop_reason` | `RunResult.answer` (`contract.answer_key`), `status` and `reason` from the terminal `result`; every stop reason maps to a reason code |
| `final_context` | `RunResult.outputs` holds the declared keys; the full context is read through the handle |
| `trace` | The event log by handle; the sugar builds a step and call summary into `detail.trace` |
| `structured_output`, `output_schema` | The sugar turns the model class into a schema option; the concluding `llm` state extracts against it, a primitive validates, a visit-bounded edge retries; `Agent.parsed(result)` returns the instance |
| `verification_fn` | A primitive called by a verify state with a retry edge |
| `reflect_every_n`, `auto_summarize_after` | An `llm` state gated by an expression over `visits` or the context length |
| `force_final_tool` | A template option: the conclusion routes through a `call` |
| `max_iterations`, `timeout_seconds` | The visit bound of the loop; `max_seconds` of the run |
| Model, temperature, token limit, history size, prompt cache, transition settings | Run settings on the context, with optional overrides on an `llm` state |
| `HumanInTheLoop` | The policy of the run: `call` enforces approval; an escalation is a `wait` or a primitive |
| Python callables passed as arguments | The sugar registers each as a primitive under a generated name and passes the name |

### B.2 The swarm

| `SwarmAgent` today | Template `agents.swarm` |
|---|---|
| A mapping of members and an entry member | Options `members: {name: {target, role}}` and `entry` |
| Run a member, read `next_agent`, run the next | A `call` with `choose` over the member names, in a loop; each frame pops before the next is pushed |
| Every member works on the original task; the handoff message (default: the previous answer), the previous agent and its answer travel with it | Declared inputs of every member call: `task`, `handoff_message`, `previous_agent`, `previous_answer`, `handoff_context` |
| Routing keys are never forwarded, and an echoed handoff message is not a new one | Routing keys are declared outputs, read once and dropped by `clear` on each hop |
| `handoff_context` is model-written and filtered | The frame input filter; it arrives as one input value and is never spread into keys |
| `max_handoffs` allowed; one more is a forced stop | A visit bound and a terminal `result` that is `failed` with the mapped reason |
| An unknown next member ends with no result | `choose` over a closed list ends `failed/unknown_target` and takes `on_failure` |
| Members own their models and tools | Each member wears a role |
| `current_agent` and `handoff_count` in the caller's memory | The same keys in the `metadata` buffer of the team memory |
| The handoff chain, traces and elapsed time in the final context | `detail` of the `RunResult` |

### B.3 Saved documents

| Saved document | Converter result |
|---|---|
| `fsm`, `strategy`, `procedure` envelope | 2.0 envelope; the body upgraded as a plain definition |
| A preset over a shipped pattern | A preset over the template of the same name, options carried over |
| A `workflow` of executable steps | A graph of `call` states with the same inputs and returns |
| A definition with roles | Roles kept; a role on a delegated call becomes a role on a frame call |
| A design session file | Upgraded with its artifact, versions kept |
| A hand-written `pattern` with handler bindings, or a `workflow` naming host callables | Refused, with one finding per name to register as a primitive first |

### B.4 Role frames

| Requirement | In the kernel |
|---|---|
| A role's environment for a child frame | The ambient role, kept beside the frame budgets, dropped in the one cleanup funnel |
| The child's result as an answer and a status | Terminal `result` and `contract.answer_key` |
| Approval inside the child | The `call` form, with the cancel token re-read after the ask |
| Driving a child that needs no user | The run loop drives a frame to its next suspension; who is asked follows from the suspension reason |
| Cancel | Leaves the child pushed and its record `running`; the next entry resumes it |
| Restore | Re-derive from the parent's call state; accept only an equal digest |

---

## Appendix C: references

**Design sources**

- Wang et al. *Perdura: The Model Decides, the Runtime Keeps State.* arXiv 2612.05288, December 2026. https://arxiv.org/abs/2612.05288
- Kumar. *The bitter lesson for agent memory.* Hatchery, 2 December 2026 (the vendor's own benchmark numbers).
- Anthropic Frontier Red Team. *Containing AI agents with honeytokens.* 3 December 2026 (results from the authors' own replayed evaluation).
- llm-d, distributed inference with prefix-cache aware routing and prefill and decode disaggregation: https://developers.redhat.com/articles/2025/10/07/master-kv-cache-aware-routing-llm-d-efficient-ai-inference
- txtai: https://github.com/neuml/txtai
- deepseek-harness: https://github.com/deepseek-ai/deepseek-harness
- NVIDIA Object-Oriented Agents: https://github.com/NVIDIA-NeMo/labs-OO-Agents

**Standards**

- MCP specification: https://modelcontextprotocol.io/specification/2026-07-28
- A2A specification: https://a2a-protocol.org/latest/specification/
- Open Responses specification: https://www.openresponses.org/specification/2026-04-24
- OpenTelemetry GenAI semantic conventions: https://github.com/open-telemetry/semantic-conventions-genai
- ATIF in Harbor: https://github.com/laude-institute/harbor
- AG-UI protocol: https://pypi.org/project/ag-ui-protocol/
- RFC 6902, JSON Patch: https://www.rfc-editor.org/rfc/rfc6902

**Prior art (Section 7)**

1. Zhang, Liu, Xiao. *MetaAgent: Automatically Constructing Multi-Agent Systems Based on Finite State Machines.* ICML 2025. https://proceedings.mlr.press/v267/zhang25bc.html
2. Wu et al. *StateFlow: Enhancing LLM Task-Solving through State-Driven Workflows.* NeurIPS 2024 Workshops. https://mlanthology.org/neuripsw/2024/wu2024neuripsw-stateflow
3. Gao et al. *FlowReasoner: Reinforcing Query-Level Meta-Agents.* 2025. https://github.com/sail-sg/FlowReasoner
4. *Lean4Agent: Formal Modeling and Verification for Agent Workflow and Trajectory.* arXiv 2606.06523. https://arxiv.org/html/2606.06523v1
5. *Guardians: static verification for AI agent workflows.* https://github.com/metareflection/guardians
6. Zhang et al. *Agentic Plan Caching.* NeurIPS 2025. https://arxiv.org/pdf/2506.14852v2
7. Wang et al. *Agent Workflow Memory.* ICML 2025. https://arxiv.org/pdf/2409.07429
8. *WISE-Flow.* arXiv 2601.08158. https://arxiv.org/html/2601.08158
9. *GRASP: Gated Regression-Aware Skill Proposer.* arXiv 2605.29668. https://arxiv.org/pdf/2605.29668
10. *Self-Healing Harness for Runtime Oversight of Agent Self-Modification.* arXiv 2609.24130. https://arxiv.org/pdf/2609.24130
11. *CoDial: Interpretable Task-Oriented Dialogue Systems Through Dialogue Flow Alignment.* arXiv 2506.02264. https://arxiv.org/pdf/2506.02264
12. *On Evaluating and Improving Conversational Agents in Production.* arXiv 2609.32092. https://arxiv.org/html/2609.32092