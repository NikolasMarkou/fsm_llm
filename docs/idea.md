# FSM-LLM: vision

**A language for LLM programs in which the model does the language and a graph does the control. The program is a graph, the function is an executable, and everything else is a library written in that language.**

## 1. The split

An LLM is good at reading and writing text and poor at keeping a process on course. FSM-LLM separates the two jobs:

- **The model** extracts structured data from text and writes text. It never invents a destination.
- **The graph** holds the state, the data and the routing. Routing is a pure expression over data, so it is deterministic, testable and checkable before anything runs.

The model takes part in routing in one bounded way: it picks from a closed set the graph offers. When several transitions pass at the same lowest priority, the author has left a tie on purpose, and a classifier chooses among exactly those targets or stays. The same rule holds for `call` with `choose` (a name from a closed list) and for tools offered to an `llm` state. The graph decides what is possible; the model decides only among what the graph allows.

A conversational turn is the smallest example: Pass 1 extracts data from the user's message into the context, the graph picks the transition (asking the model only on a tie), Pass 2 writes the reply from the state the turn landed in.

## 2. The program is a graph, and a graph is a value

A program is a JSON document of states and transitions. Because it is plain data it can be validated, drawn, hashed, versioned, patched, passed as an input and returned as a result. Code is data.

Every state has the same shape:

| Field | Meaning |
|---|---|
| `set`, `clear` | Bind and drop context keys on entry (`let`) |
| one form, or none | What the state does; a state with no form only binds and routes |
| `transitions` | JsonLogic conditions over the context, ranked by priority (`cond`); a tie goes to a classifier |
| `result` | On a terminal state: the status and reason of the run |

The context is the environment. A callee sees only its declared inputs and returns only its declared outputs.

## 3. The forms

A small closed set of forms carries every effect. Expressions and macros are pure.

| Form | Does |
|---|---|
| `conversation` | One turn with a person: extract, route, reply |
| `llm` | One model call, optionally offering executables as tools |
| `call` | Apply one executable |
| `parallel` | Apply many, join once |
| `wait` | Suspend until a notice or a deadline |

Every form writes one record `{status, reason, value}`. Failure is a value that a transition routes, never an exception across states.

## 4. Executables: one namespace

Anything callable is an executable: a name, a contract and a body. The body is Python (a primitive: a tool, an MCP tool, a remote agent) or a graph (a compound: an agent, a workflow, a strategy). A model, a graph and a host see the same names, contracts and allow-lists, so a tool list can hold a search function, a workflow and another agent alike.

## 5. `apply`, `eval` and continuations

- `call` on a name is **apply**: run the primitive, or push a frame for the graph.
- `call` on a graph value is **eval**: the one place data becomes code, and it passes a policy gate first. A model can write a graph; the system checks it, then runs it.
- A run can **suspend** and resume: its stack and contexts live in the event log, so a wait, an approval or a restart is the same thing.
- Runs exchange **notices**; a tree of runs shares one budget, one memory and one cancel token. Teams and swarms need no extra form.

## 6. The library is written in the language

Agents (ReAct, Reflexion, plan and execute, debate, swarm), workflows, reasoning strategies, synthesis and the meta-builder are documents plus primitives. Templates and derived forms are macros: expanded at load, before the checker, never at run time. One evaluator runs all of it.

| Lisp | FSM-LLM |
|---|---|
| S-expression | Graph (JSON) |
| Special form | State form |
| `cond`, `let` | Transitions, `set` |
| Function | Executable |
| `apply`, `eval` | `call` by name, `call` on a graph value |
| Macro | Template, derived form |
| Continuation | Handle in the event log |
| Standard library | Agents, workflows, reasoning, synthesis, meta |

## 7. Laws

1. Routing is JsonLogic. The model chooses only from a closed set the graph offers: a tie at the lowest priority, a `choose` list, an offered tool.
2. One evaluator. No package outside the engine loops over states or holds a stack.
3. One namespace for tools and graphs.
4. Data becomes code only through the policy gate.
5. Effects live only in forms and primitives.
6. Text from a model, a document or another run is data, never instruction.
7. A role is a claim; authority lives in host code. Approval is enforced in `call` and fails closed.
8. Nothing is added to the language without deleting what it replaces.

## 8. What this buys

A program an LLM can run is also a program an LLM can write, a checker can verify, a human can read as a diagram, and a process can stop and resume. Small kernel, large library, one way to do each thing.