# Agents in an FSM: roles per phase

> Covers FSM-LLM v0.16.0

A role is a declarative, checkable property of one phase of a finite state machine (FSM): who speaks (a persona and instructions), on which model, with which tools, behind which approval, inside which budget. With roles an FSM is a verified graph of agents: the graph is the control flow, each phase wears a role, and the checks that already judge the graph (the loader, the validator, `check_fsm`) judge the roles too. This page is the design record: the vocabulary, what a role means on each kind of state, what is built, what is designed and left unbuilt (frame-bound role agents, Tier C) with its entry criteria, what is out of scope and why, the naming, and proposed roadmap rows for the owner to accept or change.

**Status.** Built: the role table, the field `State.role`, schema version 4.4, Tier A (a role on a `conversation` state, and on an `llm` state: its persona and instructions are a `<role>` section of its one call and its `model` serves it), the host `RoleCatalog`, the static checks, the model-origin refusals, the log label, the graph marks, the monitor (`--roles FILE`) and operator-enabled role authoring in the builders. A role on a call to a TOOL is served (its `tools` bound the name and its `approval` is asked). Role frames (plan b437dce8 step 12, D-028): a role on a `call` state whose target is a frame is the ambient role of the pushed frame. Removed: Tier B (a role on a `call` state that ran a delegated pattern), with delegated mode (plan 984b4c50). Designed and not built: Tier C, the conversational and resumable part. The role operations of the design chat have not been measured against a live model. A difference between this page and the code is a defect of the page.

## The idea in one paragraph

An agent reaches an FSM state through a `call` state: a frame (an FSM body pushed on the stack) or, with `spawn`, a run of its own. Without roles no state carries its own persona, model, tools, approval or budget, so a debate or a maker and checker could not give each phase its own model inside one conversation. A role closes that gap with one optional field on a state and one table on the definition. There is no new state kind: a state kind costs an enum member, a spec, a config model, an executor and several tables, and a role is a property of a phase, not a kind of phase. Whether a role runs interactively or autonomously is never a field: it follows from the called target (a target that claims the `conversational` capability is interactive).

## The vocabulary

A definition may carry a table `roles` of name to role, and any state may name one entry with `role`:

```text
roles:  { <role name>: Role }
state:  role: "<role name>"
Role:   persona, instructions, model, tools, approval, context_scope, max_seconds
```

A role holds names and operator text only. Nothing in it runs code or reaches a provider by itself:

- `persona` and `instructions` are operator text, capped like state text, and listed with the other text keys the executable verifier judges.
- `model` is a connection name, never a model id. The name pattern refuses `/` and `:`, so a provider id such as `ollama_chat/some-model` cannot be written there. A bare model string could not reach a custom `api_base` or a local server anyway; the host owns the connection.
- `tools` are tool names. `approval` is the name of an approval object. `context_scope` is the same type a state already takes. `max_seconds` is a finite number above zero.

The host gives the objects behind the names in a `RoleCatalog`, passed as `API(roles=...)`: connections by name (an interface, or a factory called once, lazily), a `ToolRegistry` that is the superset of tools, and approvals by name (host-built `HumanInTheLoop` objects). A role that needs only `persona`, `instructions` or `context_scope` needs no catalog, so the monitor and the `fsm-llm` command line keep running such definitions.

The approval mode of a catalog entry is derived from the host object, never declared beside it: a policy set means `policy`, a callback and no policy means `flagged`, and neither (an object that can approve nothing) or no entry at all means `none`. A declared mode could disagree with the object and a check would trust the claim, so there is none. No mode `all` exists, because no static check can prove that a predicate approves every call; a `policy` approval is reported as decided by the host, never as proof of cover.

A role is a claim and never authorizes anything. No approval grant, callback, credential or model id with credentials appears in a definition. The catalog is where authority lives, and it is host code.

## Writing roles

Three definitions, each loadable as shown. The first is Tier A: two phases of one conversation, each on its own connection. The names `cheap` and `strong` are connections the host gives in a `RoleCatalog`; the definition loads without it, and an `API` built without it refuses the definition and names the missing connection.

```json
{
  "name": "DraftThenReview",
  "description": "A draft by a quick model, then a review by a stronger one",
  "initial_state": "draft",
  "roles": {
    "drafter": {
      "persona": "A quick drafter who writes plain, short sentences",
      "model": "cheap"
    },
    "reviewer": {
      "persona": "A strict reviewer",
      "instructions": "Name the weakest point of the draft, then give the improved note.",
      "model": "strong",
      "context_scope": {
        "read_keys": [
          "topic",
          "draft_text"
        ]
      }
    }
  },
  "states": {
    "draft": {
      "id": "draft",
      "description": "Write the first draft",
      "purpose": "Get a topic and write a draft",
      "role": "drafter",
      "extraction_instructions": "Extract topic, and draft_ready as true when the user asks for a review.",
      "response_instructions": "Write the draft of the note on the topic.",
      "transitions": [
        {
          "target_state": "review",
          "description": "The user asks for a review",
          "conditions": [
            {
              "description": "A topic is known and a review is asked for",
              "requires_context_keys": [
                "topic",
                "draft_ready"
              ],
              "logic": {
                "and": [
                  {
                    "has_context": "topic"
                  },
                  {
                    "==": [
                      {
                        "var": "draft_ready"
                      },
                      true
                    ]
                  }
                ]
              }
            }
          ]
        }
      ]
    },
    "review": {
      "id": "review",
      "description": "Review the draft",
      "purpose": "Review and improve the draft",
      "role": "reviewer",
      "response_instructions": "Review the draft above as your role says."
    }
  }
}
```

The second needs no catalog at all: a role with only `persona`, `instructions` or `context_scope` is plain text, so `fsm-llm`, the monitor and a bare `API` run it as it is.

```json
{
  "name": "SupportDesk",
  "description": "One greeter and one specialist, each with its own voice",
  "initial_state": "greet",
  "roles": {
    "host": {
      "persona": "A warm receptionist"
    },
    "billing": {
      "persona": "A precise billing clerk",
      "instructions": "Quote amounts exactly."
    }
  },
  "states": {
    "greet": {
      "id": "greet",
      "description": "Greet and sort the request",
      "purpose": "Find out what the user needs",
      "role": "host",
      "extraction_instructions": "Extract topic: billing when the user asks about an invoice.",
      "response_instructions": "Greet the user and ask what they need.",
      "transitions": [
        {
          "target_state": "billing",
          "description": "The user asks about billing",
          "conditions": [
            {
              "description": "The topic is billing",
              "requires_context_keys": [
                "topic"
              ],
              "logic": {
                "==": [
                  {
                    "var": "topic"
                  },
                  "billing"
                ]
              }
            }
          ]
        }
      ]
    },
    "billing": {
      "id": "billing",
      "description": "Answer a billing question",
      "purpose": "Answer the billing question",
      "role": "billing",
      "response_instructions": "Answer the billing question."
    }
  }
}
```

The third reading, Tier B (a `call` state that wears a role and runs a delegated pattern as that role), was built and then removed with delegated mode (plan 984b4c50, D-003): nothing runs a code-backed pattern from a `call` state any more and a `call` to a pattern with no frame program ends `failed/push_failed` in Pass 1. Role frames replace it (plan b437dce8 step 12, D-028): the role of a `call` state whose target is a FRAME is the ambient role of the pushed frame (the section "Role frames" below). A role on a call to a code-backed pattern is refused (`MissingExecutorError` with `missing="role_target"` at `API` construction when a declared target resolves as a pattern); a role on a call to a TOOL is served by `settle` (its `tools` bound the name, its `approval` is asked in addition; see "What a role means on each kind of state").

## What a role means on each kind of state

One field, one reading per kind. The reading is looked up through one hook on the state kind specification (`role_fields`), never through `state.<field>` tests.

| Field | On a `conversation` state (Tier A) | On a `call` state |
| --- | --- | --- |
| `persona` | Added to the Pass 2 prompt in a role section after the state context [1] | The persona of the pushed frame or the spawned run |
| `instructions` | Same role section as the persona | The instructions of the pushed frame or the spawned run |
| `model` | Connection name; its interface serves the extraction and reply calls of that state [2] | The default connection of the pushed frame or the spawned run |
| `tools` | Not taken: refused at load | Narrows the tool names the frame or the run resolves |
| `approval` | Not taken: refused at load | A host approver asked in addition for a tool call inside the frame or the run |
| `context_scope` | Intersected with the state's own `context_scope` [5] | Not taken: refused at load |
| `max_seconds` | Not taken: refused at load | Makes the frame's budget smaller; for a spawned run, an upper bound of each leg |

The role fields of a `call` state are read by role frames (the section below): a call to a frame pushes it with the ambient role. A call to a tool under a role is applied in place: the `tools` of the role bound the name (off the list is `failed/unknown_target`) and its `approval` is asked in addition to the API's approver (a tool makes no model call, so persona, instructions and model give nothing). `API` construction refuses a role on a call whose declared target resolves as a code-backed pattern (`MissingExecutorError`, `missing="role_target"`). If the state also has `response_instructions`, the reply it speaks itself is served by the conversation's own interface with no role section, exactly as for a state with no role.

On a `synthesize` state a role is refused at load: it owns its compile, so a role there would be a claim that does nothing. An `llm` state takes `persona`, `instructions`, `model`, `tools` and `context_scope`: its persona and instructions are a `<role>` section of its one call (the same tags Pass 2 renders), its `model` is the connection that serves that call, its `tools` are its `functions` intersected with the role (the executables the model may be offered; a role that offers none of them refuses the turn), and its `context_scope` intersects the state's own to scope the `functions` expression. A `parallel` state and a `wait` state wear none themselves; a branch of a `parallel` state names its own (a tool branch narrows the name it may apply by the role's `tools` and asks its `approval` in addition to the API's; a run branch wears it through the `Runner`, see "A role on a run"). A role used by two kinds may set only the fields both take; the loader names the field the other kind does not take.

1. Pass 1 prompts are unchanged: before roles the persona was read in Pass 2 only, and the role keeps that. The FSM `<persona>` section keeps its place in the stable prefix of the prompt; the role text goes after the state context, so a conversation whose states wear different roles still shares one prefix.
2. The classifier and the tie-break keep the conversation's own interface unless a classification entry names its own model, as before. A role never routes classification, so the classifier may run on a different model than the phase.
5. The effective read scope is the intersection of the state's and the role's `read_keys` when both are set, else whichever is set: a role can narrow what a state shows and never widen it. An empty list counts as not set, as it does on a state, and two lists with no key in common give an empty read set (the prompts then see no key). `write_keys` stays advisory and intersects the same way (nothing reads it at run time).

## The host catalog and where a definition is refused

A definition that needs a catalog and has none, or that names a connection, tool or approval the catalog lacks, is refused with `MissingExecutorError` (a `ValueError` too) where a definition enters an `API`: at construction, at `push_fsm`, and for the frames of `fork` and `resume`. The error names the role and what is missing. A flagged role tool with no approval, and a role on a `call` state whose declared target resolves as a code-backed pattern, are refused there as well.

Static findings come from `check_fsm` and `check_executable` when they are given a catalog (a live `RoleCatalog` or a names-only facts object, below). Core reads the catalog through a duck-typed `facts()` and imports nothing above it:

- Errors: an unknown connection, an unknown tool, an unknown approval, a flagged tool with no approval on the role, and an approval on a role that lists no `tools`.
- Warnings: a tool that is not annotated read-only and that no approval gates (an unannotated tool is worded as unannotated, not as side-effecting); a role holding an open-world tool whose returned key a later role holding a side-effecting tool takes as a declared input (the taint rule, direct edges only, a named limit); a role no state uses.

The facts type carries names and plain flags only (connection names, per tool `requires_approval`, `read_only` and `open_world`, per approval its derived mode). The monitor and the builders hold facts and never a live connection, tool or approval object.

For an executable envelope, the claim `requires.tools` must list every role tool in every origin, because tools named by a role would otherwise bypass the claim check.

## Schema 4.4 and identity

Every new field has a version-4.4 row in the field registry and the default version moves to 4.4 in the same change. A definition with no role produces byte-identical model requests, an identical `fsm_id`, identical snapshots and identical event-log lines. One documented exception: a file that declares `"version": "4.3"` explicitly sits below the new default, so the version enters the hash and its `fsm_id` moves once. The remedy is `fsm-llm-validate --upgrade`, which rewrites the version to the default and restores the old id. Sessions, logs and library entries keyed on the old id of such a file no longer match until it is upgraded; the changelog records this as a breaking change.

## Tier A: the conversation-state overlay

A role on a `conversation` state makes that state speak as the role. What is built:

- One holder of the model interface (the message pipeline) gains two lookups: the role of a state, read from the instance's own definition, and the interface for a state, which is the conversation's interface when the state has no role or the role names no model, else the catalog connection. Field extraction, bulk extraction, the Ollama memo gate (it reads the same interface as the call it gates), the Pass 2 reply, its stream and the greeting go through the lookup. Classification, the tie-break and the completion executor keep the conversation's interface.
- A role section in Pass 2, after the final state context, sanitized as the persona is, present only when the role sets persona or instructions. A state with no role adds no section, not even an empty one.
- The effective context scope is computed in the one scoping helper and never copied to a caller.
- A terminal state with a role applies it to the final reply. A pushed child uses its own `roles` table, never the parent's, even for a name both tables hold; the greeting of the child uses it.
- The role connections count toward the catalog's own usage report. The API's own meter is unchanged: one meter per interface object is the existing rule, and the catalog reports its own.

Tier A re-resolves names against the live catalog on every turn. A catalog edited between a crash and `resume` is therefore picked up at once; this is documented behaviour, not a defect.

## A role on a run (`spawn` and `parallel` branches)

A role also serves a child that is a run of its own (plan b437dce8 step 13): a `call` state with `spawn: true` that wears a role, and a branch of a `parallel` state that names one with `role`. The run wears the role as a frame does: persona and instructions in the Pass-2 prompt of its states that have no role of their own, `model` as its default connection, `tools` narrowing what it resolves, `approval` asked in addition to its own approver, `max_seconds` as an upper bound of each of its legs. The connection and the approval are resolved in the catalog of the SPAWNING executable (`GraphExecutable(roles=)`), not in the child's. The `Runner` reads the role from the spawner's definition at the spawn and again after a restart, and composes it with the role the spawner itself wears, so a run spawned by a role run is never wider than it. A role on a spawn or branch of a state inside a pushed frame, and a spawn from inside a pushed role frame, end `failed/push_failed`.

## Tier B: removed, and role frames

Tier B ran a `pattern` target of a `call` state as the role, on a worker thread of a run host, with the role's connection, tool subset, approval and narrowed budget. It was part of delegated mode and was removed with it (plan 984b4c50, D-003): the launcher, the poll and the run events of a call are gone, and a role on a `call` to a code-backed pattern is refused (at construction, `MissingExecutorError`). A role on a call to a TOOL is served by `settle`: its `tools` bound the name (off the list is `failed/unknown_target`) and its `approval` is asked in addition to the API's; persona, instructions, model and `max_seconds` give a tool nothing. A role on a call to a FRAME is served by role frames (below). `ToolRegistry.subset(names)` stays on the tool layer: it returns a registry of the same wrapper class holding only the named tools (an unknown name is `ToolNotFoundError`), built through a protected `_empty_like()` that each wrapper overrides to carry its settings. A role served by a frame (Tier C) is the way back, and its entry criteria are below.

## A pattern as a `call` target

A configured `Agent` is a target of a `call` state. Host code registers it in the registry it
gives the `API`, and the pattern's own FSM runs as a frame of the parent's stack:

```python
from fsm_llm import API
from fsm_llm.agents import Agent
from fsm_llm.engine.executables import ExecutableRegistry

researcher = Agent("react", tools, llm_interface=llm)
registry = ExecutableRegistry()
registry.register(researcher.as_executable("researcher"))
api = API.from_definition(host, llm_interface=llm, targets=registry)
```

The state names it like any other target, `{"target": "researcher", "inputs": ["task"],
"returns": {"findings": "answer"}, "on_failure": "gave_up"}`. The frame gives the status,
reason and answer of `researcher.run(task)`, because one builder makes both: the same
definition, private steps, host callables, approver, upkeep before each step and verdict.
`returns` may read `answer` and any public output of the run; it is merged only on `ok`. The
final record also holds the answer as `value`, cut like a tool's value.

Every shipped pattern file works this way. A preset takes its template inputs (`code` and
`language` for `code-review`). A bare built-in id stays refused (`push_failed`): nothing has
bound its tools or callables.

What the frame takes from the parent, and what is refused:

- The frame speaks on the parent's interface. An agent built with a different
  `llm_interface` is refused at the push; one built with `model`, `temperature` or
  `max_tokens` and no interface is refused at `as_executable`.
- A flagged tool is asked of the agent's own `hitl`. A parent `API(approver=)` that is not
  that object refuses the call (`approval_required`), so a frame never weakens a host's policy.
- History size, handlers, event log, context and the other settings of a run's own `API` are
  the parent's: an agent that sets one is refused at `as_executable`.
- The step ceiling and `timeout_seconds` bound the frame; the call's `max_steps` and
  `max_seconds` may only narrow them.
- The dwell rule of `Agent.run` (`needs_user_input` after steps that change nothing) is not
  applied to a frame: such a run ends at its step ceiling (`budget_spent`).
- A program lives in memory. A frame left open across a restart, a `resume`, a `fork` or a
  `detach` ends `failed/run_lost` and is not run on, whatever the new host serves under the id.
- A call passes the pattern's declared inputs and nothing else: `initial_context` is refused
  (`push_failed`). The executable is a call target only; its `run` is refused.
- The parent's handlers run on the frame's turns, as on any child. A handler that writes a key
  the pattern reads changes its result.
- A model outage in a turn of the frame is the call kind's rule, not `Agent.run`'s: the turn is
  rolled back and the error reaches the parent's caller, who may retry it. `Agent.run` returns
  `failed/provider_error`.

## Where roles are refused: model-written definitions

A model-written definition may never carry a role. Synthesis gate G5 refuses a `roles` table (code `roles-set`) and a state role (code `role-set`), and the executable verifier refuses both at `origin="model"`. This is explicit on purpose: the gates compute their unknown keys from the model fields, so a new field would otherwise be accepted by name. A test lists every field of the definition, the state and the role as allowed or refused for model origin and fails on any field it does not list, so the next added field cannot slip past.

The meta-builder is not in this regime. The builders are tools an operator drives, they already write `persona`, and the operator gate described below enables roles for them. The model-origin refusals stay exactly as they are, and a regression test checks that a roles document written by a builder still fails G5 and the verifier at model origin.

## Observability

- The graph export carries each node's `kind` and `role`; the mermaid, dot and ASCII renderings mark a role only when one is set, so every existing rendering is byte-identical.
- `llm/request` events carry the role name as a label only when a role scope is set (a label never an input of any decision). The label says who, where the existing `purpose` label says why; the closed `purpose` vocabulary and its wire strings are not changed. The label is added to the field set that the shape privacy level keeps, so it survives in a shape-level log.
- `executable/resolve` carries the role name and a role digest (the canonical sha256 of the role's name and non-null fields, one way: never the role text), so a log shows which role a resolved call wore (no producer writes it with a role since Tier B was removed; the fields stay declared). Both fields are absent for a call with no role, and both are in the shape-level allow-list.
- Usage folds by role name from the log (`by_role`), and `RoleCatalog.usage()` reports one count per distinct built interface object. Two states wearing one role share one digest and one usage bucket.
- The outage watch of `settle` counts errors on role connections as it does for the API's own interface.

## The role file

The monitor (`--roles FILE`) and the builders (`--role-catalog FILE`) read one data-only JSON format, defined once in `fsm_llm.core.verify.role_file`. It names a catalog without holding one: no connection, tool body or approval object, and no key.

```json
{
  "connections": {
    "fast": {"model": "ollama_chat/qwen3.5:4b", "temperature": 0.2, "max_tokens": 800,
             "api_base": "http://localhost:11434", "api_key_env": "MY_PROVIDER_KEY"},
    "strong": {"model": "anthropic/claude-sonnet-4-20250514"}
  },
  "tools": {"search": {"requires_approval": false, "read_only": true, "open_world": true}},
  "approvals": {"asks": "flagged"}
}
```

**Trust.** A role file is operator configuration, as trusted as the process environment and the command line. It names WHICH environment variable carries a connection's key (`api_key_env`: any variable name that is not itself shaped like a credential, so it can name a variable that holds a key meant for another service) and WHERE to send the requests (`api_base`: any `http` or `https` URL, a plain `http` host included), and the monitor sends the value of that variable to that host as the connection's API key. Nothing in the format can limit this, so never load a role file from another party, and pass `--roles` and `--role-catalog` only a path you typed yourself (never a path taken from a request, a message or a model reply; no route of the monitor takes one). Known limit: a connection with `api_base` and no `api_key_env` has no key of its own, and litellm's OpenAI-compatible path then falls back to the process's `OPENAI_API_KEY` and sends it to that `api_base` (litellm `main.py`, `api_key or litellm.api_key or litellm.openai_key or get_secret("OPENAI_API_KEY")`); name a variable with `api_key_env` for every connection that has an `api_base`, or leave `OPENAI_API_KEY` unset in the monitor's environment.

- Every top-level key is optional and any other key is refused. A connection name, an approval name and a tool name follow the same rules as in a `Role` (a connection name is not a provider model id: no `/` or `:`).
- A connection record has a required `model` (one token, at most 200 characters) and the optional `temperature` (0 to 2), `max_tokens` (1 to 1,000,000), `api_base` (an `http` or `https` URL with a host and no user, password, query or fragment) and `api_key_env` (the NAME of the environment variable that holds the key). The builders read the connection names only; the monitor builds its interfaces from the records.
- A tool entry has a required `requires_approval` (an omitted gate is never read as "no gate") and the optional `read_only` and `open_world` (a boolean or null, default null: unannotated). Tool entries are for checking only; a file carries no tool body. An approval is one of `flagged`, `policy` and `none`, also for checking only; what a consumer can serve of them is its own rule (the monitor serves none that asks a human).
- A key is never in the file. A field whose name looks like a credential (`api_key`, `key`, `token`, `password`, `secret` and their forms) is refused at any level, as is an unknown field, and a value that has the shape of a credential in `api_key_env`, or a `model` that starts with a published vendor key prefix. The shape judge is not applied to `model` and `api_base`, because it flags real provider ids; a key pasted into the path of an `api_base` is not detected, and the file is operator-written.
- The file is read as UTF-8, at most 256 KiB, refusing a duplicate key at any depth, `NaN` and infinite numbers, and a document nested more than 16 levels deep (an iterative check of the parsed document, so every Python gives the same line). Every refusal is one `ValueError` that names the part and the rule, never a value or the path.

In code, `RoleFacts.from_json(path)` reads the names (connections, tools with flags, approvals) as the same frozen plain data `RoleCatalog.facts()` gives (`RoleFacts.from_catalog(catalog)`, `RoleFacts.from_dict(data)`), and `read_role_file(path)` also returns the connection records. A `RoleFacts` stands wherever a catalog does in `check_fsm(catalog=)`, `check_executable(catalog=)` and `save_fsm(catalog=)`, with the same report as the catalog it was read from; `save_fsm(catalog=)` refuses an FSM whose role the catalog cannot back, and saves exactly as before when no catalog is given.

## The monitor

The monitor is a service that must hold no code from a request, so its catalog is data only.

- `fsm-llm-monitor --roles FILE` attaches a catalog read from a JSON file in the format of [The role file](#the-role-file): connection name to `{model, temperature, max_tokens, api_base, api_key_env}`, the key given by the name of an environment variable and never inline (an inline key is refused). Tools in this catalog are stubs only and approvals are none or deny. A full catalog with real tools and approvals comes only from a Python host through `attach_roles` or `API(roles=)`. The file is validated before the server starts, like `--library`.
- Persona-only roles launch with no file. A role that names a connection launches when the file serves it. A role that needs a missing catalog is refused with a role-aware message that names the role, the connection and the flag.
- A `call` state runs in the chat entry points only when they are given a registry (`--executables` or `--library`); without one it is refused with its existing text, and a `call` state that wears a role is refused as a call and names the role.
- No new route is added. Roles ride the capabilities and info routes (names only), the visualize body (`role` on each node and the role table inside `fsm`), and the `data` of events. Launch, validate and library save check against the catalog facts.
- Views show the role of the current state, a Roles tab in the Visualizer, the connection names of the catalog in Settings, a per-role usage line on the event log head when the log holds role calls, and a role pill on the graph node that emits no bytes when no role is set, so a role-free drawing is unchanged. Usage is counted once per role call, de-duplicated by interface object.

The monitor documentation is in the [monitor README](https://github.com/NikolasMarkou/fsm_llm/blob/main/src/fsm_llm/monitor/README.md) and the [command line page](cli.md); there is no separate monitor page.

## The builders

Roles are authored by an operator through the builders, never by a model reply.

- The gate is a constructor argument or server configuration: `--allow-roles` (persona, instructions and scope only) and `--role-catalog FILE` (the same file, read for names only: connections, tools with their flags, approvals; implies the first) on `fsm-llm-meta`, and the monitor's own `--roles FILE` for the Builder page. A request field never enables roles. With roles off, every builder prompt, schema, response format and output is byte-identical to what it was.
- The model proposes roles; code validates them. Role names are identifiers, `model` must be a member of the facts' connections and is an `enum` in the response schema, text is capped and control characters are refused, the context keys go through the existing key check, and a build holds a small fixed maximum of roles. An unused role is a repairable warning.
- The same facts reach every `check_fsm` call of the builder (the judge, the repair loop and the design chat), so the repair text and the judge never disagree. A library save checks against the facts too. `--strict` fails a build with any role warning, as it does for any warning.
- The design chat gains four operations (add, update and remove a role, and set a state's role); removing a role clears it from the states that use it. With roles off the operation list and its response format are the old ones, byte for byte. The saved design, undo and redo, the diff (an area `role`), the show view and the Builder page carry roles. The role operations have not been measured against a live model; the measured limits of the design chat apply to the six original operations only.
- The builders do not author a `call` state that wears a role: a model-written role can sit on a `conversation` state only. A `call` state with a role is written by hand or in an FSM file, checked by `check_fsm(catalog=)` and run by a Python host or `fsm-llm-run`. A later design could let the model choose a `target` from an `enum` of the pattern ids the operator allowed and name a role, with code writing the result key and the winning edge to `on_failure` for the failed and aborted statuses (the closed `when` grammar cannot express that edge, and the model must not write it); it is not built.
- Workflow and agent builds are unchanged: an agent build is a preset, a role is applied by a caller's `call` state to the target, and the model-origin refusals judge the document as before.

## Role frames (built)

A `call` state that wears a role and whose target is a frame (a graph executable, a built-in pattern with a frame program, a configured agent frame) pushes the frame with an AMBIENT role (plan b437dce8 step 12, D-028). The role is read from the parent's own call state and roles table at the push and again at `fork` and `resume`; the call record, a snapshot and the log never carry it, and a child never reads its parent's `roles` table.

| Role field | In the pushed frame |
|---|---|
| `persona`, `instructions` | A `<role>` section of the Pass-2 prompt of each `conversation` state of the frame that wears no role of its own (the greeting too) |
| `model` | The default connection of the frame, from the host `RoleCatalog`, for the extraction and reply calls of its conversation states and the model turn of its `llm` states (never the classifier, never the tie-break); a state with a role of its own keeps its own persona, instructions and connection and takes only what it leaves unset |
| `tools` | The tool names the frame resolves (omitted keeps the host binding, `[]` gives none); roles nested through frames intersect, and a `call` with no role inside a role frame hands the role on, so a frame is never wider than the one that made it. Frame targets are not narrowed |
| `approval` | A catalog approval, asked in addition to `API(approver=)` (or a program frame's own approver) and to the approvals of the role frames around the call: a tool applied inside the frame runs only when every one of them lets it run, on the same inputs. A role never replaces or loosens an approver. Inside a configured agent's frame it is asked whether or not the agent has a `hitl` of its own, but its yes never grants a flagged tool of an agent with no approver, it is not asked about the agent's own private steps that run no tool, and a private step that runs the agent's tools by itself (`native_fc`, `plan_execute`, `rewoo`, orchestrator workers) is refused `approval_required` under a role approval with a policy, which could not see those calls. A role's `tools` bound the agent's host tools the same way: its private steps stay, and a step that runs tools by itself stays only when the role names all of them |
| `max_seconds` | A frame budget that is the smaller of the call's own and the role's, never larger |
| `context_scope` | Refused on a `call`, as before |

The role is a claim and the catalog is the authority: an ambient role grants nothing, names no tool the host lacks (`API` construction refuses it) and a role the catalog cannot serve ends the call `failed/push_failed`. A cancel while a human is asked leaves the child pushed and its call record `running` with no marker, and the next entry asks again (the Tier B limit "a cancel after approval still runs the tool" does not hold). The model calls of the frame (a conversation state, an `llm` state, a greeting) carry the ambient role name as the `role` label of `llm/request`.

## Tier C: frame-bound, conversational, resumable role agents (designed, not built)

Tier C would let a `call` state run a conversational pattern as a frame under a role: the user talks to the agent through the normal `converse` path, the agent keeps its own history, the run resumes after a crash, and the artifact returns through `returns`. It is the role-bearing form of the roadmap row E4.7 (frame-scoped handler bindings). It is not built because it needs a larger set of changes than roles themselves, each with its own risk, and an earlier decision already dropped frame agents for size. The design below is what the first correct version needs.

**Handler scope: a tagged wrapper on the one handler system.** Frame handlers are registered on the single `HandlerSystem` of the `API`, each wrapped by a handler whose `should_execute` returns true only when the context's `_conversation_id` equals the frame's id and the inner handler agrees. That id is seeded into the instance context before the start handlers run and is a reserved key. The wrapper keeps priority interleaving, error mode, the timeout and straggler cap and the event-log handler records, with no change to the dispatch bridge. A second handler system dispatched after the global one would break each of those and the duck-typed signature, so it is rejected. This needs `HandlerSystem.unregister_handler` (copy on write under the registration lock; none exists) and detaching from the one teardown funnel `_cleanup_conversation_resources`, which end, a failed start, a rolled-back push and an abandoned restore all use. Attach happens in the locked region of the start path. While a frame lives, the system's handler list includes its handlers. A frame environment carries an `inherit_global` flag, default inheriting, because API-wide handlers already fire on pushed frames and the reasoning engine's pruner and tracer rely on it; the new work is isolation of colliding state ids (`think`, `act`), not the existence of handlers.

**A lazy environment on the resolved target.** `resolve_target` is called three times per call (the Pass 1 decision and two sites in `settle`), so an environment built there would be built repeatedly and leak. The resolved target gains a trailing environment that is a lazy factory or a spec, never live resources. The environment lives in a dict on the manager next to the turn budgets, written under the manager lock with the instance, read without a lock (handlers run under the conversation lock, so the lookup must not take another), and dropped in the cleanup funnel; an async close cannot be awaited inside the sync cleanup that holds the lock, so the entry is popped under the lock and closed after. It does not live on the instance, which is a core model whose snapshots are field projections. A `synthesize` push has no resolved target and is environment-less unless its plan carries one. Every teardown path closes it: `pop_fsm`, `end_conversation`, dropped frames, stale-conversation cleanup, a rolled-back push, an abandoned restore and `close`.

**A terminal result projector.** The pop merge reads child context data only and reports `ok` for any ended child, and a pattern such as `react` declares no contract outputs. A frame run would therefore return nothing and would hide forced, stalled, truncated and no-result stops as `ok`. A projector writes the agent's answer and its stop reason into handler-only public keys of the child at its end, so `returns` can merge them and the call record can carry the true status.

**A frame HITL guard beside `before_step`.** The grant is written today by the agent driver before each step. A frame has no such driver, and `converse` has no between-step hook, so in an interactive frame approval could never be granted and a side-effecting tool would be dead on arrival. The guard is a hook in the run loop beside `before_step`, using the grant logic extracted as a pure function (`ask_and_grant`) from the agent driver, with the role name read from the parent's own call state. It must re-check the cancel token after the ask, because today a human who approves after a cancel still gets the tool run. Until the guard exists, frames are limited to roles with no approval and read-only tools, and the loader and resolver refuse an approval role on an interactive target. Asynchronous human approval (suspend and resume) is a separate, later stage that would need a grant validated against a pending call digest.

**An autonomous drive inside `settle`.** For an autonomous target, `settle` would loop after pushing the child and step it through the manager's async advance, inside the event scope of the root, not through `API.aadvance` (which calls `settle` itself, and a second driver on one root raises `FSMError` at once). Before each step it checks that the child has not ended and its budget is not spent (`advance` raises on a terminal state and the turn entry raises on a spent budget), and it applies the host `RunContext` step hook, which `settle` does not read today. `settle` takes no conversation gate: its exclusion is the root settling mark, and the child's own gate is taken per step.

**The continuation rule.** With an unfinished child on top of the stack, `settle` neither pops (the child is not done) nor pushes (a frame is already there), so the child would silently become interactive and the next user message would go to it. The rule: whether a child is autonomous is read from the parent's own call state and the target's `conversational` claim, never from the record (the record is evidence), and an autonomous child that is on top at entry is driven to its end before the turn proceeds.

**The cancel rule.** A cancel mid-drive leaves the child pushed and the call record `running`, and the next entry resumes the drive. This is consistent with the rules already in force: `settle` catches no `CancelledError`, a cancelled child step rolls back and the frame stays, a cancel inside a push greeting leaves no child, and a turn budget stays counted. The rule "a cancel ends the child as aborted and pops it" was considered and rejected because it contradicts them. The end-of-turn settle is guarded so that a failure after a committed turn never loses the turn; a drive that fails there must therefore convert the failure into a final record and a pop, as a greeting outage does, instead of raising.

**Restore by re-derivation through the parent call state.** The event log cannot rebuild an environment today: the logged frame projection has no target id and no role. For a frame pushed by `settle`, restore re-derives the environment from the parent's call state after the parent is restored: it re-resolves the target and accepts it only if the recomputed `fsm_id` equals the child's. A frame pushed by hand with an environment would need the role or environment key name logged on the push, resolved only against the host catalog and trusted no further than the log already is. A snapshot restore saves the root frame only and re-pushes a pending child on the next entry, so a resolver rebuilds its environment naturally.

**Size and entry criteria.** The planning figure is about 750 to 1050 lines of source and about 1500 to 2100 lines of tests, plus a crash sweep and lock-order rows. It comes from the earlier sizing of the frame-scoped handler work (row E4.7) and is to be re-estimated at the entry, because it was made before the projector, the guard and the drive were designed in this detail. Work on Tier C should start only when all of these hold:

1. Tiers A and B are in use, and a named consumer needs what they cannot give: a conversational sub-agent in a frame, resume of a phase after a crash, or a cancel that is honoured inside a step.
2. The owner accepts a new decision that supersedes the earlier one that dropped frame agents for size, with the size above as the budget.
3. The handler scope (`unregister_handler`, the tagged wrapper, the cleanup funnel and the lock-order rows) is designed to the point of tests that fail on the parent.
4. The frame HITL guard has an accepted answer to the cancel-after-ask hazard, or Tier C ships limited to approval-free read-only roles.
5. The continuation and cancel rules above are pinned by tests before the drive is written.

## What is out of scope, and why

- **A new `agent` state kind.** A kind costs a spec, an executor and tables for what is a property of a phase, and it could not overlay a conversation state.
- **A proxy mode with a private `API`.** That is a second engine; the project closes gaps in core instead of building a parallel system.
- **Memory per role.** History and working memory are already per conversation frame, an overlay role shares the conversation by design, and semantic memory is a tool.
- **`temperature`, `max_tokens`, `max_iterations`, `output_schema` on a role.** Each has its own rules per call type; a field is added when a second call site needs it.
- **A model id, a credential or a callback in a definition.** A role would carry code or secrets.
- **Roles on `completion` and `synthesize` states.** They own their call. A role on a frame target is built as role frames; the conversational, resumable role agent is Tier C.
- **Rewriting the shipped patterns as role graphs.** Their files are pinned byte for byte and a rewrite would move request bytes of shipped behaviour for no new capability. `maker_checker` and `debate` stay single-conversation patterns; an FSM of roles is the new way to build the same shape.
- **A scripted catalog double in `fsm_llm.testing`.** A real `RoleCatalog` whose connections are `ScriptedLLM` doubles is the per-role double; a helper would be a single-use abstraction over a constructor.
- **A dedicated roles route in the monitor.** The data rides existing bodies.
- **A role catalog for the targets of a `call` state in the chat.** The chat entry points run a `call` state when they have a registry (plan b437dce8 step 31); what a role on that state may name is still the host's catalog, and `fsm-llm` has none.
- **Parallel fan-out over roles and a `choose` over roles.** Parallel execution is a separate roadmap row; a `choose` list is a different closed list.
- **Editing the roadmap.** The rows below are proposals; the roadmap is the maintainer's.

## Naming notes

- **`role`.** The word already means two other things nearby: the chat-message role in a model request (`system`, `user`, `assistant`, `tool`), and `fsm_llm.simulation.Roles`, the distinctness rule between the executor, the judge and the compiler of a simulation. The three do not interact: a role of this page is a property of a state, a message role is a field of a request, and `simulation.Roles` is a set of models checked for distinctness. Docs and error messages say "state role" or "the role table" when the context could be mistaken.
- **Not `profile`.** The roadmap already uses profile for serve profiles in the app file, for `profile=` on the MCP tools and for sandbox profiles.
- **Not `agents`.** `agents` is the name of a package, and a table of roles holds no agent: an agent is a role together with a body.
- **Not `mode`.** `mode` is already `frame` or `primitive` on a resolved target and in `call_result` and the `executable/resolve` event. Interactive versus autonomous is derived from the target's `conversational` capability and is not a field.
- **One field name on two kinds.** `State.role` on a conversation state and on a call state means a different run. That is the cost of one vocabulary; the table above is the explanation, and the loader refuses a field the kind of the using state does not take. The call field was not given a second name (`as_role`) because a role table shared by two kinds would then need two references.
- **Connection.** A name for a host-owned model interface: it carries the model id, endpoint and credentials, none of which a definition may hold.

## Proposed roadmap rows

These are proposals in the form of the roadmap table. Row numbers, packages, dependencies and status are the owner's to set.

| Id | Row | Packages | Depends on | Status | Acceptance |
| --- | --- | --- | --- | --- | --- |
| E4.8 | Roles per phase: `FSMDefinition.roles` and `State.role` (schema 4.4); a role on a `conversation` state overlays persona, instructions, model and read scope; (a role on a `call` state ran a delegated pattern, removed with delegated mode); a host `RoleCatalog` passed as `API(roles=)`; catalog-aware `check_fsm` and `check_executable`; model-origin refusal; role label in the log; monitor `--roles FILE`; operator-enabled role authoring in the builders | `core/`, `engine/`, `tools/`, `agents/`, `monitor/` | E3.2, E4.1, 1.14 | Proposed | An FSM whose phases wear roles with different models runs with each call on its own connection, a definition with no role is byte-identical in requests and identity, and a model-written role is refused |
| E4.9 | Frame-bound role agents (Tier C): conversational patterns run as role frames under a `call`, with frame-scoped handler bindings, a terminal result projector, a frame HITL guard, an autonomous drive inside `settle` and restore by re-derivation; extends E4.7 | `engine/`, `agents/` | E4.8, E4.7 | Role frames built (plan b437dce8 step 12); the conversational resumable agent: designed, not built | A parent FSM calls a conversational role agent, the user talks to it, an approved tool runs in it, a cancel leaves it pushed and the next entry resumes it |

## Examples

These runnable examples show roles end to end (the [examples page](examples.md) lists all of them). None has a default model: each reads `LLM_MODEL` and exits 1 with one line when it is unset.

- [triage_persona](https://github.com/NikolasMarkou/fsm_llm/tree/main/examples/basic/triage_persona) has persona-only roles on a greeter, a billing and a tech state and builds the `API` with no catalog, which is all such a role needs.
- [role_models_per_phase](https://github.com/NikolasMarkou/fsm_llm/tree/main/examples/agents/role_models_per_phase) is Tier A: a `drafter` role on the connection `cheap` and a `reviewer` role on the connection `strong`. The script builds the `RoleCatalog` (both connections from `LLM_MODEL`, the strong one from the optional `LLM_MODEL_STRONG`, which falls back to it) and prints the connections each turn used.
- `research_write_send` (Tier B, three delegated patterns run as roles) was deleted with delegated mode (plan 984b4c50).

A test per example (`tests/test_examples/test_example_roles.py`) runs the example's own host code with scripted models, so a role that names a connection, tool or approval the example does not supply fails there.

## Next steps

- The [FSM Design Guide](fsm_design.md) covers the state kinds a role is read through, in particular the `call` state and its settle step.
- [Executables](executables.md) covers `RunContext` and the verifier that refuses model-written roles.
- The [Architecture](architecture.md) page has the layers and the import contracts the catalog respects.
- [Testing](testing.md) shows how to test a role with scripted connections.
