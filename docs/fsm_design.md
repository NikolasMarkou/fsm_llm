# FSM Design Guide

> Covers FSM-LLM v0.15.0

Best practices for designing effective Finite State Machines for conversational AI.

## Core Principles

### 1. Single Responsibility States

Each state should have one clear purpose:

```json
{
  "collect_email": {
    "id": "collect_email",
    "description": "Collect the user's email address",
    "purpose": "Collect and validate user's email address",
    "extraction_instructions": "Extract the user's email address",
    "response_instructions": "Ask for email, or confirm the one provided",
    "required_context_keys": ["email"],
    "transitions": [{"target_state": "collect_phone", "description": "Valid email provided"}]
  }
}
```

**Avoid** states that try to collect everything at once.

### 2. Clear Transition Logic

Make conditions explicit with JsonLogic:

```json
{
  "transitions": [
    {
      "target_state": "vip_service",
      "description": "High-value customer",
      "conditions": [{
        "description": "Lifetime value above 1000",
        "requires_context_keys": ["lifetime_value"],
        "logic": {">": [{"var": "lifetime_value"}, 1000]}
      }]
    },
    {"target_state": "standard_service", "description": "Default path"}
  ]
}
```

Conditions can also test lists with the array operators `map`, `filter`, `reduce`, `all`, `some`, `none` and `merge`. The first argument of a lambda operator is the array (a context key, usually); the second is a body evaluated once per element, and that body sees only its element (`{"var": ""}` is the element, `{"var": "price"}` a field of it), never the context. `all` of an empty list is false, `some` is false and `none` is true, so gate a list with `requires_context_keys` when "not set" must not count as "none". One evaluation is bounded (10,000 operations, 1,000 items in a result), and a condition that exceeds it fails like any other failed condition.

```json
{"all": [{"var": "items"}, {">": [{"var": "qty"}, 0]}]}
```

The operator `obj` builds an object from alternating key and value arguments, for the fields of a `set` expression or a record: `{"obj": ["name", {"var": "n"}, "count", {"+": [{"var": "k"}, 1]}]}`. Keys are evaluated and must be non-empty strings, an odd number of arguments or a repeated key is an error (the last one never wins), one object holds at most 1,000 pairs, and `{"obj": []}` is the empty object (a bare `{}` is not valid logic). The keys of the built object are data: only the key of a `set` entry becomes a context key. A list literal is data, so build a list of objects with `map` or `merge` over bare `obj` arguments, not with `obj` inside a list literal.

### 3. Graceful Error Handling

Always provide paths for error cases -- avoid dead-end states with no transitions.

### 4. Natural Language Cues

Write purposes that guide natural conversation:

```json
{
  "purpose": "Warmly greet the returning customer by name and ask how we can help",
  "response_instructions": "Use the customer's name and offer a personalized welcome",
  "required_context_keys": ["customer_name"]
}
```

## Design Patterns

### The Gatekeeper -- Authentication/Validation

```json
{
  "verify_identity": {
    "purpose": "Verify user identity with security questions",
    "required_context_keys": ["account_number", "security_answer"],
    "transitions": [
      {"target_state": "authenticated", "description": "Identity verified"},
      {"target_state": "auth_failed", "description": "Failed verification"}
    ]
  }
}
```

With no `conditions` and equal (default) priorities, both transitions pass and tie, so they are ambiguous and the LLM picks between them from the descriptions. (Two tied transitions to the same target are one candidate and need no choice. A tie of 15 or more distinct targets cannot be classified: the conversation stays in the state and `fsm-llm-validate` warns.) Among passing transitions the unique lowest `priority` value wins outright, so to make "Identity verified" deterministic, give each transition a condition with `requires_context_keys` and a `logic` so only one passes, or give it a lower `priority` than the fallback edge.

### The Collector -- Gathering Information

```json
{
  "shipping_address": {
    "purpose": "Collect complete shipping address",
    "extraction_instructions": "Extract street, city, state, and zip code",
    "required_context_keys": ["street", "city", "state", "zip"],
    "transitions": [{
      "target_state": "confirm_address",
      "description": "All fields collected",
      "conditions": [{
        "description": "Every address field is present",
        "requires_context_keys": ["street", "city", "state", "zip"],
        "logic": {"and": [
          {"has_context": "street"}, {"has_context": "city"},
          {"has_context": "state"}, {"has_context": "zip"}
        ]}
      }]
    }]
  }
}
```

The condition is what holds the state until the address is complete; `required_context_keys` alone only asks the pipeline to extract those keys.

### The Router -- Directing to Specialized Flows

```json
{
  "issue_classifier": {
    "purpose": "Understand the issue type and route appropriately",
    "transitions": [
      {"target_state": "technical_flow", "description": "Technical issue"},
      {"target_state": "billing_flow", "description": "Billing issue"},
      {"target_state": "general_inquiry", "description": "General question"}
    ]
  }
}
```

### The Confirmer -- Validating Understanding

```json
{
  "confirm_order": {
    "purpose": "Summarize order details and get final confirmation",
    "transitions": [
      {"target_state": "process_order", "description": "Confirmed"},
      {"target_state": "modify_order", "description": "Wants changes"}
    ]
  }
}
```

## Transition Field Reference

**`evaluation_priority`** on `TransitionCondition`: Controls evaluation order (default 100, range 0-1000). Lower values evaluated first -- useful for short-circuiting:

```json
{"conditions": [
  {"description": "Account suspended", "logic": {"==": [{"var": "account_status"}, "suspended"]}, "evaluation_priority": 10},
  {"description": "Account overdue", "logic": {"==": [{"var": "payment_status"}, "overdue"]}, "evaluation_priority": 50}
]}
```

**`llm_description`** on `Transition`: Optional string (max 300 chars) that customizes how a transition is presented to the LLM during ambiguous decisions. When omitted, `description` is used.

## Context Management

**Required vs optional**: `required_context_keys` lists the data a state should extract; it does **not** block a transition (an unconditional transition fires even when a listed key is missing). To hold a state until data exists, give the transition a condition with `requires_context_keys` and a `logic` such as `{"has_context": "email"}`; `fsm-llm-validate` warns about a required key no condition gates on.

**Progressive building**: Collect information gradually across states rather than all at once.

**Context scope**: `context_scope.read_keys` restricts which context keys a state's prompts see. `write_keys` is advisory: it is not enforced. Both must be lists of strings, and any other key in `context_scope` (for example a misspelt `read_key`) is a load error.

**Gate keys the user must not set**: a key a transition condition reads (`is_admin`, `is_verified`) can be written by a steered extraction unless you list it in the FSM-level `handler_only_keys`. Listed keys are dropped from the bulk and per-field extraction, in the state's own pass and in the pass after a transition, and stay writable by handlers, `update_context` and `initial_context`. It is opt-in and covers only the listed keys: an unlisted gate key is not protected, and a listed key that a `classification_extractions` entry owns stays classifiable (in Pass 1 and after a transition, since the classifier is the author's own channel for it). The `result_key` of an `llm`, `synthesize` or `call` state needs no listing: it is closed to every channel, classification included. `fsm-llm-validate` warns about a listed key no state references (usually a typo) and about a listed key that a `classification_extractions` entry writes.

**Corrections**: a later-turn value the LLM returns for an already-set key replaces it only when the pipeline extracted that key itself (handler-set and `update_context` values are never overwritten). A refused correction leaves the stored value in place, and the Pass-2 prompt then carries a `<rejected_corrections>` block so the reply does not claim the change was made. The block appears only when the user's message states the value as a whole word of at least 3 characters (`bored` does not ground `red`; a 1 or 2 character value such as `US` never does), and never for a value that ended up stored. A handler that normalises an extracted value on `CONTEXT_UPDATE` (`blue` -> `BLUE`) counts as a handler edit and turns later corrections of that key off (the stored value stands and the reply is told so).

## FSM Stacking Patterns

FSM stacking (`push_fsm`/`pop_fsm`) enables modular, composable design. A hand-written push is for a host that decides at run time; when the FSM itself should say "run that target now", use a `call` state (below), which pushes and pops the frame for you. In async code `await api.apush_fsm(...)` is the one push body and `push_fsm` its sync wrapper.

### When to Use

- **Shared sub-flows** -- A "collect address" FSM reused by checkout, returns, account setup
- **Progressive detail** -- High-level routing FSM pushes specialized FSMs per topic
- **Reasoning integration** -- The reasoning engine's orchestrator pushes one strategy FSM per solve through a `call` state (see below)

### Guidelines

1. Keep child FSMs self-contained -- they should work independently
2. Define clear context contracts via `context_to_pass` and `shared_context_keys`
3. Design terminal states (no outgoing transitions) to trigger `pop_fsm`
4. Choose merge strategies: `"update"` (overwrite parent) or `"preserve"` (only add new keys). Only keys named in `shared_context_keys` (or given as `return_context` / `context_to_return`) come back, whatever the strategy; a child's other extracted data is dropped on pop.

```python
api.push_fsm(conv_id, "address_form.json",
    context_to_pass={"flow": "checkout"},
    shared_context_keys=["user_id"])

api.pop_fsm(conv_id,
    context_to_return={"address_complete": True},
    merge_strategy="update")
```

## Classification-Based Routing

Classification is built into the core (`fsm_llm.Classifier`). Use it with `classification_extractions` on states for automatic intent-based routing, or use a lightweight classifier layer that pushes the appropriate FSM via stacking.

Inside a conversation the classifier uses the conversation's own LLM interface, so a custom `llm_interface` given to `API` also answers the classification calls. An entry that sets its own `model` gets a separate interface for that model (no connection settings are copied to it).

### A State the User Can Discuss

An edge with no condition is taken on the user's very next message, whatever it says, and `required_context_keys` never holds a state (it only tells Pass 1 what to extract). A state that only narrates and has one unconditional edge out of it therefore moves on before the user can ask about it: a story whose scenes all end that way cannot be talked about. `check_fsm` (and the design chat's `/check`) reports this shape as the warning `narration-state`; it is a note, never repaired by the builder's repair rounds and never raised by `fsm-llm-validate`, and a `fsm-llm-meta --strict` build fails on it as it does on any warning. The initial state, a terminal state, a state that says nothing (that is `silent-state`), a state that asks a question, a state with any extraction and a state whose edges all have a condition are not reported.

To make a state discussable, gate its edge on a decision made for every message. The pattern used by `examples/basic/story_time` classifies the message in each scene and advances only on one intent:

```json
{
  "classification_extractions": [
    {"field_name": "story_intent",
     "intents": [
       {"name": "continue_story", "description": "The user answers the narrator, gives an opinion, or says to go on"},
       {"name": "discuss", "description": "The user asks a question or wants to talk about the scene first"}],
     "fallback_intent": "discuss",
     "confidence_threshold": 0.0}
  ],
  "transitions": [
    {"target_state": "next_scene", "description": "The user wants the story to go on",
     "conditions": [{"description": "The user wants the story to go on",
                     "requires_context_keys": ["story_intent"],
                     "logic": {"==": [{"var": "story_intent"}, "continue_story"]}}]}
  ]
}
```

While the verdict is `discuss` the conversation stays in the state. The `response_instructions` should read the stored verdict, which the reply prompt lists in its current context, and not judge the message text again: "If `story_intent` is `discuss`, answer the question and ask whether to go on; otherwise (`continue_story`, or not set yet) narrate this scene". A reply that re-judges the message can disagree with the classifier, for example an opinion the classifier read as `continue_story` (the story advanced) that the reply then treats as a comment and does not narrate the new scene. The cost is one classifier call per turn. Keep `confidence_threshold` at `0.0` in this pattern: with a higher threshold a low-confidence verdict for a non-fallback intent is discarded, the key then keeps the value of the previous turn (the log says it stays unset, but a stale `continue_story` still passes the gate) and the story can advance on a message that was not a go-ahead. A classifier outage also keeps the previous value (a soft failure). Both are known limits of this pattern, not fixed: a JSON-only FSM cannot clear the key on entry (`clear_keys_on_entry` is a handler). A third: a plain field extraction (`field_extractions`) does not read the classifier verdict and never overwrites a key that is set, so a `discuss` message that reads like an answer can fill the key and the user's real answer is then never extracted; write each field's `extraction_instructions` to fill the key from the value the user states themselves, even when the same message also asks something, and to leave it unset only when the message states none (the five `user_*` fields of `basic/story_time` do: a bare question leaves the key unset, and a message such as "Wasn't sticks just as bad? Please continue" still fills it, because the state is left at once and the view would otherwise be lost), which narrows the case and does not close it: a `discuss` message that states a view fills the key, and a later answer is then not extracted. Two effects of the same rule: the first view that fills a key sticks (a later, clearer answer in the same scene is never extracted, and `user_opinion_straw` keeps `silly` when the user then says "I think it's weak, go on"), and the fields of a scene are also extracted in the pass after the transition that entered it, from the message that moved the story there (the "Begin" that moves `introduction` to `first_pig_house` is offered to `user_opinion_straw` before the straw house is told, and "Go on, sticks will be better" said in `wolf_attacks_straw` is read for `user_opinion_sticks` of the next scene), so a key can be filled before its scene was narrated, from words that were meant for the scene before.

The meta-builder cannot write a classification gate (its `when` grammar is key, op and value). It is told what an edge with no `when` does and how to hold a state with a key of its own: a state `ready_after_<state_id>` whose extraction sets the key only when the user asks to go on after that state's reply, and an edge gated with `op: exists` on it, a different key for each such state. To hold a state that already has an edge with no `when`, the edit must remove that edge first and add it again with the `when`: a gated edge added beside the old open edge to the same state changes nothing, because the open edge is still taken whenever the gate is not met (`check_fsm` reports this as the warning `redundant-gate`, and the design chat repairs it). That pattern can still advance one turn late when the extraction of the entering message fills the next state's key, so for a story the classification gate above is the reliable form.

## Tool Calling and Structured Turns (`llm`)

A state may declare the optional `llm` field. Its Pass 1 is then one native tool-calling call (`tools`) or one JSON-schema call (`response_format_key`, an internal context key holding the response format), never both, over `[system(instructions)] + context[messages_key]`. The field was named `completion` until definition version 5.0; it is `llm` now (the keys `completion_result` and `_completion_messages` are context keys and keep their names). The result `{kind, text, calls}` lands in `result_key` (default `completion_result`) with the uniform form record beside it (`status`, `state`, and `reason` and `value` when set; see `docs/api_reference.md`), and transitions route on `<result_key>.kind`:

```json
"transitions": [
  {"target_state": "run_tools", "description": "The model called tools", "priority": 10,
   "conditions": [{"description": "Calls", "logic": {"==": [{"var": "completion_result.kind"}, "calls"]}}]},
  {"target_state": "conclude", "description": "Final answer or malformed turn", "priority": 900}
]
```

Design rules:

- Give every result kind (`calls`, `final`, `malformed`; no `calls` without `tools`) a route, or end on an unconditional fallback edge; `fsm-llm-validate` warns otherwise.
- The transcript (`messages_key`, default `_completion_messages`) belongs to you: seed it with the task as a `user` message, and after running the calls append `fsm_llm.tool_exchange(text, calls, results)`. Core refuses an unpaired transcript and a tool-calling turn with no user message.
- The call runs only while `result_key` is unset: the handler that acts on a result clears it, otherwise the state makes no new call.
- An llm state has no other extraction (`field_extractions`, `classification_extractions`, `required_context_keys`, `extraction_instructions`) and cannot be terminal. Leave its `response_instructions` empty unless it should also speak.
- Core runs no tool. Run tools on the next state: in a handler, or in a `call` state whose `returns` writes the grown transcript back (the `native_fc` agent does the latter).
- A definition that declares an explicit `version` below 5.0 and holds `completion` still loads (the reader renames it to `llm`, and the validator warns that the file needs 5.0); under 5.0 or with no `version` the field `completion` is refused. `fsm-llm-validate --upgrade FILE` rewrites the file.

## Procedures Written on Demand (`synthesize`)

A state may declare the optional `synthesize` field when a sub-conversation cannot be written ahead of time. The state carries a goal; a `fsm_llm.synthesis.SynthesizeExecutor` registered with `API(executors=...)` has a model write a child FSM for it, checks it, runs it on the host's model as a pushed child and merges back only the declared `return_keys`. The state itself is silent and routes on the result the executor writes to `synthesis_result`:

```json
"gather": {
  "id": "gather", "description": "Run a procedure written on demand", "purpose": "Collect the booking",
  "response_instructions": "",
  "synthesize": {"goal": "Book a table: ask the party size and the date.",
                 "inputs": ["venue"], "return_keys": ["party_size", "visit_date"], "on_failure": "sorry"},
  "transitions": [
    {"target_state": "done", "description": "It finished", "priority": 1,
     "conditions": [{"description": "ok", "requires_context_keys": ["synthesis_result"],
                     "logic": {"==": [{"var": "synthesis_result.status"}, "ok"]}}]},
    {"target_state": "sorry", "description": "It failed or was stopped", "priority": 2,
     "conditions": [{"description": "not ok", "requires_context_keys": ["synthesis_result"],
                     "logic": {"in": [{"var": "synthesis_result.status"}, ["failed", "aborted"]]}}]}
  ]
}
```

Design rules:

- Route on `synthesis_result.status` (`ok`, `failed`, `aborted`; `running` while it works). Every edge must read the result key, or it would fire before a result was written.
- Write the failure edge as `status in [failed, aborted]`. A procedure that spends its turn budget ends `aborted`, so a bare `== "failed"` would strand the host: the loader runs the edges on sample results and refuses it.
- The failure edge must also WIN. At the `failed` and the `aborted` sample the unique winner of the real ranking (the lowest `priority` number among the passing edges) must be the edge to `on_failure`: an edge with a lower number that also passes, or a second edge to another state at the same number (a tie goes to the classifier model), is refused. Let the failure edge read the result key only, and put any other gate (an attempt counter, a retry condition) on a retry edge with a LOWER priority number than the failure edge: the retry edge wins only when its gate passes, and the failure edge wins otherwise. A failure edge gated on another key is refused, because the loader fills every other key with a placeholder string.
- A retry that depends on a counter looks like this: the gate is on the retry edge, with a lower number than the failure edge, and the failure edge reads the result key only.

```json
"transitions": [
  {"target_state": "done", "description": "It finished", "priority": 1,
   "conditions": [{"description": "ok", "requires_context_keys": ["synthesis_result"],
                   "logic": {"==": [{"var": "synthesis_result.status"}, "ok"]}}]},
  {"target_state": "ask_again", "description": "It failed and fewer than 3 attempts were made", "priority": 2,
   "conditions": [{"description": "retry", "requires_context_keys": ["synthesis_result", "attempts"],
                   "logic": {"and": [{"==": [{"var": "synthesis_result.status"}, "failed"]},
                                     {"<": [{"var": "attempts"}, 3]}]}}]},
  {"target_state": "sorry", "description": "It failed or was stopped", "priority": 3,
   "conditions": [{"description": "not ok", "requires_context_keys": ["synthesis_result"],
                   "logic": {"in": [{"var": "synthesis_result.status"}, ["failed", "aborted"]]}}]}
]
```

- To treat `aborted` (a spent budget or a cancel) differently from `failed`, do not give it an edge of its own beside the failure edge: an edge `status == aborted` to another state with a lower priority number than the failure edge wins at the `aborted` sample, and the loader refuses the state. Make `on_failure` a router state instead, and know what it costs. The synthesize state keeps the one failure edge, `status in [failed, aborted]` to the router, and the router state declares its own edges on the same result key, one for `aborted` and one for `failed`, each to its own reply state. A transition runs on the turn after the state is entered, and the router is silent (empty `response_instructions`), so after a failure the conversation stops in the router and the next turn, a user message or an `advance`, gets an empty reply before it moves on to the reply state. The single failure edge `status in [failed, aborted]` straight to a reply state has no such turn, and it sends both outcomes to the same state. Choose the router only when `aborted` needs a route of its own:

```json
"sorry": {
  "id": "sorry", "description": "Tell a stop from a failure", "purpose": "Route the failure",
  "response_instructions": "",
  "transitions": [
    {"target_state": "timed_out", "description": "It was stopped", "priority": 1,
     "conditions": [{"description": "aborted", "requires_context_keys": ["synthesis_result"],
                     "logic": {"==": [{"var": "synthesis_result.status"}, "aborted"]}}]},
    {"target_state": "failed_reply", "description": "It failed", "priority": 2,
     "conditions": [{"description": "failed", "requires_context_keys": ["synthesis_result"],
                     "logic": {"==": [{"var": "synthesis_result.status"}, "failed"]}}]}
  ]
}
```

- `on_failure` names the state the failure edge reaches, one of the state's own transition targets. Give that state a reply that apologises or offers an alternative, because a failure is a normal outcome, not an exception.
- Name what the procedure may use (`inputs`) and what it must return (`return_keys`) with plain key names. Do not use a handler-only key as a return key.
- The state declares no extraction and no `llm`. Core only loads the field; an engine that would run it needs a `SynthesizeExecutor`: an `API`, `FSMManager` or `MessagePipeline` with none refuses the definition with `MissingExecutorError` (at construction, `push_fsm`, `fork` and `resume` for an `API`, at the first turn for a bare manager), so register the executor on the `API` and drive the host with the core loops. `fsm-llm-validate` and `load_fsm_definition` accept the definition without one.
- The result is skip-if-set. A state that runs again on re-entry must clear `synthesis_result` first (`clear_keys_on_entry`).

The guide is [synthesis.md](./synthesis.md); the reference is the Synthesis section of [api_reference.md](./api_reference.md).

## Running a Named Target From a State (`call`)

A state may declare the optional `call` field (definition version 4.3) when what it needs already exists as an [executable](./executables.md): a document that wraps an FSM, or a built-in strategy. The state names the target by id (`target`), or picks one from a closed list by a context value (`choose`), says which context keys the target receives (`inputs`), which of its outputs come back (`returns`, `{parent_key: child_output}`) and which state takes over when it fails (`on_failure`). The engine pushes the target as a child frame, pops it when it ends and merges only the declared `returns`, and the state routes on the result it writes to `call_result`. The state itself makes no model call and is silent.

```json
"work": {
  "id": "work", "description": "Run the greeter", "purpose": "Greet the person",
  "response_instructions": "",
  "call": {"target": "support/greeter", "inputs": ["name"],
           "returns": {"greeting": "greeting"}, "on_failure": "sorry", "max_steps": 5},
  "transitions": [
    {"target_state": "done", "description": "It returned", "priority": 1,
     "conditions": [{"description": "ok", "requires_context_keys": ["call_result"],
                     "logic": {"==": [{"var": "call_result.status"}, "ok"]}}]},
    {"target_state": "sorry", "description": "It failed or was stopped", "priority": 2,
     "conditions": [{"description": "not ok", "requires_context_keys": ["call_result"],
                     "logic": {"in": [{"var": "call_result.status"}, ["failed", "aborted"]]}}]}
  ]
}
```

The `API` needs a target resolver, because the definition only holds ids. `ExecutableRegistry` is one:

```python
from fsm_llm import API
from fsm_llm.engine.executables import ExecutableRegistry

registry = ExecutableRegistry.from_paths(["executables/"])      # holds support/greeter
api = API.from_file("host.json", llm_interface=llm, targets=registry)
conversation_id, _ = api.start_conversation({"name": "Ada"})
api.run_until_terminal(conversation_id, max_steps=10)
api.get_data(conversation_id)["call_result"]["status"]          # "ok"
```

Design rules:

- Precondition: `API(targets=...)`, keyword-only and internal like `executors=`. A bare `API` refuses a definition that holds a `call` state with `MissingExecutorError` naming the resolver; the loader and `fsm-llm-validate` accept it. Frame mode runs targets of kind `fsm`, `strategy` and `procedure`; any other id, a pattern or a workflow resolves to nothing and the call ends `failed/unknown_target`.
- Route on `call_result.status` (`ok`, `failed`, `aborted`; `running` while it works) and write the failure edge as `status in [failed, aborted]`, as for `synthesize`: every edge must read the result key and the loader refuses an edge that could fire before a result exists. The failure edge must also win outright at the `failed` and the `aborted` sample (no earlier-priority edge passes there and no tie); put a retry gate on an edge with a lower priority number. An edge of its own for `aborted` (`status == aborted` to another state, ahead of the failure edge) is refused for the same reason: make `on_failure` a router state whose own edges branch on `call_result.status` for `aborted` and `failed`, as in the synthesize section above. The router costs one turn: it is silent and a transition runs on the turn after the state is entered, so after a failure the conversation stops in the router and the next turn gets an empty reply before it moves on; the single failure edge `status in [failed, aborted]` straight to a reply state has no such turn.
- The child receives only the declared `inputs` (copied, never the parent's whole context, an internal key or an approval grant) and the parent receives only the declared `returns`. Both lists hold public key names; the loader refuses an internal-prefixed or secret-looking name (the parameter names of an `inputs` mapping are the one exception, see below). A declared return the child did not write ends `failed/return_keys_missing` and merges nothing. A `strategy` target that declares no `returns` hands back every key of its own `results` map that the child wrote.
- `max_steps` and `max_seconds` are the child frame's lifetime budget. A child that spends it ends `aborted/budget_spent` with no merge, and the parent takes the failure edge. The other reasons are `unknown_target`, `inputs_missing`, `depth_refused`, `push_failed` and `provider_error` (the child's greeting could not be generated).
- `choose` takes `key` (the context key that holds a target id), a closed non-empty `targets` list and an optional `fallback` from that list. A value outside the list takes the fallback, else the call ends `failed/unknown_target`. Write the key from a handler or an earlier state. If a user message must never pick the target, list the key in `handler_only_keys` (the reasoning orchestrator does so for `classified_problem_type`). `targets_from {capability}` records where the list came from and is never resolved by core.
- The state runs when a transition enters it, in that turn; the engine pushes the child at the end of that turn, so the next message (or the next message-free step) goes to the child. Core pops the child at its end or budget stop, the parent stays in the call state, and the next parent turn takes the exit edge. `run_until_terminal` does all of this for you; a stream does it at its start and at its normal end.
- The result key is skip-if-set per call state, for a turn that begins in the state (a start, a restore, a fork): a record of its own is not applied again. A call state ENTERED AGAIN by a transition starts a new call: the transition, after its handlers, blanks the record the state itself stamped on an earlier visit (set to `None` in place), so the call is applied and an approver asked on every pass of a loop (plan b6b24aef D-012); a handler-free graph needs no `clear` for it (the loader refuses a `clear` of a result key).
- Known limits: a target of kind `procedure` runs with no lifecycle check, so do not list a model-written procedure in a `choose` list an untrusted value can reach; a child ended from outside (`end_conversation` on the child) leaves the parent stuck until the host ends the root; delegated mode (a built-in pattern or a workflow run off the turn on a daemon thread) was removed (plan 984b4c50, D-003): a call to a `pattern` or a `workflow` ends `failed/push_failed` in Pass 1 and the same turn takes `on_failure`, and a stored `running` record of `mode: delegated` ends `failed/unknown_target`; run such an executable through `Executable.run`, `fsm-llm-run` or an agent, see [Executables](executables.md).

### A tool as the target, and inputs as expressions

A `call` state may name a TOOL instead of an executable (plan 31d45e86, step 7; one namespace, [Executables](executables.md#one-namespace-tools-are-primitives)). Give the engine the tools with `API(tools=ToolRegistry)`; a name that no executable answers is looked up there, in `choose.targets` as well (a list may mix tool names and executable ids). The tool is applied IN PLACE: no frame is pushed. The turn that enters the state only DECIDES (it writes a `running` record of `mode: primitive`, which rolls back with the turn); after the turn committed, `settle` writes a `started` marker into that record, runs the tool once on a worker thread and writes ONE final record plus the declared `returns`. A tool that needs a person's approval runs only after the host's approver granted that call (next section).

#### Approval of a tool

A tool registered with `requires_approval=True` is asked about before it starts (plan 31d45e86, step 8). The host gives the approver with `API(approver=HumanInTheLoop(approval_callback=...))` (a `RunContext` carries none); a definition cannot name or supply one.

- The turn that enters the state decides nothing about approval. After it committed, `settle` asks: the callback runs on a worker thread (a human wait never blocks the loop), under the turn scope, so `approval/request` and `approval/outcome` are written when an event log is on. The approver sees the raw resolved parameters and a filtered context summary, never an internal-prefixed or secret-looking entry; it is handed copies, so editing them changes nothing the tool gets. The model never sees the ask.
- Who is asked: a policy decides alone (it may gate an unflagged tool, and it may let a flagged one run), a callback without a policy gates the flagged tools, an approver with neither refuses a flagged tool. A tool that is not gated runs with no ask and no approver.
- The yes is bound to one call: the tool, the canonical digest of the resolved inputs, the conversation and the state. It is a strict `True` only (`None`, `1`, `"yes"` and a timeout are a denial), is kept in memory, is spent by the one run it was made for and is read again against the call derived from the context AFTER the ask, so inputs that changed during a long wait are never run on the old yes (nothing is run or written; the next entry asks again for the new call). The tool runs with `gated=True`, so a retrying registry never reruns it.
- Outcomes (the record is `failed` so the `on_failure` edge fires): `approval_required` (no approver, an approver that raises, a gated call with no callback), `approval_denied` (a no, a non-bool, a timeout of `approval_timeout`), `cancelled` (the run's cancel token was set before or during the ask: the tool does not run and no `started` marker is left; nobody is asked once the token is set, a policy that gated the call included, plan 9ee64bbc D-053; in a leg of a resumable run nothing is written at all, so the next leg asks again, D-049). The ask is not charged to the tool's `timeout_seconds`; a run loop's `max_seconds` counts it unless the call state is listed in `seconds_exempt_states`.
- A pending answer (plan 9ee64bbc, step 11): an approver that cannot decide now (a person asked out of band) has its callback return `Reason.AWAITING_APPROVAL` (`from fsm_llm.core.codes import Reason`; the member itself, its string is a denial). The tool does not run, the record stays `running` with `"awaiting": "approval"` and no `started` marker, and the conversation waits: `advance` stamps `suspended=Reason.AWAITING_APPROVAL`, `api.get_suspension(conversation_id)` answers it, and the run loops return with that stamp (asking the approver once more before they return) instead of spending their budget. The probe reads the record before the budgets, so a yes given at that ask runs the tool even in a round whose step or time budget is already spent (the loop raises right after; review R13): a waiting run spends nothing, an approved call does. Every later entry (a step, a message, a run loop, `Executable.resume` after a restart) asks the approver again, so the approver keeps its own pending answers between asks; only a strict `True` given then runs the tool, once. A notice, a user message, a record key and the event log never answer it, and a cancel token set while it is pending ends the call `cancelled` (in a leg of a resumable run it leaves the approval pending, D-049). A policy decides only whether to ask, never pending. The request names the call (plan 9ee64bbc, D-041): `ApprovalRequest.call_digest` (the sha256 of the tool, its resolved inputs, the conversation and the state; stable across asks of one call) and `ApprovalRequest.conversation_id` (the run's root conversation, the handle of its result) are read-only evidence, never a grant. Keep a pending answer under the digest, so one yes covers one call and no copy of it: a fork, a restored session or a second run with the same inputs has another digest. Known limit (review P6, carried): the digest has no part for the VISIT, so a loop that applies the same call state with the same inputs twice in one conversation asks about two calls with one digest: spend a stored yes once. A leg of an executable run (`arun`, `aresume`, the `Runner`) gives its `API` the cancel token of its run context, and nothing else of it (D-040), so a cancel set while the human decides refuses the yes there too: the tool does not run.
- A flagged tool in a `choose` list is judged the same way when it is picked. A tool mounted by `ExecutableRegistry.mount_tools` and run directly (`Executable.run`) still refuses a flagged tool: only the call form asks.

`inputs` is either a list of parent context key names (the shorthand: each key is handed over under its own name, so the tool's parameters have those names) or, since definition version 5.0, a mapping `{parameter: JsonLogic expression}`:

```json
"call": {"target": "add",
         "inputs": {"a": {"+": [{"var": "n"}, 1]}, "b": {"var": "visits.work"}},
         "returns": {"total": "value"}, "on_failure": "apology"}
```

Each expression is evaluated by the one evaluator over the context data plus the `visits` overlay when the call is decided and again, from the parent's own state, when settle runs the tool. A parameter name is a public, non-reserved name (at most 64 parameters). It may look like a secret (`password`, `key`), because it names a parameter of the target and not a context key; the `request` of the call record then holds `"<redacted>"` for its value (the tool gets the value read from the context, never from the record; a value that is that placeholder itself, as in a state rebuilt from the event log, is a missing input), and a model-written definition may not use such a name (G5 `secret-key`, V7), nor read one through any segment of a `var` path in an input or `set` expression (`{"var": "cfg.api_key"}`). A read of a whole object (`{"var": "cfg"}`, or `cfg` in the list form) carries whatever the object holds: no check of a document can see it. The list form names context keys and still refuses one; an expression must be well-formed JsonLogic over the gate allow-list and may not read a key by a computed name. A value that is missing (`null`), an expression the evaluator refuses, a parameter the tool does not have, a required parameter that is not given and a value of the wrong JSON type all end the call `failed/inputs_missing` before the tool is asked. The keys an expression reads count as reads of the state for the data-flow check, and an expression that reads `visits` turns the visit counter on. An empty mapping is refused (write `[]`).

`inputs` may also be a string, the name of the context key that holds the whole argument object, for a call whose arguments are decided at run time (a model's `tool_input` beside a `choose` of the tool). Only a person writes this form: the parameter names are known only at run time, so `origin="model"` refuses it (V7):

```json
"call": {"choose": {"key": "tool_name", "targets": ["search", "add"]},
         "inputs": "tool_input", "returns": {"answer": "value"}, "on_failure": "apology"}
```

The string is read as `{"var": "tool_input"}` reads it (a dotted path reads a nested object) when the call is decided and again when settle runs the tool; the string and its first segment are public, non-secret key names, and it counts as a read of the state. An absent or `null` object means no arguments. Anything but an object ends the call `failed/inputs_missing`, and so does an object with a name the mapping form could not declare (internal, reserved or blank) or with more than 64 names. The arguments are then judged against the tool's schema as those of a mapping are (a `null` entry is judged by the schema), an approval is bound to exactly that object, and a secret-looking name is `"<redacted>"` in the request record. A target that is a graph is handed the object through the same input filter as the other two forms: internal, secret-looking and callee-owned names are dropped.

- `returns` maps a parent key to a child output; the outputs of a tool are `value` and `value.<field>`, one key of a dict result (`{"plan": "value.steps"}`; the rest of the name is one key, not a path). A declared entry that names another output, a tool that returned nothing, a field of a result that is not a dict and a field that is absent or `null` all end `failed/return_keys_missing` and merge nothing.
- A declared return receives the WHOLE value of the tool, made JSON-safe, as a compound call merges the values of its child. One returned value may be at most 1,000,000 characters of JSON; over it the call ends `failed/return_keys_missing`, merges nothing and logs one WARNING with the sizes. The `value` of the call record is shorter: it is cut at 8000 characters (a longer text ends with a marker, a larger container becomes a one-line marker), because prompts show the record. A large returned value is context like any other, so keep it out of the prompts that do not need it with `context_scope`.
- The final record is `{status, state, reason, target, template_identity, instance_identity, value}`: `instance_identity` is always null for a tool and `value` is present only for a non-null result.
- A tool that raises ends `failed/unexpected_error` (its message never reaches the record). A tool that outlasts its own `timeout_seconds` ends `failed/tool_timeout`: the status is `failed` so that the `on_failure` edge fires, and the reason says the OUTCOME IS UNKNOWN (the tool may still run and its side effect may still land). `max_steps` and `max_seconds` of the call do not apply to a tool.
- A started tool never runs twice. A record that carries `started` and no final end (a cancel while the tool ran, a crash, a snapshot taken mid-run and restored) ends `failed/run_lost` at the next entry, and nothing is re-run.
- A role on a call state that names a tool ends `failed/push_failed` (no run serves a role on a call state; the Tier B delegated pattern was removed).


The reference is the Call state section of [api_reference.md](./api_reference.md).

## Applying Several Tools At Once (`parallel`)

A state may declare the optional `parallel` field (definition version 5.0) when one step must apply several tools and wait for all of them: ask three search tools, run one tool per item of a list. Every branch is ONE primitive call (a tool of `API(tools=)`), read exactly as a `call` state reads its target and inputs; no branch is a frame, and a tool that needs approval is refused (`approval_required` for the whole state). The state is silent, declares no extraction and takes no role.

```json
"parallel": {"map": {"over": "queries", "target": "search", "inputs": {"query": {"var": "item"}}},
             "max_concurrency": 3, "returns": {"hits": "value"}, "on_failure": "apology"}
```

- Exactly one of `branches` (a list of calls, each `target` or `choose` plus `inputs`, at most 64) or `map` (`over` is a context key holding a list, at most 64 items; the same call shape applies to each item). In a `map` the current item is read as `item` by the `inputs` expressions (`{"var": "item.query"}`, the way `visits` is read), and a `choose` reads its `key` from the item itself, so one reply that lists `{"tool": "search", "args": {...}}` entries becomes one call per entry (`"choose": {"key": "tool", "targets": [...]}`, `"inputs": "item.args"`).
- `max_concurrency` (1 to 32, default 4) bounds how many branches run at once. `result_key` defaults to `parallel_result`; `returns` maps a parent key to the one output `value` (the whole list of entries). Each entry is `{status, reason, value}`; when the whole list is over the cap of a merged return (1,000,000 characters of JSON) each value is cut to an equal share of it and its entry also carries `truncated: true`, as does the final record (a list that fits is returned as it is).
- The loader judges the edges as it does for a `call` state: no edge may pass before a result exists, and the edge to `on_failure` must pass for `failed` and `aborted` and win outright (write it as `status in [failed, aborted]`).
- A model never writes the field: the synthesis gate G5 refuses a `parallel` state (code `call-state`) and V7 refuses the key at model origin.

How the engine applies it, in `settle`, after the turn committed (the same place and the same rules as a `call` state that applies a tool):

- The branches run once, at most `max_concurrency` at a time, each as one tool call under the same tool seam (one `tool/call` and one `tool/result` event per branch). A branch that cannot run (a name that is no tool, a missing or mistyped input) is its own failed entry and the others still run.
- The record at `result_key` is `{status, state, reason, value, mode: "parallel"}`; `value` is the list of `{status, reason, value}` entries in declared order (the `map` order for a `map`). `status` is `ok` only when every entry is `ok`; otherwise `failed` with `reason` `branch_failed`. `returns` takes the whole list (up to the primitive return limit) and is merged even when a branch failed, so the next state decides what a partial result is worth.
- No branch asks for approval: a flagged tool in any branch, or an approver with a policy, ends the state `failed/approval_required` before anything runs. Use a `call` state for a tool that needs a human.
- One `started` marker is written before the branches start. A crash, a restore of a snapshot taken during the run, or a cancel of the await leaves the record `running` with the marker, and the next entry ends it `failed/run_lost` and runs nothing again: the outcome of the branches that did start is unknown.
- A run budget (`API(context=)`) cancel token set before the start ends the state `failed/cancelled` (in a leg of a resumable run it writes nothing: the state stays `running` with no marker and the next leg runs the branches, plan 9ee64bbc D-049); set during the run, the branches not yet started are `failed/cancelled` entries in every case, because the branches that did start have run.
- A final record is written only while the conversation is still in the state and on top of its stack: a tool that pushed a frame on its own conversation gets nothing written, and the state is `run_lost` on the next entry.

## Waiting for a Notice (`wait`)

A state may declare the optional `wait` field (definition version 5.0) when the run must stop until something outside the graph happens: a payment is confirmed, a document is signed, another system answers. The state names the notice it waits for, may name a context key whose value must equal the correlation of the notice, maps parts of the notice's payload to context keys with `returns`, and routes on the record written under its `result_key` (default `wait_result`).

```json
"hold": {
  "id": "hold", "description": "Wait for the payment", "purpose": "Wait until the payment is confirmed",
  "wait": {"notice": "payment_done", "correlation_key": "order_id",
           "returns": {"receipt": "value.receipt"}, "on_failure": "sorry"},
  "transitions": [
    {"target_state": "done", "description": "Paid", "priority": 1,
     "conditions": [{"description": "ok", "requires_context_keys": ["wait_result"],
                     "logic": {"==": [{"var": "wait_result.status"}, "ok"]}}]},
    {"target_state": "sorry", "description": "It failed or was stopped", "priority": 2,
     "conditions": [{"description": "not ok", "requires_context_keys": ["wait_result"],
                     "logic": {"in": [{"var": "wait_result.status"}, ["failed", "aborted"]]}}]}
  ]
}
```

- `notice` is an ASCII identifier of at most 64 characters. `correlation_key` is a public, non-secret context key name; the state reads it, so the data-flow check wants it declared on every path to the state. The correlation is HOST-OWNED (plan 9ee64bbc, D-043, D-050): the loader refuses a wait whose `correlation_key` is not listed in the definition's `handler_only_keys`, or that any state classifies, because the user whose text the model extracts into it would receive another run's notice and payload. Listing is how you say the host writes the key: every plain extraction skips a listed key (the bulk reply of `extraction_instructions`, `required_context_keys`, `field_extractions`), a classification does not, so a classification of it is refused even then. Seed the key as an input (`"handler_only_keys": ["order_id"]` beside the states) or write it from a handler. What the rule cannot judge stays yours: a `set` expression, the `returns` of a `call` state (a child frame or a tool) and the `returns` of another wait can still copy a value into the key, and the notice payload of that other wait is untrusted text, so never route what a user typed, or what a third party sent, into the correlation key.
- `returns` maps a public, non-secret context key to `value` (the whole payload) or `value.<field>` (one key of a payload that is an object). An internal-prefixed key is refused: a notice is data from outside, and it never writes a framework key.
- The loader judges the edges as for a `call` state: every edge reads the result key, no edge may pass before a result exists, and the edge to `on_failure` must pass for `failed` and `aborted` and win outright (write it as `status in [failed, aborted]`). `result_key` is none of the return keys and not the correlation key; a return key or the correlation key may not be a result key of the definition.
- The state declares no extraction, no other form and no role. It may still `say` something or `set` keys on arrival. There is no timeout: a wait waits until its notice arrives or the host cancels the run.
- The kind needs an executor: an `API` that has none for it refuses the definition with `MissingExecutorError`, so a wait state never runs as a plain conversation state. The engine has one in its table.
- A model never writes the field: the synthesis gate G5 refuses a `wait` state (code `call-state`) and V7 refuses the key at model origin.

How it runs:

- The turn that enters the state (or, for a conversation that begins there, its first step) writes the handler-only record `{"status": "running", "state": "hold", "mode": "wait"}` and reads no notice. The run loops (`run_until_terminal` and its twins) see that record at the top of the stack before they check a budget: they try one delivery and return with `suspended` set to `awaiting_notice` (a stream just ends). `advance` stamps the step the same way, and `api.get_suspension(conversation_id)` answers it at any time.
- A notice comes from your code: `api.notify(conversation_id, "payment_done", {"receipt": "R-1"}, correlation="A-17")` (or `await api.anotify(...)`). It joins the conversation's inbox, in arrival order. The waiting state takes the first notice whose name matches and, when it declares a `correlation_key`, whose correlation equals the value of that key (same type: the int `7` is not the text `"7"`). Taking it writes the record `ok` with the payload as `value` and merges the `returns`; a declared return the payload cannot give ends the record `failed/return_keys_missing` and merges nothing. Then drive the run again: the next step routes on the record.
- A notice that comes before the wait (an early notice) waits in the inbox, and the turn that enters the state takes it at its end. A notice for a conversation whose turn is in flight is queued and the end of that turn takes it: `notify` never waits for a turn and never raises for one. A notice no state takes stays queued until the conversation ends.
- The payload must be JSON data (dict, list, text, number, true, false or null) of at most `MAX_NOTICE_PAYLOAD_CHARS` characters of compact JSON; the inbox keeps a copy. An inbox holds at most `MAX_NOTICE_INBOX` notices: a full one refuses the new notice and never drops an old one.
- A notice is data, and its payload is untrusted text (a notice often carries a third party's webhook body). It never becomes a user message, never enters the history and never answers an approval; the record keeps the payload as `value` (cut at 8000 characters) in a public context key that a prompt shows, and the declared `returns` copy it into more keys, as a tool result would be, so no instruction of a state may quote it as a command. A state that loops back to the wait waits again on every visit and takes one notice per visit.
- A set cancel token of the API's run context (`API(context=...)`) ends a waiting record `aborted/cancelled` at its next delivery attempt, so the `on_failure` edge fires. The one exception is a leg of a resumable run (an executable run with an event log, a `Runner` leg): there the token only STOPS the leg and writes no final record, so the wait is still waiting for the next leg and a notice still takes it ([Executables](./executables.md), plan 9ee64bbc D-049).
- The inbox lives in the `API` that holds the conversation. With an event log it is durable: `notify` writes the event `notice/send` (fsynced) before the notice can be taken, the state that takes it writes `notice/deliver` after its record, and `api.resume(conversation_id)` puts every notice that was sent and not delivered back in the inbox. Delivery is at least once: a crash between the record and `notice/deliver` gives the notice back, so a later visit of a wait for the same name can take it again (a `correlation_key` tells such a duplicate apart). `fork` and `restore_session` start with an empty inbox: a notice is addressed to one conversation. An executable run that stops at a wait returns `running/awaiting_notice` with its handle when its run context has an event log that stores values, else `aborted/awaiting_notice` ([Executables](./executables.md)). The `Runner` keeps such runs and wakes them: `runner.notify(handle, ...)` for one run, `runner.publish(notice, ...)` for every run that waits for it, and `runner.load()` finds them again after a restart ([The Runner](./executables.md#the-runner)).

## Roles per Phase (`roles`, `role`)

A definition may carry a table `roles` and any state may wear one entry of it with `role` (definition version 4.4). A role says who speaks in that phase: a `persona` and `instructions` (operator text), a `model`, and for a `call` state the `tools`, the `approval` and a `max_seconds` budget. It is a property of a phase and not a state kind, so the graph stays the control flow and each phase wears its role. The design record, with the tiers and the limits, is [Agents in an FSM](./agents_in_fsm.md).

```json
"roles": {
  "reviewer": {
    "persona": "A strict reviewer",
    "instructions": "Name the weakest point, then give the improved note.",
    "model": "strong"
  }
},
"states": {
  "review": {"id": "review", "description": "Review the draft", "purpose": "Review it",
             "role": "reviewer", "response_instructions": "Review the draft above."}
}
```

Design rules:

- A role holds names and operator text, never a model id, a key or a callback. `model` is a connection name (no `/` or `:`) that the host gives in a `RoleCatalog` passed as `API(roles=...)`; `tools` and `approval` are names the catalog resolves. A role with only `persona`, `instructions` or `context_scope` needs no catalog.
- Which fields a role may set depends on the kind of the state that wears it. A `conversation` state takes `persona`, `instructions`, `model` and `context_scope` (the role text goes into the reply prompt after the state context, the model serves extraction and the reply, never the classifier, and the scope can only narrow the state's own). A `call` state takes `persona`, `instructions`, `model`, `tools`, `approval` and `max_seconds`, which the loader accepts as claims and no run reads (Tier B was removed with delegated mode, a call state that wears a role is refused). `llm` and `synthesize` states take none. The loader refuses an unknown role, a role on a kind that takes none and a field the kind does not take.
- A role is a claim and never an authorization. A definition that needs a catalog it does not get, or that names a connection, tool or approval the catalog lacks, is refused with `MissingExecutorError` where it enters an `API`. `check_fsm(catalog=)` reports the same defects before that, plus warnings for a role no state wears, an ungated side-effecting tool and a path from an open-world tool to a side-effecting one.
- A model never writes a role: synthesis and `origin="model"` executables refuse the table and the field. The builders write roles only when the operator turns them on at start-up.

## Pure States: `set`, `clear`, `say`, `result` (definition version 5.0)

A state may carry five optional fields next to its kind. They default to nothing, so a definition that uses none of them is unchanged, and none of them is a state kind (a state with `set` is still a `conversation` state, or whatever its config says).

```json
"count": {
  "id": "count",
  "description": "Count the visits and decide",
  "purpose": "Keep a retry counter",
  "clear": ["draft"],
  "set": {"attempts": {"+": [{"var": "visits.count"}, 0]}, "last_state": "count"},
  "transitions": [{"target_state": "give_up", "description": "Too many tries", "priority": 1,
                   "conditions": [{"description": "Over three", "logic": {">": [{"var": "attempts"}, 3]}}]},
                  {"target_state": "work", "description": "Try again", "priority": 2}]
},
"give_up": {"id": "give_up", "description": "Stop", "purpose": "Report failure",
            "say": "I could not finish this.", "result": {"status": "failed", "reason": "budget_spent"}}
```

- `set` maps a context key to a JsonLogic expression, written in insertion order when the state is entered; `clear` names keys dropped on entry, before `set`. An expression passes the same operator allow-list and depth bound as a transition gate, array operators included.
- Keys are plain public names: no internal-prefixed name (a `set` of `_approval_granted` does not load), no reserved name, no secret-looking name, no result key of the definition, at most 64 keys. `visits` and `_visits` are reserved for the per-state visit counter (`visits.<state_id>`), so no extraction field, required key or edge-required key may use them either; a gate or a `set` may read `visits` and the data-flow check treats it as always declared. `agent_trace` is the one framework key a `set` (not a `clear`) may write: an agent graph appends its trace entries to it (build each entry with `obj`); a model-written definition may not (G5 and V7 refuse it in `set` and in `clear`).
- `say` is static text shown to the user with no model call (plain text, at most 5000 characters). A state with `say` may not also set `response_instructions` (two reply sources; the loader refuses it, even for an empty one).
- `result` is `{status, reason}`: a core `Status` (default `ok`) and an optional core `Reason`, valid only on a terminal state (one with no transitions). It labels the outcome and authorizes nothing.
- `origin` is written by a macro expander and by nothing else; a model-origin document that sets it is refused (G5 `origin-set`, V7).
- A model-written definition may use `set`, `clear`, `say` and `result` only with public keys (G5 and V7 refuse an internal, reserved or secret-looking key, one it reads in an expression, and one listed in `handler_only_keys`), and may not read `visits` yet.

### What the engine does with them

- **Arrival effects.** When a state is entered, in this order: `clear` drops its keys, `set` evaluates each expression in insertion order with the one JsonLogic evaluator over the context data plus the `visits` overlay (a later expression sees an earlier one's value), then the visit counter is incremented. Effects run on a transition (inside its rollback, before the POST_TRANSITION handlers) and for the initial state when a conversation starts (before the first extraction and the START handlers). A restore, `fork` or `resume` is not an arrival and runs none. For a `call` state the effects come first, then the call decision.
- A `set` expression that evaluates to `None` drops its key; a written value is a copy; the CONTEXT_UPDATE handlers run once for the keys written or dropped. An expression that fails (a bound of the evaluator, an unsupported operand) or a write the key rules refuse fails the whole transition: state, data and metadata are put back as for a failing POST_TRANSITION handler, and the turn raises `TransitionEvaluationError`. At start the conversation is not registered.
- **Visits.** `{"var": "visits.<state_id>"}` is the number of arrivals at that state, 0 for a state not yet entered. A self-loop is a visit; a turn that stays (BLOCKED, or the classifier chose to stay) is not; the initial state counts 1. In a `set` expression the counts are those before the arrival that reads them. The counter lives under the internal key `_visits`, never in `get_data()`, prompts or classifier input, and is kept only for a definition that reads it (a gate or `set` expression that reads `visits`, or a state that has `set`, `clear` or `say`): any other definition has the same context, snapshots and log blobs as before. It is carried by the event log (so `fork` and `resume` continue the count) and by `FileSessionStore` (`SessionState.metadata["completion_context"]["_visits"]`); a session saved without it restarts the counts at a restore.
- **Say.** The reply of a state with `say` is the static text, with no model call, at the greeting, the turn and the stream (one chunk), appended to the history like a generated reply. Nothing is logged as a model request.
- **Terminal result.** `AdvanceResult.result` is the `StateResult` of the terminal state a step ended in (`None` while the run continues or when that state declares none); `run_until_terminal` returns it on its last step.

The default definition version is 5.0 and the five fields are its tier: a file that declares an older version and uses one gets the usual version warning. An explicit `"version": "4.4"` is below the default now, so its `fsm_id` moves once; `fsm-llm-validate --upgrade` stamps 5.0 and restores it.

### The form record

A state that runs a form (today the `call` state) writes one record under its `result_key`. `fsm_llm.core.definitions.results.form_record(state_id, status, reason=None, value=None, **extra)` builds it and `FormRecord` is its type: `status` and `state` are always present; `reason` and `value` are present only when they are not `None`, so an absent key means null; the form's own keys (`target`, `mode` and the identities of a call) follow. A falsy value that is not `None` (`0`, `""`, `False`, `[]`) is kept. The record of a `call` state is built through it and is unchanged. `Reason.MALFORMED_OUTPUT` (`malformed_output`) names a model reply whose tool call the provider could not read.

## Templates (`template`, `$`, `$each`)

A definition whose top level has a `template` header is a template: it is expanded when it is loaded, before the definition is validated, so `fsm-llm-validate`, `check_fsm` and `API` judge and run the expanded graph and never the syntax. A document with no `template` key is read as it is: its `fsm_id` and every request it makes stay what they were. The expander is a pure function of the document and its options; it reads no context, no clock and no model, and runs no handler.

```json
{
  "template": {"id": "tool-fan-out", "options": {"tools": ["search", "calc"]}},
  "name": "FanOut",
  "states": {
    "pick": {
      "transitions": [
        {"$each": {"over": {"var": "options.tools"}, "as": "tool", "index": "i",
                   "do": {"target_state": {"$": {"cat": ["use_", {"var": "tool"}]}},
                          "description": "Use the tool", "priority": {"$": {"+": [{"var": "i"}, 1]}}}}}
      ]
    },
    "$each": {"over": {"var": "options.tools"}, "as": "tool",
              "do": {"$key": {"cat": ["use_", {"var": "tool"}]}, "$value": {"id": {"$": {"cat": ["use_", {"var": "tool"}]}}}}}
  }
}
```

(The sketch shows the shape only: the other fields every state needs are left out.)

- **Header.** `template.id` names the template (letters, digits, `_`, `.`, `:`, `-`, at most 100 characters) and becomes the `origin` of every state the expansion emits; `template.options` declares the options and their defaults. A caller overrides a declared option (`load_fsm_from_file(path, options=...)`, `check_fsm(data, options=...)`, the expander directly) and may name no other (`unknown_option`). The header is dropped from the output.
- **`{"$": <expression>}`** (the only key of its object) is replaced by the value of the JsonLogic expression, evaluated over `{"options": ...}` plus the names bound by the enclosing `$each`. The operators are those of a gate. `options.NAME` must name a declared option (`unbound_option`; only the first segment under `options` is checked). The value is copied, so an output never shares an object with the options.
- **`{"$each": {"over": <expression>, "as": "name", "index": "name", "do": <node>}}`** (`index` optional) expands `do` once per element of the list `over` yields, with the element and its position bound to the names. As the only key of a list element it splices the results into that list. As the key `$each` of an object (its value one spec, or a list of specs) its `do` is `{"$key": <expression>, "$value": <node>}` and the pairs become entries of the object beside its static keys; a key produced twice is `duplicate_key`. A name is a plain identifier, is not `options` and may not rebind a name of an enclosing `$each`.
- **Reserved keys.** Inside a template every other key starting with `$` is an error (`reserved_key`). To emit one, build it with an expression: `{"$": {"obj": ["$ref", "#/x"]}}`. A document with no header is never read for `$` keys.
- **Bounds** (`MAX_EXPAND_*` in `constants.py`): 100000 nodes (every node visited, every `$each` iteration again), nesting depth 128, 256 elements per `$each`, 5000 expressions, 1000000 bytes of expanded JSON. Past one, the expansion raises `ExpansionError` with the code of the bound (`too_many_nodes`, `too_deep`, `too_many_items`, `too_many_evaluations`, `output_too_large`); a deep document never raises `RecursionError`. Arithmetic of JsonLogic yields floats (`{"+": [0, 1]}` is `1.0`), which the loader accepts where an integer field wants a whole number.
- **Origin.** Every state of the output gets `origin` equal to the template id; a template state that sets `origin` itself is `origin_set`.
- **Identity.** The `fsm_id` of an expanded definition is the digest of the EXPANDED definition, as for any definition (so two option sets give two ids). `fsm_llm.core.definitions.expand.template_identity(doc, options)` is the digest of the template document plus the effective options.
- **A model never writes a template.** G5 (`template-set`) and V7 (a model-origin body) refuse a top-level `template` key and any key of the syntax (`$`, `$each`, `$key`, `$value`) at any depth. `$hole` of a pattern body is a different mechanism and is not judged. `fsm-llm-validate --upgrade` never rewrites a template file.
- **A pattern body may be a template** (plan b6b24aef, step 1). The `body.fsm` of a `pattern` executable may carry the header `{"template": {"id": "..."}}` with no `options`: the options are the ones of the pattern, and instantiation expands it after the variants, the holes and the text variables are filled. An option value with a `$` key or a `{{` is refused there (`option_syntax`, `option_marker`). Contract: [Executables](executables.md#the-pattern-body).

## Designing for Agents

Agent patterns (`fsm_llm.agents`) are FSMs too, and most are JSON files (`fsm_llm/agents/patterns/`, kind `pattern`, see [Executables](executables.md)): a static template whose tool section is filled from the run's tool registry, and a list of handlers the agent binds to its states. The core ReAct loop is a 3-4 state FSM: **Think -> Act -> Observe -> Conclude**. Tool execution happens via handlers, not state instructions.

Design rules follow from the pattern files. The `description` of an agent FSM is static text, never the caller's task: the task is an input of the run (`task`), so an agent definition keeps one `fsm_id` however many tasks it runs, and any text a caller supplies reaches the model as data, not as definition text. (These still depend on the caller: the key names of its `initial_context`, the tool section when the registry is a `SemanticToolRegistry`; see the known limits in [Executables](executables.md#known-limits).) An FSM that must change shape with its input, such as a chain with one state per step, is a template with `$each` over records derived from typed options (`patterns/prompt_chain.json`), with the caller's texts put in after the expansion, never spliced into it.

For agent-style flows that accumulate intermediate results across turns, `WorkingMemory` (`fsm_llm.WorkingMemory`) provides named buffers (`core`, `scratch`, `environment`, `reasoning`) so tool outputs and intermediate reasoning are organized rather than flattened into one context dict. Note the reach: buffer data is merged into the Pass-1 per-field extraction prompt only (default `context_keys`), never into the Pass-2 response prompt, which reads `context.data` alone; put anything the response model must see in `context.data` (via `update_context` or a handler). Intermediate states can also set an empty `response_instructions` to skip the Pass-2 response LLM call entirely (see the 2-pass notes), which is the common pattern for tool-dispatch states inside a ReAct loop.

## Anti-Patterns to Avoid

| Anti-Pattern | Problem | Fix |
|-------------|---------|-----|
| Megazord State | One state handles everything | Split into single-responsibility states |
| Dead End | Error state with no transitions out | Add recovery/retry transitions |
| Infinite Loop | State transitions back to itself | Add max retry logic or a fallback transition |
| Context Blackhole | Too many `required_context_keys` at once | Collect progressively across states |
| Runaway Narrator | A state that only narrates, with an unconditional edge out: it moves on at the next message | Gate the edge on a decision (see [A State the User Can Discuss](#a-state-the-user-can-discuss)) or ask a question |

## Testing FSMs

```python
# Validate structure
from fsm_llm import validate_fsm_from_file
result = validate_fsm_from_file("my_fsm.json")  # checks reachability, missing transitions
```

Or from the command line:

```bash
fsm-llm-validate --fsm my_fsm.json
```

Test all paths, context flow, and edge cases (empty input, very long input, off-topic).

---

**Next:** [Handler Development](./handlers.md)
