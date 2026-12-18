# FSM Design Guide

> Covers FSM-LLM v0.16.0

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

A state may declare the optional `llm` field. Its Pass 1 is then one native tool-calling call (`tools`, raw OpenAI function schemas, or `functions`, executable ids whose schemas are built from their contracts at run time) or one JSON-schema call (`response_format_key`, an internal context key holding the response format), never more than one, over `[system(instructions)] + context[messages_key]`. The field was named `completion` until definition version 5.0; it is `llm` now (the keys `completion_result` and `_completion_messages` are context keys and keep their names). The result `{kind, text, calls}` lands in `result_key` (default `completion_result`) with the uniform form record beside it (`status`, `state`, and `reason` and `value` when set), and transitions route on `<result_key>.kind`:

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
- Five optional fields tune the call (definition version 5.0). `"plain": true` makes it a plain-text turn: no tools and no schema, instead of `tools`, `functions`, `extract` or `response_format_key` (exactly one of the five is set), and the reply arrives as `kind` `final`. `"extract"` is a list of public context keys the reply fills: the request adds one system section asking for ONE JSON object holding them and each key the reply holds is written to the context key of its name. `"functions"` is a list of executable ids offered to the model as native tool calls, or a JsonLogic expression over the state's scoped context that selects such a list at run time; each name resolves to a tool or a frame and its provider schema is built from its contract at run time (a tool's parameter schema, or a frame's declared inputs as strings). A dotted, slashed or colon-bearing id is offered under a provider-safe wire name (any other character becomes `_`, cut to 64), a named `tool_choice` follows the same map, and a returned call name is mapped back to the id in the record (two ids that share a wire name are refused). `"max_tokens"` (an integer of 1 or more) is the token limit of this one request. `"purpose"` is the label the event log records for the call; it is never a request field. A state that omits them sends the same bytes as before, and a model-written document may set none of them.
- `"say": true` (definition version 5.0) makes the reply to the user this state's OWN call text: when a turn ends (stays) on the state, Pass 2 speaks the `final` text of the record the state just wrote, with no second model call, exactly as a state-level `say` does. A record that is not a `final` with text leaves Pass 2 as it was. A model never writes it.
- Core runs no tool. Run tools on the next state: in a handler, or in a `call` state whose `returns` writes the grown transcript back (the `native_fc` agent does the latter).
- A definition that declares an explicit `version` below 5.0 and holds `completion` still loads (the reader renames it to `llm`, and the validator warns that the file needs 5.0); under 5.0 or with no `version` the field `completion` is refused. `fsm-llm-validate --upgrade FILE` rewrites the file.

## Procedures Written on Demand (`synthesize`)

A state may declare the optional `synthesize` field when a sub-conversation cannot be written ahead of time. The state carries a goal. It is a derived form: the loader expands it into `call` states, and an `API` given `**fsm_llm.synthesis.SynthesisRegistry(...).api_options()` has a model write a child FSM for the goal, checks it, runs it on the host's model as a pushed child and merges back only the declared `return_keys`. The state itself is silent and routes on the result the form writes to `synthesis_result`:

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
- The state declares no extraction, no `llm` and no other form. It loads as `call` states, so an `API` with no target resolver refuses the definition with `MissingExecutorError`: pass `**registry.api_options()` and drive the host with the core loops (or with `registry.drive` after each user message). `fsm-llm-validate` and `load_fsm_definition` accept the definition without a registry.
- A state entered again by a transition obtains again (a reuse, when the library holds the procedure).

The guide is [synthesis.md](./synthesis.md).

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

- Precondition: `API(targets=...)`, keyword-only and internal like `executors=`. A bare `API` refuses a definition that holds a `call` state with `MissingExecutorError` naming the resolver; the loader and `fsm-llm-validate` accept it. Frame mode runs targets with the label `fsm`, `strategy` or `procedure` ([the label](executables.md#the-label)); a `pattern` resolves only with a frame program (a built-in pattern that needs no tool or callable, or a configured agent registered with `Agent.as_executable`); any other id or pattern resolves to nothing and the call ends `failed/unknown_target`. Every target has the output `answer`.
- Route on `call_result.status` (`ok`, `failed`, `aborted`; `running` while it works) and write the failure edge as `status in [failed, aborted]`, as for `synthesize`: every edge must read the result key and the loader refuses an edge that could fire before a result exists. The failure edge must also win outright at the `failed` and the `aborted` sample (no earlier-priority edge passes there and no tie); put a retry gate on an edge with a lower priority number. An edge of its own for `aborted` (`status == aborted` to another state, ahead of the failure edge) is refused for the same reason: make `on_failure` a router state whose own edges branch on `call_result.status` for `aborted` and `failed`, as in the synthesize section above. The router costs one turn: it is silent and a transition runs on the turn after the state is entered, so after a failure the conversation stops in the router and the next turn gets an empty reply before it moves on; the single failure edge `status in [failed, aborted]` straight to a reply state has no such turn.
- The child receives only the declared `inputs` (copied, never the parent's whole context, an internal key or an approval grant) and the parent receives only the declared `returns`. Both lists hold public key names; the loader refuses an internal-prefixed or secret-looking name (the parameter names of an `inputs` mapping are the one exception, see below). A declared return the child did not write ends `failed/return_keys_missing` and merges nothing. A `strategy` target that declares no `returns` hands back every key of its own `results` map that the child wrote.
- `max_steps` and `max_seconds` are the child frame's lifetime budget. A child that spends it ends `aborted/budget_spent` with no merge, and the parent takes the failure edge. The other reasons are `unknown_target`, `inputs_missing`, `depth_refused`, `push_failed` and `provider_error` (the child's greeting could not be generated).
- `preserve_history` (a bool, default false; definition version 5.0) pushes the child as `push_fsm(preserve_history=True)` does: the child starts with the caller's exchanges as its conversation history, so its prompts (the greeting included) show them in the normal history section under its own `max_history_size`, and the pop adds `_sub_conversation_summary` (the child's definition name, final context and exchange count) to the caller. It applies to a frame target, whichever one `choose` picks. A tool has no history to receive: a call that resolves to one ends `failed/push_failed` with one WARNING and the tool does not run (the loader cannot tell a tool from a frame, so the refusal is at run time). A restart (`resume`, `fork`) rebuilds the frame with the flag its push logged. A definition that omits the field keeps its `fsm_id`.
- `choose` takes `key` (the context key that holds a target id), a closed non-empty `targets` list and an optional `fallback` from that list. A value outside the list takes the fallback, else the call ends `failed/unknown_target`. Write the key from a handler or an earlier state. If a user message must never pick the target, list the key in `handler_only_keys` (the reasoning orchestrator does so for `classified_problem_type`). `targets_from {capability}` records where the list came from and is never resolved by core.
- The state runs when a transition enters it, in that turn; the engine pushes the child at the end of that turn, so the next message (or the next message-free step) goes to the child. Core pops the child at its end or budget stop, the parent stays in the call state, and the next parent turn takes the exit edge. `run_until_terminal` does all of this for you; a stream does it at its start and at its normal end.
- The result key is skip-if-set per call state, for a turn that begins in the state (a start, a restore, a fork): a record of its own is not applied again. A call state ENTERED AGAIN by a transition starts a new call: the transition, after its handlers, blanks the record the state itself stamped on an earlier visit (set to `None` in place), so the call is applied and an approver asked on every pass of a loop (plan b6b24aef D-012); a handler-free graph needs no `clear` for it (the loader refuses a `clear` of a result key).
- Known limits: a target with the label `procedure` runs with no lifecycle check, so do not list a model-written procedure in a `choose` list an untrusted value can reach; a child ended from outside (`end_conversation` on the child) leaves the parent stuck until the host ends the root; delegated mode (a built-in pattern run off the turn on a daemon thread) was removed (plan 984b4c50, D-003): a call to a `pattern` with no frame program ends `failed/push_failed` in Pass 1 and the same turn takes `on_failure`, and a stored `running` record of `mode: delegated` ends `failed/unknown_target`; run such an executable through `Executable.run`, `fsm-llm-run` or an agent, see [Executables](executables.md).

### Running a target in the background (`spawn`)

A `call` state with `"spawn": true` (plan b437dce8 step 11, D-001; definition version 5.0) does not push its target as a frame of the parent's stack. It starts it as a run of its OWN: its own conversation tree and event log, hosted by the [`Runner`](executables.md#the-runner) that started the spawning run. The parent keeps going, answers its user and joins the child later with a `wait` state.

```json
{
  "launch": {
    "id": "launch", "description": "Start the researcher", "purpose": "Run it in the background",
    "call": {"target": "researcher", "inputs": ["topic"], "on_failure": "failed",
             "spawn": true, "handle_key": "child", "as": "researcher_1",
             "inbox": [{"notice": "go", "payload": {"depth": 2}}]},
    "transitions": [
      {"target_state": "chat", "description": "started", "priority": 1,
       "conditions": [{"description": "ok", "requires_context_keys": ["call_result"],
                       "logic": {"==": [{"var": "call_result.status"}, "ok"]}}]},
      {"target_state": "failed", "description": "not started", "priority": 2,
       "conditions": [{"description": "failed", "requires_context_keys": ["call_result"],
                       "logic": {"in": [{"var": "call_result.status"}, ["failed", "aborted"]]}}]}
    ]
  },
  "join": {
    "id": "join", "description": "Wait for the researcher", "purpose": "Collect its outputs",
    "wait": {"notice": "call_done", "correlation_key": "child", "on_failure": "failed",
             "returns": {"findings": "value.outputs"}},
    "transitions": ["... the same two edges on wait_result ..."]
  }
}
```

The definition lists `child` in `handler_only_keys` (a wait's `correlation_key` must be one).

- The record. Pass 1 writes the `running` record `{mode: spawn}`; `settle` mints the child's handle, writes it into the record, asks the Runner, and then writes ONE final record `{status: ok, mode: spawn, handle, member}` together with the `handle_key` key. The handle is an id of the shape `run-<32 hex>`, which the prompt builders leave out of every context they render: the record, the key and a `call_done` payload keep it for gates, waits and returns, and no model sees it. A refusal is a final `failed` record with the reason: `push_failed` (no Runner holds the run: a bare `API`, or a run started with `Executable.run`; the Runner is at `max_live`; the member name is taken; the target is a tool, a configured agent frame or a pattern, which are not graph runs), `unknown_target`, `inputs_missing` (the child declared an input it was not given, or refused its start), `depth_refused` (the spawning run is at `DEFAULT_MAX_STACK_DEPTH` levels), `run_lost` and `budget_spent` (the shared `RunBudget.max_runs` is spent; the record also says `shared_budget: runs`).
- At most once. The handle is written into the record before the Runner is asked, so a settle that died or was cancelled asks again for the SAME handle: the Runner accepts the child its log already holds (its `run/start` names this parent and this target) and starts nothing. A handle that names any other run is `run_lost`. The record is evidence, never an instruction: target, inputs, member and inbox are read from the parent's own state.
- Inputs. The child gets the inputs its contract declares and no other (the others are dropped with one WARNING); it is a root run, so an undeclared input would be refused.
- `inbox` (at most 8 `{notice, payload}` entries, payload JSON of at most 10,000 characters, no expression: the author writes the data) is queued in the child as notices of source `user` after its `run/start` and before its first step, so a child that waits for a go-ahead needs no outside sender. If the process dies before the last entry is logged, the retry of the spawn sends the ones that are missing.
- `as` (the model field is `member`; an ASCII identifier that is not `parent`) writes the handle into the hidden `metadata` buffer of `RunContext.memory` under `<root handle>/<member>` (in a `Runner(team=True)` tree, whose memory is its own, under the name alone); the name is used once per tree, another tree of the same Runner takes it too, a second spawn under it ends `failed/push_failed` and leaves the first entry alone. With no memory the member is only in the record. The buffer never reaches a prompt.
- No `returns`, `max_steps`, `max_seconds` or `preserve_history`: nothing exists to return when the parent moves on, and the child is a root run under the Runner's own limits (the shared ledger still charges its steps and `max_runs`).
- Cancel and close. The child's cancel token is linked to its spawner's: a set token stops the child between steps, and it stays OPEN in its log (a later `load` resumes it). A spawner that ENDS without joining ends its open children `aborted/cancelled`, idle or running, and theirs. `Runner.close()` and `aclose()` set every child's token and join the threads or await the tasks for at most `LANE_WAIT_SECONDS`.
- The join. When the child's log holds its `run/end` the Runner owes its spawner the notice `call_done`: source `run`, correlation the child's handle, payload `{handle, status, reason, outputs}` (the declared outputs the child wrote; over the payload cap, `outputs` is `null` and `outputs_cut` is true). It is delivered at least once, to a parent that is indexed, idle and not waiting for its approver or user (a run's notice never answers those, so it is kept until the parent reaches its wait); a restart rebuilds the debt from the logs, and a parent that already holds a `call_done` of that child is never sent a second. The wait takes it as any notice (a notice that arrives before its wait is kept in the inbox). Every string leaf of the payload reaches the context under `RUN_UNTRUSTED_LABEL`, the child's outputs included; the engine's own `handle`, `status` and `reason` are the exception when they hold what the engine writes, so a gate reads `value.status` with `==`.
- A model-written document may not set any of the four fields (G5 refuses every `call` state; V7 refuses each key by presence).
- Known limits: a sync caller hosts each child on a daemon thread, so `Runner(max_live=)` bounds the threads; `aspawn` returns once the child's `run/start` is logged, and its greeting is a model call; a child that does not start within `MAX_SPAWN_START_SECONDS` (600) is refused `failed/push_failed` and cancelled, and if its `run/start` lands later it ends `failed` at once, is never resumed and owes no `call_done`; the child's `run/end` writes its outputs blob inline on the thread that ends it.

### A tool as the target, and inputs as expressions

A `call` state may name a TOOL instead of an executable (plan 31d45e86, step 7; one namespace, [Executables](executables.md#one-namespace-tools-are-primitives)). Give the engine the tools with `API(tools=ToolRegistry)`; a name that no executable answers is looked up there, in `choose.targets` as well (a list may mix tool names and executable ids). The tool is applied IN PLACE: no frame is pushed. The turn that enters the state only DECIDES (it writes a `running` record of `mode: primitive`, which rolls back with the turn); after the turn committed, `settle` writes a `started` marker into that record, runs the tool once on a worker thread and writes ONE final record plus the declared `returns`. A tool that needs a person's approval runs only after the host's approver granted that call (next section).

#### Approval of a tool

A tool registered with `requires_approval=True` is asked about before it starts (plan 31d45e86, step 8). The host gives the approver with `API(approver=HumanInTheLoop(approval_callback=...))` (a `RunContext` carries none); a definition cannot name or supply one.

- The turn that enters the state decides nothing about approval. After it committed, `settle` asks: the callback runs on a worker thread (a human wait never blocks the loop), under the turn scope, so `approval/request` and `approval/outcome` are written when an event log is on. The approver sees the raw resolved parameters and a filtered context summary, never an internal-prefixed or secret-looking entry; it is handed copies, so editing them changes nothing the tool gets. The model never sees the ask.
- Who is asked: a policy decides alone (it may gate an unflagged tool, and it may let a flagged one run), a callback without a policy gates the flagged tools, an approver with neither refuses a flagged tool. A tool that is not gated runs with no ask and no approver.
- The yes is bound to one call: the tool, the canonical digest of the resolved inputs, the conversation and the state. It is a strict `True` only (`None`, `1`, `"yes"` and a timeout are a denial), is kept in memory, is spent by the one run it was made for and is read again against the call derived from the context AFTER the ask, so inputs that changed during a long wait are never run on the old yes (nothing is run or written; the next entry asks again for the new call). The tool runs with `gated=True`, so a retrying registry never reruns it.
- Outcomes (the record is `failed` so the `on_failure` edge fires): `approval_required` (no approver, an approver that raises, a gated call with no callback), `approval_denied` (a no, a non-bool, a timeout of `approval_timeout`), `cancelled` (the run's cancel token was set before or during the ask: the tool does not run and no `started` marker is left; nobody is asked once the token is set, a policy that gated the call included; in a leg of a resumable run nothing is written at all, so the next leg asks again). The ask is not charged to the tool's `timeout_seconds`; a run loop's `max_seconds` counts it unless the call state is listed in `seconds_exempt_states`.
- A pending answer: an approver that cannot decide now (a person asked out of band) has its callback return `Reason.AWAITING_APPROVAL` (`from fsm_llm.core.codes import Reason`; the member itself, its string is a denial). The tool does not run, the record stays `running` with `"awaiting": "approval"` and no `started` marker, and the conversation waits: `advance` stamps `suspended=Reason.AWAITING_APPROVAL`, `api.get_suspension(conversation_id)` answers it, and the run loops return with that stamp (asking the approver once more before they return) instead of spending their budget. The probe reads the record before the budgets, so a yes given at that ask runs the tool even in a round whose step or time budget is already spent (the loop raises right after): a waiting run spends nothing, an approved call does. Every later entry (a step, a message, a run loop, `Executable.resume` after a restart) asks the approver again, so the approver keeps its own pending answers between asks; only a strict `True` given then runs the tool, once. A notice, a user message, a record key and the event log never answer it, and a cancel token set while it is pending ends the call `cancelled` (in a leg of a resumable run it leaves the approval pending). A policy decides only whether to ask, never pending. The request names the call: `ApprovalRequest.call_digest` (the sha256 of the tool, its resolved inputs, the conversation and the state; stable across asks of one call) and `ApprovalRequest.conversation_id` (the run's root conversation, the handle of its result) are read-only evidence, never a grant. Keep a pending answer under the digest, so one yes covers one call and no copy of it: a fork, a restored session or a second run with the same inputs has another digest. Known limit: the digest has no part for the VISIT, so a loop that applies the same call state with the same inputs twice in one conversation asks about two calls with one digest: spend a stored yes once. A leg of an executable run (`arun`, `aresume`, the `Runner`) gives its `API` the cancel token of its run context, and nothing else of it, so a cancel set while the human decides refuses the yes there too: the tool does not run.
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
- A role on a call state that names a tool narrows and asks: its `tools` bound the name (a name off the list ends `failed/unknown_target`) and its `approval` is asked in addition to the API's approver. A tool makes no model call, so the persona, instructions and model of the role give nothing, and `max_seconds` bounds a frame, not a tool. A frame target runs under the role as its ambient role (see Roles).


The call state is described further in [executables.md](./executables.md).

### A graph that is a value as the target (`eval`)

A `call` state may evaluate a graph instead of naming one. `eval` is the third alternative (exactly one of `target`, `choose` and `eval`, definition version 5.0):

```json
"call": {
  "eval": {"graph": {"var": "procedure"}, "allow": ["search", "summarize"]},
  "inputs": ["topic"],
  "returns": {"answer": "found"},
  "on_failure": "apology"
}
```

`graph` is a JsonLogic expression that yields an FSM definition as a JSON object, usually `{"var": "<key>"}`. `allow` is the closed list of tool and executable names that graph may use; an empty list allows none. The value is read and judged when the call is pushed, after the turn committed:

1. It is bounded (size, nodes, nesting) and judged as text a model wrote: no `persona`, `roles`, `role`, `origin`, template syntax, model or llm settings, regex patterns, `synthesize`, `parallel` or `wait` states, no `spawn`, `inbox`, `as`, `handle_key` or `preserve_history`, and no reserved, internal or secret-looking key name anywhere it names a key. It must load, pass `fsm-llm-validate` and have no flow error.
2. Every tool and executable it names must be on `allow`, within the `tools` of the role the call state wears (or of the role frame around it), within the allow-list of the evaluated graph around it, and served by the host.
3. It is pushed as a frame with only the declared `inputs` and popped with the declared `returns`. While it runs, the frame and every frame pushed from inside it resolve only the allowed names. A tool that needs approval is asked of the host's approver as anywhere else. A call with no `max_steps` gives the frame 100 turns.

A refusal is a final record and takes `on_failure`: `unknown_target` for a name off the list, `push_failed` for any other finding (the record carries the closed `findings` codes and never a word of the graph), `depth_refused` when evaluated graphs would nest deeper than three, `budget_spent` when the run's `max_runs` is spent. A graph may itself hold a `call` with `eval`; its `allow` must be a subset of the outer one.

The record holds the `graph_digest` of the value. After a restart, a `resume` or a `fork` the value is read again from the parent's context: another value, or a value the restore did not keep, ends the call `failed/run_lost` and nothing of the frame runs on. Keep the value under a public key when the run must survive a restart (internal keys are dropped on restore); a public key is also visible to the prompts of the parent's states, which `context_scope` can narrow.

A model never writes this form: synthesis and the meta-builder's check refuse a document that holds `eval`.

## Applying Several Tools At Once (`parallel`)

A state may declare the optional `parallel` field (definition version 5.0) when one step must do several things and wait for them: ask three search tools, run one tool per item of a list, or start three graphs at once. The branches of one state are all tools or all runs. A tool branch is ONE primitive call (a tool of `API(tools=)`), read exactly as a `call` state reads its target and inputs, and a tool that needs approval is refused (`approval_required` for the whole state). A branch that is a run is described in "Branches that are runs" below; no branch is ever a frame. The state is silent, declares no extraction and wears no role itself (a branch may).

```json
"parallel": {"map": {"over": "queries", "target": "search", "inputs": {"query": {"var": "item"}}},
             "max_concurrency": 3, "returns": {"hits": "value"}, "on_failure": "apology"}
```

- Exactly one of `branches` (a list of calls, each `target` or `choose` plus `inputs`, at most 64) or `map` (`over` is a context key holding a list, at most 64 items; the same call shape applies to each item). In a `map` the current item is read as `item` by the `inputs` expressions (`{"var": "item.query"}`, the way `visits` is read), and a `choose` reads its `key` from the item itself, so one reply that lists `{"tool": "search", "args": {...}}` entries becomes one call per entry (`"choose": {"key": "tool", "targets": [...]}`, `"inputs": "item.args"`).
- `max_concurrency` (1 to 32, default 4) bounds how many branches run at once. `result_key` defaults to `parallel_result`; `returns` maps a parent key to the output `value` (the whole list of entries), or, with an `aggregate`, to `aggregate` or `aggregate.<field>` (see below). Each entry is `{status, reason, value}`; when the whole list is over the cap of a merged return (1,000,000 characters of JSON) each value is cut to an equal share of it and its entry also carries `truncated: true`, as does the final record (a list that fits is returned as it is).
- `join` (plan b437dce8 step 8; omitted is `"all"`) says when the state is done: `"all"` needs every branch `ok` and always runs every branch; `"any"` needs one; `{"quorum": n}` needs `n` (at most the number of branches of a `branches` list; a `map` shorter than `n` can never meet it and fails). Once an `any` or quorum join is met no further branch starts, and a branch that never started is an `aborted/cancelled` entry; the record is one entry per branch either way. A branch that had already started is not interrupted (a thread cannot be): it runs to its end and its entry is recorded as it came, so the join waits for it. A run that stops by its own cancel token still records its unstarted branches `failed/cancelled`.
- `aggregate` names one tool of `API(tools=)` that runs ONCE after the join, with the whole list of entries (aborted ones included) as its one parameter `entries`, even when the join failed, so it can decide what the partial result is worth. The record gets `aggregate`, an entry `{status, reason, value}` (its value cut for prompts); `returns` takes the whole value of the tool as `aggregate`, or one key of it as `aggregate.<field>`, only when it succeeded. A name that is no tool ends the state `failed/unknown_target` before any branch runs; a flagged tool refuses the state as a flagged branch does; a tool that fails, with the join met, ends the state with its reason (`unexpected_error`, `tool_timeout`, ...), and a missing field is `return_keys_missing`. It is covered by the one `started` marker, so it never runs twice.
- The loader judges the edges as it does for a `call` state: no edge may pass before a result exists, and the edge to `on_failure` must pass for `failed` and `aborted` and win outright (write it as `status in [failed, aborted]`).
- A model never writes the field: the synthesis gate G5 refuses a `parallel` state (code `call-state`) and V7 refuses the key at model origin.

How the engine applies it, in `settle`, after the turn committed (the same place and the same rules as a `call` state that applies a tool):

- The branches run once, at most `max_concurrency` at a time, each as one tool call under the same tool seam (one `tool/call` and one `tool/result` event per branch). A branch that cannot run (a name that is no tool, a missing or mistyped input) is its own failed entry and the others still run.
- The record at `result_key` is `{status, state, reason, value, mode: "parallel"}`; `value` is the list of `{status, reason, value}` entries in declared order (the `map` order for a `map`). `status` is `ok` only when the join is met (by default every entry is `ok`); otherwise `failed` with `reason` `branch_failed`. `returns` takes the whole list (up to the primitive return limit) and is merged even when a branch failed, so the next state decides what a partial result is worth.
- Each runnable tool branch is judged by the one approval gate (`primitive_approval.review`): a branch the approver denies, or that nobody can decide, is its own failed entry (`approval_denied`, `approval_required`) and the others still run, and a granted branch runs with a grant bound to that exact call. An answer of PENDING leaves the record `running` with `awaiting: "approval"` and no marker, and the run suspends with `awaiting_approval`. The `aggregate` tool is the one exception: it has no fixed call to ask about, so a flagged `aggregate` tool, or an approver with a policy beside an aggregate, ends the whole state `failed/approval_required` before anything runs.
- A tool branch may wear a `role` with the fields a `call` state's role takes: its `tools` narrow the name the branch may apply (a name off the list is that branch's own `unknown_target` entry and the other branches still run) and its `approval` is asked in addition to the API's for that branch. It has no persona, instructions or model to give (a tool makes no model call). A run branch wears its role through the `Runner` (see "Branches that are runs").
- One `started` marker is written before the branches start. A crash, a restore of a snapshot taken during the run, or a cancel of the await leaves the record `running` with the marker, and the next entry ends it `failed/run_lost` and runs nothing again: the outcome of the branches that did start is unknown.
- A run budget (`API(context=)`) cancel token set before the start ends the state `failed/cancelled` (in a leg of a resumable run it writes nothing: the state stays `running` with no marker and the next leg runs the branches); set during the run, the branches not yet started are `failed/cancelled` entries in every case, because the branches that did start have run.
- A final record is written only while the conversation is still in the state and on top of its stack: a tool that pushed a frame on its own conversation gets nothing written, and the state is `run_lost` on the next entry.

### Branches that are runs

A branch whose target resolves to a graph executable, and a branch that holds an inline `graph`, starts as a run of its own (its own conversation tree and event log) under the `Runner` that hosts this run, exactly as a `call` state with `spawn` does. All runs of the state start at once; the state then waits for their ends and joins them.

```text
"parallel": {
  "branches": [
    {"target": "research.web", "inputs": ["topic"], "role": "researcher"},
    {"target": "research.papers", "inputs": ["topic"]},
    {"graph": {"fsm": {"name": "critic", "description": "...", "initial_state": "say",
                       "states": {"say": {"id": "say", "description": "...", "purpose": "..."}}},
               "outputs": ["verdict"]},
     "inputs": ["topic"]}
  ],
  "join": {"quorum": 2}, "returns": {"findings": "value"}, "on_failure": "apology"
}
```

- A branch declares exactly one of `target`, `choose` and `graph`. `graph.fsm` is an FSM definition that belongs to the document: it is loaded with the document (a graph that does not load refuses the document), its inputs are the parameters of the branch and `graph.outputs` are the keys it returns. It runs with the private tools, the approver and the role catalog of its document. A `map` starts one run per item of its list.
- While the runs work, the state is suspended with `awaiting_notice` (`get_suspension`, the run loops and `Runner.list_waiting` say so). The end of each run arrives as its `call_done` notice of source `run`; a notice of that name from a user, or about another run, is not taken.
- The entry of a branch is the status and reason its run ended with and, as `value`, the outputs it declared (text under the run-untrusted label, as every run notice). A branch that could not start is a `failed` entry and the others run (`unknown_target`, `inputs_missing`, `push_failed`; `budget_spent` with `shared_budget: "runs"` when `RunBudget.max_runs` is spent).
- `join` decides as for tools: `all` waits for every run; `any` and a quorum finish as soon as the join is met or can no longer be met. The runs still working then are `aborted/cancelled` entries: the parent logs them as dropped, their cancel tokens are set (a run stops between its steps), they are not resumed by a later `Runner.load` and they owe no `call_done`. `aggregate` runs once, after the join.
- `role` on a branch (or on the `map`) names an entry of the roles table and takes the fields a `call` state's role takes. The run wears it as the frame of a `call` state does ([agents in an FSM](agents_in_fsm.md)); it is read from the parent's definition and resolved in the parent's role catalog at the spawn and again after a restart.
- A restart loses nothing: the handles of the runs are in the record before they start, `Runner.load` resumes the open ones and delivers the ends that are owed.
- Limits: a state with a run branch needs a run a `Runner` holds, and a state that mixes tool and run branches, or has runs and no Runner, ends `failed/push_failed`. `max_concurrency` applies to tool branches only (`Runner(max_live=)` and `max_runs` bound the runs). A role or an inline graph is read from the root definition of a run, so such a branch of a state inside a pushed frame is `push_failed`. A run that stops on a provider failure stays open, and its branch waits until that run is resumed.

## Waiting for a Notice (`wait`)

A state may declare the optional `wait` field (definition version 5.0) when the run must stop until something outside the graph happens: a payment is confirmed, a document is signed, another system answers. The state names the notice it waits for (or a list of notices, see below), may name a context key whose value must equal the correlation of the notice, maps parts of the notice's payload to context keys with `returns`, and routes on the record written under its `result_key` (default `wait_result`).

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

- `notice` is an ASCII identifier of at most 64 characters. `correlation_key` is a public, non-secret context key name; the state reads it, so the data-flow check wants it declared on every path to the state. The correlation is HOST-OWNED: the loader refuses a wait whose `correlation_key` is not listed in the definition's `handler_only_keys`, or that any state classifies, because the user whose text the model extracts into it would receive another run's notice and payload. Listing is how you say the host writes the key: every plain extraction skips a listed key (the bulk reply of `extraction_instructions`, `required_context_keys`, `field_extractions`), a classification does not, so a classification of it is refused even then. Seed the key as an input (`"handler_only_keys": ["order_id"]` beside the states) or write it from a handler. What the rule cannot judge stays yours: a `set` expression, the `returns` of a `call` state (a child frame or a tool) and the `returns` of another wait can still copy a value into the key, and the notice payload of that other wait is untrusted text, so never route what a user typed, or what a third party sent, into the correlation key.
- `returns` maps a public, non-secret context key to `value` (the whole payload) or `value.<field>` (one key of a payload that is an object; for several notices see below). An internal-prefixed key is refused: a notice is data from outside, and it never writes a framework key.
- The loader judges the edges as for a `call` state: every edge reads the result key, no edge may pass before a result exists, and the edge to `on_failure` must pass for `failed` and `aborted` and win outright (write it as `status in [failed, aborted]`). `result_key` is none of the return keys and not the correlation key; a return key or the correlation key may not be a result key of the definition.
- Several notices: write `"notices": ["design_ok", "legal_ok", "budget_ok"]` instead of `notice` (exactly one of the two; 1 to 16 distinct names) and a `mode`: `"all"` (the default: every name), `"any"` (the first) or `{"count": 2}` (that many distinct names, 1 up to the length of the list). The state takes, in arrival order, the first matching notice of each name until the mode is met, so a second notice of a name it already holds, and any notice after the mode is met, stays queued for a later state. While it collects, the record stays `running` and its `value` lists the arrivals so far as `{"notice", "payload"}` entries (in a log run it also carries `sends`, the log line of each, so a notice a crash gave back is consumed and not collected twice); once the mode is met the record is `ok` and `value` is that list, in arrival order. `returns` of this form may name only `value` (the whole list; there is no `value.<field>`). The `correlation_key` rule applies to every notice of the list. The loader also runs your edges on the partial record: an edge that passes on it (for example one that tests only that `value` is not empty) is refused, as one that passes on `running` is. A payload list over the cap of a returned value ends `failed/return_keys_missing`. The `Runner` takes any listed name (`publish` of one name wakes the run, which keeps waiting until the mode is met) and `list_waiting` shows the list of names as `notice`.
- Prompts render the record of a wait, so its `value` is cut as the value of a tool call is (a long list becomes a one-line marker naming its size). The `returns` of a several-notice wait still get the whole list: until the mode is met it is kept under an internal key that no prompt shows.
- A timeout: `"timeout_seconds": 3600, "on_timeout": "escalate"` (both or neither; a number above 0 and at most 30 days, and a state one transition of the state reaches). The engine starts no timer: it writes a wall-clock `deadline` (seconds since the epoch, from the clock of the host) into the `running` record when the state is entered, so a snapshot and the event log keep it, and checks it whenever the run is TOUCHED: a run loop step, `notify`, `Runner.load`, `Runner.publish`, `Runner.notify` and `Runner.expire()` (the sweep a host calls when it wants one, for example from a cron job). Once the deadline passed the wait ends `failed/budget_spent` (the reason of a spent budget) and merges no `returns`; the arrivals so far of a several-notice wait stay in the record as `value`. The deadline is read BEFORE the inbox: a notice that arrives after it never revives the wait, it stays queued for a later state. The loader asks that the edge to `on_timeout` WIN on that record (the edge to `on_failure` passes it too, since the status is `failed`, so give `on_timeout` the lower priority number or gate `on_failure` on the reason) and that the edge to `on_failure` win on every other failure, `return_keys_missing` and `cancelled` included; a tie or the wrong winner is refused in the wording of the `on_failure` rule. A wait with no timeout writes no `deadline` and its definition keeps its `fsm_id`. A deadline passes unseen until something touches the run: a host that wants it seen in time calls `Runner.expire()` on its own schedule.
- A pure deadline: a wait with NO notice (`"notice"` and `"notices"` both absent) suspends until a deadline and takes no payload, so it requires `"timeout_seconds"` and `"on_timeout"` and refuses `returns` and `correlation_key`. It never takes a notice (no name matches) and ends `failed/budget_spent` at `on_timeout` exactly as the timeout of a notice-bearing wait does. This is the backoff timer a `retry` wrapper uses (gospel 2.6).
- The state declares no extraction, no other form and no role. It may still `say` something or `set` keys on arrival. Without a timeout a wait waits until its notice arrives or the host cancels the run.
- The kind needs an executor: an `API` that has none for it refuses the definition with `MissingExecutorError`, so a wait state never runs as a plain conversation state. The engine has one in its table.
- A model never writes the field: the synthesis gate G5 refuses a `wait` state (code `call-state`) and V7 refuses the key at model origin.

How it runs:

- The turn that enters the state (or, for a conversation that begins there, its first step) writes the handler-only record `{"status": "running", "state": "hold", "mode": "wait"}` and reads no notice. The run loops (`run_until_terminal` and its twins) see that record at the top of the stack before they check a budget: they try one delivery and return with `suspended` set to `awaiting_notice` (a stream just ends). `advance` stamps the step the same way, and `api.get_suspension(conversation_id)` answers it at any time.
- A notice comes from your code: `api.notify(conversation_id, "payment_done", {"receipt": "R-1"}, correlation="A-17")` (or `await api.anotify(...)`). It joins the conversation's inbox, in arrival order. The waiting state takes the first notice whose name matches and, when it declares a `correlation_key`, whose correlation equals the value of that key (same type: the int `7` is not the text `"7"`). Taking it writes the record `ok` with the payload as `value` and merges the `returns`; a declared return the payload cannot give ends the record `failed/return_keys_missing` and merges nothing. Then drive the run again: the next step routes on the record.
- A notice that comes before the wait (an early notice) waits in the inbox, and the turn that enters the state takes it at its end. A notice for a conversation whose turn is in flight is queued and the end of that turn takes it: `notify` never waits for a turn and never raises for one. A notice no state takes stays queued until the conversation ends.
- The payload must be JSON data (dict, list, text, number, true, false or null) of at most `MAX_NOTICE_PAYLOAD_CHARS` characters of compact JSON; the inbox keeps a copy. An inbox holds at most `MAX_NOTICE_INBOX` notices: a full one refuses the new notice and never drops an old one.
- A notice is data, and its payload is untrusted text (a notice often carries a third party's webhook body). It never becomes a user message, never enters the history and never answers an approval; the record keeps the payload as `value` (cut at 8000 characters) in a public context key that a prompt shows, and the declared `returns` copy it into more keys, as a tool result would be, so no instruction of a state may quote it as a command. A state that loops back to the wait waits again on every visit and takes one notice per visit.
- The source of a notice: `api.notify(..., source=MessageSource.RUN)` (default `MessageSource.USER`; `from fsm_llm.core.codes import MessageSource`; a value the enum does not hold is a `ValueError`) says who sent it, and the `notice/send` event records it. A notice from another run (`run`) is data that the kernel contains, never believes: when a waiting state takes it, each string of its payload (every depth; keys, numbers and structure stay) is stripped of control characters, defanged (`[ ] < >` become other signs, so it cannot spell the label or a tag), cut at `MAX_RUN_NOTICE_TEXT_CHARS` and starts with `RUN_UNTRUSTED_LABEL`, so the `value` and the `returns` a prompt shows are under the label; internal-prefixed keys are dropped at every depth and secret-looking values redacted, as the log does. `notify` refuses a `run` notice with an `FSMError` and one WARNING, queuing and logging nothing, while the conversation waits for an approval (`get_suspension` is `awaiting_approval`); `Runner.notify` also refuses it for a run that last waited for its approver or its user (`needs_user_input`, which a conversation does not store: only a run loop observes it). A notice of any source is never a user message and never an approval answer. A user notice is unchanged, byte for byte.
- A set cancel token of the API's run context (`API(context=...)`) ends a waiting record `aborted/cancelled` at its next delivery attempt, so the `on_failure` edge fires. The one exception is a leg of a resumable run (an executable run with an event log, a `Runner` leg): there the token only STOPS the leg and writes no final record, so the wait is still waiting for the next leg and a notice still takes it ([Executables](./executables.md#a-resumable-run)).
- The inbox lives in the `API` that holds the conversation. With an event log it is durable: `notify` writes the event `notice/send` (fsynced) before the notice can be taken, the state that takes it writes `notice/deliver` after its record, and `api.resume(conversation_id)` puts every notice that was sent and not delivered back in the inbox. Delivery is at least once: a crash between the record and `notice/deliver` gives the notice back, so a later visit of a wait for the same name can take it again (a `correlation_key` tells such a duplicate apart). `fork` and `restore_session` start with an empty inbox: a notice is addressed to one conversation. An executable run that stops at a wait returns `running/awaiting_notice` with its handle when its run context has an event log that stores values, else `aborted/awaiting_notice` ([Executables](./executables.md)). The `Runner` keeps such runs and wakes them: `runner.notify(handle, ...)` for one run, `runner.publish(notice, ...)` for every run that waits for it, and `runner.load()` finds them again after a restart ([The Runner](./executables.md#the-runner)).

## Retrying a call (`retry`)

A state may wrap a `call` with a policy that tries it several times before giving up (gospel 2.6). The field is a derived form: it is expanded into ordinary call, conversation and wait states before anything is validated, so the runtime has no special path.

```json
"charge": {
  "id": "charge", "description": "Charge the card", "purpose": "Try the charge, with backoff",
  "retry": {
    "call": {"target": "charge_card", "inputs": {"amount": {"var": "total"}},
             "returns": {"charge_id": "value.id"}, "on_failure": "declined"},
    "max_attempts": 3,
    "backoff_seconds": 30
  },
  "transitions": [
    {"target_state": "paid", "description": "Charged", "priority": 1,
     "conditions": [{"description": "ok", "requires_context_keys": ["call_result"],
                     "logic": {"==": [{"var": "call_result.status"}, "ok"]}}]},
    {"target_state": "declined", "description": "Gave up", "priority": 2,
     "conditions": [{"description": "failed or aborted", "requires_context_keys": ["call_result"],
                     "logic": {"in": [{"var": "call_result.status"}, ["failed", "aborted"]]}}]}
  ]
}
```

- `call` is exactly the `call` config of a `call` state (see above), minus a `spawn`. `max_attempts` is how many times the call runs before a failure is the author's (an int of 1 or more, default 3). `backoff_seconds` (a number above 0 and at most 30 days, or absent) waits that long between two attempts.
- The form builds the call state you wrote (its record under the call's `result_key`, default `call_result`), a silent `<id>__gate`, and, with a backoff, a deadline-only `<id>__backoff` wait. The call's `on_failure` and every transition of yours that targeted the original `on_failure` are rerouted to the gate (or to the backoff wait, which then reaches the gate), so a failure is retried before it reaches your failure state. The gate's retry edge reads `visits.<id> < max_attempts` and goes back to the call state, which applies the call again on every visit; when the attempts are spent the gate takes your declared `on_failure`.
- A backoff SUSPENDS the run (like any wait: `suspended` is `awaiting_notice`). There is no timer: the deadline is checked when the run is touched, exactly as for a `wait` timeout, and a host that wants it seen in time calls `Runner.expire()`. A retry with no `backoff_seconds` does not suspend: the gate retries immediately.
- A `retry` state declares no other form, no extraction and no role, and may not be terminal (its `on_failure` must be a transition target). A model never writes it: G5 and V7 refuse the field by presence, as they refuse `synthesize`.
- The identities change: a `retry` state has no `fsm_id` of its own, the expanded definition does.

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
- Which fields a role may set depends on the kind of the state that wears it. A `conversation` state takes `persona`, `instructions`, `model` and `context_scope` (the role text goes into the reply prompt after the state context, the model serves extraction and the reply, never the classifier, and the scope can only narrow the state's own). A `call` state takes `persona`, `instructions`, `model`, `tools`, `approval` and `max_seconds`, which a call to a FRAME reads as the ambient role of the pushed frame (persona and instructions are the reply prompt of its conversation states that wear no role of their own, `model` its default connection, `tools` the tool names it can resolve, `approval` the approver of its flagged tools, `max_seconds` a narrower budget; it only narrows and is read again from the call state at every push and restore). A call to a TOOL under a role is served: the role's `tools` bound the name (an off-list name ends `failed/unknown_target`) and its `approval` is asked in addition to the API's; the persona, instructions, model and `max_seconds` give a tool nothing (it makes no model call). A call to a code-backed `pattern` is refused `failed/push_failed` whatever the role (delegated mode is gone). An `llm` state takes `persona`, `instructions` and `model`: its persona and instructions are a `<role>` section of its one call and its `model` is the connection that serves it. A `synthesize` state takes none. The loader refuses an unknown role, a role on a kind that takes none and a field the kind does not take.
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
- **A model never writes a template.** G5 (`template-set`) and V7 (a model-origin body) refuse a top-level `template` key and any key of the syntax (`$`, `$each`, `$key`, `$value`) at any depth. `fsm-llm-validate --upgrade` never rewrites a template file.
- **A pattern body may be a template.** The `body.fsm` of a `pattern` executable may carry the header `{"template": {"id": "..."}}` with no `options`: the options are the ones of the pattern, and instantiation expands it after the variants are applied and the text variables are filled. An option value is data: a `$` key or a `{{` inside it stays as written. Contract: [Executables](executables.md#the-pattern-body).

## Designing for Agents

Agent patterns (`fsm_llm.agents`) are FSMs too, and most are JSON files (`fsm_llm/agents/patterns/`, pattern documents, see [Executables](executables.md)): a static template whose tool section is filled from the run's tool registry, with no handler bound to its states. The core ReAct loop is a 3-4 state FSM: **Think -> Act -> Observe -> Conclude**. Tools run in `call` states of the graph, not through state instructions.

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
