# Executables

> Covers FSM-LLM v0.15.0

An executable is one thing that can be run by id and reports one result. Most are a JSON document that wraps an FSM body with a header: who it is, what it reads and writes, which names it needs, and which `{{variables}}` an operator fills in. This page covers the format, the two identities of a document, the rule that keeps a caller's input out of instruction text, the load sequence that checks a document, how an executable runs (the run context, the protocol and the FSM-body adapter), the registry that serves executables by id, the `pattern` kind (agents as files: holes, variants, options, hooks and presets), the `workflow` kind (steps as data, its checks and its adapter), the agents that run from a pattern file or a user directory, the built-in agent patterns and reasoning strategies, the workflow step that runs one, the `call` state that runs one as a frame, and the limits that are known.

What runs today: a document is parsed and checked, wrapped by `FsmBodyExecutable` (the kinds `fsm`, `strategy` and `procedure`), by `PatternExecutable` (the kind `pattern`, once `fsm_llm.agents` is imported), by `WorkflowExecutable` (the kind `workflow`, once `fsm_llm.workflows.executable` is imported) or implemented in Python (the code-backed built-ins), served by an `ExecutableRegistry`, and run with `run` or `arun` under a `RunContext`. The result is a [`RunResult`](results_and_names.md) that carries both identities. Nothing in a document executes code or imports a module: a document names its tools, handlers and callables, and the host supplies them.

## The document

```json
{
  "schema": "fsm-llm/executable",
  "schema_version": "1.0",
  "kind": "fsm",
  "id": "support/greeter",
  "version": "1",
  "name": "Greeter",
  "description": "Greet a named person, then say goodbye",
  "contract": {"inputs": ["name"], "outputs": ["name"]},
  "variables": ["company"],
  "body": {
    "fsm": {
      "name": "Greeter",
      "description": "Greet a named person, then say goodbye",
      "initial_state": "greet",
      "persona": "A receptionist at {{company}}",
      "states": {
        "greet": {
          "id": "greet",
          "description": "Greet the person by name",
          "purpose": "Welcome the person",
          "response_instructions": "Greet the person by the name in the context",
          "transitions": [
            {
              "target_state": "goodbye",
              "description": "Always, after the greeting",
              "priority": 100
            }
          ]
        },
        "goodbye": {
          "id": "goodbye",
          "description": "Say goodbye",
          "purpose": "Wrap up",
          "response_instructions": "Say goodbye by name"
        }
      }
    }
  }
}
```

The header fields:

| Field | Meaning |
|---|---|
| `schema` | The constant `fsm-llm/executable`. It is how a tool tells an executable from a plain FSM file. |
| `schema_version` | The version of this envelope format, `N.M`, default `1.0`. It is not the FSM definition version and not the author's `version`. This release reads `1.0` up to any `1.x`; another major or a lower number is refused. |
| `kind` | `fsm`, `strategy`, `procedure`, `pattern` or `workflow`. It decides the shape of `body`. A `pattern` is a template (see [The pattern body](#the-pattern-body)); a `workflow` is a body of step documents (see [The workflow body](#the-workflow-body)); the agent patterns that have no file are code (see [Built-in executables](#built-in-executables)). |
| `id` | A name of letters, digits and `_ . : / -`, at most 128 characters, starting with a letter or digit. |
| `version`, `name`, `description` | The author's own label and texts, all optional. |
| `contract` | `inputs` (keys the caller supplies), `outputs` (keys the run returns), `handler_only_keys`, and `input_templates` (see below). |
| `requires` | The names the body uses: `tools` (a list, or the bare claim `"none"` or `"some"`), `handlers`, `callables`, `executables`. |
| `capabilities` | A list drawn from `tools`, `hitl`, `streaming`, `strategy` and `conversational`. |
| `lifecycle` | `draft` (the default), `verified`, `trusted`, `deprecated` or `builtin`. |
| `variables` | The operator-filled `{{name}}` placeholders (lower case letters, digits and `_`, starting with a letter). |
| `metadata` | Free-form author data. |
| `body` | By kind: `{fsm}`, `{fsm, strategy}` (a strategy declares `aliases`, `results` and a `solution_key`), `{fsm, provenance}`, the pattern body below or the workflow body (`{initial_step_id, steps}`). |

Every model forbids a key it does not know, so a misspelt field is an error and not silently dropped.

`lifecycle`, `capabilities`, `contract` and `requires` are claims of the document. Nothing treats them as authorization: a document that says `trusted` is not trusted for it, and the checks below read the claims to compare them with the body, not to grant anything.

`body.fsm` is a plain JSON object here. It is checked by the same validator as an FSM file and loaded exactly as `API` loads a definition, so an FSM written for `API.from_file` can be wrapped without changes.

The generated JSON Schema of the format ships with the package as `fsm_llm/core/definitions/schemas/executable.schema.json` (package data). `fsm_llm.core.definitions.executable.executable_json_schema()` builds the same schema from the models, and a test holds the file equal to it. The schema describes the header; for `body.fsm` it says only "an object" because the FSM is judged by the validator, not by the schema. The bytes of the file depend on the pydantic version that generated it, which is pinned in `constraints.txt`.

## The pattern body

A document of kind `pattern` carries a template instead of a bare FSM. Its `body` is `{fsm | generator | extends, handlers, options_schema, options, variants, run}`, and exactly one of `fsm` (an object), `extends` (a preset: see [Presets](#presets)) and `generator` (a name; a generator body takes no variants and is written by the function the caller's `generators` lookup returns for it, from the resolved options: see "A generator" below). The pattern fields are part of envelope format `1.0`. `load_executable` loads a `pattern` document through the pattern rules of the table below (V2 to V4 and V7). A registry serves one once `fsm_llm.agents` is imported: the package registers the `pattern` kind (`ExecutableRegistry.add_document` and a directory of files then give a `PatternExecutable` that runs a `PatternAgent`), and the patterns that have a file under `fsm_llm/agents/patterns/` are built-ins served from it (the list is in [Built-in executables](#built-in-executables)).

A generator is the form of a pattern whose FSM depends on its input: `prompt_chain` has one state per step and a gate edge after a gated step, so `prompt_chain.json` declares `generator: agents.prompt_chain` and the options `steps` (a list of flat objects) and `max_iterations`. A generator is `generator(options) -> dict`: it gets the resolved options and nothing else (no task, no variant, no variable), and what it writes is checked before anything runs it (a mapping, within the depth cap, a valid FSM definition) and returned as a copy. `instantiate_body`, `instantiate_envelope`, `rebuild_instance` and `load_executable` take the lookup as `generators=` (`GENERATORS.get`; with none, the body fails closed with `GeneratorUnavailableError`); `ExecutableRegistry.add_document` passes it for a pattern, so V2 builds and checks the default instance of the generator. An error names the generator and the exception type, never an option value. A model-origin document may not name a generator (V7), and no document registers one. Known limit: a step text over 10000 characters or a chain over 256 steps is refused by the options schema.

- **Holes.** A hole is the leaf `{"$hole": "<option name>"}`. It stands for one whole JSON value of any option type (an integer, a list) and replaces the leaf in place, with the key order of its parents kept. A hole is never a key, never beside other keys, never inside another hole and never the root of `fsm`; each is refused with one message at parse. Its value is inserted as given and is never rescanned for `{{name}}` text. `{{name}}` stays text-only and takes the declared `variables`.
- **Options.** `options_schema` is `{"properties": {name: spec}}`, a closed subset: `type` is `string`, `integer`, `number`, `boolean` or `array` (of one scalar type, of flat objects, or of `json` values, in `items`), with `minimum`, `maximum`, `maxLength`, `maxItems` and `enum`; no `$ref` and no object option of its own. A list of flat objects is `items: {type: object, properties: {name: scalar spec}}`: an entry has exactly the declared keys (all required, at most 16, no nesting) and is returned in the caller's key order (the tool intents of the classification variant of `react`). `items: {type: json}` declares nothing: an entry is any nested JSON value (text keys, finite numbers, at most 24 levels and 20000 values), returned as a copy (the tool schemas of `native_fc`); the defaults of `options` may be nested the same way. A value is checked strictly (a boolean is not an integer), an `enum` entry matches by exact type (`1` and `1.0` differ), so an entry its option type or its bounds can never take is refused at load (a `string` option lists only text within `maxLength`, an `integer` option only integers, a `number` option integers or finite floats, all within `minimum` and `maximum`), a `maxLength` of 0 admits only the empty text, and a number option or `enum` entry is finite (NaN and Infinity are refused). `options` holds the default of each option that has one: an option with no default is required. An option may not be named like a contract input or an input template placeholder, as for a variable.
- **Variants.** `variants` maps a name to a list of RFC 6902 operations (`add`, `remove`, `replace`, `test`) applied to the template. The caller of `instantiate_body` selects them by name. The agent runner selects `approval` from its HITL predicate (no option can, and an option named `approval` is refused), `without_tools` for a registry that is `None` or empty, and any other variant for a boolean option of the same name that the caller sets to `true` (`native_fc` has `without_repair`). Variants apply in the order they are declared, and a refused patch names the variant and the patch code.
- **Instantiation.** `instantiate_body(envelope, options=None, *, variants=(), variables=None)` in `fsm_llm.core.definitions.executable_instance` returns the FSM as a fresh dict (two calls give equal dicts that share nothing), so key order is observable and a pattern file can reproduce an existing builder byte for byte: variants first, then one pass that fills holes and text. `instantiate_envelope(envelope, options=, variants=, variables=)` loads that dict as an `FSMDefinition` and returns the record `{"options": {resolved options}, "variables": {...}, "variants": [selected, in declaration order]}`, which `rebuild_instance` replays.
- **Identities.** The template identity is the digest of the document and never changes with the options or variants a caller picks; the instance identity is the digest of the instantiated FSM, so it varies with the options and variants that change the body and with nothing else.
- **Bindings and the run block.** `handlers` is a list of `{handler, on: entry|exit|state|context_update, states, keys, priority, params}`; `run` is `{agent_type, answer_keys, success_keys, evidence_keys, judged, run_output_keys, context_seed, step_budget, seconds_exempt, hooks}`. Core only checks their shape: the names resolve later. `step_budget`, `run_output_keys` and `seconds_exempt` are read by no runner yet: `PatternAgent` refuses a file that sets one when the agent is built (`AgentError`), it never ignores it. `context_seed` may not name an internal-prefixed or secret-looking key, so a file cannot seed a driver key or an approval grant. A hook is `{hook, at: before_run|on_iteration|after_run, params}` and names a library entry of the `handlers` namespace; the agent runner (`fsm_llm.agents.pattern_agent.PatternAgent`) calls it at its position. `before_run` takes the task and returns the task the attempts run on (applied once per `run`, in declared order). `after_run` is called with no argument when each attempt's loop ends, in declared order, also when the loop raised, and an error of a hook propagates (the orchestrator pattern re-raises the budget or timeout error a worker left in its run's holder this way; the `rewoo` pattern rewrites the answer of a cut-off plan by replacing the run's result, which the runner keeps in the handler context for the hooks); it returns `None` to accept or a `Retry` note that runs the loop again on the task followed by the note (the first `Retry` ends the chain of that attempt, and the hook owns the bound: `agents.verify_retry` counts attempts against its `max_verify_retries` option). `on_iteration` is called at every step with the step number, a reader of the conversation data and a writer, AFTER the human-in-the-loop driver of that step, and the writer refuses an internal-prefixed key and a secret-looking entry, so no hook can write the approval grant; it is built anew at each step, so it keeps nothing between steps. A `run_stream` applies `before_run` and calls the `after_run` hooks with an empty result slot; a file that binds a hook which can ask for a retry (`RETRY_HOOKS` of the handler library: `agents.verify_retry`) streams by running `run` and yielding the answer once, so a stream never ships an unverified answer, as `VerifiedReactAgent` (with a verifier) and `AutoMemoryReactAgent` do; a hook of an operator that returns a `Retry` must be named in that set. The hooks of the react family are `agents.verify_retry`, `agents.periodic_reflection`, `agents.memory_recall` and `agents.memory_remember`; `verified_react` and `auto_memory` are presets that extend `react` and add them. A model-origin document may not bind a hook (V7).

## Presets

A preset is a `pattern` document whose body has `extends: <pattern id>` instead of a template (it replaces the SOP dicts of `fsm_llm.agents.sop`, which are gone). It adds options, option defaults and run hooks to its base and nothing else: `handlers`, `variants`, `fsm`, `generator` and the other `run` fields are refused when the document is parsed, and an option named `model` is refused in any pattern (one model resolver). `load_executable(data, bases=lookup)` resolves it, where `lookup(id)` returns the base `PatternEnvelope` or `None`, and returns the FLAT envelope: the base's body with the preset applied, so the registry, `PatternExecutable` and `PatternAgent` see an ordinary pattern. The header (`id`, `name`, `description`, `version`, `lifecycle`, `metadata`) is the preset's own, a `contract` field or `requires.tools` the preset wrote replaces the base's, and `requires.handlers`, `callables`, `capabilities`, `variables` and `run.hooks` are the base's followed by the preset's. `extends` joins `requires.executables`, so it is resolved with the other names and a model-origin preset may extend only a base on `allow["executables"]`; V7 judges the document AS WRITTEN (the base is trusted because it is on the list), so a model preset may set only options its base declares. A chain may hold at most `MAX_EXTENDS_DEPTH` (4) `extends` links; a cycle, a deeper chain, an unknown base and a base with no template (a code-backed pattern) are refused by name, and a preset loaded with no `bases` is refused. A registry gives `bases` from the pattern executables it holds (flat, so a chain through a registry is one link per load, and `MAX_EXTENDS_DEPTH` bounds only a chain that one `bases` lookup returns unflattened, not a chain of files, which the 256-entry cap of `requires.executables` bounds: a chain of 256 presets over one plain base loads and the 257th fails with "List should have at most 256 items"). No file order is needed. A load pass of path sources (`from_paths`, `reload`) loads the files without `extends` first and then the preset files in rounds: a preset binds the entry the registry would serve for its base id among the entries known when the preset is bound: the files that pass has loaded so far, the memory entries (the built-ins and anything registered with `register` or `add_document`) and, when the base file is present but fails in that pass (half-saved JSON, a validation problem), the base's kept entry, which is still served. It never binds a file entry of the previous snapshot for a file that was removed or replaced, nor the kept entry of a preset that is still waiting for its own base. The candidates go through the registry's own rule (the same refusals and the same order as `get`: versions as dotted integers with the greatest winning, a label that is not dotted integers only as the sole version of its id, the first file in file order winning one version, ids that differ only in case are one id), so an entry the registry refuses among those known then (a casing clash, a duplicate version, a label beside a numeric version) is never the base. A preset whose base is not there yet waits for the next round, so a chain of files loads in any file name order; the first `reload` of a directory with both files serves both, a `reload` after the base file changed makes the preset follow the new base in the same pass, a broken base file is reported and its presets still load against the kept base, and when the base file is gone the preset fails with "extends ..., which is no pattern with a template that can be found" and, as for any failed file, keeps its previous entry. When a round loads nothing, the presets still waiting have no base the pass can bind (a cycle across files, a missing or deleted base, a base that is not a pattern; a running registry may still serve that id from the kept entry of a file that failed): each one is reported as failed and keeps its previous entry, and none of them is used as a base for another, so a cycle written over files that used to load fails every member in a running registry just as in a fresh one. A preset is bound to its base before the pass knows which entry the registry finally serves for that id, and it does not wait for other files that define the id, so a dependent can stay on an entry the registry does not serve. Three layouts are known, each pinned by a test row (`TestDocumentedResidualsOfPresetBinding`): (1) in a running registry, the file that served the base id becomes a preset that waits for a missing base, fails at the stall and keeps serving its previous entry, while another file defines the same id with a lower version or with a label the registry refuses beside it: the dependent is built on that other file, and every reload of the unchanged files binds it the same way; (2) a preset file defines the base id in a later round than the dependent (a greater version, the same version from an earlier file, a case variant of the id, or a label that is not dotted integers beside a numeric version), also on the first load: the dependent is built on the plain file's entry, which the registry may then refuse, and every reload of the unchanged files binds it the same way; (3) in a running registry, a base file fails hard and a preset file that sorts earlier defines the same id and version in a later round: that reload binds the dependent to the kept entry of the broken file and then refuses that entry, and the next reload of the same files binds the entry then served. A dependent is never rebuilt inside a pass once it is bound. A preset whose base exists only as an entry the registry refuses (a duplicate or an id that differs only in case) and refuses already when the preset is bound is not built on it and fails, and so does a preset whose base is itself a preset that is still waiting (it never binds the kept entry of a file that is waiting). `load_sources()` applies the same two phases to one batch a source yields: the items without `extends` are added first, then the presets in rounds against what the registry holds, and an item whose `extends` cannot be read, or that raises anything but an `ExecutableError` when it is added, is reported by its class name only, an `ExecutableError` raised when it is added is reported with its message (the registry's own text, as for an invalid document), and none is raised out of `load_sources`; a preset is built when it is added and is not rebuilt when its base changes later (a later source or `add_document` does not rebind it, and the next `reload` rebuilds the file presets). A preset that extends a built-in needs the built-ins registered before the pass (a memory entry): `ExecutableRegistry.from_paths([dir])` alone has none, so call `load_sources()` and then `reload()`, or load the directory with `load_directory_registry`, which registers the built-ins first. The template identity of a preset is the digest of the flat document, so it changes when its base changes.

The three shipped presets, `code-review`, `summarize` and `data-extraction`, extend `react`, sit beside the pattern files in `agents/patterns/` and are served by the `agent_presets` source (the same registry call as the patterns: `load_sources()`). Each declares `temperature` and `max_iterations` as options with defaults: a `PatternAgent` that stands alone (a preset or a user file; a thin class such as `DebateAgent` owns its options) applies the options named like the numeric `AgentConfig` fields on top of the config, with an option the caller gave first, a field the host's own `config` set second and the file default last (`system_prompt=` sets only `instructions`: it never turns the other config fields into host choices). `requires.tools` as a list of names makes the agent refuse a registry that lacks one. Converting an SOP by hand: `agent_pattern` becomes `extends`, `task_template` with `{var}` becomes `contract.input_templates.task` with `{{var}}`, `config_overrides` become declared options with defaults (never `model`), `required_tools` become `requires.tools`, and `output_schema` and `metadata` go to `metadata` (nothing read them).

## Agents from pattern files

`fsm_llm.agents.pattern_agent.PatternAgent(envelope, tools=None, config=None, hitl=None, options=None, callables=None, **api_kwargs)` runs a loaded `PatternEnvelope` on the run body every agent shares. Per run it instantiates the template, builds a fresh `HandlerContext` (the tools, the agent's own `hitl`, the one approval predicate, the options, the `callables`, a scope of its own) and registers the handlers the file binds, resolved by name from the `handlers` namespace in the order the file lists them. Nothing per-run lives on the agent or in a registry. The packaged classes (`ReactAgent`, `ReflexionAgent`, `DebateAgent` and the others with a file) are thin subclasses of it bound to their file; they keep their constructors, and `create_agent(id)` returns them.

- **Options.** `options=` are checked against the file's `options_schema` when the agent is built (an undeclared name or a value the schema refuses is an `AgentError` that names the option, never its value). The agent resolves them once: the caller's values plus the file's default of every other declared option, and that one mapping is what the handler context, the `before_run`, `after_run` and `on_iteration` hooks and the FSM holes read, so a default written in a file or a preset (`max_verify_retries: 3`) is the value everywhere. The default of an option named like an `AgentConfig` field is left to the config (host field first, see below). An option named `approval`, `context_keys`, `schema_field_names` or `tool_intents` is refused (`AgentError`): the first is the agent's HITL predicate, the others are filled by the agent. A standalone `PatternAgent` (a user file or a preset, not a thin class) also applies the options named like the numeric `AgentConfig` fields (`max_iterations`, `timeout_seconds`, `temperature`, `max_tokens`, `max_history_size`, `enable_prompt_cache`, `reflect_every_n`, `auto_summarize_after`) on top of the config, as the Presets section says; an option named `instructions`, `force_final_tool`, `output_schema`, `transition_config` or `verification_fn` stays a plain option of the file and never reaches the config (only a declared text variable puts text into a prompt).
- **Tools and approval.** A file that lists `tools` in `requires.callables` refuses an empty registry or none at all (`AgentError`), and `requires.tools` as a list of names makes the agent refuse a registry that lacks one. A file with `requires.tools: none` refuses `tools=` and `hitl=` with `TypeError`. A file that runs tools (its `requires.tools` is not `none`, or it binds a tool-running handler: `agents.tool_executor`, `agents.rewoo_executor` or `agents.native_fc`, the set `TOOL_RUNNING` of the handler library) and binds no `agents.approval_gate` refuses a registry that holds a tool flagged `requires_approval`, at construction and at the start of every run; a file that binds `agents.rewoo_executor` or `agents.native_fc` refuses it even beside the gate (only `agents.tool_executor` consults the approval predicate), and those two factories refuse it themselves. A claim in the document never lifts the refusal: what the file binds decides. A model-origin preset may not write `requires.tools: none`. A file that binds the gate runs the same refusal for a flagged tool nobody can approve, and a `HumanInTheLoop` given to a file with no gate is refused at construction (it could never be consulted). The grant `_approval_granted` is made only by the agent's driver, bound to one exact call: no document, option, hook, preset or binding `keys` entry can write it (an internal-prefixed or secret-looking key is refused in `context_seed` and in a binding's `keys`, and the writer an `on_iteration` hook gets refuses an internal-prefixed key and a secret-looking entry, the same rule as the rest of the framework).
- **Run fields with no reader.** `step_budget`, `run_output_keys` and `seconds_exempt` of the `run` block are refused at construction (`AgentError`); the other `run` fields and the three hook positions are honoured.
- **A file from a registry.** `create_agent(id, tools=None, *, registry=reg, config=None, **kwargs)` builds a `PatternAgent` over a `pattern` executable of the registry (`options=` and `callables=` pass through `kwargs`; `tools` is accepted when the file's `requires.tools` is not `none`). It refuses at creation what `ReactAgent` refuses: a flagged tool and a file with no `agents.approval_gate`, a gate and no `hitl` or policy to approve, a `HumanInTheLoop` and no gate. A built-in id never consults the registry, so a registry without `react` still builds `react` and a user file named like a built-in does not replace it. An id found nowhere raises one `ValueError` listing the built-in ids and the pattern ids of the registry.
- **A directory of files.** `load_directory_registry(directory, builtins, *, prog)` in `fsm_llm.engine.executables.directory` is the one loader behind the `--executables DIR` flag of `python -m fsm_llm.reasoning` and of `fsm-llm-meta`. The built-ins are registered first, so a file with a built-in id is refused with one stderr warning and never replaces it (in a registry a memory entry precedes a file whichever order they were added, so `register` after `from_paths` displaces the file and warns once). An unreadable or invalid file is one warning and is skipped, a missing directory is `FileNotFoundError`, and the file rules are the registry's (sorted `*.json` in any case of the suffix, a byte order mark accepted, a symbolic link or a file over `MAX_DOCUMENT_BYTES` skipped). `fsm-llm-meta` accepts the ids of the pattern files of the directory as `agent_type`.
- **Operator configuration.** A document of a user directory loads as operator origin: V7 does not apply, so the file may bind any handler of the `handlers` namespace, hooks, variants, options and run fields, exactly as a file passed on the command line. A document a model wrote is never loaded that way: with `origin="model"` it cannot carry handlers, hooks, variants, a generator, an options schema, `run.agent_type`, `run.run_output_keys`, `run.context_seed` or `requires.handlers`, whatever its claims say (see V7 above).
- **The `draft` convention.** A document with no `lifecycle` is `draft`, and the directory convention is that a file you or a model wrote stays `draft` until you edit it. Nothing enforces the label for a caller: a registry serves a `draft`, a `verified` and a `trusted` file alike, and only `deprecated` stops a document being a `call` target. V7 refuses any lifecycle but `draft` in a model-written document, so a model cannot promote its own file; an operator's promotion authorizes nothing.

## The workflow body

A document of kind `workflow` carries the steps of a workflow as data. Its `body` is `{initial_step_id, steps}`, where `steps` maps a step id to a step document `{type, ...the fields of that step}`: the `serialize(callables=)` form of a `WorkflowDefinition` (see [Executables in a workflow](#executables-in-a-workflow)) minus `workflow_id`, `name`, `description` and `metadata`, which the header carries (the workflow id is the envelope `id`). `fsm_llm/monitor/workflows/demo_branching.json` is a complete document.

```json
{
  "schema": "fsm-llm/executable",
  "kind": "workflow",
  "id": "route_by_amount",
  "requires": {"tools": "none", "callables": ["amount_is_high", "mark_high"]},
  "body": {
    "initial_step_id": "route",
    "steps": {
      "route": {"type": "ConditionStep", "step_id": "route", "name": "Route",
                "condition": "amount_is_high",
                "true_step_id": "high", "false_step_id": "done"},
      "high": {"type": "AutoStep", "step_id": "high", "name": "High",
               "action": "mark_high", "next_step_id": "done"},
      "done": {"type": "AutoStep", "step_id": "done", "name": "Done", "next_step_id": ""}
    }
  }
}
```

- **Names, never code.** A step field that holds a function, an agent or an interface holds its registered NAME (`"condition": "amount_is_high"`), and `requires.callables` lists those names. `variables` must be empty: a workflow has no placeholder channel into a step, so a `{{name}}` in a step text is an error. The tables of the fields that hold a name live in core once (`fsm_llm.core.definitions.executable_workflow`), and `fsm_llm.workflows` reads them from there.
- **`registry` and `callables` of an `ExecutableStep` are never in a document.** They bind to the run (`RunContext.registry` and `RunContext.callables`) when the document runs, so a step document that sets either is refused by the load sequence in every origin.
- **V1 judges shape and size only.** Core is below `fsm_llm.workflows`, so the steps stay plain objects in core: each is an object with a text `type`, the key equals the step's own `step_id` when it has one, `initial_step_id` is a key, a step nests no deeper than `MAX_STEP_NESTING` levels of `step` and `steps` and the body holds at most `MAX_WORKFLOW_STEPS` step documents counted through the nesting. The walk is iterative, so a deep or large document is refused with one capped line and never a `RecursionError`.
- **Identity.** The template identity is the digest of the document as written. The instance identity is the digest of the `body` tree as written, never loaded as an FSM: a body whose steps are named `initial_state` and `states` is still hashed as a workflow. `instantiate_envelope` and `rebuild_instance` refuse a `workflow` envelope with one `InstantiationError` ("a workflow is instantiated by its adapter").
- **Where the steps are judged.** The step classes, and so the structure of the graph, are checked by the adapter when a registry loads the document, not by `load_executable` (see [A workflow executable](#a-workflow-executable)): `fsm-llm-validate` on a workflow file says so in one info line.

The checks of the [load sequence](#the-load-sequence) for a `workflow` read the body and never a claim:

| Step | Tag | What a `workflow` adds |
|---|---|---|
| V3 | `[names]` | Every callable name a step holds must be in `requires.callables` and every `ExecutableStep.target` in `requires.executables`: a used name the header does not list is an error, a listed name no step uses is a warning. With a `resolver`, each name must also resolve. A named-object field that holds no text is an error, and so is a name that is blank or starts with `$run.` (the prefix of the names the run binds for itself): the document is refused whole, so a directory that holds it still serves its other files. |
| V4 | `[variables]` | A `{{name}}` anywhere in the steps is an error: a workflow takes no variables. |
| V5 | `[body]`, `[contract]` | One info line (the structure is the adapter's), and the data-flow rule, an ERROR for every origin: every `inputs` value and every `input_parts` key of an `ExecutableStep`, every `SwitchStep.key` and every `contract.outputs` entry must be a contract input or a key a step that can run before it may write. The run starts with the contract inputs and an `ExecutableStep` writes `executable_<step_id>_status`, `_identity` and `_answer`, the same three with the bare `executable_` prefix (the latest step) and its `returns` keys; a `SwitchStep` writes `switch_<step_id>_matched` and `_target`, a `ConditionStep` `condition_result`. The line names the key, says the key of a step is named after the STEP and never the target (and gives the key to use), and lists the keys known there. The rule is conservative: a reader is not judged when a step that can run before it writes unknown keys (an `action`, a `ParallelStep`, a step type the table does not model), and a step counts as a writer only when it is reachable from `initial_step_id` and can reach the reader (a loop counts itself). The tables live in `core/definitions/executable_workflow.py`, the one place the engine and the verifier both read. |
| V7 | `[model]` | A model-origin workflow may use only the step types `ExecutableStep`, `SwitchStep`, `AutoStep`, `ConditionStep`, `ParallelStep` and `RetryStep`, every step of a nested `ParallelStep` or `RetryStep` included (a wrapper is allowed only around allowed steps). `LLMStep`, `AgentStep`, `ConversationStep`, `APIStep`, `TimerStep`, `WaitEventStep` and an unknown or differently cased type are refused. Every callable name must be on `allow["callables"]` and every target on `allow["executables"]` (`None` is an empty list). Any `requires.handlers`, a `requires.tools` other than `"none"` or an empty list, and a lifecycle other than `draft` are refused. The claim `"none"` skips nothing: the body is judged whatever the header says. |

Each line names a step id, a type tag or a capped name, never a value a step holds. V7 does not judge a key an allowed step does not declare: the step classes refuse unknown keys when the adapter loads the document. No compile target writes a model-origin workflow yet, so V7 is exercised only on hand-written documents. A document that passes V1 to V7 still failed at run time when it read a key no step wrote (live: a 9b wrote three such whole-envelope documents, each naming the key after the target, `failed (inputs_missing)` at the third step): the V5 rule above is what refuses them.

## Two identities

A document has two digests, and a run can report both (the `identity` field of a [`RunResult`](results_and_names.md)):

- The **template identity** is the 64-hex sha256 of the canonical dump of the whole document: by alias, with every field still at its default left out, keys sorted. Adding a defaulted field in a later release does not move it.
- The **instance identity** is the `definition_digest` of the FSM after the variables are filled: the full digest of which the engine's `fsm_id` keeps the first characters.

```python
from fsm_llm.core.definitions.executable import parse_executable
from fsm_llm.core.definitions.executable_instance import identity_of, instantiate_envelope

envelope = parse_executable(document)                  # V1, see below
definition, record = instantiate_envelope(envelope, variables={"company": "Acme"})
identity = identity_of(envelope, definition)           # template_identity, instance_identity
# record == {"options": {}, "variables": {"company": "Acme"}}
```

`instantiate_envelope(envelope, *, options=None, variables=None)` replaces `{{name}}` in the string values of `body.fsm` for the declared variables. It never touches a key, never rescans a replacement, and leaves an unknown `{{name}}` as text. It raises `InstantiationError` for a declared variable with no value, a value for a name that is not declared, a value that is not text, a non-empty `options` or `variants` for a kind other than `pattern` (only a pattern has an option schema), a `workflow` envelope (its adapter builds it, see [The workflow body](#the-workflow-body)), or a body that is not a valid FSM definition. The returned `record` is what you log. `rebuild_instance(envelope, record, expected_instance_identity)` re-instantiates from a record and raises `InstanceIdentityMismatchError` unless the digest equals the one that was logged, so a replay can prove it ran the same body.

`identity_of(template, instance=None)` returns an `Identity` with `instance_identity` left `None` when no instance is given. The instance may be an `FSMDefinition` or a dict: a dict that loads as an FSM definition gives the same instance identity as the definition (one instance, one identity), and only a dict that is not an FSM is hashed as written. Parse and instantiation functions raise `ExecutableDocumentError` and `InstantiationError`, both `ValueError`s and `FSMError`s.

## A caller's input is data, never instruction text

The rule behind the `variables` and `contract.input_templates` split: text a caller supplies at run time may become the value of an input, but it never becomes part of an instruction, a persona or any other text the model is told to obey.

- `variables` are filled by the operator when the template is instantiated. They are part of the instance, so they are part of its identity.
- `contract.inputs` are filled by the caller per run, as data. `contract.input_templates` maps an input name to a text with `{{placeholders}}` that is rendered from the caller's arguments into that input's value, and only there: `render_inputs(contract, inputs, optional=())` (`fsm_llm.core.definitions.executable_instance`) runs first in both run bodies, before the input check. A template whose input the caller did not give is rendered in one pass (a value is never rescanned) from placeholder arguments that are text, numbers or booleans, and the arguments are consumed; an input given directly is used as it is; an argument that is neither an input, an optional input nor a placeholder (an internal-prefixed name is never one) is a `ValueError`, and so is a missing or non-scalar placeholder argument. A `call` state still passes only declared inputs: a delegated `call` accepts the declared and optional inputs of the contract (`task`, `initial_context`) and nothing else, so it cannot supply the placeholder arguments of an `input_templates` entry and must pass the finished text as `task` (frame mode reads no contract).
- A variable may not be named like an input or like a placeholder of an input template. An `input_templates` key must be a declared input. Both are refused when the document is parsed.
- A body that uses `{{x}}` in its text, where `x` is a caller input, is an error at load (`[inputs]`).

A caller's task therefore never enters either identity function: no function that computes an identity takes a caller input.

## The load sequence

`load_executable` runs the checks in order and reports every failure it can find in one result, each message tagged by its step:

```python
from fsm_llm.core.verify.executable import load_executable

envelope, result = load_executable(
    document,
    variables={"company": "Acme"},   # None: check the template as written
    resolver=None,                   # Callable[[str, str], bool], see V3
    origin="operator",               # or "model", see V7
    allow=None,
)
result.is_valid, result.errors, result.warnings, result.info
```

It returns `(envelope or None, FSMValidationResult)`. The envelope is returned only when the result is valid. A document that is not an object, is nested too deep (more than 200 levels) or is refused by the models is an invalid result, never an exception.

| Step | Tag | What it checks |
|---|---|---|
| V1 | `[schema]` | The document against the models. A failure here ends the call: nothing else can be read. |
| V4 (values) | `[variables]` | With `variables` given: every declared variable has a text value and no value is undeclared. The FSM body is then checked with the values filled in. With `variables=None` the body is checked as written and an info line says the variables are not filled. |
| V2 | `[body]` | `FSMValidator` over the body. Its errors, warnings and info are copied in. |
| V4 (text) | `[inputs]`, `[variables]` | A `{{caller input}}` in body text, a role's `persona` and `instructions` included, is an error (they are the text keys V4 already scans). A `{{name}}` that is not declared, or a declared one that sits in a key (keys are left alone), is a warning. |
| V5 | `[contract]` | The data-flow and liveness analyses against the declared inputs and outputs. These are warnings only, so a document is never refused for a finding the analysis can get wrong. (A `workflow` has its own V5, an error: see [The workflow body](#the-workflow-body).) |
| V3 | `[names]` | LLM tool names in the raw states, and the `tools` of every entry of a `roles` table, must be listed in `requires.tools` (when it is a list), for every origin. With a `resolver`, every name of `requires.tools`, `handlers`, `callables` and `executables` must resolve. With none, one info line says names were not resolved. |
| V7 | `[model]` | Only when `origin="model"`. See below. |

The numbering follows the roadmap: V6 (a strict mode) is not built. A document of kind `pattern` takes the same sequence over instances:

| Step | Tag | What a `pattern` adds |
|---|---|---|
| V2 | `[body]` | `FSMValidator` runs on the DEFAULT instance (every option at its default, no variant) and on the instance with every variant applied once in declaration order; an error of the second that the first has is not repeated, the rest is prefixed `with every variant applied:`. A variant is never checked alone. An option with no default makes the default instance impossible, so it is one error. A generator body is instantiated on its default options when the caller passes a `generators` lookup (the registry and the shipped files do) and is then checked like a template; with no lookup there is nothing to check. |
| V3 | `[names]` | Every handler named in `requires.handlers`, in `body.handlers` and in `body.run.hooks` is resolved through the `handlers` category and the generator through `generators`. With no `resolver`, a pattern that uses any such name is refused (a name that cannot be resolved does not load). The `hitl` rule: the capability `hitl`, a binding of `agents.approval_gate` and an `await_approval` state must all be present or all absent, whatever the claims say; each broken side is one error. |
| V4 | `[variables]`, `[inputs]` | A `{{name}}` that is not a declared variable is an error (for an `fsm` document it stays a warning). A hole of a free-text option (a string with no `enum`) under `description`, `purpose`, `persona`, `instructions`, `extraction_instructions` or `response_instructions` is an error: only a declared variable may put text into instruction text. |
| V7 | `[model]` | A model-origin pattern (or preset, judged as written) may carry none of `body.handlers`, `body.run.hooks`, `body.variants`, `body.generator`, `body.options_schema`, `body.run.agent_type`, `body.run.run_output_keys` and `body.run.context_seed`; each is its own message and no claim of the document lifts any of them. |

A registry adapts a loaded pattern through the `pattern` kind of `executable_kinds`, which `fsm_llm.agents` registers when it is imported; before that import `ExecutableRegistry.add_document` refuses a pattern that binds a handler (its names do not resolve: `ExecutableError`) and any other pattern with `ExecutableKindError` (no adapter).

A document of kind `workflow` takes its own V1, V3, V4, V5 and V7 (the table in [The workflow body](#the-workflow-body)), reads no `body.fsm` and runs no `FSMValidator`. A registry adapts it through the `workflow` kind of `executable_kinds`, which `fsm_llm.workflows.executable` registers when it is imported (`import fsm_llm.workflows` alone registers nothing); before that import `ExecutableRegistry.add_document` refuses a workflow with `ExecutableKindError` (no adapter).

The `resolver` is a function called with `(category, name)`, the category being `tools`, `handlers`, `callables` or `executables` (and `generators` for a pattern). The loader reads no registry itself; build the function from your [name registries](results_and_names.md#name-registries): `lambda category, name: name in namespaces[category]`. The `fsm-llm-validate` command passes no resolver, so it checks that the names are declared and not that they resolve; it passes no bases either (`base_unavailable=True`), so for a preset (`extends`) it checks the document itself and reports its base as not loaded in one `info` line (valid, exit 0; `fsm-llm-run --list --library DIR` loads the base and gives the whole verdict); `ExecutableRegistry.add_document` takes a `resolver` of its own.

### Text written by a model (`origin="model"`)

`origin` says who wrote the document. `"operator"` is a file a person wrote and V7 never applies. `"model"` is text a model produced, and V7 then refuses it when:

- a `requires` name of `tools`, `callables` or `executables` is not on the `allow` list (`allow` maps a category to the names a model may require; `None` is an empty list, so every name is refused);
- a tool that an llm state of the body declares is not on the `tools` list. The body is read as written and, when variables were filled, as filled, and the check runs whatever `requires.tools` says: the claim `"some"` cannot be checked and is refused, the claim `"none"` beside declared tools is a disagreement and is refused, and a list that omits a declared tool is a `[names]` error as well;
- a `call` state of the body names a target (its `target`, every `choose.targets` entry and the `choose.fallback`, read from the raw body) that is not on the `executables` list, that `requires.executables` does not name, or that has no readable name. The body is read as written and as filled, whatever `requires.executables` says: an empty claim beside a body that calls an executable is a disagreement, as `"none"` beside declared tools is. The resolver of a host serves any executable it registered and knows no origin, so V7 is where a model-written target is judged (a compiled procedure may not hold a `call` state at all: gate G5, `call-state`);
- the body sets a `persona`, a `model` or `prompt_config` on a classification entry, a validation rule `pattern`, a non-empty `roles` table or a state `role`, or has a `synthesize` state (a message names the key, never its value; a role names a connection, tools and an approval object of the host, so a model writes none, not even a persona-only one; a `pattern` template is read the same way, and a `roles` key beside the template is a schema error in every origin);
- `requires.handlers` names anything: a handler binding comes from a template, never from a model;
- the document is a `pattern` that carries a binding, a hook, variants, a generator, an options schema or a run field that names code or the driver channel (see the table above);
- the document is a `workflow` that uses a step type off the closed list, a callable or target off the `allow` list, or any handler or tool binding (see the V7 row of [The workflow body](#the-workflow-body));
- `lifecycle` is anything but `draft`.

A body key that would bind code (`handlers`, `variants`, `generator`) is refused by V1 for every origin. Names, keys and state ids that came from a document reach a message only after they are capped and stripped of control characters, because a repair loop may show the message to a model. V7 has two consumers: `core.executable_library.save_executable` (a model-written document is checked at origin `model` before the file exists) and the meta-builder (`fsm-llm-meta --type workflow|agent`, a workflow or agent build: the model writes a compact spec, the program compiles the document, `check_executable` is the verdict and the repair loop's findings). It is not the synthesis gate G5: V7 covers the lines above (the `requires` names, the declared tools, the call targets, those four body settings, handlers and lifecycle) and nothing else of G5, so text length, key names, unknown keys, priorities and the abort edge are still checked only by G5, and a synthesis or meta-builder output needs both.

### Limits of the load sequence

- `newer_envelope_fields(envelope)` lists fields newer than the declared `schema_version`, but `load_executable` does not call it. Only version `1.0` exists, so there is nothing newer to report yet.
- The contract check (V5) of an FSM-bodied document warns and never refuses; the data-flow rule of a `workflow` document is an error.
- Claims are not authorization, as above.

## `fsm-llm-validate` and executables

```bash
fsm-llm-validate --fsm greeter.exe.json
```

The command reads the file and routes on its header: a file whose `schema` is `fsm-llm/executable` is validated as an executable, anything else as an FSM definition, whatever the extension. The report is the same JSON as for an FSM (`fsm_name` is the document `id`, then `is_valid`, `errors`, `warnings`, `info`), with the step tags in each line. It checks the template as written (no variables given) and resolves no names. The exit code is 0 for a valid document and 1 otherwise. A `workflow` document gets the checks of [The workflow body](#the-workflow-body) (V1, V3, V4, V5; V7 applies only to `origin="model"`, so never here) and one info line saying that its structure is checked when a registry loads it.

`--upgrade` rewrites an older FSM definition file. An executable is never rewritten: with `--upgrade` the command prints the report, logs one warning and exits 1, and no file changes.

## Running an executable

### The run context

`RunContext` (`fsm_llm.engine.context`) is the frozen value a runner takes for one run. It is imported by name; `import fsm_llm` does not load it, and `API` reads one only by attribute (below), importing nothing of the module.

| Field | Meaning |
|---|---|
| `llm_interface` | The model interface of the run. |
| `llm_factory` | A function with no arguments that returns an interface, called once per run. It is refused together with `llm_interface`. With neither, the run resolves a model the way `API` does, from `LLM_MODEL`. |
| `event_log` | What `API(event_log=)` takes: an `EventLog` or a directory path. |
| `max_steps`, `max_seconds` | The limits of one run, checked by the same rule as `API`: `max_steps` is an `int` of at least 1, `max_seconds` a number above 0, and neither is a `bool`. `None` means no limit from the context. |
| `cancel` | A `CancelToken`; a fresh one by default. |
| `callables` | A `NameRegistry` of the host objects a code-backed executable needs (see [Built-in executables](#built-in-executables)). |
| `parent` | The reference (a conversation or instance id) of the run that asked, or `None`. |
| `registry` | The `TargetResolver` (an `ExecutableRegistry` is one) that the `API` of a run gets as `targets=`, so a body with a `call` state resolves its target; `None` gives that `API` no resolver. |
| `budget` | A `RunBudget`, the shared ledger of the runs under this context (below), or `None`. |
| `instructions` | Operator text (a `str` or `None`) that a pattern applies as a prefix of its own configuration's instructions. Only the role of a `call` state sets it (see [Agents in an FSM](agents_in_fsm.md)); `derive(instructions=)` appends to the parent's and never replaces it. |

A bad value raises `ValueError` (`TypeError` for a `cancel`, `callables`, `registry`, `budget` or `instructions` of the wrong type) when the context is built. `resolve_llm()` returns the interface, one fresh `llm_factory()` result, or `None`.

`context.derive(parent=..., max_steps=None, max_seconds=None, cancel=None, instructions=None)` returns a child context that shares everything else (the cancel token too, unless a `CancelToken` is given as `cancel`: then the child has its own, and cancelling it leaves the parent's alone; the ledger by reference, so a child draws on the same budget), names `parent`, and narrows the limits it is given: a value above the parent's own raises `ValueError`, and `None` keeps the parent's limit, it never removes one. `max_steps` and `max_seconds` are per run: a child's steps are not subtracted from the parent's limit, only a shared `budget` counts them together.

`CancelToken` is one thread-safe, set-once request: `cancel()`, `cancelled`, and `raise_if_cancelled()`, which raises `RunCancelledError` (an `FSMError`). It is not an `asyncio` cancel: a cancelled task still raises `CancelledError`, and the engine rolls its turn back whole.

#### The shared budget

`RunBudget(max_steps=None, max_seconds=None)` is one ledger for every runner of a context: `charge()` counts one step or raises `RunBudgetExceededError` (the count is unchanged by a refusal), `spent()` names the budget that forbids the next charge (`"seconds"` first, then `"steps"`) or is `None`, `steps_taken` counts, and `last_refusal` is the error of the latest refused charge (`None` before one). The seconds are measured from the first charge, never from construction. A lock guards the arithmetic only. The ledger is a run-level object of its own: it is not the lifetime `TurnBudget` of a conversation, which `API(max_steps=, max_seconds=)` sets and which nothing here reads.

The unit is one loop step of the runner that charges: a step of an agent, of a solve (the orchestrator and its nested classifier each charge theirs), of a workflow, or of one `run_until_terminal` call of an `API`, including the steps of a child run that inherits the context. `context.step_hook()` returns a fresh `before_step` callable for ONE run: it raises `RunCancelledError` when the token is set, before it charges, then charges the ledger once per distinct step number, and never for the offer of an ended pushed frame: the engine hands the hook an `EndedFrameOffer` (an `int` of the next step's number, which never runs when nobody pops the frame), the hook only checks the token, and the step after a pop is charged when it runs, so a frame nobody pops costs no step even on a ledger at its limit. Other helpers: `budget_spent()` (the spent budget, or `None`, a fact before a run), `stopped_by_ledger(error)` (the ledger's own refusal that is the error or one of its causes, else `None`: the one test of a ledger stop, so a run's own timeout or step ceiling that ends on the step the ledger fills up stays that run's own error, and a concurrent runner's later refusal changes nothing), `ledger_detail(error=None)` (`{"shared_budget": "steps" | "seconds"}` for such a stop, or, with no error, when the ledger is spent now; else `{}`: what an executable adds to the `detail` of a stop, by a fact and never by error text), `last_refusal()`, and `adopt_into(kwargs)`, which fills `llm_interface` and `event_log` of a keyword dict from the context where the caller set none (one `resolve_llm()` call).

#### What each runner takes from a context

| Runner | Takes | Never takes |
|---|---|---|
| The executables (`FsmBodyExecutable`, the patterns, `reasoning.solve`, `WorkflowExecutable`) | the interface, the log, the token, the ledger and the limits, as each result table below says | an approval grant (an executable never supplies one) |
| `BaseAgent(context=)` (every agent class but `SelfConsistencyAgent` and `SwarmAgent`, which refuse the keyword with `TypeError`; `AgentGraph` has no such keyword) | the interface (one `resolve_llm()` call per agent), the log, the token, the ledger, and `max_seconds` as a cap on `AgentConfig.timeout_seconds` (the smaller of the two) | `callables` (so no `hitl` and no grant), `max_steps` (a context that sets one is a `ValueError` naming `max_iterations`) |
| `ReasoningEngine(context=)` | the interface, the log, the token, the ledger; the limits of `solve_problem` default to the narrower of the engine's own and the context's, and an explicit value above the context's is a `ValueError` | `callables`, any grant |
| `WorkflowEngine(context=)` | the token and the ledger, and the ambient scope that an `ExecutableStep` derives its child run from (interface, log, token, ledger, registry) | limits (`max_steps` and `max_seconds` stay the engine's own and the adapter's), `callables`, any grant |
| `API(context=)`, read by attribute | the interface, the event log and the registry (as `targets=`); each run-loop call (`run_until_terminal`, `arun_until_terminal`, the two streams) runs one fresh step hook before the caller's `before_step`; `max_steps` and `max_seconds` of the context narrow each CALL, never the lifetime budget (a larger caller value is a `ValueError`) | `callables`, any grant, the lifetime `TurnBudget` |

The keyword rule differs by runner, and the difference is kept on purpose. For an agent and for the reasoning engine, an explicit `llm_interface=` or `event_log=` wins over the context (the context fills only what the caller left unset). For `API`, a context beside an `llm_interface=`, an `event_log=` or `targets=` that the context also supplies is a `ValueError` naming both, and a `model=` or other LLM setting beside a context that has an interface falls under the existing rule that an injected interface refuses every other LLM setting. An `llm_factory` is called once per agent, engine or `API`, not once per run of it. A context whose `event_log` is a path makes each runner open and own its own log under that path: only an `EventLog` object is one log shared by every runner.

#### Cancel and budget stops are cooperative

A stop is read BETWEEN steps, before the next step starts, and before any model call of a run that has not started: an agent, a reasoning engine, an FSM-body run and `API.astart_conversation` (a start that makes a greeting call) refuse a set token before the greeting, and a workflow adapter before its first step. These do not stop a thing in flight: a model call (its reply is seen at the next check, and the step that made it finishes), a wait for a human approval, and a tool or callable that never yields (a blocking call holds its thread or the loop until it returns). Cancelling the context is separate from cancelling an `asyncio` task.

A `WorkflowEngine` built with a context runs the hook at the top of its step loop, BEFORE each step: a set token ends the instance `cancelled`, a refused charge fails it with the ledger error (as the engine's own `max_steps` does), and the refused step never runs. A run of `async` steps that never yield is stopped between steps too; one step that never yields still holds the loop until it returns. `WorkflowEngine.cancel()` called by the host is a request, not a context stop, and keeps its own semantics: it is honoured between steps and the step in flight finishes.

A cancelled context stays cancelled (the token is set-once): a later run on it ends at its first check, and a long-lived `ReasoningEngine` on it raises at the start of each later solve while `close()` still works. A solve or agent stopped this way has ended its conversations. A stop by the ledger reads as follows: an executable run is `aborted` with `budget_spent` and `detail["shared_budget"]`; a direct agent raises `BudgetExhaustedError` naming the shared budget (never `max_iterations`); a direct solve raises `ReasoningExecutionError` chained from `RunBudgetExceededError`, with a message that names the shared budget; a direct workflow instance is `failed`; an `API` run loop raises `RunBudgetExceededError`. A ledger already spent when an executable starts refuses the run before any model call. An agent whose own step ceiling and the ledger are both spent when it stops reads as the shared budget.

### The protocol

An `Executable` has `id`, `kind`, `version`, `contract`, `requires`, `capabilities`, `lifecycle` and `template_identity`, and three methods:

- `instantiate(options=None, variables=None)` returns an `Instance`: the body with its variables filled, with `record` (the instantiation record) and `instance_identity` (`None` when the body is code and has no static instance).
- `run(inputs, *, context=None)` and `arun(inputs, *, context=None)` run the executable and return a `RunResult`. `run` is the thin sync name over `arun` (`run_sync`), so a sync caller needs no event loop. On an executable, `run` is the run of the default instance, with no variables: a document that declares variables must be instantiated with values first, or `run` raises `InstantiationError`.

An instance is built per run and no registry keeps it. Both `run` and `arun` raise `ValueError` for an input key the contract does not declare, or one with an internal prefix, before any model call.

### An FSM-body executable

`FsmBodyExecutable(envelope, *, setup=None, pins=None, approver=None)` runs a parsed envelope of kind `fsm`, `strategy` or `procedure`. `setup(api)` is an optional function called once per run on the fresh `API`, before the conversation starts: the strategies that need handlers register them there. `approver` is the host's `HumanInTheLoop` (or an object shaped like one); it is handed to the run's own `API(approver=)`, so a `call` state of the body that applies a flagged tool asks it (see [FSM Design](fsm_design.md#approval-of-a-tool)). It belongs to the executable, never to `RunContext` (a context carries no approver and no grant) and is never read from the document; with none, a flagged tool is refused.

```python
from fsm_llm.core.definitions.executable import parse_executable
from fsm_llm.engine.context import RunContext
from fsm_llm.engine.executables import FsmBodyExecutable

executable = FsmBodyExecutable(parse_executable(document))
instance = executable.instantiate(variables={"company": "Acme"})
result = instance.run(
    {"name": "Ada"},
    context=RunContext(llm_interface=llm, max_steps=20, max_seconds=60),
)
result.status, result.outputs, result.answer
result.identity        # both digests of this run
result.handle          # the conversation id the run used
```

A run does this, in order:

1. Checks the input keys (above). A declared input that is missing is not an error but a result: `failed` with the reason `inputs_missing`.
2. Builds a fresh `API` for the instance with the interface and the event log of the context, calls `setup(api)` if there is one, and starts a conversation with the inputs as its initial context.
3. Drives the body with the message-free step loop (`arun_until_terminal`): no user message is sent. The step budget is `max_steps` of the context, or 100 (`DEFAULT_EXECUTABLE_MAX_STEPS`) when it sets none, and `max_seconds` bounds the time. The `before_step` of the run is `context.step_hook()`: before every step it checks the cancel token, then charges the shared ledger when the context has one. A token already set, or a ledger already spent, ends the run before the greeting.
4. Ends the conversation and closes the `API` in a `finally`, once, whatever the outcome.

The outcome maps to a result:

| What happened | `status` | `reason` |
|---|---|---|
| The body reached a terminal state and every declared output is there | `ok` | none |
| The body reached a terminal state that declares a `result` (`State.result`) | its `status` | its `reason` (the declared outputs and the answer are kept) |
| The body reached a terminal state and a declared output is missing | `failed` | `return_keys_missing` |
| A declared input was not given | `failed` | `inputs_missing` |
| The step or time budget was spent | `aborted` | `budget_spent`; a spent shared ledger adds `detail.shared_budget` (`steps` or `seconds`) |
| The cancel token was set | `aborted` | `cancelled` |
| The provider failed (`LLMResponseError`) | `failed` | `provider_error` |
| A request was refused for a system prompt or user message over the cap (`PromptTooLargeError`, an `LLMResponseError`) | `failed` | `prompt_too_large` |

Any other exception propagates, and an `asyncio.CancelledError` is never caught. `outputs` holds the declared output keys (a strategy with none declared returns its mapped result keys), `answer` the last reply the run spoke (the opening reply when no step spoke), and `detail` the kind, the number of steps and the final state. A strategy's `answer` is its solution when there is one.

### A workflow executable

`fsm_llm.workflows.executable.WorkflowExecutable(envelope, *, pins=None)` runs a `workflow` envelope. A host imports that module by name to register the kind (`import fsm_llm.workflows` registers nothing and loads no executable module, and `import fsm_llm` loads none of the workflow modules); the monitor does it for its own registry.

```python
from fsm_llm.core.names import NameRegistry
from fsm_llm.engine.context import RunContext
from fsm_llm.engine.executables import ExecutableRegistry
import fsm_llm.workflows.executable  # registers the `workflow` kind

callables = NameRegistry("callables")            # the names the document lists
callables.register("amount_is_high", lambda context: float(context.get("amount", 0)) >= 1000)
callables.register("mark_high", lambda context: {"tier": "high"})

registry = ExecutableRegistry()
registry.add_document(document)                    # V1, V3, V4 and the structure check below
workflow = registry.get("route_by_amount")
result = workflow.run({"amount": 5000}, context=RunContext(callables=callables))
result.status, result.outputs, result.identity     # both digests
```

A run does this, in order:

1. Checks the input keys as an FSM-body run does: an undeclared or internal-prefixed key (`_approval_granted`, `_workflow_info`) is a `ValueError`, a declared input that is missing is `failed` with `inputs_missing`, and a name of `requires.callables` that `context.callables` lacks is an `ExecutableError`. A set cancel token ends the run `aborted/cancelled` before the first step, and a shared ledger that is already spent ends it `aborted/budget_spent` (with `detail.shared_budget`) before the first step.
2. Builds the definition with the host objects bound: every name a step holds resolves in `context.callables`, and each `ExecutableStep` gets `context.registry` (with none, every target is unknown and the step takes its failure route) and the same callables. `WorkflowExecutable.build_definition(callables, registry=None)` is the public form of this step.
3. Starts ONE `WorkflowEngine` for the run, on the caller's event loop, with `max_steps` of the context (100, `DEFAULT_EXECUTABLE_MAX_STEPS`, when it sets none) and `max_seconds` of the context, built with `context=` so that the engine itself runs the context's step hook before each step (a set token cancels the instance, a refused ledger charge fails it, and the step does not run). The run is the caller's `asyncio` task: a cancelled `await` is never caught, and the engine is closed in a `finally` whatever the outcome.
4. Maps the instance to a result.

`run` is `asyncio.run(arun(...))`, never `run_sync` (the engine needs a real loop), so it raises `RuntimeError` and starts nothing when called with an event loop already running in the thread: use `arun` there.

| What happened | `status` | `reason` |
|---|---|---|
| The instance completed and every declared output is in its context | `ok` | none |
| The instance completed and a declared output is missing | `failed` | `return_keys_missing` |
| A declared input was not given | `failed` | `inputs_missing` |
| `max_seconds` was spent | `aborted` | `budget_spent`, `detail.budget` `max_seconds` |
| The instance failed after as many steps as the step limit (every step the engine ran, a failed one included) and the last of them routed on, so the engine refused the next | `aborted` | `budget_spent`, `detail.budget` `max_steps` |
| The cancel token was set (the instance cancelled, or failed while the token was set) | `aborted` | `cancelled` |
| The shared ledger of the context refused a charge: the engine's own hook, or a step of the child run of an `ExecutableStep`, during an instance that then failed | `aborted` | `budget_spent`, `detail.budget` and `detail.limit` of the refusal, `detail.shared_budget`; a ledger already spent at the start ends the run the same way before the first step, with `detail.shared_budget` only |
| Any other failed instance (a step raised, a route was missing) | `failed` | none, the capped error text in `detail` |
| The instance is still running or waiting after `start` | `failed` | none, `detail.workflow_status` |

`outputs` holds the declared `contract.outputs` of the instance's public context and nothing else: with none declared it is `{}`, and an internal-prefixed or engine key never appears. `handle` is the instance id. The adapter builds no approver and no grant and resolves no model: an `ExecutableStep` that runs an FSM, a strategy or a pattern takes the interface, the event log, the cancel token and the registry of the run (see [Executables in a workflow](#executables-in-a-workflow)), and a child run that needs a model the context lacks fails as it would anywhere.

Preconditions of the table and its limits:

- **No pausing step runs.** A registry that loads a document with a `WaitEventStep`, a `TimerStep` or a `RetryStep` around one refuses it (`ExecutableDocumentError`): nothing persists a parked instance yet (roadmap E5.3), so a wait could never be resumed. The check that the instance is terminal after `start` is the guard behind that refusal.
- **The structure check runs when a registry loads the document.** The adapter factory loads the body over stub objects and runs `validate_structure()`; `load_executable` and `fsm-llm-validate` do not, so a dangling step id is an `ExecutableDocumentError` of `registry.add_document`, not a finding of the validator.
- **Cancel is checked between steps, before the next one starts.** The engine runs the context's step hook at the top of its loop, so a set token or a refused ledger charge stops the run before the next step and that step never runs, even for `async` callables that never await. The step in flight is not stopped: an `async` callable that never awaits holds the loop until it returns, and a sync callable is not stopped in its thread. A cancel that lands after the last step leaves the run `ok`.
- **The ledger label has a precondition.** A failed instance reads `aborted/budget_spent` when the ledger's latest refused charge changed during the run (`RunContext.last_refusal()`), so a run that failed for its own reason is never relabelled by a ledger that merely reached its limit on an accepted charge. On a ledger shared by runners that run at the same time, a refusal of another runner inside that window can relabel a run that failed for its own reason. A child run that the ledger refuses by its pre-run check (the workflow's own step spent the ledger exactly) charges nothing and records no refusal, so it reads `failed`.
- **A budget read.** A step budget is the engine's count of the steps it ran (a step that failed and took its error route counts, as does one that succeeded), not the number of conversation turns of a composed run. A step that fails with no route to go on, even the last allowed one, is a plain `failed`: only a run whose next step the engine refused is `budget_spent` (`max_steps`).
- **No `workflow/*` event.** A composed child run writes to the inherited event log, but the workflow run writes no event of its own and no instance is persisted: a delegated workflow that outlives its process ends `failed/run_lost` (see [Executables as `call` targets](#executables-as-call-targets)).

## The registry

`ExecutableRegistry` (`fsm_llm.engine.executables`) serves executables by id.

```python
from fsm_llm.engine.executables import ExecutableRegistry

registry = ExecutableRegistry.from_paths(["executables/"])   # files, or folders of *.json
registry.add_document(document)                              # one more, checked by load_executable
executable = registry.get("support/greeter")                 # the greatest version
registry.get("support/greeter", version="1")
registry.list(kind="fsm", launchable=True)         # also capability="hitl" and the like
```

- **Adding.** `add_document(data, *, variables=None, resolver=None)` runs the [load sequence](#the-load-sequence), raises `ExecutableError` with every error of an invalid document, and builds the executable through the adapter of its kind. `register(executable)` adds one that is already built, such as a code-backed executable. Two executables with the same `(id, version)` are refused with `ExecutableCollisionError`.
- **Path sources.** `from_paths(paths)` and `reload()` read files, and the `*.json` files of folders in sorted order. Each file is read as UTF-8 (a byte order mark is accepted), the `.json` suffix is matched without regard to case, at most `MAX_DOCUMENT_BYTES` (2 MiB), and a folder member is confined to its folder (`security.resolve_within`); a symbolic link is reported and skipped. `reload()` validates every source first and then swaps one immutable snapshot, so a reader sees a wholly old or a wholly new view, never half of each. A file that fails keeps the entries it had and is reported, and so does a folder that cannot be listed (all its entries stay, reported under the folder's resolved path); a file that is gone drops out. For a duplicate `(id, version)` the first source wins, and a numeric version label equal to one already served as an integer dotted tuple (`01` beside `1`) is refused the same way, so `get(id)` never depends on the order of registration. `ReloadReport` names the ids served, the failures per source and the refusals.
- **Reading.** `get(id, version=None)` returns the greatest version, ordered as dotted integers (`"2"` above `"1.5"`); a version label that is not dotted integers is allowed only as the sole version of its id. `get_by_template(identity)` finds an executable by its template identity. A miss raises `ExecutableNotFoundError`, or `ExecutableEvictedError` for an identity that is neither current nor retained. `list(kind=None, capability=None, launchable=None)` is sorted by id and version; an executable is `launchable` when its `requires.callables` is empty, which is what a server or a launcher may start without a host that supplies objects.

### Retention

The registry keeps templates and never keeps an instance.

- The current snapshot holds the executables of the sources. Every `get`, `get_by_template`, `register` and reload also touches a bounded least-recently-used set of templates (`MAX_RETAINED_TEMPLATES`, 256, or `max_retained_templates=` on the constructor), so a template that a reload replaced stays reachable by its identity while it is recent.
- An executable built through the registry pins its template for the length of every run (`pin` and `unpin` are counted and public). A pinned template is never evicted, so a run that started before a reload finishes on the template it started with, while new `get` calls see the new one.
- `rebuild(template_identity, record, expected_instance_identity)` returns the instance of a logged run, rebuilt from its retained template and its instantiation record. It raises `InstanceIdentityMismatchError` unless the rebuilt digest equals the logged one, and `ExecutableEvictedError`, naming the identity, when the template is gone: the registry never guesses.
- A server that runs a million distinct tasks therefore holds one template and no instances. A caller's task is an input, not part of the template.

Pins and the retained set are in memory. A restart forgets them, and nothing on disk keeps a template.

### Aliases

An alias is one name served by several versions, with weights:

```python
registry.set_alias("greeter", {"1": 90, "2": 10}, target="support/greeter")
served = registry.resolve("greeter", experiment="tone-test", conversation_id=conversation_id)
served.executable, served.template_identity, served.route
```

A route key is a version label of `target` (the alias name when `target` is omitted) or a 64-hex template identity. Weights are finite numbers of at least 0 that sum above 0. With several live routes both `experiment` and `conversation_id` are required, and the route is a pure function of them: the first 64 bits of `sha256(f"{experiment}:{conversation_id}")` placed on the cumulative weights of the routes sorted by key. The same pair always gets the same route, and a route of weight 0 is never picked. `resolve(..., pinned_template_identity=...)` returns that template as it is and never rolls again, which is how a resumed conversation keeps what it was served. A name that is not an alias resolves to the plain id. Aliases are held in memory and set by code; no file defines one, and `resolve` writes no event.

### The namespaces

Four [name registries](results_and_names.md#name-registries) hold the extension points, each with an entry-point group:

- `EXECUTABLE_KINDS` (`executable_kinds`, group `fsm_llm.executable_kinds`) maps a document `kind` to the adapter factory that turns a parsed envelope into an executable. `fsm`, `strategy` and `procedure` are registered, each to `FsmBodyExecutable`, and `fsm_llm.agents` registers `pattern` (to `PatternExecutable`) when it is imported, and `fsm_llm.workflows.executable` registers `workflow` (to `WorkflowExecutable`) when it is imported. `adapter_for(kind)` raises `ExecutableKindError` for a kind with no adapter.
- `EXECUTABLE_SOURCES` (`executable_sources`, group `fsm_llm.executable_sources`) maps a source name to a function with no arguments that returns executables or envelope documents. `registry.load_sources()` calls each source that this registry has not called yet, once, and adds what it returns; a source or an item that fails is reported in the `ReloadReport` and warned, never raised. This is how `fsm_llm.agents` and `fsm_llm.reasoning` declare their built-ins without the engine importing them.
- `HANDLERS` (`handlers`, group `fsm_llm.handlers`) maps a handler name that a `pattern` file binds to its factory `factory(ctx, binding) -> list[Handler]`. The registry stores factories, never built handlers: a factory is called once per run with that run's `HandlerContext`, so per-run state is never in a registry. `fsm_llm.agents.handlers` registers the `agents.*` library when it is imported, so nothing is registered until a package imports its library. The factories by role: the tool loop (`agents.tool_executor`, `agents.think_turn_limiter`, `agents.iteration_limiter`), the keys a turn clears (`agents.think_fresh_keys`, `agents.approval_fresh_keys`, `agents.feedback_consumed` and the fresh-key handlers of single patterns), the approval gate (`agents.approval_gate`), the evaluators, reflectors, checkers, delegators and counters of the worker patterns (`reflexion`, `rewoo`, `plan_execute`, `maker_checker`, `debate`, `evaluator_optimizer`, `orchestrator`, `prompt_chain`), the function-calling group of `native_fc` (`agents.native_fc`) and the run hooks (`agents.verify_retry`, `agents.periodic_reflection`, `agents.memory_recall`, `agents.memory_remember`, `agents.raise_run_ending_error`, `agents.rewoo_cut_off_answer`). `HANDLERS.list()` is the list in force. A key a binding names is refused when it is internal-prefixed or secret-looking, and a binding cannot move the approval gate.
- `GENERATORS` (`generators`, group `fsm_llm.generators`) maps a generator name to a function that writes a pattern's FSM; `fsm_llm.agents` registers one, `agents.prompt_chain`.
- `PATTERN_AGENTS` (`pattern_agents`, no entry-point group) maps each built-in pattern id to the agent class `create_agent` builds for it; `fsm_llm.agents` fills it when it is imported and it is the one class table of the package. `builtin_executables()` follows its order.

A `pattern` document loaded through `ExecutableRegistry.add_document` resolves its handler and generator names through the last two namespaces, so a name that no package registered is refused; any other kind is not judged. The `fsm-llm-validate` command has no resolver and so refuses a pattern that names a handler.

A directory of pattern files, and `create_agent(id, registry=)` for a file a registry holds, are described in [Agents from pattern files](#agents-from-pattern-files).

The package `pyproject.toml` declares no entry point for either group yet, so a source is registered by an explicit `EXECUTABLE_SOURCES.register(name, factory)` call, and `load_sources()` finds only the packages the process has imported. An entry point installed after the process started is not seen until it restarts. `ExecutableRegistry(kinds=..., sources=...)` takes registries of its own.

The event vocabulary of the event log declares `run/start`, `run/end` and `executable/resolve` (`fsm_llm.runtime.EventType`). Only `settle` writes the first two, for a delegated `call` (see the `call` targets section below); the `call` executor writes `executable/resolve` (the target id, the mode and the two identities) when a target resolves, with the log on; a run through `run` adds no event of its own, and the registry logs nothing (`ExecutableRegistry.resolve` writes no event). Nothing reads them back, so a pin that a restart could rebuild from the log waits for that reader.

## Built-in executables

`fsm_llm.agents` and `fsm_llm.reasoning` declare their built-ins through the `executable_sources` namespace: each registers its lazy factories, named `agents`, `agent_presets` (the shipped presets) and `reasoning`, when the package is imported, and `ExecutableRegistry().load_sources()` calls the factories of the packages your process has imported (there is no entry-point wiring yet, so import the package first). The built-ins have lifecycle `builtin`: the agent patterns under their `create_agent` names (`react`, `debate`, and so on), the presets, the nine reasoning strategies (`reasoning.deductive`, and so on) and `reasoning.solve`.

```python
import fsm_llm.agents
from fsm_llm.engine.context import RunContext
from fsm_llm.engine.executables import ExecutableRegistry

registry = ExecutableRegistry()
registry.load_sources()
result = registry.get("debate").run(
    {"task": "Is tea better than coffee?"}, context=RunContext(llm_interface=llm)
)  # a RunResult
```

A `PatternExecutable` (every pattern id, from a file or from code) and `reasoning.solve` are subclasses of `CodeBackedExecutable` (`fsm_llm.engine.executables`) that build their agent or engine per run and run it. The strategies are `strategy` documents on `FsmBodyExecutable`. Which pattern is a file and which is code:

- **Served from a file** under `fsm_llm/agents/patterns/`: `react`, `reflexion`, `rewoo`, `plan_execute`, `prompt_chain` (a generator), `native_fc`, `orchestrator`, `maker_checker`, `debate`, `evaluator_optimizer`, and `verified_react` and `auto_memory`, which extend `react` and add hooks and options. Their `create_agent` classes are thin subclasses of `PatternAgent`. The presets `code-review`, `summarize` and `data-extraction` extend `react` and have no class: a `PatternAgent` runs them.
- **Code-backed**: `self_consistency`, `adapt`, `swarm`, `parallel_react`, `meta_builder` and `reasoning_react`, and `reasoning.solve`. `parallel_react` stays code because its think prompt still carries the task text (see the known limits). `reasoning_react` is built on the reasoning engine, so the import edge from `agents` to `reasoning` stays. The files under `fsm_llm/agents/patterns/` and the `pattern_agents` namespace give the list in force; a file replaces a code-backed row under the same id.

- A pattern's input is `task` (and an optional `initial_context`). A pattern that needs Python objects (its tools, a chain, an evaluation function, maker and checker instructions, the members of a swarm) names them in `requires.callables` and is not `launchable`: the host supplies them in `RunContext(callables=...)`, a `NameRegistry`, and an unresolved name raises `ExecutableError` before any model call. Optional objects, such as `hitl` and `config`, are read from the same registry when present. Patterns that need none (`debate`, `self_consistency`, `adapt`, `plan_execute`, `orchestrator` and `meta_builder`, with `reasoning.solve`) are launchable.
- An executable never supplies an approval. The `hitl` object you give passes through unchanged, and a tool that needs approval without one is refused when the agent is built.
- `max_seconds` of the context becomes the agent's `timeout_seconds`, but never widens a host `config`: the smaller of the two is used (a host `config` of 30 seconds under a 600 second run budget keeps 30); `max_steps` is refused for a pattern (set `max_iterations` on the config), while `reasoning.solve` takes both: they are the two keywords of `solve_problem`, and the engine's own derived step budget applies when the context sets none. A pattern whose agent class takes a context (every one but `self_consistency`, `swarm` and `meta_builder`) and `reasoning.solve` also stop between steps on the context's token and share its ledger, as [The run context](#the-run-context) describes; `self_consistency` and `meta_builder` check the token once, before the run starts, and a `swarm` runs member agents that are not given the context.
- As an executable, `meta_builder` is single-shot: `run(task)` returns the artifact in `outputs`, and a build that does not validate is `failed`, with the errors in `detail`. The chat that keeps changing a draft after its first build is the design session of `fsm-llm-meta --chat` (see [the design chat](cli.md#the-design-chat)), not an executable.
- A strategy takes one input, `problem_statement`, declares no output, and reports both identities: a standalone run returns every non-None key of the strategy's `results` map, so a refused calculator expression returns its `calculation_error_details` instead of failing the run, and a caller with no `constraints` runs. A `call` state that targets a strategy and declares no `returns` merges the same map (every non-None mapped child value, a key the child never wrote simply absent); frame mode reads no contract, the call's own `inputs` are what the child receives. `simple_calculator` and `hybrid` run with the handler registration of the reasoning package as their `setup`. A pattern and `reasoning.solve` report the template identity only: their instance identity is `None`, because the tools of a run shape the instructions (a semantic tool registry retrieves its tools by the task) and the FSM is built per run.
- Budget and provider errors map as for an FSM body: a spent agent budget or timeout, a spent reasoning budget or a spent shared ledger (which adds `detail.shared_budget`) is `aborted` with `budget_spent`, and a cancel of the token, also one that reaches the agent or solve between its steps, is `aborted` with `cancelled`; a provider failure of `reasoning.solve` is `failed` with `provider_error` (a request over the prompt cap is `failed` with `prompt_too_large`); any other error propagates.

To add your own, subclass `CodeBackedExecutable` and implement `execute`:

```python
from fsm_llm.core.codes import Status
from fsm_llm.core.definitions.executable import Contract
from fsm_llm.core.results import RunResult
from fsm_llm.engine.executables import CodeBackedExecutable


class Shout(CodeBackedExecutable):
    def __init__(self) -> None:
        super().__init__(
            id="demo/shout", kind="pattern", impl="myapp.Shout",
            contract=Contract(inputs=["text"], outputs=["shouted"]),
        )

    async def execute(self, inputs, objects, context, identity):
        return RunResult(
            status=Status.OK, outputs={"shouted": inputs["text"].upper()}, identity=identity
        )


registry.register(Shout())
```

The base checks the inputs, resolves `requires.callables` from the context into `objects` and the cancel token, then awaits `execute`. Its `template_identity` is the digest of `{kind, id, impl, the fsm_llm version, requires}`: `impl` names the code (a claim about the code revision, never about behaviour), and a caller's task is never part of it. A code-backed executable takes no variable or option, and its lifecycle is `builtin`.

## Executables in a workflow

`fsm_llm.workflows` runs an executable as a step and reads a workflow back from a document; `fsm_llm.workflows.executable` runs the document itself as an executable (see [A workflow executable](#a-workflow-executable)).

```python
from fsm_llm.workflows import auto_step, create_workflow, executable_step

workflow = create_workflow("greet", "Greet a customer")
workflow.with_initial_step(
    executable_step(
        "run_greeter", "Run the greeter",
        target="support/greeter", registry=registry,
        inputs={"name": "customer"},          # {executable input: workflow key}
        returns={"greeted": "name"},          # {workflow key: executable output}
        success_step_id="done", error_step_id="failed",
    )
)
workflow.with_step(auto_step("done", "Done", next_step_id=""))
workflow.with_step(auto_step("failed", "Failed", next_step_id=""))
```

`ExecutableStep` awaits `registry.get(target).arun(inputs, context=RunContext(...))`. A workflow key the context lacks is left out of the inputs, and the executable judges its own contract. An input that needs more than one source (the original request and the answer of an earlier step) is named in `input_parts` instead of `inputs`: `{executable_input: [{"label": "Original request", "key": "text"}, ...]}`, a one-line label of at most 80 characters and the workflow key whose value follows it. The value is the parts that have a value in the context, each as `<label>:` and the value, joined by a blank line, in the order written (no part with a value leaves the input out, as for `inputs`; a value is never rescanned, there is no template and no callable); an input named in both maps, an empty list, a label with a line break and an unknown field of a part are refused. The data-flow rule (V5) reads the part keys like the `inputs` values, so a part that names a key nothing writes is refused. A step with no parts serializes exactly as before (no `input_parts` key), so a saved document loads and runs unchanged. `returns` copies only outputs that are not `None`, and a `returns` entry naming a workflow key with an internal prefix is refused. A result whose status is not `ok` (`failed`, `aborted`) is a failure that routes to `error_step_id` and never to the success route; with no `error_step_id` the instance fails. `max_steps` and `max_seconds` are the budgets of the one run, and the step's own `timeout_seconds` cancels the run in flight. A budget the executable refuses (`max_steps` for a pattern) is a construction error when the registry already serves the target, and a failure at run time otherwise. The step writes `executable_status`, `executable_identity` (both digests), `executable_answer` and the `executable_<step_id>_...` forms. It owns no conversation: the executable ends its own.

An executable that needs host objects (`requires.callables` is not empty) is refused unless the step names a `callables` registry (`callables=`, a `NameRegistry` of namespace `callables`), which becomes `RunContext.callables`. The step has no interface field. Run by a bare `WorkflowEngine`, the step builds its own `RunContext` and an FSM body takes its model from `LLM_MODEL`. Run by the workflow adapter, the step derives its context from the run's: the child gets the same interface, event log, cancel token, ledger and registry (`RunContext.derive(parent=<step id>, ...)`, so a nested `call` resolves through the run's registry and the child's `turn/*` events land in the run's log), and the step's own `callables` field, when set, replaces the inherited callables. A `max_steps` or `max_seconds` of the step above the run's own is refused (the step takes its failure route with the `derive` message): a limit narrows, it never widens and is never clamped. The context reaches the step through one `ContextVar` that only `run_context_scope` sets and resets, once per step, and only for an engine built with `context=` (the adapter builds its engine so), so a step in an engine built without a context sees none, a resumed instance sees it at each step, and a child run in a worker thread (`run_in_executor`) does not need it. No approval grant is carried: the context has no member for one. Workflow runs composed this way nest at most `DEFAULT_MAX_STACK_DEPTH` (10, the limit of pushed FSM frames) deep, counted one level per adapter run: an `ExecutableStep` that would start the eleventh takes its failure route with one fixed message that names no document value, so a workflow that targets itself, or two that target each other (also through a `ParallelStep`), stops at that depth and a run with no error route ends `failed`. Only a workflow run under a context (the adapter, or an engine built with `context=`) adds a level, one per step; an FSM, strategy or pattern run does not.

`workflow.serialize(callables=objects)` writes the registry and any function, interface or agent as its registered name, and `load_workflow(document, objects=objects)` reads it back, so a workflow with an executable step round-trips:

```python
from fsm_llm.core.names import NameRegistry
from fsm_llm.workflows import load_workflow

objects = NameRegistry("callables")
objects.register("executables", registry)
document = workflow.serialize(callables=objects)
assert load_workflow(document, objects=objects) == workflow
```

The loader resolves a step `type` only through the built-in step classes and the classes you pass, matches names only through `objects`, and reports every failure of a document in one `WorkflowValidationError`. See the [API Reference](api_reference.md#workflowengine-fsm_llmworkflows).

The model-calling steps are awaited on the loop: a `ConversationStep`, an `AgentStep` whose agent has its own `async def arun` and an `LLMStep` over a real interface run with no worker thread, and their time limit cancels the call in flight. `BaseAgent.arun` has a default that runs the sync `run` on a worker through `aoffload`; `AgentStep` does not count that default as native.

## Executables as `call` targets

A state of the `call` kind (see [FSM Design](fsm_design.md) and the Call state section of the [API Reference](api_reference.md)) names an executable by id and the engine runs its FSM body as a child frame of the host conversation, not through `run`. The registry is the resolver: `API(targets=registry)` (keyword-only, internal like `executors=`) asks `registry.resolve_target(id)`, which answers a `ResolvedTarget(definition, template_identity, instance_identity, mode="frame", returns=...)` or `None`.

- **What resolves.** The greatest version of a plain id of kind `fsm`, `strategy` or `procedure` that instantiates. `None` (the call ends `failed/unknown_target`) for an unknown id, a kind with no body to push (`pattern`, `workflow`), a body whose variable is unfilled (one warning naming the error type) and an id that only names an importable module (nothing is ever imported by id). Aliases and experiments are not routed by `resolve_target`. A pattern, and any executable whose `requires.handlers` is non-empty, is never pushed as a frame (a frame runs no handler), so a call that targets one ends `failed/unknown_target`; a built-in pattern runs in delegated mode. The one exemption is a built-in strategy with a host binding (`setup`, code only; the reasoning host registers its handlers on the `API` that pushes the frame): an operator strategy file that requires handlers is still refused.
- **What the child sees.** Only the `inputs` the call state declares, copied; `contract.inputs` is not read in frame mode. The child never receives the parent's context, an internal key or an approval grant. The parent receives only the declared `returns`, and for a `strategy` that declares none, every key of the strategy's own `results` map that the child wrote (`ResolvedTarget.returns`).
- **What the record carries.** The final `call_result` holds the template identity of the executable and the instance identity of what was pushed (the identities `run` would report for the same inputs), read from what `settle` pushed and never from the forgeable public record; after a restart that cannot prove it they are `None`.
- **Nested runs.** `FsmInstance.arun` gives its own `API` the context's registry (`RunContext.registry`), so a body with a `call` state runs under a run; a body with a call state and no registry is refused.
- **Delegated mode (a pattern or a workflow as a target).** A pattern cannot be a frame: it needs its agent, which binds its handlers. With `API(targets=ExecutableTargets(registry, context))` (a resolver that is also a `RunLauncher`) the call runs it off the turn on a daemon thread, and a registry alone still ends such a call `failed/unknown_target`. Pass 1 reserves a minted handle and writes `call_result {status: running, mode: delegated, handle, deadline, ...}`; `settle` starts the run after the turn commits, from the parent's own state and only from that reservation, and writes `run/start` first (an fsynced checkpoint, `source: run`, the parent frame id); on every later turn the executor polls the host, and a finished run lands as ONE write (the final `call_result` and the declared `returns`, each reading a declared output of the run or the pseudo output `answer`, capped at `MAX_DELEGATED_RETURN_CHARS`). `aadvance` and the step streams (`advance_stream`, `aadvance_stream`, so also `run_until_terminal_stream`) make one bounded wait (`DELEGATED_WAIT_SECONDS`, 0.5) after their step so a run loop does not spin. The call's `max_seconds` defaults to 600 and is capped at 3600 (`DEFAULT_DELEGATED_MAX_SECONDS`, `MAX_DELEGATED_MAX_SECONDS`); past it the call ends `aborted/budget_spent` and the run is only detached. A handle the host never saw for that conversation (a restart, a restored snapshot, a fork, a forged `call_result`) ends `failed/run_lost` and nothing is re-run. The child receives only the declared `inputs`, never the parent's context or an approval grant. `run/end` is written by `settle` on the engine thread when the committed record is final, never by a worker. Only a `pattern` or a `workflow` executable resolves (a built-in, a preset or a pattern file the registry holds, or a workflow document), and only when the host context supplies its `requires.callables` (a `react` call needs a `tools` callable in `ExecutableTargets(registry, context).context`), it is not `conversational`, the call's `inputs` are inputs of its contract (`task`, and `initial_context` for most) and the call sets no `max_steps` for a pattern (a pattern refuses it): anything else ends `failed/unknown_target`. A call's `max_steps` reaches an executable that accepts a step budget (`reasoning.solve` receives it, narrowed against the host context's own `max_steps`). The child runs on the host context's interface, callables and event log, never on the parent's context, so two delegated runs share that interface on two worker threads (a sync-only interface must tolerate it; the usage meter of a `LiteLLMInterface` is locked and loses no call). A target of kind `workflow` runs delegated the same way, on a daemon thread with `asyncio.run` per run (the adapter's own `run`), and is never a frame (the guard is by kind, not by the type of the instance's definition): it resolves only when the host's `ExecutableTargets` context supplies every name of its `requires.callables`, the call's `inputs` are inputs of its contract and the call is not conversational; a workflow refuses neither budget, so the call's `max_steps` and `max_seconds` narrow the host context's. An unbound callable ends `failed/unknown_target` and nothing runs. The record's returns read the declared `contract.outputs` of the workflow (a workflow result has no `answer`, so the pseudo output `answer` lands nothing). A workflow has no persisted instance: a run the host never saw (a restart, a restore, a fork) ends `failed/run_lost` and nothing is re-run (E5.3 carried), and a cancel stops the run between steps at best (see [A workflow executable](#a-workflow-executable)).
- **A role on a delegated call.** A `call` state that wears a role (see [Agents in an FSM](agents_in_fsm.md)) runs its `pattern` target as that role: `ExecutableTargets` judges the target against the context overlaid by the role and starts it with the connection the role names as the run's model, the host tools narrowed to the role's `tools`, the catalog approval the role names, the narrowest `max_seconds` of the role, the call and the host, and the role's text as `RunContext.instructions`. The host launcher must carry the `serves_roles` marker, or the call ends `failed/push_failed`; a frame or `workflow` target, the swarm, a pattern with no `serves_roles` marker, and the orchestrator with a host `worker_factory` under a role that sets tools or model, are refused for a role; a role that names an approval must list its tools. The role is re-read from the parent's own definition and re-judged against the live catalog at the Pass 1 decision and at `settle` (the poll re-reads it for the identities and judges nothing), never read from the record, so a flagged tool with no approval ends `failed/approval_required`. A role carries no approval grant: the worker's own agent gate asks as it does for any delegated pattern.
- **A `procedure` target is not gated.** The call kind trusts the ids its author or its closed `choose` list names; it checks no provenance and no lifecycle but `deprecated`, which resolves to nothing and ends the call `failed/unknown_target` (the `synthesize` kind judges both, through its executor). Do not list a model-written procedure where an untrusted value can reach the list.

## One namespace: tools are primitives

A `ToolRegistry` stays the store of tools, and its tools are in the same namespace as executables (plan 31d45e86, step 6). Two seams make a tool a target by name; a `call` state applies it in place (below).

- **The mount.** `ExecutableRegistry.mount_tools(tool_registry)` (`fsm_llm.engine.executables.primitives`, imported by module) makes the tools reachable by id as a LAZY OVERLAY, not a copy. `registry.get("name")` answers a `ToolExecutable` (kind `primitive`, version `"1"`, lifecycle `builtin`, capability `tools`) for a tool name the registry does not hold, read from the live tool registry, so a tool registered after the mount is found. The contract is derived from the parameter schema: `inputs` are the required parameters, the others are optional inputs, the one output is `value`, and `requires_approval` is read from the tool definition. Its template identity is the digest of the tool's claims (name, description, parameter schema, annotations, approval flag, timeout), never of the function. `list()` does not show mounted tools and `resolve_target` answers `None` for one (a tool is never a frame); `resolve_primitive(id)` is its answer, a `ResolvedPrimitive`. `run` applies the tool once through `ToolRegistry.execute`; a tool that `requires_approval` is refused with `failed/approval_required` there (approval is decided in the `call` form, so this path fails closed).
- **Collisions fail closed.** A name that is both a tool and an executable (or differs only in case: executable ids are case-insensitive) raises `NameCollisionError` (`fsm_llm.core.names`, namespace `executables`) at the mount, at `register` and at the next lookup, whichever side arrived later. A tool whose name is not a valid executable id (a leading `_` or `-`) refuses the whole mount with a `ValueError` that names it, and so do two tools that differ only in case and a tool whose parameter list does not fit the contract limits; nothing is skipped silently and nothing is mounted. One source: mounting a different registry raises `ValueError`.
- **`tools=` on the engine.** `API(tools=)`, `FSMManager(tools=)`, `MessagePipeline(tools=)`, `RunContext(tools=)` (and the `set_tools` of the two builders) take the same registry. With no `targets=` the pipeline gets a one-purpose `ToolTargets` resolver (`fsm_llm.engine.kinds.primitives`), so a definition holding a `call` state is accepted and a tool name resolves with `resolve_primitive`. `RoleCatalog.tools` is the same source: `tools=` defaults to it when only `roles=` is given, and a different registry beside it is a `ValueError`. `ToolRegistry.subset(names)` is the narrowing op (`ToolMount.subset`, `ToolTargets.subset`). `import fsm_llm` loads neither the tool layer nor the mount.
- **The call form runs primitives (step 7).** A `call` state that names a tool applies it in place after the turn committed, behind a durable `started` marker, with `inputs` as a list of key names or a mapping of JsonLogic expressions (see [FSM Design](fsm_design.md#a-tool-as-the-target-and-inputs-as-expressions)). The tool runs on `tools=` of the `API`, or on the registry a mounted `ExecutableRegistry` holds (`mounted_tools`) when `targets=` is that registry. An unknown name ends `failed/unknown_target`; a timeout ends `failed/tool_timeout` (outcome unknown); a tool that requires approval runs only after the host's approver (`API(approver=)`; a `RunContext` carries none) granted that exact call, else it ends `failed/approval_required`, `failed/approval_denied` or `failed/cancelled` and never runs (see [FSM Design](fsm_design.md#approval-of-a-tool)). A `ToolExecutable` run directly (`Executable.run`, for example from a workflow `ExecutableStep`) has no approver and still refuses a flagged tool with `approval_required`: only the call form asks.

## A pattern as a graph

A pattern can also be written as a plain graph: a document of kind `fsm` whose body uses only the forms of the one graph (`set`, `clear`, `visits`, `call` of a primitive with expression `inputs`, and `result` on the terminal states) and binds no handler, hook or callable. It runs through `FsmBodyExecutable`, not `PatternAgent`: the loop of the pattern is the edges of the graph, the tools are applied in place by `call` states, and the host's approval is the `approver=` of the executable. `react` and `react_approval` exist this way as test documents (`tests/fixtures/graphs/`, run by `tests/pattern_runs.run_graph_case`); the shipped patterns are unchanged.

What a graph run reports: the terminal state's `result` is the `status` and `reason` of the `RunResult`, the last spoken reply is its `answer`, and the keys of `contract.outputs` are its outputs.

Known gaps against the handler path, each pinned by a strict xfail in `tests/test_fsm_llm_agents/test_graph_pattern_bytes.py` (the run is correct; what the model sees differs):

- **No trace entry with a timestamp.** `agent_trace` entries are objects with a wall-clock `timestamp`. An expression has no object constructor and no clock, so a graph cannot append one, and the reply prompt of a run that used a tool shows an empty trace.
- **The record of a call is visible.** A `call` writes its uniform record under its `result_key`, which `set` and `clear` may not touch, so the record appears in the prompts that show the context.
- **No recovery of an empty tool input in the record.** The handler path records the recovered call (an empty `tool_input` filled from the task) in the observation; a graph runs the same call but can print only the input as extracted.
- **A timed-out tool has a fixed text.** The record of a failed call carries the closed reason `tool_timeout`, not the registry's message, so the observation cannot carry the timeout value of the tool.

Rows that are equal request for request on a scripted model: a stall (three turns with no tool) and an unknown tool name. `reflexion` has no graph yet.

## Known limits

Each limit has the condition under which it applies.

- **The key names of `initial_context` are caller data in definition text.** The patterns that declare a `context_keys` option (`react`, `reflexion`, `rewoo`, `orchestrator`) list the string keys of the caller's `initial_context` in the field prompts of the instantiated FSM, so a key name is caller text in instruction text. Internal-prefixed names, run-output keys and `agent_trace` are left out (`caller_prompt_keys`), and the values never enter the definition. A key name is not otherwise sanitized: do not build `initial_context` keys from untrusted text.
- **No stall detection.** A body that needs a user message to leave a state (a transition gated on a value only a user supplies) runs message-free steps until the step budget is spent, and ends `aborted` with `budget_spent`. The run is bounded, never stuck. Give such a body its inputs as contract inputs, or do not run it as an executable.
- **Templates are bounded and pins are in memory.** The registry retains at most `MAX_RETAINED_TEMPLATES` templates beside the current ones. A template that was replaced, evicted and is not pinned cannot be found by its identity (`ExecutableEvictedError`), and a restart forgets every pin. A run that started and never ended is not pinned from the log: a delegated `call` writes `run/start` and `run/end`, but no reader turns them into a pin yet.
- **Cancel hazard of the patterns.** A pattern and `reasoning.solve` run their synchronous body on a worker thread (`aoffload`). A cancelled `await` returns at once, but the worker keeps running to its end: its tools and handlers are not stopped, and its late result is dropped. A context's token is a separate stop: an agent or solve that takes the context reads it between its own steps on that worker. The same holds for an `AgentStep` whose agent has no `arun` of its own, and for the default `BaseAgent.arun`: it is one worker hop, not an async body.
- **A pattern has no instance identity.** A pattern served from a file has the digest of its document as template identity (a preset the digest of its flat document), and a code-backed one the digest of its code claim. Both report `RunResult.identity` with the template identity and `instance_identity=None`, because the per-run tools shape the instructions (and a semantic tool registry retrieves its tools by the task). A caller's task never enters either identity or the FSM description: every agent builder writes a static description and the task is the input `task`. Exceptions keep task-derived text in definition text: `parallel_react` writes the task into its think prompt line, and a `SemanticToolRegistry` makes the tool section of `react`, `reflexion`, `rewoo` and `plan_execute` depend on the task.
- **A delegated run is interrupted only between steps and is not resumable.** A deadline, a cancel, `end_conversation` and `close()` only set the run's token. The run's token is the cancel of the context the host derived for it (`cancel=` of `derive`), so an agent that takes a context (every pattern agent but `self_consistency`, `swarm` and `meta_builder`) and `reasoning.solve` read it between their own steps and end `aborted/cancelled` at the next one; the step in flight, a model call in flight and a tool that never yields are not stopped, and `self_consistency`, `meta_builder` and a `swarm` check it once, before the run starts, so a cancel after the start only detaches them: a detached run may keep running and calling tools on its daemon thread, and nothing joins it, so a run that never reads its token also keeps one of the `max_runs` slots of the host until its thread ends (a cancel only sets the token; counting such runs as gone would allow unbounded threads), and a call that finds the host full ends `failed/push_failed`. The ledger of the host context is shared with the run by reference, so a run whose token is never set (its parent stopped for another reason) keeps charging it from its own thread until it ends. After a restart, a snapshot restore or a fork the run is lost (`failed/run_lost`) and nothing is re-run, because the host scopes a handle to the conversation that reserved it: even a fork on the same `API`, taken while the run was in flight, adopts nothing; a fork taken after the final record is a normal fork. The mark that owes `run/end` is in memory, so after a crash a log with a `run/start` and no `run/end` stays that way, even after the resumed process wrote the final `failed/run_lost` record, and so does a log whose process died between the turn that committed the final record and the append of `run/end`; a reader takes a `run/start` with no `run/end` as lost. A host context that sets `max_steps` makes every pattern fail (a pattern refuses it).
- **A detached pattern delays the exit of the process.** `PatternExecutable` runs its agent on an executor thread of the run's own event loop, and the interpreter joins executor threads at exit, so a process that exits while a pattern is still running its agent waits for what is left of that run, bounded by the agent's own timeout (the call's `max_seconds`, 600 by default, 3600 at most). A run that only awaits is killed with its daemon thread. The parent's log stays intact either way: the run thread writes no run event into it (a pattern handed the host's event log writes the files of its own agent conversations).
- **Finished results are consumed, bounded and few.** The host keeps the result of a finished run only until the record that lands it is committed (`settle` then drops it with the optional `forget` method of the launcher) or its conversation ends, and caps what it keeps at `MAX_FINISHED_RUNS` (256, owner-visible): results whose parents have not polled yet count toward it, the oldest goes, and its parent ends `failed/run_lost` for work that succeeded, so a host with more than 256 unpolled finished runs at once loses the oldest. Each stored result is capped when the run ends, not only when it is merged: every value of `outputs` and `detail` and the `answer` follow the 8000 character rule (a longer text is cut at 8000 characters and ends with a marker, so it is 8000 characters plus the marker; a larger container becomes a one-line marker). A failed `run/start` write (a full disk, a log that cannot be written) puts the reservation back: the end settle of the turn entry logs it at WARNING and the next entry starts the same handle, until the call's own deadline.
- **A delegated run's neighbours: the approval callback, the executor pool, the clock.** The host context's `hitl` object reaches a delegated `react` unchanged and its approval callback runs on the run's worker thread, with no user attached, and two concurrent runs share one `HumanInTheLoop`: it must be thread-safe and must not block on a console (`input()` parks the thread until the agent's timeout). The 0.5 second wait of `aadvance` and the step streams takes one slot of the event loop's default executor (`asyncio.to_thread`, `min(32, cpu + 4)` threads) for up to 0.5 seconds, so a host with that many delegated parents in async run loops saturates it and the sync-only twins of an interface queue behind the waits: size the executor, or keep the number of concurrent delegated run loops below it. A cancel during that wait (a task cancel) is not swallowed and drops the `AdvanceResult` of a step that is already committed (the end settle had the same window before); a launcher whose `poll` or `wait` raises costs one WARNING and never turns a committed step into an error. The `deadline` of a call is wall-clock (`time.time()`, so it survives a snapshot): a forward jump of the system clock (NTP, a suspend) can abort every running delegated call at once as `aborted/budget_spent`.
- **The identities of a delegated run come from the host.** The final record and `run/end` name the template and instance the host STARTED the run with (`RunPoll.template_identity`), so a registry reload during the run does not change them and a forged `call_result` cannot name them; a run that never started (lost) is described by the current registry. A host that cannot start a run (full at start, a thread the process cannot start) ends the call `failed/push_failed` at once and writes no `run/start`; a failure while settle prepares the run (resolution, copying an input) ends it `failed/push_failed` at once too, naming only the exception type in the log, instead of waiting for the deadline. `is_run_launcher` reads the six methods on the CLASS of the resolver: a `MagicMock` is no launcher (use a real class for a double), and a proxy that forwards names through `__getattr__` is none either.
- **A popped frame stops its runs.** `pop_fsm` (a hand pop, or the engine's pop of a child whose budget is spent) tells the launcher to stop the runs of the popped frame and writes `run/end` (`aborted`, `cancelled`) right after `stack/pop`; a detached pattern may keep running as above. `end_conversation` drops the runs of the ended conversation without a `run/end` (its log writer is released), so a `run/start` with no `run/end` reads as lost.
- **A delegated parent spends a step per poll.** Every turn of a parent in a delegated call state polls once and is a step, and `aadvance` and the step streams wait at most 0.5 seconds for the run (one helper, `wait_for_run`, one semantics), so the `max_steps` of a run loop over it must cover the seconds of the run divided by 0.5. Leave the call state silent (no `response_instructions`) or every poll turn calls the model. `aconverse` and the message streams never wait.
- **Limits are per run; only a ledger is shared.** `RunContext.derive` narrows `max_steps` and `max_seconds`, which a child spends on its own: the steps of a child are not taken from its parent's limit. A context with a `budget` (`RunBudget`) counts every runner that holds it in one ledger, with the preconditions in [The run context](#the-run-context): the unit is one loop step of each runner, a charge is made before the step starts, and a context without a `budget` shares nothing.
- **No entry-point wiring.** `pyproject.toml` declares no entry point for `executable_kinds` or `executable_sources`, so a source is found only when its package was imported and registered it.
- **The monitor launches and draws patterns by id, agents only.** `fsm-llm-monitor` reads the registry (the built-in patterns and presets, and the files of `--executables DIR`) and launches a `pattern` whose inputs are exactly `task`, whose `requires.callables` are at most `tools`, that is not `conversational` and is not `orchestrator` (`GET /api/agent/types` lists every pattern with its `launchable` and `drawable` flags). A pattern with any other required callable (`evaluation_fn`, a chain, instruction strings, swarm members) is listed and not launchable, since a request carries no Python object. It draws the FSM `PatternExecutable.preview_definition()` returns (the file instantiated with `<name>` placeholders, or the dict builder of a code-backed pattern; `swarm` has none). It passes `tools=` stub tools that are never flagged `requires_approval` and never an approver or a grant (D-061 of plan ace7a8c8). Workflows start from the two presets, or from the library: `demo_linear` and `demo_branching` are `workflow` documents under `fsm_llm/monitor/workflows/` that the monitor reads through a registry of its own, built once, lazily, from named callables the monitor registers (a request names a preset id, never a file, a callable or a step; a pasted workflow definition alone is refused, and a workflow file of `--executables DIR` is not offered as a preset). With `--library DIR` a workflow saved under `DIR/executables` launches by its library name (`POST /api/workflow/launch` with `library_name`), on the registry of the server and never one a request supplies; see the [API reference](api_reference.md#monitor-fsm_llmmonitor). Importing the monitor registers the `workflow` kind for every registry of the process, so such a file now loads into the agent registry (it is not launchable) where it used to be refused, and a bad one is refused with one warning while the other files are served. A preset directory of the package that fails to load is read again on every presets or launch request, under the lock the agent catalog shares, and the presets route answers a generic 500 until it loads (no backoff). The monitor does not launch strategies, `fsm` or other `workflow` executables by id. Moving the presets to documents changed two things a client can see, named in the changelog: the `finish` step is an `AutoStep` with no next step, so its history message reads `Auto-transitioned to ` and the `step_completed` hook data carries `next_step_id` as `""` instead of null.
- **The meta-builder writes an envelope for a workflow or an agent, and a bare FSM for an FSM.** A workflow build is a `workflow` document and an agent build is a `pattern` preset over the one allowed base (see [`fsm-llm-meta`](cli.md#fsm-llm-meta)); `MetaBuilderResult.artifact` and `fsm-llm-meta -o` hold the document, `fsm-llm --fsm` reads a bare FSM file and not an envelope, and an FSM built for the library stays a bare definition under `DIR/fsms`. The model writes a compact spec and the program writes the document, so the model's own text never becomes a key, a contract or a requirement. A saved document is checked at origin `model` before the file exists (`save_executable`: V1 to V7 and the data-flow rule, against the allow-list of the server or the command), and the registry that loads the file later treats it as operator input and never applies V7, so a hand edit of a saved file is trusted as much as `--executables DIR`.
- **No `resume`, no persisted workflow instance, no `target` on `AgentStep` or `ConversationStep`.** An `ExecutableStep` is the only workflow step that runs an executable by id, and a workflow executable keeps no state after its run ends (roadmap E5.2 and E5.3 carried): no pausing step is accepted in a document, and a delegated workflow whose process dies ends `failed/run_lost`.
- **The greeting is outside `max_seconds`.** An FSM-body run starts its conversation (the greeting, the first model call when the initial state speaks) before the message-free step loop, and `max_seconds` bounds only that loop, so a slow greeting adds to it. Use the step's `timeout_seconds` (which cancels the whole run) when the total matters.
- **`ExecutableStep` sets `RunContext.parent` only under a context.** Run by an engine built without `context=` (the adapter builds its engine with one), the run is one the step starts and no parent reference is passed, so a derived child budget or a log link to the workflow instance is not built. Under a context the parent is the step id (not the workflow instance id), and the limits are per run: the steps a child spends are not taken from the workflow's step budget, unless the context carries a shared `budget`, which counts both.
- **A run that starts on an already spent ledger can spend its greeting.** An executable (an FSM body, a pattern, `reasoning.solve`, a workflow) refuses a spent ledger before any model call. A runner built directly does not: a `ReasoningEngine` on a spent ledger spends its greeting call before its first hook refuses it, and so does a `BaseAgent` whose first state speaks (a `prompt_chain` agent does; a `react` agent's first state is silent), because an agent checks the token before its greeting and the ledger only at its first step. `API(context=)` refuses a set token or a spent ledger before the greeting of a start that would make one.
- **An `API` with a context is gated only where it runs a loop.** The hook and the limits of the context apply to `run_until_terminal`, `arun_until_terminal` and the two streams, and a set token or a spent ledger refuses the greeting of `start_conversation` and `astart_conversation`. A plain `converse`, `advance` or their streams on the same `API` read neither the token nor the ledger (a host that drives turns itself is the step), the greeting of `push_fsm` is not pre-checked, and nor are `fork` and `resume`; restoring a snapshot makes no model call and is not refused.
- **A context whose `event_log` is a path gives each runner its own log.** An `API` or agent that gets a path opens and owns a log under it, so the runs of one context are not one log; pass one `EventLog` object to share it.
- **Not under a context.** `ConversationStep`, `AgentStep` and `LLMStep` run their own conversation or model call and do not read the ambient context, so those calls are not charged or interrupted unless the host built the agent or interface of the step with `context=` (the engine's hook still stops the workflow before the next step); the `run_procedure` tool of `fsm_llm.synthesis` builds its own sub-`API` and takes no context; and the monitor jobs build no context: `launch_agent` keeps its own cancel event, which `cancel_agent` sets and which does not reach a running agent, so the monitor still cannot interrupt an agent between its steps.
- **`create_agent(system_prompt=..., context=)` reads the interface the context holds, not its factory.** The default config it builds for the instructions takes the model of `context.llm_interface`; a context with only an `llm_factory` and no `LLM_MODEL` raises `ModelNotConfiguredError` there (pass a `config`, or an interface).
- **A class with no step seam takes no context.** `SelfConsistencyAgent`, `SwarmAgent` and `MetaBuilderAgent` refuse `context=` with a `TypeError` (the meta builder builds its own `API` at run time, so a context would reach those and not the run; `context=None` is no context) and `AgentGraph` has no such keyword. The reasoning engine has no async API, so `SolveExecutable` runs its sync body on a worker thread and a cancel of that worker's `await` leaves it running (the cancel hazard above).
- **A pattern or built-in is checked at construction only when the registry serves it.** A target a registry has not loaded yet is judged when the step runs.
- **Importing `fsm_llm.workflows.executable` loads the `fsm_llm.engine.executables` package and the executable document and verifier modules of core**, which `import fsm_llm.workflows` does not (of these it loads only the one core module that holds the two name tables, `fsm_llm.core.definitions.executable_workflow`). A host that wants a registry to serve workflow documents imports it by name.
- **Importing `fsm_llm.agents` or `fsm_llm.reasoning` loads the `fsm_llm.engine.executables` package** (with the run context and the document loader), because each registers its source in the namespace that lives there; the executables of the two packages load only when a registry loads the sources.
- **Claims are not authorization.** `lifecycle`, `capabilities`, `contract` and `requires` describe a document; the registry serves a `trusted` or `builtin` one exactly as it serves a `draft`.

## Next steps

- [Runs, results and names](results_and_names.md) for the `RunResult` that carries both identities and for `NameRegistry`.
- [FSM Design Guide](fsm_design.md) for the FSM inside `body.fsm`.
- [Runtime FSM synthesis](synthesis.md) for the library that stores model-written FSMs by digest.
- [Command line](cli.md) and the [API Reference](api_reference.md).
