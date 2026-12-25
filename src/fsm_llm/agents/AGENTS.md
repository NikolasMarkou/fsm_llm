# fsm_llm.agents

Path: `src/fsm_llm/agents`
Purpose: the agent library of FSM-LLM. An agent pattern is a JSON document (a graph template with options and variants) that one class, `Agent`, instantiates and runs on the core engine, returning a core `RunResult`. The package also holds the primitives those documents apply and the adapters that bring tools and memory to an agent.

## Scope

- Here: the pattern and team documents, the `Agent` facade and `create_agent`, the private primitives a `call` or `parallel` state of a pattern applies, tool and memory adapters (MCP, A2A over HTTP, semantic and working memory, a Python tool loader), and the patterns served as executables of kind `pattern`.
- Not here: the engine and its run loop (`fsm_llm.engine`), `ToolRegistry` and `@tool` (`fsm_llm.tools`), `HumanInTheLoop` and the approval vocabulary (`fsm_llm.policy`), the approval gate and the grant (`engine/api/primitive_approval.py`), the OKF and Agent Skills formats and their agent tools (the distributions `llm-fsm-okf` and `llm-fsm-skills`, which import this package), the meta-builder (`fsm_llm.meta`).
- Imported by name (`from fsm_llm.agents import create_agent`); `import fsm_llm` never loads it. It adds no dependency of its own: `mcp.py` needs the extra `mcp`, `RemoteAgentTool` needs `a2a` (httpx), `AgentServer` needs fastapi and uvicorn.
- No console script.

## Layout

| Path | Holds |
| --- | --- |
| `__init__.py`, `agent.py` | The facade. `create_agent(pattern, tools, *, registry, **settings)` and `Agent` (`run`, `arun`, `parsed`, `as_executable`). `Agent._prepare_run` is the one builder of a run and of a frame. `__init__.py` registers the lazy `agents` executable source and the `pattern` executable kind and loads no pattern file |
| `agent_context.py`, `agent_hitl.py`, `agent_verdict.py`, `outcome.py` | The mixins of `Agent`: interface, run context and seed; the HITL predicate and the two refusals; the finish seam (answer, outputs, detail); the trace, the standard answer and the `stop_reason` label |
| `settings.py`, `definitions.py`, `exceptions.py`, `run_guards.py`, `recording.py`, `prompts.py` | `AgentSettings` (behind `Agent.config`, not exported); `ChainStep`, `EvaluationResult` and the setting rules shared with `fsm_llm.meta`; `BudgetExhaustedError`, `AgentTimeoutError`; `RunScope` and the holder that carries a stop out of a sub-run; how a tool step is written down; the tool texts a document's variables take |
| `patterns/*.json` | Pattern documents (data only): graph templates `react`, `parallel_react`, `rewoo`, `plan_execute`, `orchestrator`, `adapt`, `self_consistency`, `debate`, `maker_checker`, `evaluator_optimizer`, `prompt_chain`, `native_fc`, `swarm`, and presets that extend `react` (`reflexion`, `verified_react`, `auto_memory`, `code-review`, `summarize`, `data-extraction`) |
| `pattern_files.py` | The loader of `patterns/`: `PATTERN_ORDER` (the only id list), `load_document`, `load_envelope` (checked, presets flattened, cached and shared: do not mutate) |
| `pattern_specs.py`, `pattern_inputs.py`, `pattern_graph.py`, `pattern_tools.py`, `pattern_answers.py`, `pattern_chain.py`, `swarm_steps.py` | From a document to one run: the Python-side facts of a pattern (`spec_of`: keywords, `run_outputs`); options, variants and text variables (`pattern_fsm`); the `API` keywords, step ceiling and upkeep of a graph run; the `tools` option of a template; the answer rules of three patterns (`RULES`); chain step texts; the members of a swarm |
| `fsm_definitions/` | Code beside two documents: text variables of `debate`, the system message, seed and step ceiling of `native_fc`, the typed-field helper `loop_field_context_keys`. The rules of those JSON files are comments here, because JSON holds none |
| `pattern_primitives.py`, `pattern_primitive_records.py` | The table of private primitives and `primitive_registry`: a new registry of one run's own `API`, which no model picks from. `applied_primitives`, `step_primitives`, `runs_tools`, `with_private_steps_unasked` |
| `rewoo_plan.py`, `plan_execute_steps.py`, `parallel_react_steps.py`, `orchestrator_workers.py`, `adapt_subtasks.py`, `self_consistency_steps.py`, `native_fc_turns.py`, `auto_memory_steps.py`, `verify_steps.py`, `debate_position.py` | The bodies of the primitives a `call` or `parallel` state applies, one module per pattern or variant |
| `host_tools.py`, `reasoning_tool.py` | Tools a document applies by name: the evaluator of `evaluator_optimizer` and the gates of `prompt_chain` (a registry of their own); the `reason` tool of `reasoning_react`, which runs the executable `reasoning.solve` by name |
| `executables.py`, `frames.py` | Patterns as executables: `PatternExecutable`, `builtin_executables`, `pattern_adapter`; a configured agent as a `call` target (`frame_program`, `refuse_unframeable`) |
| `teams/*.json`, `team_documents.py` | The shipped team (`agents.team`, `agents.team_member`) and `add_team_executables(registry)`; run on a `Runner(team=True)` |
| `tools.py`, `tool_registries.py`, `semantic_tools.py` | Tool helpers (input recovery, `flagged_tool_names`, the `gated=` contract); `CachingToolRegistry`, `RetryingToolRegistry`, `OverlayToolRegistry`; `SemanticToolRegistry` |
| `mcp.py`, `remote.py` | Adapters: `MCPToolProvider` (MCP servers as tools); `AgentServer` and `RemoteAgentTool` (A2A over HTTP) |
| `untrusted_reply.py` | The sizing and labelling of a tool reply that carries untrusted text; the OKF and Agent Skills tools of `packages/` read it |
| `memory_tools.py`, `semantic_memory.py`, `summarization.py` | Adapters: working-memory tools (bodies in `fsm_llm.tools.memory`), `SemanticMemoryStore`, the observation summarizer |
| `python_tools.py` | Adapter: `PythonToolLoader`, tools from folders of Python files |
| `constants/` | `ContextKeys`, `Defaults`, message templates, state ids, `StopReason`, and the key sets of the trust boundary (`RUN_OUTPUT_KEYS`, `FRAMEWORK_ONLY_KEYS`, `RESULT_DROPPED_CONTEXT_KEYS`) |

## Rules

Approval:
- The engine asks the approver and holds the grant, inside the `call` form. An agent writes no approval key, holds no grant, builds no default approver and never auto-approves.
- `HitlGateMixin._hitl_active` alone selects the `approval` variant: a policy, or a callback with no policy while some tool is flagged `requires_approval`. Never let an option select it, and never AND the predicate with "some tool is flagged" (a policy may gate any tool).
- Every tool of an agent is applied by a `call` or a `parallel` state of its graph, so the engine asks for each call and a role and the log see it. No module here calls `ToolRegistry.execute` itself (`test_pattern_tool_refusal.py`): never bring a tool loop back into a primitive. `applies_tools(envelope)` (the options `tools` or `tool_targets`) is the one test of such a pattern. It takes `hitl=`, its file has the `approval` variant and claims `hitl`, and `test_pattern_approval.py` runs each one refused, approved and cancelled.
- A flagged tool with nobody to ask is refused at construction and at every run start (a registry can gain one later). A pattern that applies no tool refuses `hitl=`. Keep both checks.
- A flagged tool with nobody to decide on it raises `AgentError`, never a warning. A `HumanInTheLoop` given to a pattern that applies private primitives is refused.
- A private primitive and a host evaluator or gate tool never go into a registry a model picks tools from. Only the private steps are exempt from the host approver (`with_private_steps_unasked`), and none of them runs a tool of the agent.
- A registry's `execute` must accept `gated=`. A `gated` call is never cached and never retried.
- `MCPToolProvider` never replaces a name already in the registry: a server-chosen name must not replace a local tool and its approval gate.

Caller input and untrusted text:
- A caller's `initial_context` passes `filter_caller_inputs` and never sets `RUN_OUTPUT_KEYS`, the pattern's `run_outputs` or a key the graph writes for itself. A new key that decides the answer or the success goes into the pattern's `run_outputs` or the document's `handler_only_keys`. `AgentServer` filters with the `REMOTE` side, which also drops internal-prefixed keys.
- Never fold a pattern's keys into `RUN_OUTPUT_KEYS`, and never add the whole internal-prefix family to it. `final_answer` stays in it and is never an answer source.
- A remote peer's reply is data: `RemoteAgentTool` keeps a peer's `stop_reason` as text and never parses it into `StopReason`. `AgentServer` compares its API key only through `security.api_key_matches`.
- `PythonToolLoader` executes the files it loads. Load from trusted folders only.
- The personas of `debate`, the instructions of `maker_checker` and the texts of a chain step go into prompts unsanitized: that text is the developer's, never live end-user input.
- What the model wrote as arguments is fitted to the tool's parameters once, BEFORE the state that applies the tool (`tools.fitted_input`): a lone text goes to the only parameter, a number written as text becomes one, an undeclared name is dropped. The approver is asked about the fitted call.
- A failed call is shown to the model by its reason (`recording.call_outcome`), never by the tool's own error text: the engine writes that text nowhere.
- Tool input shown in a trace, an observation or a log is the `redact_secret_entries` copy; the tool gets the real value.

Structure:
- No module here imports `fsm_llm.reasoning`, `fsm_llm.meta` or `litellm` (`.importlinter`). `reasoning_react` reaches `reasoning.solve` by name through an `ExecutableRegistry`.
- The loop, the step cap and the clock are the engine's `run_until_terminal`. Do not add a loop, a step counter or a synthetic user turn here.
- A pattern is data and binds no handler. What a graph cannot express is a private primitive in `pattern_primitives._PRIMITIVES`.
- A run registers nothing on its `API`. A key that lives for one step is dropped by the document (`clear` on the state that follows, as `parallel_react` drops `tool_status`) or never leaves the primitive that reads it (`check_step` of `plan_execute`). A record a private step must read after another call state is copied by `set` on its arrival (`act_result`), because its own record takes the key. `auto_summarize_after` is a step of the run's upkeep between two steps (`pattern_graph.graph_upkeep`), so a frame carries it too.
- Per-run state lives in a `RunScope` on a shallow copy of the agent, never on the shared agent.
- Read the Python-side facts of a pattern through `spec_of(envelope)`, never by `envelope.id`: a preset has an id of its own.
- A frame (`as_executable`) is memory only. A new per-run duty of `Agent` is given to the frame or refused in `refuse_unframeable`.
- The locks of the registries and the memory store are non-reentrant: do not switch one to `RLock`. File writes go through `fileio.atomic_write`.

Documents:
- The prompt text of a pattern is in its file, never in Python: a variable carries only what a run knows (its tools, its task, a persona).
- A pattern file is canonical bytes: `json.dumps(doc, indent=2, ensure_ascii=True)` plus one final newline. `PATTERN_ORDER` equals the file stems on disk.
- Variant patches address array items by index. Reordering the fields or the transitions of a state retargets them silently: check every variant of the file after a reorder.
- `react.json` writes its loop edges and its verdict once through a one-item `$each` (`shared`). Do not read `body.fsm["states"]` of the file or move the edges into options.
- `reflexion.json` is a preset over `react`: its graph is the `reflexion` variant of `react.json`, taken by a file whose `reflexion` option is on (`pattern_specs.is_reflexion_file`, never a caller's option). Do not copy the react states into a second file; `test_reflexion_instances.py` pins the digests of its instances.
- A typed field always carries explicit `context_keys` from `loop_field_context_keys`: `None` puts the whole context, the unbounded `agent_trace` included, into every field prompt.
- Do not name a typed field `field_name`, `confidence` or `reasoning`: they are keys of the extraction envelope, and an envelope-shaped reply then reads as no value (`llm/parsing.py`).
- Flags are compared with `===`; a loop state keeps an unconditional lowest-priority fallback edge; a state that extracts and says nothing keeps empty `response_instructions` in its `conversation`, and one that only binds and routes has no form.

Outcome and wire strings:
- A document states its own verdict in the `result` of its last state, so a plain `call` of it says what `Agent` says (`test_document_verdicts.py`). A speaking terminal computes it from the context and `last_reply`; a silent one may be split per outcome. A forced stop ships its answer with a status that is not `ok`; `truncated` is never a success.
- `Agent` takes status and reason from the engine and computes neither. `outcome.stop_reason_of` only labels them (`detail["stop_reason"]`), and `pattern_answers.RULES` only picks the text of the answer. A clause of a verdict that reads `last_reply.fields` names the fields the answer rests on when the document extracts others too.
- A spent budget, a timeout and a cancel are values (`aborted/budget_spent`, `aborted/cancelled`), never exceptions out of `Agent.run`.
- `StopReason` values, context-key values and state ids are wire strings: never rename one with an identifier. Write `.value` in messages.
- `forced_stop_reason` stays a public key: `API.get_data` drops internal keys, and the label of a forced pass would be lost.
- A value shared with `fsm_llm.tools.constants` is inherited from the class there, never typed again.
- Text variables, prompts and options change the request bytes that the goldens pin. Do not regenerate a golden to make a failure go away: a difference means the pattern now sends something else.

## Failure modes

- `AgentError` (an `FSMError`, defined in core): a construction refusal (missing or empty tools, a flagged tool nobody can approve, `hitl=` on a pattern that asks no approval, a setting a frame cannot carry, instructions that overflow a prompt slot) and any non-stop error of a run, chained.
- `TypeError`: a keyword the pattern does not declare, a missing required keyword, `tools=` or `hitl=` on a pattern that takes none. `ValueError`: an unknown pattern id in `create_agent`.
- `pydantic.ValidationError` for a bad setting; `ModelNotConfiguredError` with no model and no interface.
- `ExecutableError`: a shipped file that does not load, or a frame-only `PatternExecutable` run directly.
- `BudgetExhaustedError` and `AgentTimeoutError` carry the stop of a sub-run or worker to its parent (`run_guards`), where it becomes a status; `MCPToolProvider` raises `AgentTimeoutError` on a discovery timeout.
- A tool failure is an observation (`[TOOL FAILED]`), a tool timeout is `[TOOL OUTCOME UNKNOWN]`; neither raises out of a run. A failed critical primitive ends the run with its error. `RemoteAgentTool` raises `ToolExecutionError` when the peer reports `success: false`.
- `AgentServer` answers 401 (bad key), 413 (oversize input), 503 (all slots busy), 504 (timeout) and 500 with a generic message.

## Testing

- `.venv/bin/python -m pytest tests/test_fsm_llm_agents/`, then `make lint-imports` after an import change and `make api-snapshot` after a change of `__all__`.
- Request bytes: `test_request_bytes.py` (every pattern and `native_fc` against its recorded requests), `test_pattern_request_bytes.py` (`tests/fixtures/executables/pattern_request_bytes.json`), `test_react_rows.py` (what the `react` and `reflexion` rows must show), `test_native_fc_golden.py` (`tests/test_fsm_llm_agents/fixtures/native_fc_golden_requests.json`).
- Documents: `test_pattern_files.py`, `test_pattern_shapes.py` (the shape rules, each proven able to fail), `test_shipped_pattern_findings.py` (`tests/test_fsm_llm_agents/fixtures/shipped_pattern_findings.json`), `test_builtin_pin.py` (`tests/fixtures/executables/builtin_pin.json`), `test_agent_preview_golden.py` (`tests/fixtures/agent_preview_golden.json`).
- Trust boundary: `test_hitl_security.py`, `test_trust_boundary.py`, `test_secret_hygiene.py`. Wire strings: `test_stop_reason.py`, `test_constants.py`, `test_public_api.py`.
- A test patch aims at the module that performs the lookup (`fsm_llm.agents.agent_context.API`), never at the package.
