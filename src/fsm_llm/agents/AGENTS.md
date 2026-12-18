# fsm_llm.agents

Path: `src/fsm_llm/agents`
Purpose: Agent patterns for FSM-LLM. JSON pattern files are instantiated and run by one class, `Agent`, on the core FSM engine and return a core `RunResult`; the package also holds agent tools, memory, OKF and Agent Skills adapters, MCP and HTTP (A2A) integration and a shipped team of runs.

## Scope

- Subpackage of the `llm-fsm` distribution, imported by name (`from fsm_llm.agents import ...`), never loaded by `import fsm_llm`. Extra `agents` adds no deps; `mcp.py` needs extra `mcp`, `RemoteAgentTool` needs `a2a` (httpx), `AgentServer` needs fastapi and uvicorn.
- No console script. `python -m fsm_llm.agents` accepts `--info` and `--version`.
- Not here: the FSM engine (`fsm_llm.API`, state kinds, approval grants, `FsmInstance`), `ToolRegistry` and `@tool` (`fsm_llm.tools`), `HumanInTheLoop` (`fsm_llm.policy`), the OKF and skills file formats (`fsm_llm.okf`, `fsm_llm.skills`), the meta-builder (`fsm_llm.meta`, which imports this package; this package imports nothing of it).
- No module here imports `litellm` or `fsm_llm.reasoning`. Model calls go through core's LLM layer; `reasoning_react` runs `reasoning.solve` by name through an `ExecutableRegistry`.
- Subdirs: `patterns/` (19 built-in pattern and preset JSON files, data only), `fsm_definitions/` (Python helpers beside `debate`, `maker_checker`, `native_fc`, plus typed-field helpers; no state machine builder, no model call), `constants/` (keys, defaults, state ids, `StopReason`, trust-boundary key sets), `teams/` (two graph documents for a multi-run team; described below).

## Architecture

```mermaid
flowchart TD
    C["create_agent(id, tools) or Agent(id, tools)"] --> E["pattern_files.load_envelope(id)\npatterns/*.json, presets flattened"]
    E --> S["pattern_specs.spec_of(envelope)\nkeywords, run outputs, judge"]
    S --> P["Agent._prepare_run\noptions + variants: pattern_inputs.pattern_fsm\nseed: agent_context._seed\ntools + approver: pattern_graph.graph_api_kwargs"]
    P --> R["FsmInstance.arun (core)\nseed / setup / finish seams"]
    R -->|setup| U["host handlers, lifecycle handlers,\nbefore-step pattern_graph.graph_upkeep"]
    R -->|call and parallel states| T["agent tools, host tools by name,\nor private primitives (pattern_primitives)"]
    R -->|finish| V["agent_verdict.AgentVerdict._verdict\noutcome.OutcomeMixin._run_outcome"]
    V --> O["RunResult(answer, status, reason, outputs, detail)"]
    P -.->|same builder| F["frames.frame_program\nagent.as_executable(id): a call target"]
```

- One async body, `Agent.arun`; `Agent.run` is its `run_sync` wrapper. The loop, step cap and wall clock are core's `run_until_terminal`. Do not add a loop, step counter or synthetic user turn here.
- A pattern is data. No pattern file binds a handler. What needs code is a private tool applied by a `call` or `parallel` state, registered in a NEW registry of the run's own `API` (`pattern_primitives.primitive_registry`), where no model can select it.
- Per-run state lives in a `run_guards.RunScope` on a shallow copy of the agent (`Agent._for_attempt`), never on the shared agent.
- Per-pattern Python facts are read through `pattern_specs.spec_of(envelope)` (keyed by the template id `<name>_graph`), never by `envelope.id`: a preset has its own id.

## Pattern map

| Id | Graph summary | Python behind it |
| --- | --- | --- |
| `react`, `reflexion` | think, choose a tool in one `call` state, record, conclude | tools via `pattern_tools.ShownResults` |
| `reasoning_react` | the `react` file plus a `reason` tool | `reasoning_tool.py` |
| `verified_react`, `auto_memory` | presets of `react` with `verify` / memory variants | `verify_steps.py`, `auto_memory_steps.py` |
| `code-review`, `summarize`, `data-extraction` | presets of `react` with a task template | none |
| `parallel_react` | `parallel` map over a batch of tool calls | `parallel_react_steps.py` |
| `rewoo` | plan all, execute plan, solve | `rewoo_plan.py` |
| `plan_execute` | plan, execute and check steps, replan | `plan_execute_steps.py` |
| `orchestrator` | subtasks, one delegation round, collect, synthesize | `orchestrator_workers.py` |
| `adapt` | attempt, assess, decompose into recursive runs, combine | `adapt_subtasks.py` |
| `self_consistency` | `parallel` map over temperatures, then vote | `self_consistency_steps.py` |
| `debate` | propose, critique, counter, judge in rounds | `debate_position.py`, `fsm_definitions/debate.py` |
| `maker_checker` | make, check, revise | `fsm_definitions/maker_checker.py` |
| `evaluator_optimizer` | generate, evaluate with a host tool, refine | `host_tools.py` |
| `prompt_chain` | one state per step, host gate tools between | `pattern_chain.py`, `host_tools.py` |
| `native_fc` | provider-native tool calling on `llm` states | `native_fc_turns.py`, `fsm_definitions/native_fc.py` |
| `swarm` | one `call` state per named member, handoffs | `swarm_steps.py` |

## Key files

| File | Role | Notes |
| --- | --- | --- |
| `__init__.py` | `create_agent`, static `__all__` | Registers the lazy `agents` source and the `pattern` executable kind; loads no pattern file |
| `agent.py` | `Agent`, `PreparedRun` | `_prepare_run` is the one builder for `arun` and for frames |
| `agent_context.py` | `AgentRunContext`, `HostObjects` | Run context, interface building, seed, lifecycle handlers |
| `agent_hitl.py` | `HitlGateMixin` | `_hitl_active` predicate and refusals of flagged tools. Security boundary; asks nothing itself |
| `agent_verdict.py` | `AgentVerdict` | `finish` seam: answer, status, `outputs`, `detail` |
| `outcome.py` | `OutcomeMixin`, `RunTrace` | The one success rule `_run_outcome`; instruction prefixing; `adopt_context` |
| `run_guards.py` | `RunScope`, `RunEndingErrorHolder`, `stopped_result`, `ending_error_of` | How a sub-run or worker stop becomes the parent's status |
| `recording.py` | `record_tool_step`, `trace_entry`, `artifact_text` | Observation entries (2,000 chars, last 20) and trace steps |
| `settings.py` | `AgentSettings` | Validated settings behind `Agent.config`; not exported |
| `definitions.py` | `ChainStep`, `EvaluationResult`, setting rules | Rules shared with `fsm_llm.meta.MetaBuilderConfig` |
| `exceptions.py` | `BudgetExhaustedError`, `AgentTimeoutError` | `AgentError` is defined in core |
| `pattern_files.py` | `PATTERN_ORDER`, `load_document`, `load_envelope` | `PATTERN_ORDER` is the only id list of the file patterns |
| `pattern_specs.py` | `PatternSpec`, `SPECS`, `spec_of` | `run_outputs` per pattern: keys a caller may not seed |
| `pattern_inputs.py` | `pattern_fsm`, keyword and option handling | Derives variants, options and text variables |
| `pattern_graph.py` | Graph-run glue | API kwargs, step ceiling, upkeep hook, cut-off carry, refused-action upkeep |
| `pattern_tools.py` | `tool_options`, `tool_targets`, `ShownResults` | Turns a registry into the `tools` option of a template |
| `pattern_primitives.py` | Private tool table and registry | Reads/writes of each primitive; which run tools, which are critical |
| `pattern_primitive_records.py` | `failed_critical_call`, `drop_record_value` | Reads and trims call records of private tools |
| `pattern_judges.py` | `RULES` | Non-standard answer/success rules: `prompt_chain`, `adapt`, `native_fc` |
| `pattern_chain.py` | Chain records and text placement | Step texts are inserted after template expansion; also `raw_context` |
| `host_tools.py` | Host tools applied by name | Evaluator of `evaluator_optimizer`, gates of `prompt_chain`; own registry |
| `prompts.py` | Instruction builders | Persona and maker/checker text is interpolated unsanitized |
| `tools.py` | Agent-only tool helpers | Input normalizing and recovery, flagged names, `gated=` contract, `register_agent` |
| `tool_registries.py` | `CachingToolRegistry`, `RetryingToolRegistry`, `OverlayToolRegistry` | Overlay is a live view of the caller's registry; its own names win |
| `untrusted_reply.py` | Reply sizing and labelling | Shared by `okf.py` and `agent_skills.py` |
| `okf.py` | `create_okf_tools`, `OKFMemoryBackend`, exporters | Read-only tools; exporters are functions, not tools |
| `agent_skills.py` | `create_skill_tools` | `skill_list`, `skill_load`, `skill_read`; nothing is executed |
| `aggregation.py` | `create_aggregation_tools` | `agents_vote`, `agents_rank` for the `aggregate` of a `parallel` state |
| `memory_tools.py` | `create_memory_tools` | Bodies live in `fsm_llm.tools.memory` |
| `semantic_memory.py` | `SemanticMemoryStore`, `create_semantic_memory_tools` | Embedding store, JSON-persisted |
| `semantic_tools.py` | `SemanticToolRegistry`, `embedding_backend` | Returns all tools below 10 registered |
| `memory_persistence.py` | `MemorySessionStore`, save/load of `WorkingMemory` | Memory files under `<directory>/_memory/` |
| `summarization.py` | `make_observation_summarizer` | PRE_PROCESSING handler, deterministic by default |
| `python_tools.py` | `PythonToolLoader` | Executes the files it loads; trusted sources only |
| `mcp.py` | `MCPToolProvider` | Reconnects per call; never replaces a name already registered |
| `remote.py` | `AgentServer`, `RemoteAgentTool` | `/invoke`, `/stream`, `/health`, `/info` |
| `executables.py` | `PatternExecutable`, `builtin_executables` | Patterns served by id; builds the agent per run |
| `frames.py` | `frame_program`, `refuse_unframeable` | A configured agent as a `call` target |
| `team_documents.py` | `add_team_executables` | Registers the two files of `teams/` |
| `patterns/*.json` | The shipped pattern and preset files | Read only through `pattern_files` (`PATTERN_ORDER`, `load_document`, `load_envelope`); canonical bytes (`json.dumps(indent=2, ensure_ascii=True)` plus a final newline); a test holds `PATTERN_ORDER` equal to the stems on disk. `react.json` and `reflexion.json` build `states` with a `$each` binding `loop_edges`, so variant ops address `/$each/do/$value/<state>`; variant ops address array items by index, so reordering fields or edges retargets them |
| `fsm_definitions/` | `loop_field_context_keys` (the only export), `_loop.py`, `debate.py`, `maker_checker.py`, `native_fc.py` | Text variables of `debate.json` and `maker_checker.json`; `native_fc` system message, step ceiling (`native_step_ceiling`), seed and options; typed fields always carry explicit `context_keys`. The `# DECISION` rules of those JSON files live in these modules because JSON has no comments |
| `constants/` | `ContextKeys`, `Defaults`, `ErrorMessages`, `LogMessages`, `HandlerNames`, `HandlerPriorities`, `StopReason`, `FORCED_STOP_REASONS`, `RUN_OUTPUT_KEYS`, `RESULT_DROPPED_CONTEXT_KEYS`, `FRAMEWORK_ONLY_KEYS`, state-id classes | `core.py` classes use `MirroredConstants` with `mirrors=` so a value shared with `fsm_llm.tools.constants` or `fsm_llm.policy.constants` is the same object on both sides (`ValueError` at import otherwise). Values are wire strings: renaming one is a breaking change. A new `StopReason` also needs a row in `_STOP_REASON_CODES` of `core/codes.py` |
| `teams/team.json` | `agents.team` | Inputs `goal`, `todo`; output `answer`. Spawns members `one`, `two`, `three`, waits for `call_done` (timeout 900 s), cancels with `team_cancel` on failure or timeout, writes a report |
| `teams/team_member.json` | `agents.team_member` | Inputs `goal`, `todo`; output `taken`. Loops `team_claim`, does each claimed entry, stores it with `team_remember` |

## Public interface

Everything below is exported by `fsm_llm.agents` (`__all__`).

- `Agent(pattern: str | ExecutableEnvelope, tools: ToolRegistry | None = None, *, hitl=None, llm_interface=None, context: RunContext | None = None, event_log=None, model=None, temperature=None, max_tokens=None, max_iterations=None, timeout_seconds=None, max_history_size=None, enable_prompt_cache=False, transition_config=None, instructions=None, output_schema=None, verification_fn=None, force_final_tool=None, reflect_every_n=None, seed=None, auto_summarize_after=None, handler_timeout=None, handlers=None, roles=None, options=None, **pattern_kwargs)`
  - `run(task, initial_context=None) -> RunResult`, `await arun(task, initial_context=None)`, `__call__` = `run`.
  - `parsed(result) -> BaseModel | None`: the `output_schema` instance, never raises.
  - `as_executable(id) -> PatternExecutable`: a target for a `call` state of another FSM.
- `create_agent(pattern="react", tools=None, *, registry: ExecutableRegistry | None = None, **settings) -> Agent`. A built-in id (`PATTERN_ORDER` plus `reasoning_react`, matched after `strip().lower()`) never consults `registry`; any other id must be a pattern file held by it. Unknown id: `ValueError`.
- Pattern keywords: the options the file declares (for example `max_rounds`, `max_revisions`, `max_workers`, `evaluator`, `members`) plus `spec_of(...).keywords`: `proposer_persona`/`critic_persona`/`judge_persona` (debate), `maker_instructions`/`checker_instructions` (required, maker_checker), `chain` (required, prompt_chain), `worker_factory` (orchestrator), `aggregation_fn`/`num_samples` (self_consistency), `system_policy` (native_fc). Memory files take `memory` and `enable_respond`; `swarm` takes `targets` and `memory`; `reasoning_react` takes `reasoning_model` and `reasoning_registry`.
- Tools and approval (re-exported): `tool`, `ToolRegistry`, `ToolDefinition`, `ToolAnnotations`, `ToolCall`, `ToolResult`, `ToolExecutionError`, `ToolNotFoundError`, `HumanInTheLoop`, `ApprovalRequest`, `ApprovalPolicy`, `ApprovalCallback`, `EscalationCallback`, `ApprovalDeniedError`.
- Tool sources: `SemanticToolRegistry`, `CachingToolRegistry(max_entries=256)`, `RetryingToolRegistry(max_retries=2, backoff_seconds=0.0)`, `create_aggregation_tools()`, `PythonToolLoader`, `PythonToolDefinition`, `PythonToolLoadReport`, `MCPToolProvider`, `create_okf_tools(bundle)`, `create_skill_tools(catalog)`, `create_memory_tools(memory)`, `create_semantic_memory_tools(store, top_k=5)`.
- Memory: `SemanticMemoryStore`, `MemoryEntry`, `MemorySessionStore`, `save_working_memory`, `load_working_memory`, `augment_task_with_memories`, `remember_interaction`, `make_observation_summarizer`, `OKFMemoryBackend`.
- Export: `export_semantic_memory(store, directory, *, overwrite=False) -> list[Path]`, `export_agent_result(result, directory, *, task=None, overwrite=False) -> Path`.
- Serving: `AgentServer(agent, host="127.0.0.1", port=8500, api_key=None, ...)`, `RemoteAgentTool(url, name, description, timeout=120.0, api_key=None)`.
- Teams: `add_team_executables(registry) -> registry`; run on `Runner(registry, context=..., team=True)` with an event log.
- Other: `ChainStep`, `EvaluationResult`, `StopReason`, `AgentError`, `BudgetExhaustedError`, `AgentTimeoutError`, `__version__`.

## Data shapes

- `RunResult` of an agent run: `answer`; `status` and `reason`; `success` (derived, `status is Status.OK`); `outputs` = public context without internal-prefixed keys, stash keys and secret-looking entries; `detail` with `stop_reason`, `iterations_used`, `tools_used`, `trace` (`{"tool_calls": [...], "total_iterations": n}`).
- `StopReason` wire values: `answered`, `evidence`, `max_iterations`, `ended`, `forced_pass`, `stalled`, `verification_failed`, `no_result`, `gate_failed`, `truncated`. Only `answered` and `evidence` give status `ok`.
- Settings defaults: `max_iterations` 10, `timeout_seconds` 300.0, `model` from `LLM_MODEL`, `instructions` at most 2,000 characters. Precedence for a setting the file also declares: given option, then host setting, then the file's default.
- Step ceiling: `step_budget * iterations + 16` for graphs (`agent.step_budget` of the file, default 8 per iteration; `debate` counts `max_rounds`), `2 * max_iterations + 4` for `native_fc`, `6 * max_iterations + 2 + 2 * replans` for `plan_execute`.
- A swarm member: a graph executable taking `task`, `handoff_message`, `previous_agent`, `previous_answer`, `handoff_context` and returning `answer` and `handoff` (`{"next_agent", "message", "context"}`; no `next_agent` ends the run).

## Invariants and constraints

Approval and trust:
- The engine asks the approver and holds the grant. Nothing here writes an approval key, builds a default approver or auto-approves.
- `Agent._hitl_active` alone selects the `approval` variant: a policy, or a callback with no policy while some tool is flagged `requires_approval`. An option named `approval` is refused. With a policy set, the policy alone decides.
- Runners with no approval path (`rewoo`, `plan_execute`, `parallel_react`, `native_fc`) refuse a registry holding a flagged tool, at construction and at every run start. Flagged tools with nobody to decide raise `AgentError`.
- Private primitives and host evaluator/gate tools never go into a registry a model picks tools from. Only private steps that run no host tool are exempt from the host approver's policy (`with_private_steps_unasked`).
- A custom registry's `execute` must accept `gated=` where the engine calls it. A `gated` call is never cached or retried.

Caller input and output:
- `initial_context` passes `filter_caller_inputs`; `RUN_OUTPUT_KEYS`, a pattern's `run_outputs` and a graph's self-written keys may not be seeded. A new key that decides the answer or success must be listed in the pattern's `run_outputs` or the file's `handler_only_keys`. `AgentServer` uses the `REMOTE` side, which also drops internal-prefixed keys.
- Internal keys are matched with `has_internal_prefix`, secrets with `is_forbidden_context_entry` / `redact_secret_entries`. Do not re-inline either.
- Tool input shown in traces, observations and logs is a redacted copy; the tool gets the real value.
- OKF and skill text is untrusted: tool output under a fixed label (or a labelled one-line memory summary), never a tool description, instructions or persona.

Outcome:
- Success is computed in one place, `OutcomeMixin._run_outcome` (with the `pattern_judges.RULES` overrides). A forced stop ships its answer with a status that is not `ok`. `final_answer` is never an answer source.
- Budget, timeout and cancel stops are values (`aborted/budget_spent`, `aborted/cancelled`), not exceptions out of `Agent.run`. A sub-run's ending stop travels in `RunScope.holder` and is read after the run by `Agent._held_stop`; a sub-run that only stood still (`needs_user_input`) ends only itself.
- A cut-off is judged once, where the answer source is known. A pattern that overrides `_extract_answer` overrides `_answer_source_keys` beside it.
- `native_fc`: states in `NativeFCStates.SECONDS_EXEMPT` finish on a spent clock so an answer in hand is not lost.

Lifecycle:
- A frame (`as_executable`) speaks on the calling `API`'s interface, asks the agent's own approver only, registers no handler on the host and is never persisted: a restart with its frame open ends the call `failed/run_lost`. A new per-run duty of `Agent` must be given to the frame or refused in `refuse_unframeable`.
- Thread-safety locks in the registries and the memory store are non-reentrant; do not switch to `RLock`. File writes go through `fsm_llm.fileio.atomic_write`.

## Dependencies

- `fsm_llm.engine`: `API`, `RunContext`, `FsmInstance`/`GraphExecutable`, `ExecutableRegistry`, frame types, `filter_caller_inputs`, session stores.
- `fsm_llm.core`: `AgentError`, executable envelope models and loader, `RunResult`, `Status`/`Reason`, template instantiation.
- `fsm_llm.tools`, `fsm_llm.policy`: registry, tool models, timeouts, redaction; `HumanInTheLoop`.
- `fsm_llm.llm`: `LiteLLMInterface`, `LiteLLMEmbedder`, model resolution.
- `fsm_llm.okf`, `fsm_llm.skills`, `fsm_llm.memory`, `fsm_llm.handlers`, `fsm_llm.context`, `fsm_llm.text`, `fsm_llm.fileio`, `fsm_llm.security`.
- Optional third party: `mcp`, `httpx`, `fastapi`, `uvicorn`. `patterns/*.json` and `teams/*.json` ship as package data.
- Importers outside this folder include `fsm_llm.meta` and `fsm_llm.monitor` (`instance_manager/agent.py` launches patterns through `create_agent`).

## Failure modes

- `AgentError` (an `FSMError`): construction refusals, and any non-stop error of a run, chained as `"<Type> execution failed: ..."`.
- `TypeError`: a keyword the pattern does not declare; a missing required keyword; `hitl=` on a file whose `requires.tools` is `none` (`debate`, `maker_checker`, `self_consistency`, `swarm`, `plan_execute`, `orchestrator`, `adapt`, `evaluator_optimizer`, `prompt_chain`); `tools=` on such a file that also takes no tools (`debate`, `maker_checker`, `self_consistency`, `swarm`; the other five take a registry, `pattern_inputs.takes_tools`).
- `AgentError` for `hitl=` on a file that claims tools and applies private primitives (`rewoo`, `parallel_react`, `native_fc`): "pattern ... asks no approval: a HumanInTheLoop given to it could never be consulted" (`Agent.__init__`, the `applied_primitives` check).
- `pydantic.ValidationError` for a bad setting; `ModelNotConfiguredError` with no model and no interface.
- `AgentError` naming the slot when `instructions` plus the tool catalogue overflow a core instruction slot.
- `ExecutableError` for a shipped file that does not load (a packaging bug), or for running a frame-only `PatternExecutable` directly.
- A tool failure is an observation (`[TOOL FAILED]`), a tool timeout is `[TOOL OUTCOME UNKNOWN]`; neither raises out of the run. A failed critical private primitive (`native_fc` turns, the self-consistency vote) does end the run with its error.
- `AgentServer`: 401 bad key, 413 oversize input, 503 all slots busy, 504 timeout, 500 with a generic message and `error_id`.

## Working here

- New pattern: add `patterns/<id>.json` in canonical form, add the id to `PATTERN_ORDER`, add a `PatternSpec` only for Python-side facts, a `pattern_judges.RULES` entry only for a non-standard answer or success rule, and a private tool in `pattern_primitives._PRIMITIVES` only for what a graph cannot express.
- New preset: a JSON file whose `body.extends` names a base, plus its id in `PATTERN_ORDER`.
- Read the `# DECISION plan-.../D-NNN` comments before editing nearby code. Rules for JSON files live as comments in Python modules (`pattern_files.py`, `fsm_definitions/`, and the tails of `adapt_subtasks.py`, `pattern_chain.py`, `host_tools.py`).
- Intermediate states keep empty `response_instructions` so core skips the reply call. Loop states need an unconditional fallback edge: a turn with no passing edge stays put.
- New stop reason: add the member in `constants/outcomes.py`, a row in `_STOP_REASON_CODES` of `src/fsm_llm/core/codes.py`, and an entry in `FORCED_STOP_REASONS` if it is a forced stop. Never rename a context key or enum value with an identifier rename.
- Text variables or options of `debate`, `maker_checker` or `native_fc` change request bytes that golden tests pin; edit them in `fsm_definitions/`, and keep `fsm_definitions/__init__.__all__` to `loop_field_context_keys`.
- Do not name a typed field after an extraction envelope key (`reasoning`, `confidence`, `value`, `field_name`, `extracted_data`).
- `.importlinter` restricts imports of the run-support modules (`agent_context`, `agent_hitl`, `outcome`, `recording`, `settings`) and forbids `fsm_llm.reasoning`.
- A test patch aims at the module that performs the lookup (for example `fsm_llm.agents.agent_context.API`), not the package.
- A change to the public `__all__` needs `make api-snapshot`; add a `**BREAKING:**` changelog entry for a removal or rename.
- Commands, from the repo root: `.venv/bin/python -m pytest tests/test_fsm_llm_agents/`, `make lint`, `make type-check`, `make lint-imports`. Request-byte and golden tests pin what patterns send to a model.
- Programs under `examples/agents/` follow the live API and are scored by `fsm-llm-eval examples`; an example broken by an API change is updated in the same commit.
