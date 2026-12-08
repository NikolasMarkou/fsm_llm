# test_fsm_llm_agents

The pytest suite for the agents package of FSM-LLM (`src/fsm_llm/agents`, imported as `fsm_llm.agents`). It lives at `tests/test_fsm_llm_agents/` and checks every agent pattern, the tool registry, human approval (HITL), memory, MCP, remote serving and the meta CLI, without calling a real LLM.

## What it is for

FSM-LLM builds each agent pattern (ReAct, Reflexion, Plan-Execute, Debate, and others) as a generated finite state machine (FSM) that an LLM drives turn by turn. Small or weak models often return missing, wrong or forged values, and many past bugs were loops that never ended, runs that reported success with no real work, or gated tools that ran without a human saying yes. These tests pin the fixes for those bugs. Most of them replace the LLM with a scripted fake, so the real FSM, handlers and pipeline run and the result is deterministic. A few also cover core, workflows and monitor code that the agent features depend on.

## How it works

The tests come in these kinds:

- Unit tests call one class or function directly: models in `fsm_llm.agents.definitions` (the tool models and `ToolRegistry` are in `fsm_llm.tools`), `ToolRegistry`, the `build_*_fsm` builders, handler bodies such as `track_revisions` or `execute_plans` (through `tests/pattern_seams.py`).
- Structure tests build an FSM dict and check its states, transitions and priorities, or evaluate a transition's JsonLogic condition with `fsm_llm.core.expressions.evaluate_logic`.
- Loop tests run `agent.run(...)` end to end with a fake LLM passed as `llm_interface=`. The fake subclasses `fsm_llm.llm.LLMInterface` and answers `extract_field`, `extract_bulk_data` and `generate_response` from a script.

```mermaid
flowchart LR
    T[test] --> A[agent.run task]
    A --> F[generated FSM + real handlers + real pipeline]
    F --> M[fake LLMInterface]
    M -->|scripted field values| F
    F --> R[AgentResult: answer, success, trace, final_context]
    R --> T
```

To see what happened inside a run, several files wrap agent internals: `_on_loop_iteration` to record the state before each turn, or `_run_conversation_loop` to count loop turns.

## Files

- `__init__.py` - empty; makes the folder a package so `test_forced_stop_flag.py` can import from `test_maker_checker.py`.
- `conftest.py` - autouse fixture `_offline_network`, which calls `block_network` from `tests/conftest.py`: for every test it patches `socket.socket.connect` and `connect_ex` (loopback included, because a model such as a local Ollama is on loopback) so any IPv4/IPv6 connection raises `ConnectionRefusedError` at once, naming the address. Unix sockets (MCP stdio, asyncio self-pipes) stay open, and tests marked `real_llm` or `integration` are exempt. The patch is undone at teardown.
- `fixtures/native_fc_golden_requests.json` - recorded requests that `test_native_fc_golden.py` compares against.
- `test_foundation_dedup.py`, `test_fsm_definitions_golden.py` - one class per finding fixed by the 2026-11-05 source pass (plan 5980fbb7 step 10; the pass's pattern and integration findings now sit in the feature files below), and the golden file that pins the sha256 of the fragment builder cases (the full FSM cases are pinned by `tests/fixtures/executables/index.json`).
- `support.py` - helpers shared by several test files (`SequenceMockLLM`, `_Out`, `_all_builder_fsms`, the registry builders, `_DecisionLLM`, `_run_recording_states` and `_FakeApi` of the pattern tests); never collected.
- `mcp_fixture_server.py` - a real stdio MCP server used by `test_mcp_stdio.py` (not a test). Tools `add`, `slow`, `fail`; flag `--hang`.
- `test_advance_driver.py` - agents run on core's bounded loops (`run_until_terminal`) with no synthetic turn: loop hook, core budgets (and the budget error of a pattern's own `max_iterations`), HITL approval through `before_step`, `refused_actions` records true in every order, `final_answer` never read, a run ended from outside, a speaking initial state's greeting, VerifiedReact reflection and AutoMemory on the loop.
- `test_async_agents.py` - the async seam of `agents/base/runs.py`: the loop, the standard run and its stream against their sync names on a double whose `a*` twins really suspend (parity, interleave, HITL ask before step in both modes, budget errors, a cancel at every model await, the thin-wrapper AST row).
- `test_pattern_shapes.py`, `test_pattern_handler_order.py`, `test_pattern_request_bytes.py` - the safety nets of the pattern-to-file conversion (plan a555dcfe step 8): the shape rules of the pattern FSM dicts as rows with planted mutants; the handlers each pattern registers in execution order (`fixtures/executables/pattern_handler_order.json`); the hash of every request each pattern sends to a scripted model (`fixtures/executables/pattern_request_bytes.json`). The scripted runs live in `tests/pattern_runs.py`, the fixtures are written by `python -m tests.executables_corpus --write`.
- `test_pattern_prompt_chain.py` - `PromptChainAgent` run from `patterns/prompt_chain.json` through the generator `agents.prompt_chain` (plan a555dcfe step 11): the FSM is the generator output, the gate factory, the step budget, the caps of the options, the executable row.
- `test_pattern_native_fc.py` - `NativeFunctionCallingReactAgent` run from `patterns/native_fc.json` (plan a555dcfe step 12): the FSM of a run, the two removal variants in every combination, the hazards of its private turns, the fail-closed refusal, the executable row.
- `test_pattern_orchestrator.py` - the graph `orchestrator` and the `after_run` hook seam: the FSM and seed of a run, the delegation round (long answers, cap, rounds, nesting, timeouts), the private worker tool, a worker's end-of-run error re-raised by the hook, hook order, refusals, the executable row.
- `test_pattern_rewoo.py` - `REWOOAgent` run from the graph `patterns/rewoo.json`: the FSM and seed of a run, the plan executor and the cut-off hook, the refusals, the frozen runs of the former handler agent (`tests/rewoo_rows.py`), the executable row.
- `test_pattern_plan_execute.py` - `PlanExecuteAgent` run as the handler-free graph `patterns/plan_execute.json`: the outcomes of the handler agent it replaced, timeouts, long results, bounds, the approval refusals, the private tools, the executable row.
- `test_pattern_debate.py` - `DebateAgent` run from `patterns/debate.json` (plan a555dcfe step 17): the round cap hole, the persona texts, the registration, the budget, the three factories, the seed, the refusals, the executable row.
- `test_pattern_maker_checker.py` - `MakerCheckerAgent` run from `patterns/maker_checker.json` (plan a555dcfe step 16): the `cap` variant, the text variables, the registration, the five factories, the seed, the refusals, the executable row.
- `test_pattern_evaluator_optimizer.py` - `EvaluatorOptimizerAgent` run from `patterns/evaluator_optimizer.json` (plan a555dcfe step 18): the static file, the registration, the three factories, the seed, the refusals, the executable row.
- `test_pattern_reflexion.py` - `ReflexionAgent` run from `patterns/reflexion.json` (plan a555dcfe step 10): the registration order, the three library factories, the optional `evaluation_fn`, the seed copy.
- `test_pattern_preview.py`, `test_agent_preview_golden.py` - the preview FSM of a pattern (`PatternExecutable.preview_definition()`) and the parent goldens of the drawn graphs, the old launch classes and the visualize bytes (plan 659c07c3); `agent_preview_cells.py` writes the golden and is not collected.
- `test_pattern_agent.py`, `test_pattern_files.py` - `PatternAgent`, `ReactAgent` run from `patterns/react.json` and the loader of the shipped files (plan a555dcfe step 9): the approval variant is the agent's choice, a flagged tool with no gate is refused, a user file with library handlers runs a tool loop, the files are canonical package data.
- `test_adapt.py` - ADaPTAgent, its FSM, `DecompositionResult`, JSON-envelope leak fix, assess/decompose fallback edges, `output_schema` and lifecycle handlers, `operator` as a run output, subtask execution.
- `test_agent_config_passthrough.py` - newer `AgentConfig` fields and what `_create_api` forwards to `API.from_definition`, prompt cache and settings with an injected interface.
- `test_auto_memory.py` - `augment_task_with_memories`, `remember_interaction`, `AutoMemoryReactAgent` recall and remember.
- `test_auto_memory_coherence.py` - the `respond` action, recall score threshold, conclude prompt wording.
- `test_base_agent.py` - `BaseAgent` budgets, answer extraction, trace building, context filtering, `create_agent` (an empty registry is refused), and the layout of the `fsm_llm.agents.base` package (facade, MRO of the shell, every `_AgentSurface` declaration backed).
- `test_cli_entrypoints.py` - `fsm-llm-meta` (`meta_cli.main_cli`) and `python -m fsm_llm.agents`.
- `test_completion_guard.py` - `BaseAgent._completion_is_real` and `_has_execution_evidence`.
- `test_composition.py` - `react_worker_factory`, `default_llm_judge` (a malformed score fails), `_default_complete` error wrapping.
- `test_constants.py` - constants classes are strings, unique and format correctly.
- `test_debate.py` - DebateAgent, its FSM, typed `consensus_reached`, limiter boundary, the base answer lookup.
- `test_definitions.py` - pydantic models, including the tool name rule (ASCII, 1 to 64 chars).
- `test_evaluator_optimizer.py` - EvaluatorOptimizerAgent, its FSM, refine re-extraction, forced stop.
- `test_exceptions.py` - agent exception hierarchy.
- `test_cut_off_agents.py` - a final reply cut by `max_tokens` ends a ReAct run with `success=False` and `stop_reason="truncated"` (answer still shipped); REWOO stops on a cut plan and runs no tool; the answer source decides (step 12.33, D-027): EvalOpt, MakerChecker, ADaPT and PromptChain, whose answer is a context key, stay `answered` when only the unused closing reply is cut, and `BaseAgent._answer_was_cut_off` is pinned unit by unit (a judged pattern on the limiter round still reports a cut).
- `test_internal_key_log.py` - a ReAct run logs no `internal-prefix key` WARNING for the keys it seeds.
- `test_forced_stop_flag.py` - a model cannot forge `max_iterations_reached`.
- `test_grounded_patterns.py` - each pattern run through the real `API` with `PromptGroundedLLM`, a fake that only answers when the prompt contains the evidence.
- `test_fsm_definitions.py` - ReAct FSM shape, required keys on planner states, typed `tool_name`/`tool_input`.
- `test_handlers.py` - `AgentHandlers.execute_tool`, `make_iteration_limiter`, empty-input recovery.
- `test_hitl.py` - `HumanInTheLoop` policy, callback, timeout and escalation; the base loop hook asks for approval.
- `test_hitl_security.py` - a gated tool runs only on a driver grant bound to that exact call.
- `test_integration_methods.py` - `to_classification_schema`, ReAct FSM used as a workflow step, reasoning key uniqueness.
- `test_maker_checker.py` - MakerCheckerAgent, its FSM, re-judging each round, forced pass only on a check turn.
- `test_limits.py` - `require_int_limit` and every `max_*` / `num_*` constructor limit: a bool, float (also 1.0, NaN, inf), string, `None`, a value below the minimum and an int past 2**63-1 are refused with a bounded message.
- `test_mcp_stdio.py` - `MCPToolProvider` against the real fixture server (skipped without `mcp`).
- `test_mcp_provider.py` - `MCPToolProvider` with mocked sessions: result formatting without content, reconnect per call, timeouts, name collisions (no `mcp` SDK needed).
- `test_memory_persistence.py` - `save_working_memory`/`load_working_memory`, `MemorySessionStore`, atomic saves, session id path validation of `FileSessionStore`.
- `test_memory_tools.py` - `create_memory_tools` over `WorkingMemory`.
- `test_native_fc.py` - `NativeFunctionCallingReactAgent` (an FSM run by core): loop, success signal, repair turn, forced final tool, Ollama gating, post-loop turns past the deadline, raw arguments kept out of the final context, through a scripted `llm_interface=`.
- `test_native_fc_golden.py` - the exact requests native_fc sends, compared with a recorded fixture (`fixtures/native_fc_golden_requests.json`).
- `test_native_fc_fsm.py` - the native_fc FSM definition and its private turns.
- `test_one_engine.py` - every pattern sends all its model calls to an injected `LLMInterface`; nothing reaches litellm directly.
- `test_toolspec.py` - tool annotations, exact schemas (Enum and `$ref` types shown to prompt-mode models), enforced tool timeouts, the `gated` keyword (old-signature registries refused or accepted per pattern) and retry rules.
- `test_tool_timeouts.py` - a timed-out tool call ends as `unknown`: the waitable bound, `ToolRunStatus`, executor context and traces, parallel and REWOO batches, PlanExecute never re-runs such a step.
- `test_orchestrator.py` - OrchestratorAgent, its FSM, delegation, typed `all_collected`.
- `test_parallel_react.py` - ParallelReactAgent dispatch, concurrency, conclude needs evidence.
- `test_plan_execute.py` - PlanExecuteAgent, its FSM, `PlanStep`, plan extraction, unplannable task.
- `test_plan_execute_evidence.py` - step results only count as success when a tool really ran.
- `test_plan_execute_toolless.py` - a Plan-and-Execute run with no tool reports `ok` (stop reason `evidence`) when its steps recorded results and it answered, and still fails when a step has no result or the run said nothing.
- `test_premature_terminate_guard.py` - ReAct cannot conclude on turn 1 with no tool.
- `test_prompt_chain.py` - PromptChainAgent, `ChainStep`, its FSM, gate checker.
- `test_prompts.py` - prompt builder functions.
- `test_public_api.py` - `create_agent` (pattern first, `system_prompt=` keyword fills `instructions`), `AgentConfig` strict fields, `LLM_MODEL`, static `__all__`, core owning typed fields and key clearing, and `TestConfiguredAgentBuilder` (`ConfiguredAgentBuilder`: mutators return the same builder, a default build equals `create_agent`, config isolation and independent builds, shared callables, named-option refusal, tool registration).
- `test_removed_timeout_keyword.py` - the removed `timeout_s` spelling raises on `ToolDefinition` (any unknown keyword does), `PythonToolDefinition` and `@tool`, and a tool file still using it lands in `PythonToolLoadReport.errors`.
- `test_react.py` - ReactAgent creation, HITL gating, concurrent runs, single-use approval, the ReAct family's shared run skeleton.
- `test_reasoning_react.py` - ReasoningReactAgent export, `reason` tool (its input, a caller's own `reason`, failures).
- `test_reflexion.py` - ReflexionAgent, its FSM, models, conclude needs evidence, every budget ends, a user `evaluation_fn` is called.
- `test_remote.py` - `AgentServer` API key and input size limit, `RemoteAgentTool` auth header (skipped as a module without fastapi or httpx).
- `test_remote_agent.py` - `AgentServer` and `RemoteAgentTool` imports without the extras, `/invoke` timeout (per-test skips).
- `test_rewoo.py` - REWOOAgent, its FSM, `#E1` evidence substitution, plan execution.
- `test_run_stream.py` - `run_stream` through the real `API`: model text only, no state markers, verified and memory streams.
- `test_self_consistency.py` - SelfConsistencyAgent, its FSM, `_majority_vote`, aggregation failures, lifecycle handlers, per-sample temperature.
- `test_secret_hygiene.py` - secret-looking tool arguments and memory values stay out of observations, traces, logs (fallback DEBUG lines included) and listings.
- `test_self_consistency_parallel.py` - parallel sampling matches serial.
- `test_semantic_memory.py` - `SemanticMemoryStore` and its `remember`/`recall` tools, loaders.
- `test_semantic_tools.py` - `SemanticToolRegistry`: retrieval, `top_k` bounds, embedding-failure log level.
- `test_tool_registry_subset.py` - `ToolRegistry.subset(names)` and the wrapper policy of each registry class.
- `test_session_save_and_restore.py` - core session paths run from this suite: `converse_stream` auto-save, partial streams, restore seed (core code, kept here to keep the pinned ids).
- `test_presets.py` - presets: `extends` (depth, cycles, V7), the `input_templates` renderer, the three shipped presets run by id on the task their SOPs rendered, the config options, the clean break.
- `test_swarm_graph.py` - `SwarmAgent` and `AgentGraph`: hand-offs, shared memory, iteration counts, edge-condition safety.
- `test_semantic_memory_robustness.py` - thread safety, embedding model mismatch warning, `max_entries`, atomic save.
- `test_python_tools.py` - `PythonToolLoader`: the `load_directory` report (`PythonToolLoadReport` with `tools` and `errors`), `from_directory` returning the list and warning once per failed file, dedupe, removed names.
- `test_okf.py` - the OKF tools, memory backend and exporters in `fsm_llm.agents`.
- `test_agent_skills.py` - `create_skill_tools`: the read-only tools, reply budget against the 2,000-character observation cap, injection containment, parameter clamping, end-to-end runs (scripted `native_fc` and `ReactAgent`) and the no-execution pin.
- `test_structured_output.py` - `output_schema` parsing into `structured_output` (the model's answer outranks context hints).
- `test_summarization.py` - `make_observation_summarizer` and its handler wiring (a summary is not wrapped twice).
- `test_think_fallback.py` - `think` never BLOCKs; unknown tool names are not evidence.
- `test_tool_registries.py` - `get_json_schemas`, `CachingToolRegistry` (never serves a granted call), `RetryingToolRegistry` (never retries a flagged tool).
- `test_trust_boundary.py` - caller context cannot forge approval or a finished run (also through `AgentServer`, graph edges and swarm hand-offs), constructor kwargs checks, gated tools refused where there is no approval step, flagged tools with no approver fail closed.
- `test_tools.py` - `ToolRegistry`, `@tool`, thread safety, `normalize_tool_input`, list and dict parameters, `register_function` shapes.
- `test_tools_layer.py` - the tool layer `fsm_llm.tools`: the agents constants keep every attribute and share the tool-layer objects, `fsm_llm.agents` re-exports them, the old modules define none of the moved names, `AgentError` lives in core, importing the layer loads no subpackage.
- `test_constants_mirror.py` - a shared constant has one value for every reader whichever class it is set on (review gate 2 concern 1, D-045): the names across the tool, policy and agents `ContextKeys`, `Defaults`, `ErrorMessages` and `LogMessages`; a probe per name over every reader, set one class versus all, undo restores, delete, the registry pinned against the AST of `agents/constants`, and concurrent overrides serialised by one lock (D-053: deterministic interleaving tests, an unlocked mutant, a stress test).
- `test_policy_layer.py` - the policy layer `fsm_llm.policy`: the agents constants share the policy-layer objects, `fsm_llm.agents` re-exports the approval names, the old modules define none of them, importing the layer loads no agents module, the manager logs under `fsm_llm.policy.hitl`, and the `make_hitl_checker` gate handler is pinned.
- `test_otel_exporter.py` - `OTELExporter` (monitor code, tested from this suite): thread-safe span handling and the exporter lifecycle.
- `test_dependency_resolver.py` - `DependencyResolver` of `fsm_llm.workflows` (kept here to keep the pinned ids).
- `test_truncation.py` - `smart_truncate`.
- `test_verified_react.py` - VerifiedReactAgent retries and periodic reflection.

## How to use it

From the repo root, with the project virtualenv:

```bash
.venv/bin/python -m pytest tests/test_fsm_llm_agents/
.venv/bin/python -m pytest tests/test_fsm_llm_agents/test_hitl_security.py -v
.venv/bin/python -m pytest tests/test_fsm_llm_agents/ -k "think_fallback or premature"
.venv/bin/python -m pytest tests/test_fsm_llm_agents/ --collect-only -q | tail -1
```

The whole suite needs no network or API key; the `conftest.py` network block makes sure of it. A default run takes about 20 seconds. If a new test must open a real connection, mark it `real_llm` or `integration`; otherwise it fails with `ConnectionRefusedError`.

## Things to know

- Some tests skip when an optional package is missing: `mcp` (all of `test_mcp_stdio.py`, which is a module-level skip), `fastapi` and `httpx` (`test_remote.py` and the `AgentServer` tests in other files), the opentelemetry SDK (OTEL tests), `fsm_llm.reasoning` and `fsm_llm.workflows` (a few tests that use them). In a venv without `mcp` a default run shows that module skipped.
- The async tests in `test_mcp_provider.py` need `asyncio_mode = "auto"`, which `pyproject.toml` sets.
- Library logging is off by default. Tests that check a warning call `logger.enable("fsm_llm")`, add a sink, and disable logging again afterwards.
- Many docstrings cite `DECISION plan-.../D-NNN` ids. They record why a behaviour exists; do not weaken those assertions.
