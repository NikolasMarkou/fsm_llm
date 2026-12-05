# test_fsm_llm_agents

Path: `tests/test_fsm_llm_agents`
Purpose: Pytest suite for the FSM-LLM agents package (`src/fsm_llm/agents`, imported as `fsm_llm.agents`); pins agent patterns, tools, HITL security, memory, MCP, remote serving and CLI behaviour with scripted fake LLMs.

## Scope

- In: the `test_*.py` files, `support.py` (helpers shared by several test files, never collected: `SequenceMockLLM`, `_Out`, `_all_builder_fsms`, the registry builders, `_DecisionLLM`, `_run_recording_states`, `_FakeApi` and `_layer_probe_output`, the isolated-interpreter probe of the layer import tests), `mcp_fixture_server.py` (a real stdio MCP server, not a test), empty `__init__.py`, and `conftest.py`, whose autouse fixture calls `tests.conftest.block_network`: every IPv4/IPv6 connect (loopback included) raises `ConnectionRefusedError` unless the test is marked `real_llm` or `integration`. Global fixtures and `PromptGroundedLLM` come from `tests/conftest.py` (adds `src` to `sys.path`); most older files build their own mocks.
- Also in (historical placement, not agents code; moving them would change their pinned ids): `test_session_save_and_restore.py` covers core `API.converse_stream` auto-save and `FSMManager.seed_restored_conversation`, `test_memory_persistence.py::TestSessionPathValidation` covers `FileSessionStore._path`, `test_otel_exporter.py` covers `fsm_llm.monitor.otel.OTELExporter`, and `test_dependency_resolver.py` covers `fsm_llm.workflows.dependency_resolver.DependencyResolver`.
- Out: live-LLM agent tests (none here; no test calls a real provider, and the network block enforces it), meta-builder internals beyond the CLI.
- Every test passes; `test_mcp_stdio.py` skips as a whole module with the project `.venv`, which lacks `mcp`. To measure the collection, run `pytest tests/test_fsm_llm_agents --collect-only -q | tail -1`.

## Architecture

Test styles:

1. Unit: construct a model, registry, handler or agent and call one method (`track_revisions`, `run_evaluation`, `delegate_to_workers`, `execute_all_plans` of `tests/pattern_seams.py`, `substitute_evidence_refs`, `_make_gate_checker`, `_dispatch_parallel`, `_normalize_calls`, `_extract_answer`, `_completion_is_real`).
2. Structure: call a `build_*_fsm` builder from `fsm_llm.agents.fsm_definitions`, assert states/targets/priorities, validate with `FSMDefinition(**fsm)`, or evaluate a transition's `conditions[*]["logic"]` with `fsm_llm.core.expressions.evaluate_logic`.
3. Loop: `agent.run(task)` with `llm_interface=<fake>`; real FSM, real `AgentHandlers`, real `MessagePipeline`.

```mermaid
flowchart LR
    test --> run[agent.run]
    run --> fsm[build_*_fsm + API]
    fsm --> pipe[MessagePipeline]
    pipe -->|extract_field / extract_bulk_data / generate_response| fake[fake LLMInterface]
    fsm --> h[AgentHandlers.execute_tool, limiters]
    run --> res[AgentResult]
```

Fake LLM conventions:

- `PromptGroundedLLM` (`fsm_llm.testing`): a fact comes back only when its evidence string is in the request, so a test fails when the prompt lacks the context the fix claims to add. `test_grounded_patterns.py` (one class per pattern) and `test_trust_boundary.py` drive `agent.run()` through the real `API` with it; assert on `fake.calls("extract_field")` prompts as well as on the result. It cannot show whether a real model will terminate or fill a field (D-034 of plan 06a5ec0a); extraction changes still need a live probe.
- Older files define their own fake (the cross-file imports are named below):

- Subclass `fsm_llm.llm.LLMInterface`, set `self.model`, implement `extract_field(FieldExtractionRequest) -> FieldExtractionResponse`, `generate_response(...) -> ResponseGenerationResponse`, and optionally `extract_bulk_data(...) -> DataExtractionResponse`.
- Field-name keyed (safe under concurrency): `_DeterministicMockLLM` (`test_react.py`), `_FieldMapLLM`, `_ScriptedBehaviourLLM`, `_NoSelectionLLM`, `_ForgingLLM`.
- Call-order keyed: `SequenceMockLLM` (`support.py`) advances once per core step; not thread safe.
- Turn detection: `_RespondLLM` counts a new turn when a field name repeats; `_BatchLLM` and `_ToolThenTerminateLLM` count on the `tool_calls` / `tool_name` request.
- Invalid field: return `value=None, is_valid=False, confidence=0.0`.
- Bulk-prompt fakes parse requested keys with `re.findall(r'- "(\w+)"', request.system_prompt)` (`_DecisionLLM` in debate/orchestrator).
- `test_forced_stop_flag.py` imports `_AlwaysRejectLLM` from `.test_maker_checker`; renaming it breaks that file.
- `test_cut_off_agents.py` and `test_internal_key_log.py` import `_ANSWER`, `_FACTS`, `_TASK` and `_registry` from `.test_advance_driver`; renaming them breaks both files.
- `test_async_agents.py` imports `_ANSWER`, `_FACTS`, `_HITL_TASK`, `_TASK`, `_EndlessAgent`, `_endless_fsm`, `_HitlLLM` and `_registry` from `.test_advance_driver`; renaming them breaks it.

Observation hooks used by loop tests:

- `_run_recording_states`: wraps `agent._on_loop_iteration` and records `api.get_current_state(conv_id)` before each turn.
- `_recording_loop`: wraps `agent._run_conversation_loop` and records the returned `iteration`.
- Handler spies: `monkeypatch.setattr(AgentHandlers, "execute_tool" | "approval_refusal", spy)`.
- Logging capture: `logger.enable("fsm_llm")`, `logger.add(sink, level=...)`, then `logger.remove(id)` and `logger.disable("fsm_llm")` in `finally`.

## Key files

| File | Role | Notes |
| --- | --- | --- |
| `test_grounded_patterns.py` | Phase-1 pattern loops on `PromptGroundedLLM` | Classes per pattern (`TestReactLoop`, `TestReflexionLoop`, `TestPlanExecuteLoop`, `TestDebateLoop`, `TestSelfConsistencyVote`, `TestPromptChainLoop`, `TestMakerCheckerLoop`, `TestEvaluatorOptimizerLoop`, `TestREWOOOutcome`, `TestOrchestratorWorkers`, `TestAgentGraphOrder`, `TestSwarmHandoff`) plus the fake's self-tests, `TestOfflineNetworkGuard`, `TestSuccessContract`, `TestSuccessReflectsWhoConcluded` (fix 13.1), `TestTypedFieldExtraction`, `TestGeneratedFieldsAreComposed`, `TestAgentInstructions`; written to fail on the parent commit of each fix |
| `test_trust_boundary.py` | Caller context and constructor boundary | Forged `_approval_granted`/run-output keys via `initial_context`, `AgentServer` `/invoke` and `/stream`, SelfConsistency, AgentGraph; misplaced constructor kwargs; gated-tool refusal in REWOO/PlanExecute/ParallelReact/native_fc; callback-only HITL with flagged tools; security review fix 3.1 (D-052 of plan 06a5ec0a): `TestPatternRunOutputsUnforgeable` (also through AgentGraph and Swarm), `TestFlaggedToolsFailClosed` (no approver raises on the ReAct family), `TestHitlKwargsRejected`. Its sibling classes sit in `test_tools.py` (`register_function` shapes), `test_secret_hygiene.py` (redacted fallback DEBUG lines) and `test_tool_registries.py` (`RetryingToolRegistry` never retries a flagged tool) |
| `test_public_api.py` | `create_agent`, `AgentConfig`, `__all__` | Pattern-first factory (a non-pattern first argument raises `ValueError`; the legacy prompt shim is gone), `extra="forbid"`, `LLM_MODEL`, `instructions` reach field prompts, static `__all__` |
| `test_advance_driver.py` | Agent loops on core `run_until_terminal` | No synthetic user message, no `[state]` marker, budgets mapped from `RunBudgetExceededError`, hook timing parity, HITL refusal record (`refused_actions`, true in every order), `await_approval` extracts nothing; plan 07ad3f8c review fixes: `final_answer` never read, `*States` classes equal their FSM's state set, conversation ended from outside -> `(False, "ended")`, a speaking initial state's greeting; the run clock of the agents is read in `fsm_llm.agents.base.runs` only, and the `clock` fixture binds it (`TestTheRunBudgetReadsTheBoundClock`, step 87: the old binding of `agents.base.time` was inert). ADaPT `operator` stripped is in `test_adapt.py` |
| `test_async_agents.py` | The async seam of `agents/base/runs.py` | `_arun_conversation_loop`, `_astandard_run` and `_astandard_run_stream` against their sync names on a double whose `a*` twins suspend: parity, interleave, HITL ask before step in both modes, budget errors, a cancel at every model await, and the thin-wrapper AST row. The `before_step` hook is awaited and reaches the sync `_on_loop_iteration` through `acall` (D-009 of plan a555dcfe) |
| `test_pattern_shapes.py` | The shape rules of the agent pattern FSMs (plan a555dcfe step 8) | One function per rule over a definition dict from `tests.executables_corpus.fsm_cases()` (so a re-pointed corpus re-points the rows): the unconditional lowest-priority fallback edge, the approval edge at 150 with one predicate, conclude on evidence or a forced stop, a silent `await_approval`, strict `===` flag gates, `any` for artifacts and `str` for prose, no `None` `context_keys`, no state-level bulk call; each rule has a planted mutant row. Replaces the anchors of the builders it names, which go with them |
| `test_pattern_agent.py` | `PatternAgent`, `ReactAgent` as a pattern agent and a user file run by the registry (plan a555dcfe step 9, D-015) | `ReactAgent` is a `PatternAgent` and keeps its patched names; the FSM of a run is the file; the approval variant is the agent's choice and an option named `approval` or a derived input is refused; a flagged tool with no gate is refused at construction and at run start (no model call), a `HumanInTheLoop` for a file with no gate is refused, a run field with no seam is refused; a user file that binds only library handlers runs a tool loop through `ExecutableRegistry.add_document`; the built-in `react` executable is the document (template identity, no instance identity); nothing per run stays on the agent. Guard row D1 |
| `test_pattern_prompt_chain.py` | `PromptChainAgent` as a pattern agent run from `patterns/prompt_chain.json` through the generator (plan a555dcfe step 11, D-019) | the hierarchy and `takes_tools`, the FSM of a run is the generator output and never the task, the registration order (gates then limiter), the step budget of `run` and `run_stream`, `agents.chain_gate_checker` (a gated step with no function is refused, the binding moves the priority and never the states), the generator is registered once, a model never names it, the caps of the options | the core seam has its own rows in `tests/test_fsm_llm/test_pattern_generator.py` |
| `test_pattern_native_fc.py` | `NativeFunctionCallingReactAgent` as a pattern agent run from `patterns/native_fc.json` (plan a555dcfe step 12, D-021) | the hierarchy and the `hitl=` TypeError, the FSM of a run is the builder over what is read now (tools, system message, forced tool, output schema), every combination of the two removal variants keeps the states and the edge order, the nested `json` option and its caps, the group factory `agents.native_fc` (eight critical handlers in order, a binding changes nothing, the turn cap, the forced tool and the parser are read from the run), a flagged tool is refused at construction and at run start, the executable row | the request bytes are `test_native_fc_golden.py`; the handler tuples are `test_pattern_handler_order.py`; the core `json` rows are in `tests/test_fsm_llm/test_pattern_body.py` |
| `test_pattern_orchestrator.py` | `OrchestratorAgent` as a pattern agent run from `patterns/orchestrator.json`, and the `after_run` hook seam of `PatternAgent` (plan a555dcfe step 13, D-022) | the hierarchy and the two kept seams of the old class, the FSM of a run and the prompt keys (own run outputs left out, the ReAct loop lists all), the seed and the iteration budget per run, the registration order, the factories `agents.orchestrator_*` (cap, callable, holder), a worker's run-ending error re-raised by the hook from `run` and `run_stream`, hooks in declared order and after a raising loop, an erroring hook propagates, a hook at `before_run` or `on_iteration`, a handler as a hook and the reverse refused, V7, the executable row | the request bytes and handler tuples are the two goldens; `test_orchestrator.py` is unedited |
| `test_pattern_rewoo.py` | `REWOOAgent` as a pattern agent run from `patterns/rewoo.json` (plan a555dcfe step 14, D-025) | the hierarchy and the refusals (`hitl=` a `TypeError`, an empty registry, a flagged tool at construction and at run start, `run_stream`), the FSM of a run and its prompt keys, the registration order, the seed per run, the executor and cut-off factories, the hook replacing `scope[RUN_RESULT]`, the model-origin refusal and the executable row. Guard row D1 |
| `test_pattern_plan_execute.py` | `PlanExecuteAgent` as a pattern agent run from `patterns/plan_execute.json` (plan a555dcfe step 15, D-026) | the hierarchy and the refusals (`hitl=` a `TypeError`, a flagged tool at construction and at run start, a bad `max_replans`), the FSM with and without tools (the derived `without_tools` variant, a semantic registry), the registration order with and without a registry, the four factories and the cap option, the seed per run, the run, the executable row |
| `test_pattern_maker_checker.py` | `MakerCheckerAgent` as a pattern agent run from `patterns/maker_checker.json` (plan a555dcfe step 16, D-027) | the hierarchy and the refusals (`tools=` and `hitl=` a `TypeError`, a bad `max_revisions`), the `cap` variant and the text variables (caller text stays data, read at run time), the registration order, the five factories, the seed (a caller cannot forge the count or the cap), the executable row |
| `test_pattern_debate.py` | `DebateAgent` as a pattern agent run from `patterns/debate.json` (plan a555dcfe step 17, D-028) | the hierarchy and the refusals (`tools=` and `hitl=` a `TypeError`, a bad `num_rounds`), the round cap as the integer hole of the judge edge (the round disjunct and the fallback edge kept), the persona and the five prompts as text variables (each persona reaches only its prompts, caller text stays data), the registration order, the budget option, the three factories, the seed (a caller cannot forge the rounds or the cap), the executable row |
| `test_pattern_evaluator_optimizer.py` | `EvaluatorOptimizerAgent` as a pattern agent run from `patterns/evaluator_optimizer.json` (plan a555dcfe step 18, D-029) | the hierarchy and the refusals (`tools=` and `hitl=` a `TypeError`, a bad `max_refinements`), the static file (no variable, no variant, the builder dict), the registration order, the three factories (the required callable, the cap option and the cap in the context, the forced pass and its reason, the redraft pair), the seed (a caller cannot forge the count or the cap), the executable row |
| `test_pattern_reflexion.py` | `ReflexionAgent` as a pattern agent run from `patterns/reflexion.json` (plan a555dcfe step 10, D-018) | the hierarchy and attributes, the FSM of a run is the file with `episodic_memory` among the lead keys, the registration order, the evaluator, fresh-keys and reflector factories (the cap is the option `max_reflections`, a bad cap is refused), a flagged tool nobody can approve is refused at construction and at run start, two runs share neither context nor seed, the executable keeps `evaluation_fn` as an optional host object. Guard row D1 |
| `test_pattern_preview.py`, `test_agent_preview_golden.py`, `agent_preview_cells.py` | plan 659c07c3 steps 1 and 2: `PatternExecutable.preview_definition()` (a fresh dict per call, `<name>` placeholders, swarm `None`, no agent, model, handler or `HumanInTheLoop`, equal to the real agent's FSM for the comparable ids, `native_fc` drawn from its file) and the parent goldens (`tests/fixtures/agent_preview_golden.json`: the drawn graph per id, the class and FSM digest of the seven old launch classes, the `/api/fsm/visualize` bytes) with a comparer that a planted mutant must fail | the golden is written only from a `git archive` of the parent, never from a work tree; `agent_preview_cells.py` is a helper and is not collected; guard files of the D1 and D12 rows |
| `test_pattern_files.py` | The shipped pattern files and their loader (plan a555dcfe step 9) | `PATTERN_ORDER` equals the files, canonical text, deep copies, one parse, no path from a name, the names a file binds equal the library and the constants it stands for, no anchor in a JSON file, the package-data glob, and that `import fsm_llm.agents` loads neither the loader nor `agents.executables`. Guard row D4 |
| `test_pattern_handler_order.py` + `fixtures/executables/pattern_handler_order.json` | The handlers each pattern registers | Read through `api.handler_system.handlers` of a scripted run (`tests/pattern_runs.py`): name, timings, states, target states, keys, priority, in execution order, lifecycle handlers included. Written on the parent tree by `python -m tests.executables_corpus --write`; never regenerate to make a failure go away |
| `test_pattern_request_bytes.py` + `fixtures/executables/pattern_request_bytes.json` | Request bytes of the file-able patterns | sha256 of every request a scripted model receives (clock frozen, timestamps and uuids normalised) plus the run outcome; `native_fc` stays with `test_native_fc_golden.py`. Same writer, same rule |
| `test_removed_timeout_keyword.py` | The removed `timeout_s` spelling is refused | `ToolDefinition`, `PythonToolDefinition` and `@tool` raise; a tool file still using it lands in the load errors |
| `test_secret_hygiene.py` | Secret redaction | Memory tools skip hidden buffers; secret-shaped tool args absent from observations, trace, logs, `context_summary` |
| `test_hitl_security.py` | Gated tool needs call-bound driver grant | Forged `approval_granted`/`_approval_granted`, swapped call, empty-then-filled input, non-bool approval, forged `approval_required`, internal-key policy; parametrized over React, Reflexion, ReasoningReact |
| `test_react.py` | ReactAgent | `_hitl_active`, policy-only builds `await_approval`, concurrent `run()` isolation (barrier in `build_react_fsm`), single-use approval |
| `test_think_fallback.py` | `think` never BLOCKs | Null/unknown tool for React, Reflexion, ParallelReact, ReasoningReact, PlanExecute; loop bounds `MAX_ITERATIONS + 2` / `+ 3` |
| `test_premature_terminate_guard.py` | ReAct conclude guard | `(should_terminate AND observation_count > 0) OR max_iterations_reached` on think and act (D-051 of plan 06a5ec0a) |
| `test_cut_off_agents.py` | A final reply cut by `max_tokens` (D-025) | `ReactAgent` gives `success=False`, `stop_reason="truncated"` and keeps the answer; a stop already forced keeps its reason; a cut in an earlier turn is not flagged; `REWOOAgent` on a cut `plan_blueprint` runs no tool, sets `plan_cut_off` and answers `ErrorMessages.REWOO_PLAN_CUT_OFF`; D-027: EvalOpt, MakerChecker, ADaPT and PromptChain with a whole key answer and a cut closing reply stay `answered`, a reply answer (ReAct, ADaPT without an attempt) is still `truncated`, and `_answer_was_cut_off` / `_run_outcome(answer_cut_off=)` are tested directly (judged limiter round, forced reason outranks a cut) |
| `test_internal_key_log.py` | No internal-prefix WARNING per agent run (D-026) | a ReAct run seeds its `_max_iterations` and other driver keys without a log line |
| `test_forced_stop_flag.py` | Forged `max_iterations_reached` | React, Reflexion, MakerChecker |
| `test_completion_guard.py`, `test_plan_execute_evidence.py` | `_completion_is_real`, `_has_execution_evidence` | Evidence keys `WORKER_RESULTS`, `EVIDENCE`, `STEP_RESULTS`; step success tied to `TOOL_STATUS == "success"` |
| `test_plan_execute_toolless.py` | a run with no tool: a step with a recorded result is the execution (`ok`, stop reason `evidence`); with tools a narrated step is still no evidence; no result or no answer stays `failed` | The success rule that other agents rely on is unchanged |
| `test_handlers.py` | `AgentHandlers`, `make_iteration_limiter`, `make_fresh_keys_handler` | ReAct-family limiter counts think exits (`max_iterations=N` gives N think turns for N >= 2; N = 1 behaves like 2); factory limiter forces at count `max - 1`; empty-input recovery only for string-compatible or single list params |
| `test_limits.py` | `require_int_limit` and every `max_*` / `num_*` constructor limit (plan 0068b055 step 12.8) | Refused: bool, float (1.0, NaN, inf), str, None, below the minimum, above `Defaults.MAX_INT_LIMIT`; the message holds a bounded prefix of the value (a 5000-digit int must not make the error path raise) |
| `test_tools.py` | `ToolRegistry`, `@tool`, `normalize_tool_input` | Thread-safety with `fine_grained_gil` fixture (`sys.setswitchinterval(1e-6)`), 256-dim stub embeddings, dict/list/kwargs calling conventions; `TestOneSchemaRule` (one schema rule for `@tool` and `register_function`: mapping types advertised as `object`, a flat object refused for a keyword-only dict parameter) |
| `test_tools_layer.py` | The tool layer `fsm_llm.tools` and its seam with `fsm_llm.agents` (step 85, D-035, D-036) | The agents `ContextKeys`, `Defaults`, `ErrorMessages`, `LogMessages` keep every attribute and each tool-layer attribute is the same object in `vars()`; `fsm_llm.agents` re-exports the tool-layer objects and the old modules DEFINE none of the moved names; `AgentError` is the core class and `except AgentError` catches a tool error; importing the layer loads no subpackage (`python -I` probe) and its one `context` edge is `arguments` to `context.filtering` |
| `test_constants_mirror.py` | The write-through of the shared constants (review gate 2 concern 1, D-045): `MirroredConstants` and `mirror` of `fsm_llm.tools.constants` | For each attribute the agents classes copy from the tool and policy layers: a probe that depends on every reader (tool models, registry, timeout and int-limit helpers, HITL log lines, agents recording, summary and okf budget, the synthesis tools room, `AgentConfig`) gives the same result when the name is set on one class (each in turn) as on all of them, and the undo restores every class; set, assign, restore and delete propagate; the classes stay plain (`vars()` order, `__bases__`); the registry equals the AST-derived set of assignments from a lower layer; concurrent overrides cannot leave the copies different (D-053): deterministic interleaving tests at the point between the class write and its peers, an unlocked-metaclass mutant, a stress test; every override goes through a `MonkeyPatch` undone inside the test, and the delete test uses throwaway classes (a real constant would move to the end of `vars()`) |
| `test_policy_layer.py` | The policy layer `fsm_llm.policy` and its seam with `fsm_llm.agents` (step 86, D-037) | The agents `Defaults` and `LogMessages` keep every attribute and each policy-layer attribute is the same object in `vars()`; `fsm_llm.agents` re-exports the policy names and the old modules (`agents.hitl`, `agents.definitions`, `agents.exceptions`) define none of them; `ApprovalDeniedError` is a core `AgentError`; importing the layer loads no agents module (`python -I` probe) and its source names no module above it; the manager's log records are named `fsm_llm.policy.hitl`; `make_hitl_checker` (`agents/tools.py`, no other test named it) gates, clears and skips as before |
| `test_okf.py` | `fsm_llm.agents.okf`: `create_okf_tools`, `OKFMemoryBackend`, exporters | Offline; injection containment, observation wrapper and echo margin, incomplete-bundle signal |
| `test_agent_skills.py` | `create_skill_tools` over a `SkillCatalog` | The read-only tools, reply never over its budget (`TestReplyBudget`), injection stays out of descriptions, clamped parameters, scripted `native_fc` and `ReactAgent` runs, an `ast` pin that nothing is executed; ASCII file (controls via `chr`) |
| `test_native_fc.py` | `NativeFunctionCallingReactAgent` (an FSM on core) | Scripted `LLMInterface` via `llm_interface=` (no `complete_fn`), or a stub on `fsm_llm.llm.providers.litellm.completion` under the agent's own interface; repair turn has `response_format` and no `tools`; forced final tool; malformed turn runs none of its calls; success through `forced_stop_reason` |
| `test_native_fc_golden.py` + `fixtures/native_fc_golden_requests.json` | Request bytes of native_fc | Recording stub on `fsm_llm.llm.providers.litellm.completion` and `litellm.completion`; every payload key except `timeout`, `max_retries`, `api_key`, `api_base` equals the fixture captured from the old private loop; a byte change here is a model-visible change |
| `test_native_fc_fsm.py` | `build_native_fc_fsm` and `NativeFCHandlers` | Structure (states built only when due, distinct priorities, fallback edges), handler units (whole-turn check, execution order, redaction, `tool_exchange` pairing, turn counting) |
| `test_one_engine.py` | One engine (W2) | Every `create_agent` pattern except `swarm` runs on an injected scripted interface while the provider bindings raise; the interface receives every model call |
| `test_toolspec.py` | ToolSpec | `ToolAnnotations`, `args_model` exact schemas (`Optional[int]` is `integer or null`), MCP annotations, `timeout_seconds` enforcement (a 2 s tool with `timeout_seconds=0.2` returns in under 1 s), `gated` on every `execute`, `RetryingToolRegistry` retries only `retry_safe` and never `gated` |
| `test_tool_timeouts.py` | Timeout outcome `unknown` (plan 944e2692 review fixes) | The waitable timeout bound, `ToolRunStatus` mapping, executor context and trace say `unknown`, parallel and REWOO batches, PlanExecute never re-runs an unknown step |
| `test_toolspec.py`, `test_tool_registries.py`, `test_native_fc.py`, `test_agent_config_passthrough.py`, `test_self_consistency.py` | Same review fixes, by feature | Caching bypass for `gated`, refusal of `execute` without `gated`, Enum/`$ref` prompt types, `system_policy` type, post-loop turns past the deadline, prompt-cache with an injected interface, SelfConsistency per-sample temperature |
| `test_maker_checker.py` | MakerCheckerAgent | Limiter at `max` (not `max - 1`), pass forced by `force_pass_at_limit` only on check turns |
| `test_evaluator_optimizer.py` | EvaluatorOptimizerAgent | Refine re-extracts `generated_output`; `PREVIOUS_OUTPUT` absent from `final_context` but present in prompts |
| `test_reflexion.py` | ReflexionAgent | Conclude from think/act/evaluate needs evidence; every budget 1..5 terminates |
| `test_debate.py`, `test_orchestrator.py`, `test_adapt.py`, `test_prompt_chain.py`, `test_rewoo.py`, `test_plan_execute.py`, `test_parallel_react.py`, `test_self_consistency*.py`, `test_verified_react.py`, `test_reasoning_react.py` | Per-pattern creation, FSM shape, constants, handlers | Priority rule: lower number wins |
| `test_mcp_stdio.py` + `mcp_fixture_server.py` | Real stdio MCP round trip | `importorskip("mcp")`; fixture writes its PID to `argv[1]`; tools `add`, `slow` (sleeps 120 s), `fail`; `--hang` sleeps before serving |
| `test_remote.py` | `AgentServer` / `RemoteAgentTool` | `importorskip` fastapi and httpx; `/invoke` and `/stream` auth (401) before size (413); default limit 100,000 chars; the import-without-extras and invoke-timeout classes are in `test_remote_agent.py` (per-test skips) |
| `test_cli_entrypoints.py` | `meta_cli.main_cli`, `fsm_llm.agents.__main__.main` | Fake `MetaBuilderAgent`; exit codes 0, 1, 2 |
| `test_tool_registry_subset.py` | `ToolRegistry.subset(names)` and the wrapper policy of each registry class (caching, retrying, semantic, reasoning) | A narrowed registry is the same kind of registry |
| `test_python_tools.py` | `PythonToolLoader`: `load_directory` report (`PythonToolLoadReport`), `from_directory` list and one `UserWarning` per failed file, dedupe, removed names | Loads files written to `tmp_path`; a clean directory warns nothing |
| `test_mcp_provider.py`, `test_swarm_graph.py`, `test_presets.py`, `test_semantic_tools.py`, `test_otel_exporter.py`, `test_remote_agent.py`, `test_dependency_resolver.py`, `test_session_save_and_restore.py` | Strands phase 1 and 2 features and their review fixes, by feature | Mocked MCP sessions (reconnect per call, timeouts, name collisions), swarm and agent graph, the presets, semantic tool registry, OTEL exporter, A2A without the extras installed, `DependencyResolver`, core session save and restore |
| `test_foundation_dedup.py`, `test_fsm_definitions_golden.py` | 2026-11-05 source pass (plan 5980fbb7 steps 10, 13) | one class per fixed finding; the golden file pins the sha256 of the fragment builder cases (the full FSM cases are pinned by `tests/fixtures/executables/index.json`); the pass's pattern and integration findings now sit in the feature files |

## Public interface

Nothing is exported. Entry points are pytest node ids, for example:

```bash
.venv/bin/python -m pytest tests/test_fsm_llm_agents/
.venv/bin/python -m pytest tests/test_fsm_llm_agents/test_hitl_security.py::TestRefusalShape -v
.venv/bin/python -m pytest tests/test_fsm_llm_agents/ -k "think_fallback" -v
```

## Data shapes

- Driver grant (`ContextKeys.DRIVER_APPROVAL == "_approval_granted"`): `{"tool_name": str, "parameters": dict}`; built by `fsm_llm.agents.handlers.approval_grant(name, params)`; list input binds as `{"input": [...]}`.
- Refusal delta from `execute_tool`: `TOOL_STATUS == "awaiting_approval"`, `APPROVAL_REQUIRED is True`, `APPROVAL_GRANTED is None`, no `TOOL_NAME`/`TOOL_INPUT`/`OBSERVATIONS`/`OBSERVATION_COUNT` keys; mismatched grant set to `None`.
- Successful `execute_tool` delta: `TOOL_STATUS == "success"`, `TOOL_RESULT`, `OBSERVATIONS` (pruned to `Defaults.MAX_OBSERVATIONS`), `OBSERVATION_COUNT`, `AGENT_TRACE`, and `TOOL_NAME`/`TOOL_INPUT` cleared to `None`.
- Unknown tool name: `TOOL_STATUS == "skipped"`, feedback naming the bad and valid tools in `TOOL_RESULT`, no observation, selection cleared; third repeat sets `should_terminate` and `max_iterations_reached` to `True`.
- Plan-execute step entry: `{"step_index": int, "result": str, "success": bool}`.
- Native FC model turn: a scripted interface's `complete(request)` returns core `CompletionResponse(kind="calls"|"final"|"malformed", text, calls=[ModelToolCall(id, name, arguments: dict)])`; the transcript the agent sends is `request.messages` (system message plus `_native_messages`).
- Orchestrator worker result: `{"subtask", "answer", "success"}`; placeholder answer contains `Pending LLM processing`.
- `SemanticMemoryStore.search` returns `(text, score, metadata)` tuples.

## Invariants and constraints

Behaviour these tests pin; changing agents code that breaks them is a regression unless the owning DECISION is revised:

- Budget hard ceiling is `max_iterations * Defaults.FSM_BUDGET_MULTIPLIER` (3), passed to core `run_until_terminal` as `max_steps` with the seconds left as `max_seconds`; `BaseAgent._budget_error` maps core's `RunBudgetExceededError` to `BudgetExhaustedError` / `AgentTimeoutError`. `_check_budgets(start_time)` keeps only the wall-clock check (SelfConsistency samples). native_fc's ceiling is `2 * max_iterations + 4` (`_step_ceiling`) and its post-loop states are seconds-exempt.
- `think -> act` is an unconditional lowest-priority fallback; approval edge beats it. Loop states in ADaPT (`assess`, `decompose`), EvalOpt (`generate`) and MakerChecker (`check`) each have exactly one unconditional fallback with the highest priority number.
- `max_iterations_reached` is seeded `False` in `_init_context`; it, `forced_stop_reason`, `iteration_count` and `observation_count` are core `handler_only_keys` on every agent FSM, so no extraction can set them (D-051 of plan 06a5ec0a).
- A forced stop, forced pass, stall, rejected verification or failed gate gives `success=False` with the matching `stop_reason`; the answer still ships.
- A gated tool (policy set, or callback-only HITL with a `requires_approval` tool) runs only with a matching driver grant; `initial_context` can never supply the grant or run-output keys; one approval covers one call; a callback returning `None` is a denial; a model-written `approval_required` with no real gated tool triggers no ask.
- `BaseAgent._filter_context` drops keys with internal prefixes `_`, `system_`, `internal_`, `__`, case-insensitively.
- Tool names: ASCII `[A-Za-z0-9_-]`, 1 to 64 chars; `none` is reserved.
- `AgentHandlers` is built per `run()` call and never stored on `self` (`_handlers` must not exist).
- `AgentConfig.verification_fn` and `output_schema` are excluded from `model_dump()`.
- Saves are atomic across instances and threads with no `.tmp` residue, including on non-`OSError` failures.

Test-writing constraints:

- `test_react.py::TestReactAgentConcurrentRuns` warms up with one single-threaded `run()` first because first-use FSMDefinition validation is not thread safe.
- `TestMCPTimeouts` uses `async def` tests; this relies on `asyncio_mode = "auto"` in `pyproject.toml`.
- Concurrency tests assert both "no exception" and "nothing dropped"; keep both clauses.
- Tests that set `mcp_mod.ClientSession.call_delay` mutate a per-test subclass created in `_provider`.

## Dependencies

- Internal: `fsm_llm.agents` (all modules), `fsm_llm.core.definitions` (request/response models, `FSMDefinition`, `State`, `FSMError`), `fsm_llm.llm.LLMInterface`, `fsm_llm.engine.kinds.conversation.executor.ConversationPass1` (`_build_field_configs_from_state`) and `fsm_llm.engine.turn.message_pipeline.MessagePipeline` (patched `Classifier`), `fsm_llm.llm.ollama`, `fsm_llm.core.expressions`, `fsm_llm.memory`, `fsm_llm.engine.session`, `fsm_llm.constants`, `fsm_llm.logging`, `fsm_llm.engine.fsm`, `fsm_llm.monitor`, `fsm_llm.workflows`.
- Optional, skip-gated: `mcp` (`importorskip`), `fastapi` + `httpx` (`importorskip` or `find_spec` skipif), opentelemetry SDK (`_has_otel()` checks `fsm_llm.monitor.otel._HAS_OTEL`), `fsm_llm.reasoning` (`importorskip` or try/skip), `fsm_llm.workflows` (`importorskip` in one test).
- Not gated: `test_dependency_resolver.py` and `test_public_api.py::TestPhase2Exports` import `fsm_llm.workflows` and `fsm_llm.monitor` directly.
- No agents module imports litellm; tests stub core's send binding `fsm_llm.llm.providers.litellm.completion` (also `litellm.completion` where a test proves it is never reached: `test_one_engine.py`, `test_native_fc.py`, `test_composition.py`) or inject a scripted `LLMInterface`. No network call happens.

## Failure modes

- The project `.venv` has no `mcp`, so `test_mcp_stdio.py` skips locally; CI installs the extra.
- An OpenTelemetry "I/O operation on closed file" traceback may print after the session; it is exporter shutdown noise, not a failure.
- Loop tests that regress usually fail as `BudgetExhaustedError` (a BLOCKED state) or with a loop-count assertion, not as a wrong answer.
- A fake LLM that returns a value for every field can hide a regression; the evidence tests rely on specific fields being invalid.

## Working here

- Run: `.venv/bin/python -m pytest tests/test_fsm_llm_agents/` (seconds, no network).
- Naming: `test_<module>.py`, classes `Test<Feature>`, helpers prefixed `_` (`_make_registry`, `_registry`, `_agent`, `_run`).
- New agent pattern: add creation, FSM-shape (`FSMDefinition(**fsm)` must validate), constants, handler unit tests, and a loop test with a fake LLM that proves no state BLOCKs.
- New HITL-capable agent: add it to `_agent_classes()` in `test_hitl_security.py` and to the parametrized cases in `test_think_fallback.py`.
- Read the `DECISION plan-.../D-NNN` notes in docstrings before changing an assertion; many pin a measured failure.
- No document states this suite's test count; measure it with `pytest tests/test_fsm_llm_agents --collect-only -q | tail -1`.
