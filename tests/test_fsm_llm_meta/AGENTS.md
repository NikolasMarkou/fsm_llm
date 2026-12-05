# test_fsm_llm_meta

Path: `tests/test_fsm_llm_meta`
Purpose: Pytest suite for the meta-builder in `fsm_llm.agents`: builders, builder tools, prompts, definitions, output helpers, the meta FSM (`build_meta_builder_fsm`) and `MetaBuilderAgent`, which drives that FSM through core.

## Scope

Covers these source modules (all under `src/fsm_llm/agents/`):

- `meta_builder/` (`MetaBuilderAgent`, the driver, a package since step 90 of plan d454fd62: the shell `agent.py` over the mixins `hints.py` (keyword hints), `handlers.py`, `assembly.py`, `runs.py`, `session.py` and `results.py`; `specs.py`, `names.py`, `surface.py`)
- `fsm_definitions/meta_builder.py` (`build_meta_builder_fsm`: `classify`, `collect`, `build`, `build_failed`, `done`)
- `meta_builders/` (the package of `base.py`, `fsm.py`, `workflow.py`, `agent.py`; `FSMArtifactBuilder`, `WorkflowArtifactBuilder`, `AgentArtifactBuilder`)
- `meta_tools.py` (`create_fsm_tools`, `create_workflow_tools`, `create_agent_tools`, `create_builder_tools`)
- `meta_prompts.py` (`build_welcome_message`, `build_review_presentation`, `build_meta_collect_response_instructions`, `artifact_schema`, `build_response_format`, `build_artifact_prompt`)
- `meta_output.py` (`format_artifact_json`, `format_summary`, `save_artifact`)
- `definitions.py` (`ArtifactType`, `BuildProgress`, `MetaBuilderConfig`, `MetaBuilderResult`, `ToolCall`)
- `exceptions.py` (`MetaBuilderError`, `BuilderError`, `MetaValidationError`, `OutputError`, `AgentError`)
- `constants.py` (`MetaDefaults`, `MetaBuilderStates`, `MetaContextKeys`, `MetaBuildOutcome`, `META_*` keyword tables and key lists)
- `meta_design/` (the design session: `DesignSession` and its mixins, `chat.run_chat`, the op lane, `decompile`, the run ports, the design file `store.py`, `progress`, `ideas`, `ask`, `auto`) and the `fsm-llm-meta` flags `--chat`, `--edit` and `--resume` of `meta_cli.py`
- `core/design_library.py` (the plain-file store of design sessions)

Not covered here: the one-shot paths of `meta_cli.py` beyond the pinned exit codes (see `test_meta_cli.py`), the monitor routes of the design session (`tests/test_fsm_llm_monitor/test_builder_design.py`, `test_builder_progress.py`, `test_builder_design_page.py`), other agent patterns, core FSM runtime (only `fsm_llm.core.definitions.FSMDefinition` is used to check that `FSMArtifactBuilder.to_dict()` output is valid).

## Architecture

Test layers, from pure to LLM-adjacent:

1. Pure builder tests (`test_builders.py`, `test_builders_elaborate.py`): call builder methods, assert on `states`/`steps`/`tools`, returned warning lists, raised `BuilderError`, `to_dict()`, `validate_complete()`, `get_summary(level)`.
2. Tool tests (`test_tools.py`, part of `test_integration.py`): build a `ToolRegistry` over a builder, call `registry.execute(ToolCall(...))`, assert the builder was mutated in place.
3. FSM tests (`test_meta_fsm.py`): `build_meta_builder_fsm()` loads as `FSMDefinition`, validates clean, priorities distinct, silent states silent, handler-only keys, routing on `===` gates, the build state's request (schemas with the `step_type` and `agent_type` enums), and the FSM run through core.
4. Agent tests (`test_agent.py`, `test_meta_conversation.py`, part of `test_integration.py`): drive `MetaBuilderAgent` through its public driver (`start`/`send`/`run`/`run_interactive`) on the real FSM and core `API`; there is no session state in Python to set (the agent reads everything from the conversation's context).

LLM isolation methods used:

| Method | Where |
| --- | --- |
| `ScriptedMetaLLM(intents=, builds=, replies=)` (conftest), passed as `llm_interface=`: classifier calls (`call_type == "classification"`), build calls and collect replies (Pass 2) answered from queues, every request recorded | `test_meta_conversation.py`, `test_meta_fsm.py`, most of `test_agent.py` |
| `monkeypatch.setattr("fsm_llm.llm.providers.litellm.completion", ...)` (core's one send binding) raising or returning a fake response | `TestLlmCallProviderFailure`, `TestWorkflowStepTypeEnum` |
| `offline_llm` fixture (conftest): `fsm_llm.llm.providers.litellm.completion` raises `RuntimeError("offline")`, so the keyword type (`_detect_type_fallback`) and the canned collect reply are asserted with no network call | `TestTypeDetection`, `TestStartSendFlow` |

## Key files

| File | Role |
| --- | --- |
| `conftest.py` | Fixtures: `fsm_builder`, `workflow_builder`, `agent_builder`, `populated_fsm_builder`, `meta_config`, `offline_llm` |
| `test_agent.py` | `MetaBuilderAgent` behavior; carries DECISION references |
| `test_builders.py` | Builder core behavior |
| `test_builders_elaborate.py` | Builder edge cases, exceptions, config validators |
| `test_builder_roles.py` | The safety core of a model-written role (`meta_builder/roles.py`) and the G5 and V7 regression rows |
| `test_builder_roles_build.py` | Roles ON in a build: schema, prompt, builder, assembly, scripted end to end, the five `check_fsm` sites |
| `test_builder_prompt_bytes.py` | Roles OFF is byte-identical to the parent, the builder surfaces and, from step 31, the design session ones: ops, edit prompt, refusals, lane request, show, diff (`builder_bytes_corpus.py` against `tests/fixtures/builder_prompt_bytes.json`) |
| `test_meta_cli_roles.py` | `--allow-roles` and `--role-catalog FILE` of `fsm-llm-meta` (plan 32019baf step 30): the flags, a bad file as one stderr line and exit 1 with no content, a one-shot build with roles on and off, `--strict` on a role warning |
| `test_tools.py` | Tool registries; the `_make_call(tool_name, **kwargs)` helper is at the file bottom |
| `test_integration.py` | Cross-piece checks |
| `test_definitions.py` | Pydantic models and enum |
| `test_prompts.py` | Prompt text builders |
| `test_meta_output.py` | `save_artifact`: atomic write, failed replace keeps the old file |
| `test_meta_cli.py` | `fsm-llm-meta` script on an unencodable stdout, domain error as one stderr line |
| `test_meta_fsm.py` | `build_meta_builder_fsm` structure, gates, build request, run through core |
| `test_meta_conversation.py` | Conversations by behaviour with `ScriptedMetaLLM`: each artifact kind, type switch, build retry, outages, lifecycle, monitor state, collect-reply build prompt, reply parsing, retryable start, malformed build reply, no session state beside the FSM, reclassification, `start` never builds, prompt never doubled, keyword hints, negation |
| `test_meta_executables.py` | Workflow and agent builds as executable documents (allow-lists, flags, compiled shape, request, judge, repair, labels) |
| `test_refine.py` | `MetaBuilderAgent.refine` (a new run from the stored request, the model's own spec, the change as data, the type fixed, the repair loop, a failed refine leaves the build) and the `--strict` report rule (plan 276ef57a step 18, D-064, D-065) |
| `test_workflow_reads.py` | the compile of `reads` as a list: one source is the plain `inputs` entry (a saved document equal), two or more are one input of labelled parts written by code, the input name is the one the target takes, a step id in a label is defanged and fits the cap, a source that is not `input` or an earlier step is refused, and a run against recording executables sees the joined text | Rows run the real compiler, the real check and the real step |
| `test_field_extractions.py` | A built FSM carries the extraction text as one `field_extractions` entry per key and no state-level text (D-044, D-046): the clause and the null sentence of D-069 (added also after the model's own copy of the clause), the gate keys of a keyless state, updates, a scripted engine run with no bulk call and no minted key, and the build prompt rows (the `confirmed` key of D-067, when a confirmation state is built, D-070) |
| `test_live_build.py` | Live build check on a local model (`real_llm`, opt-in through `FSM_LLM_LIVE_BUILD_MODEL`, also a script): fixed tasks, CLI and monitor paths, a baseline arm from a `git archive`, and the `exec` path (workflow and agent tasks built, saved, loaded and run through the Python call); the judging helpers and a scripted `exec` run are unit tested with no model. The FSM table counts builds with an undeclared key and with a duplicate pair (step 12). Step 19 adds the arms `exec-cli`, `exec-monitor` (workflow and agent: build, save, validate, list, run or launch through the console scripts or a monitor over HTTP, one run per distinct document) and `synth-cli`, `synth-monitor` (two synthesis goals), a rerun of a cell whose build took over 100 s, and the column `pass with the confirmation turn`. |
| `test_design_session.py`, `test_design_history.py`, `test_design_diff.py`, `test_design_checks.py`, `test_design_suggest.py`, `test_design_show_defang.py` | The design session core and its pure parts, no real model: collect then one change per message, versions with undo, redo and goto, a change equal to the draft adds none, the diff by planted mutants, the one place a draft is judged, a suggestion for every check code (the code set is read from the checker source), the defang of a drawn draft |
| `test_design_decompile.py`, `test_design_ops.py`, `test_design_editlane.py` | A saved document read back as the spec and the round-trip rule (read-only with a reason), the closed op list and its applier, the op lane over a scripted model (repair rounds, the order of edges inside a state) |
| `test_design_load.py`, `test_design_save.py`, `test_design_fix.py`, `test_design_try.py`, `test_design_tryrun.py`, `test_design_port.py`, `test_design_adopt_hint.py` | `load` and `adopt_document`, `save` and its overwrite and errors rules, `suggestions` and `fix`, `try_run` and `fix_run`, `RunReport` and `FsmTryPort`, `SubprocessRunPort` over a fake child and over the real `fsm_llm.run_cli` |
| `test_design_ideas.py`, `test_design_ask.py`, `test_design_auto.py`, `test_design_progress.py` | `suggest_more` and `apply_idea` and the idea filter, `ask`, `try_auto`, the stage holder and the stages a call reports |
| `test_design_resume.py`, `test_design_store.py`, `test_design_chat.py`, `test_design_cli.py`, `test_design_resume_cli.py` | `save_session` and `resume`, the design file format and the plain-file store, the slash-command loop, `--chat` and `--edit`, `--resume` and the session commands over piped stdin |
| `test_design_roles.py` | Roles in the design session (plan 32019baf step 31): roles off keeps the six ops, the refusal line and the response format; the four role ops and `add_state(role=)` (each success and refusal, judged by `compile_role`, the cap, the void list); the roles-mode format and prompt; the lane; decompile and the round trip (editable only with the facts); session undo, redo and diff; show; save and try; ideas and a resumed design file |
| `test_design_docs.py` | The sentences of the one-shot builder (cannot take another message, no refine, `resume_name` answered 400, a `progress` that is always null, an unbuilt command, the old `is_valid` description) are gone from the docs, the page and the source texts, and the measured rate is quoted as 7 of 15 with the 27b-only note |
| `test_live_design.py`, `test_live_edit.py` | Live checks of the design chat and of the op lane against a real local model (`real_llm`, opt-in through `FSM_LLM_LIVE_DESIGN_MODEL` and `FSM_LLM_LIVE_EDIT_MODEL`, also scripts) |
| `test_agent_adopt.py` | `MetaBuilderAgent.adopt` and `get_draft` (the seam of the design session) |
| `test_handlers.py`, `test_handlers_elaborate.py` | Import smoke test, one per file; the handlers module was removed, only the `fsm_llm.agents.meta_builder` import is checked |
| `__init__.py` | Package marker, empty |

## Public interface

A test package exports no runtime API. What other tests here reuse:

Fixtures in `conftest.py` (all function-scoped):

| Fixture | Returns |
| --- | --- |
| `fsm_builder` | `FSMArtifactBuilder()` (empty) |
| `workflow_builder` | `WorkflowArtifactBuilder()` (empty) |
| `agent_builder` | `AgentArtifactBuilder()` (empty) |
| `populated_fsm_builder` | `FSMArtifactBuilder` with the states and transitions of the shape below |
| `meta_config` | `MetaBuilderConfig` with test values (shape below) |
| `offline_llm` | `None`; monkeypatches `fsm_llm.llm.providers.litellm.completion` (core's send binding, which every meta-builder call goes through) to raise at once. Apply with `@pytest.mark.usefixtures("offline_llm")` |

Also in `conftest.py`: `ScriptedMetaLLM` (class, contract in its docstring) and `SCRIPTED_REPLY` (its default collect reply, ending with the build sentence).

Helper in `test_tools.py`:

- `_make_call(tool_name: str, **kwargs) -> ToolCall`: returns `ToolCall(tool_name=tool_name, parameters=kwargs)` for `registry.execute(...)`.

## Data shapes

- `populated_fsm_builder`: `set_overview("GreetingBot", "A simple greeting bot", persona="Friendly assistant")`; states added as `add_state(state_id, description, purpose, ...)`: `greeting`, `ask_name` (with `extraction_instructions` and `response_instructions`), `farewell`; transitions `greeting -> ask_name` and `ask_name -> farewell`, the second with `conditions=[{"description": "Name is set", "logic": {"has_context": "user_name"}}]`. `validate_complete()` returns `[]`. Many tests assert exact strings from it ("GreetingBot", "States (3)", "-> ask_name", "Persona:").
- `meta_config`: `MetaBuilderConfig(model="gpt-4o-mini", temperature=0.5, max_tokens=1000, max_turns=20)`. No test in the directory requests this fixture at present (`agent.meta_config` in `test_agent.py` is the agent attribute, not the fixture).
- `ToolCall` (from `fsm_llm.tools`): `tool_name` plus a `parameters` dict. Tool results are read through `result.success` and `result.result`.

## Invariants and constraints

Behavior pinned by the tests:


Builders:
- First `add_state`/`add_step` auto-sets the initial state/step and returns an "Auto-set" warning (FSM). Duplicate state id overwrites with an "already exists" warning. Empty id raises `BuilderError` matching "empty".
- `remove_state` clears `initial_state` if it was removed and strips transitions pointing at it; returns `False` for unknown ids. `remove_step` also strips transitions.
- `add_transition` raises `BuilderError` "not found" if source or target is missing; default priority is `MetaDefaults.DEFAULT_PRIORITY` (100). Self-transitions allowed.
- `update_state`: unknown fields give an "Ignoring" warning; `None` is rejected with a warning and the old value kept; non-strings are converted with a warning (`42` becomes `"42"`); unknown state raises "not found".
- `FSMArtifactBuilder.to_dict()` sets `version == "4.4"` (the default, `SCHEMA_VERSION_DEFAULT`) and must load as `FSMDefinition(**d)`.
- `validate_complete()` reports missing name, unreachable (orphan) states, and transitions to nonexistent states.
- `get_summary(level)` levels: `minimal` < `standard` <= `full`; default equals `full`; only `full` includes `extraction:`; `minimal` on an empty FSM builder contains "none yet". Headers: "FSM Builder Status", "Workflow Builder Status", "Agent Builder Status".
- `WorkflowArtifactBuilder(targets)` holds `{id, run, reads}` steps: an empty or repeated id, the id `done` (the closing step), an empty `run` and a `reads` that is not `input` or an earlier step raise `BuilderError`; `to_dict()` is the compiled executable document and `validate_complete()` the real check of it (an id off the allow-list is an error). `AgentArtifactBuilder(bases, lookup)` holds a name, a base, a task text with `{{request}}` and option defaults; an option the base lacks is an error of the check. The conftest has `new_workflow_builder()`, `new_agent_builder()`.

Tools:
- Tool errors are returned as text: `result.success` stays `True` and `"Error"` is in `result.result` (bad transition, invalid agent type).
- `create_builder_tools(builder, artifact_type)` raises `TypeError` on a builder/type mismatch.

Definitions and exceptions:
- `MetaBuilderConfig` defaults: `temperature 0.7`, `max_tokens 4096`, `max_turns 50`; `max_iterations` is the inherited `AgentConfig` field (default 10, accepted, unread); `build_max_iterations`, `build_timeout_seconds`, `build_temperature` and `output_path` raise `ValidationError` (`extra="forbid"`). `max_turns=0` raises "max_turns must be at least 1". Temperature must be in 0.0-2.0, `max_tokens >= 1`.
- `BuildProgress.is_complete` is false when `total_required == 0`.
- `BuilderError.action`, `MetaValidationError.errors` (default `[]`), `OutputError.path`; each subclasses `MetaBuilderError`.

Agent:
- `send` before `start` raises "not been started"; second `start` raises "already been started"; `send` after completion raises "already completed"; reaching `max_turns` raises "Maximum turns"; `get_result` before completion raises "not complete".
- `_TYPE_ALIASES` (module constant) orders longer aliases first ("finite state machine" before "state machine", "data pipeline" before "pipeline"). Unknown text defaults to `ArtifactType.FSM`.
- `_is_build_trigger` accepts "build it", "go", "done", "approve", "yes", "lgtm"; build phrases match on word boundaries and a governing negation ("don't build it yet") blocks them; a switch word plus a build phrase reclassifies first; `start(msg)` never builds.
- `_is_schema_echo` flags JSON-schema-shaped specs; `run` raises `MetaValidationError` matching "JSON schema" on an echo (DECISION plan_2026-05-30_26c9510a/D-001, marked STALE); any wrong-typed or null field of a build reply is a `MALFORMED` build (`send`: failed-build reply with one error per field; `run`: `MetaValidationError(errors=...)`).
- A build-call outage raises `BuilderError` from `run`, chained from core's `LLMResponseError`, which chains the provider exception; an empty model answer is an invalid build, not an error (DECISION plan-2026-07-20T040150-876e7164/D-006, marked STALE). From `send` the outage keeps the session open with the failed-build reply. A collect-reply outage returns the canned reply ending with `META_BUILD_PROMPT`.
- Every collect reply `start`/`send` return ends with "Say 'build it' when you're ready." exactly once (appended when the model drops it; quote and case variants count as present).
- Workflow and agent request: `build_response_format(type, targets)` puts the ids of the allow-list in the enum of `run` (workflow) or `extends` (agent), and the enum survives into `response_format` and litellm's Ollama `format` (DECISION plan-2026-09-24T091842-c1d5bfbc/D-010); the prompt lists each target with its input.
- A low-confidence, fallback (`unknown`) or failed reclassification keeps the previous artifact type.
- `_result_from(data)` with no build gives `success is False`, `is_valid is False`; with a valid build, `final_context` has `artifact_json` and `artifact_type` ("fsm").
- `get_internal_state()` keys the monitor reads (`phase`, `turn_count`, `is_complete`, `started`, `message_count`, `artifact_type`, `builder_progress`, `builder_summary`, `artifact_preview`, `validation_errors`, `is_valid`) come from the conversation context.
- `save_artifact` writes to the resolved path (`..` segments collapsed); it does not confine the path.
- `fsm_llm.agents` exports `MetaBuilderAgent`, the builders, `ArtifactType`, `MetaBuilderConfig`, `MetaBuilderResult`, `MetaBuilderError`, `create_builder_tools`, `create_fsm_tools`, `__version__`.

## Dependencies

- Internal: `fsm_llm.agents` (modules listed in Scope), `fsm_llm.core.definitions` (`FSMDefinition`, `CompletionRequest`, `CompletionResponse`, request models), `fsm_llm.llm.LLMInterface`, core `API`.
- External: `pytest`; `litellm` only for `litellm.llms.ollama.chat.transformation.OllamaChatConfig` in `TestWorkflowStepTypeEnum` (the meta-builder itself never imports litellm).

## Failure modes

- A litellm upgrade that moves `OllamaChatConfig` or changes `map_openai_params` breaks `test_enum_reaches_response_format_and_ollama_format`.
- Every meta-builder call goes through `fsm_llm.llm.providers.litellm.completion`, a name bound at import, so patching `litellm.completion` reaches nothing; patch `fsm_llm.llm.providers.litellm.completion` or inject `ScriptedMetaLLM`.
- An exhausted `ScriptedMetaLLM.builds` queue raises `IndexError`: a test that sees it made a build call it did not expect.
- Changing `populated_fsm_builder` breaks many exact-string assertions.

## Working here

- Run: `.venv/bin/python -m pytest tests/test_fsm_llm_meta/ -q` from the repo root.
- Use the conftest fixtures instead of building builders inline; for new tool tests use `_make_call` in `test_tools.py`.
- Inject `ScriptedMetaLLM` with `llm_interface=` (or patch `fsm_llm.llm.providers.litellm.completion`); do not add tests that need a live provider (`test_live_build.py` is the one opt-in exception: `real_llm`, skipped unless `FSM_LLM_LIVE_BUILD_MODEL` is set).
- Read the DECISION notes in `TestSchemaEchoRejection`, `TestLlmCallProviderFailure`, `TestWorkflowStepTypeEnum` and the D-0xx references of plan 944e2692 in `test_meta_fsm.py`, `test_meta_conversation.py` before changing the behavior they pin.
- No document states this suite's test count; measure it with `.venv/bin/python -m pytest tests/test_fsm_llm_meta --collect-only -q | tail -1`.
