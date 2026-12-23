# fsm_llm.monitor.instance_manager

Path: `src/fsm_llm/monitor/instance_manager`
Purpose: `InstanceManager`, the dashboard's in-process manager of launched FSM instances (each an `fsm_llm.API`), agent instances (each an agent run in a daemon thread) and Steps pipeline runs (an FSM driven in a daemon thread), with event collection, snapshots, usage totals and lifecycle.

## Scope

- Here: launch, control and query of FSM, agent and pipeline-run instances; observer handlers; conversation snapshots; preset reading; construction of the executable registry and of the data-only role catalog.
- Not here: HTTP routes and the WebSocket (`monitor/server/`), event buffering and redaction (`monitor/collector.py`), request and config models (`monitor/definitions.py`), bounds and event names (`monitor/constants.py`), monitor exceptions (`monitor/exceptions.py`), the Steps compile, read-back and tool rules (`monitor/pipeline.py`), the FSM engine (`fsm_llm` core), agent implementations (`fsm_llm.agents`).
- Context: this is a package of the `fsm_llm.monitor` subpackage (the FastAPI dashboard, extra `monitor`). `monitor/server/` calls into it and it never imports `server`.

## Architecture

`InstanceManager(SnapshotsMixin, FsmMixin, AgentsMixin, LifecycleMixin, PipelineMixin)` in `manager.py`. Each mixin inherits `_InstanceSurface` (`surface.py`), which declares shared attributes and methods under `TYPE_CHECKING` only.

```mermaid
flowchart TD
    LF[FsmMixin.launch_fsm] --> R[_resolve_fsm_data: library name, raw JSON or preset id]
    R --> B[_build_api: API.from_definition with roles, targets, synthesis options]
    B --> RF[FsmMixin._register_fsm: handlers on instance collector + global collector]
    LA[AgentsMixin.launch_agent] --> C[_agent_catalog: rows + registry in one lock scope]
    C --> V[match id against launchable rows, stub tools, roles, capacity]
    V --> REG
    LP[PipelineMixin.run_pipeline] --> RP[read_pipeline gate, pipeline_targets, API.from_definition]
    RP --> RF
    RF --> REG[LifecycleMixin._register_instance]
    REG --> MR[_make_room: evict oldest finished, outside _lock]
    MR --> INS[one _lock scope: capacity check + insert]
    INS --> T[agent: daemon thread _run_agent -> create_agent -> agent.run]
    INS --> T2[pipeline: daemon thread _run_pipeline -> run_until_terminal]
```

```mermaid
stateDiagram-v2
    state "FSM instance" as F {
        [*] --> running
        running --> completed: every started conversation ended
        completed --> running: start_conversation
    }
    state "Agent instance" as A {
        [*] --> a_running
        a_running --> a_completed: result.success
        a_running --> a_failed: not success or exception
        a_running --> cancelling: cancel_agent
        cancelling --> cancelled: thread ends
    }
    state "Pipeline run (PipelineRun.status)" as P {
        [*] --> p_running
        p_running --> p_completed: ended in state done
        p_running --> p_failed: other state or error
        p_running --> p_stopped: RunBudgetExceededError
        p_running --> p_cancelled: cancel flag read between steps
    }
```

The instance status of a pipeline run follows `_INSTANCE_STATUS`: `completed`, `failed`, `stopped` becomes `failed`, `cancelled`.

## Key files

| File | Role | Notes |
| --- | --- | --- |
| `__init__.py` | Facade with a static `__all__` | Re-exports only; never a patch target |
| `manager.py` | Shell: constructor, `attach_*`, loguru sink, `close`, `_successor`, queries, metrics and usage, typed getters, event recorders | `_lock` is an `RLock`; `_catalog_lock` is a leaf `Lock` |
| `fsm.py` | `FsmMixin`; module helpers `_build_api`, `_refusal`, `_synthesis_of`, `_unresolved_refusal`, `_step_on`; `_register_fsm` is shared with the pipeline run | Lazy import of `fsm_llm.synthesis` inside `_synthesis_of` |
| `pipeline.py` | `PipelineMixin`: `save_pipeline`, `open_pipeline`, `run_pipeline`, `pipeline_status`, `cancel_pipeline`; the run thread `_run_pipeline`, `_copy_progress`, `_run_of` | Compile, read-back and tool rules are `monitor/pipeline.py`'s; module docstring is the interface contract; `_SAVE_LOCK` serializes the check and write of a save |
| `agent.py` | `AgentsMixin`; launchable rule `_launchable`, `_NOT_LAUNCHABLE = {"orchestrator"}`, `_agent_row`, `_stub_registry`, `RunResult` readers | |
| `lifecycle.py` | `LifecycleMixin`: `_register_instance`, `end_instance`, `_teardown`, `_make_room`, `_check_instance_room`, `_close_fsm_api` | |
| `snapshots.py` | `snapshot_from_api`, `SnapshotsMixin`: conversation queries, ended cache (max 1000), activity list | |
| `handlers.py` | `_MonitorHandler(BaseHandler)`, `register_monitor_handlers`, `unregister_monitor_handlers`, `monitor_handlers_on`, agent handler builders | Imports only `managed` from this package |
| `managed.py` | `ManagedFSM`, `ManagedAgent`, `PipelineRun`, `ManagedInstance` union, `_new_instance_id`, `api_usage`, `catalog_usage` | Imports no other module of the package |
| `examples.py` | `find_examples_dir`, `validate_preset_id`, `read_json_file`, `load_preset_json` | Reads `Path(__file__).resolve().parents[4]`: depth-sensitive |
| `registry.py` | `build_executable_registry(executables=(), library=None, *, prog="fsm-llm-monitor")` | Shared by `monitor/__main__.py` and a manager that has no attached registry |
| `roles.py` | `build_role_catalog`, `RoleConnectionError`, `role_error_text`, `missing_catalog_text`, `first_catalog_need` | Data-only catalog: lazy `LiteLLMInterface` factories, stub tools, approvals of mode `none` only |
| `surface.py` | `_InstanceSurface` | mypy declarations only, no runtime behavior |

## Public interface

`__all__`: `InstanceManager`, `ManagedAgent`, `ManagedFSM`, `ManagedInstance`, `find_examples_dir`, `load_preset_json`, `monitor_handlers_on`, `read_json_file`, `register_monitor_handlers`, `snapshot_from_api`, `unregister_monitor_handlers`, `validate_preset_id`. `PipelineRun`, `build_executable_registry` and `build_role_catalog` are imported from their modules.

`InstanceManager(config: MonitorConfig | None = None)`; raises `MonitorInitializationError` if the loguru sink cannot be added.

FSM:
- `launch_fsm(preset_id=None, fsm_json=None, model=None, temperature=0.5, label="", library_name=None) -> ManagedFSM`. `library_name` beside another source is a `ValueError`; no source is a `ValueError`; `library_name` with no library is `LibraryNotConfiguredError`. Without `library_name`, `fsm_json` wins over `preset_id` as the definition.
- `start_conversation(instance_id, initial_context=None) -> tuple[str, str]` (conversation id, greeting).
- `send_message(instance_id, conversation_id, message) -> {"response", "current_state", "is_terminal"}`; runs under `message_source(MessageSource.REMOTE_CLIENT)`; a terminal conversation is cached and ended (a failure to end is logged at DEBUG).
- `end_conversation(instance_id, conversation_id) -> None`: `KeyError` for an unknown conversation, no-op if already ended, `ConversationEndingError` if another caller is ending it.
- `get_fsm_conversations(instance_id) -> list[ConversationSnapshot]` (live, else ended cache).

Agents:
- `launch_agent(agent_type="react", task="", tools_config=None, model=None, max_iterations=10, timeout_seconds=120.0, label="") -> ManagedAgent`. `ValueError` for limits outside the `LaunchAgentRequest` bounds, an id that is not a launchable row, missing tools for a `needs_tools` row, or a role that needs a catalog when none is attached; `MonitorCapacityError` at capacity.
- `cancel_agent(instance_id) -> bool` (False if finished or already cancelling).
- `get_agent_status(instance_id)`, `get_agent_result(instance_id)`, `agent_progress(instance_id)` (status, live fields while running, `log_entries` count without copying the log).
- `agent_types() -> list[dict]`, `agent_preview(agent_type) -> dict | None` (`KeyError` if the id is not listed).
- `executable_registry()` (may load: call from a worker thread), `reload_executables()`, `library_reserved_ids()`.

Steps pipelines (need a library, else `LibraryNotConfiguredError`; both read the registry, so call from a worker thread):
- `save_pipeline(name, description, cards) -> {name, presets, warnings}` (`ValueError` 400, `LibraryError` code `exists` 409). Compiles, checks tool steps against `self.tools`, checks each preset and `check_fsm(fsm, inputs=("request",))`, then saves presets and the FSM and calls `reload_executables()`. A stored name is replaced only when `read_pipeline` accepts it; a stored preset only when `is_tool_preset` says it is that step's.
- `open_pipeline(name) -> {name, description, cards}` (`ValueError` for a file the compiler did not write).
- `run_pipeline(library_name, request, *, model, seconds, max_tokens) -> ManagedFSM`: returns before any model call; source `pipeline:<name>`; builds one `LiteLLMInterface(max_tokens=...)` and `API.from_definition(fsm_data, llm_interface=..., targets=pipeline_targets(...))`; a daemon thread runs `run_until_terminal(max_steps=PIPELINE_MAX_STEPS, max_seconds=seconds * cards + PIPELINE_SLACK_SECONDS, dwell_steps=None, before_step=hook)` after `start_conversation({"request": request})`. `ValueError` 400 for a blank request, a file `read_pipeline` refuses or a target or tool that does not resolve, `ModelNotConfiguredError` without a model, `MonitorCapacityError` at the running-agents limit (a run counts as a running agent).
- `pipeline_status(instance_id) -> {instance_id, name, status, steps, answer, error, budget}` (`KeyError`; `TypeError` for an instance with no run); `answer` is the last step's answer when it is `ok`.
- `cancel_pipeline(instance_id) -> bool` (False when the run is not `running` or already flagged; the flag is read between steps).

Instances and queries:
- `end_instance(instance_id)` (`KeyError` unknown), `close()` (idempotent), `closed`.
- `list_instances(type_filter=None)`, `get_instance`, `get_instance_collector`, `get_metrics() -> MetricSnapshot`, `get_events(limit=50)`, `get_capabilities()`.
- `get_active_conversations`, `get_conversation_snapshot`, `get_all_conversation_snapshots(include_ended=True)`, `get_all_activity_snapshots(include_ended=True)`.

Attachments and properties:
- `attach_api(api)` (caller-owned API, one at a time, never closed here; `MonitorConnectionError` if handler registration fails), `attach_event_log(log)`, `attach_executables(registry)`, `attach_library(root)`, `attach_tools(registry)` (`TypeError` unless a `ToolRegistry`; the one caller is `monitor/__main__.py`), `attach_okf(root)`, `attach_skills(root)`, `attach_roles(catalog)` (`TypeError` unless a `RoleCatalog`).
- Properties: `config` (settable), `dashboard_config` (settable), `dashboard_config_version`, `event_log`, `library`, `roles`, `tools`, `okf_root`, `skills_root`, `executables`, `global_collector`.

## Data shapes

- `ManagedFSM`: `instance_id`, `label`, `status`, `created_at`, `api`, `source` (preset id, `library:<name>`, `pipeline:<name>` or `custom`), `conversation_ids`, `ended_conversation_ids`, `ending_conversation_ids`, `synthesis`, `state_roles` (state id to role name), `roles` (catalog at launch time or None), `run` (`PipelineRun` or None).
- `PipelineRun` (dataclass in `managed.py`): `name`, `steps` (`{id, status, reason, answer}` per card; `pending`, `running`, `ok`, `failed`, `aborted`), `status` (`running`, `completed`, `failed`, `cancelled`, `stopped`), `error`, `budget`, `cancel` (an Event), `thread`. Written under `_lock`, read by copy.
- `ManagedAgent`: `instance_id`, `label`, `status`, `created_at`, `agent_type`, `task`, `thread`, `cancel_event`, `max_iterations`, `result` (a core `RunResult`), `error`, `conversation_log` guarded by `_conv_lock`.
- Instance ids: first 12 characters of a uuid4 string.
- Agent row (`agent_types`): `{id, name, library, launchable, needs_tools, takes_tools, tool_names, drawable, needs_roles}`.
- Agent result fields come from `RunResult`: `answer`, `success`, `reason`, `detail["stop_reason"]`; with `detail["trace"]` also `total_iterations` (from `detail["iterations_used"]`) and `tools_used` (name plus redacted parameters). `get_agent_result` adds `final_context = redact_context(result.outputs)`.

## Invariants and constraints

- `_lock` guards `_instances`, the ended cache, attachments, agent status and every `PipelineRun` write. `_catalog_lock` guards the registry and agent rows and is never held together with `_lock`.
- LLM calls, `api.end_conversation`, evictions, thread joins and usage meter reads run outside `_lock`.
- `_register_instance` does the capacity checks and the insert in one `_lock` scope (a pipeline run is also checked with `_check_agent_capacity`); eviction stays outside, retried at most `MAX_ROOM_ATTEMPTS` (3) times. Everything that can fail on validation happens before `_register_instance`, so a bad request never evicts a finished instance.
- `_finish_conversation` checks and claims the id in one `_lock` scope; the claim is released in a `finally`. A `HandlerExecutionError` raised after the core teardown still marks the conversation ended and is re-raised.
- `_close_fsm_api` caches live conversations and calls `api.close()` before `unregister_monitor_handlers`. Do not swap: END events would be lost.
- `launch_agent` and `run_pipeline` start the thread before publishing it as `managed.thread` / `run.thread`; a failed `thread.start()` removes the registered instance (`launch_agent` pops it directly, `run_pipeline` calls `end_instance`). A published dead agent thread is read as a finished agent by `_reconcile_agent` and `cancel_agent`.
- A launch and its run thread use the same registry object read once by `_agent_catalog`.
- Agent ids are matched exactly against launchable rows. Launchable: `kind == "pattern"`, `contract.inputs == ["task"]`, `requires.callables` subset of `{"tools"}`, not `Capability.CONVERSATIONAL`, not in `_NOT_LAUNCHABLE`, not applying a host tool, and every listed tool name valid. A library row is launchable only with no tools and never `takes_tools`.
- `create_agent` receives `model`, `max_iterations`, `timeout_seconds`, `handlers`, `registry`, plus `tools` (stubs) and `roles` only when due. No approver, no `initial_context`, no `llm_interface`.
- The `tools` passed are stubs: one per tool name the pattern file lists, overridden or extended by the launch form's `tools_config`. An agent can still hold a tool that is not a stub: `reasoning_react` adds a real `reason` tool (`fsm_llm/agents/reasoning_tool.py`) that runs `reasoning.solve` with model calls, unless the registry it was given already has a tool named `reason`.
- The form task is rendered through `contract.input_templates["task"]` only when that template has exactly one placeholder; `ManagedAgent.task` keeps the typed text.
- FSM targets and synthesis come from operator configuration only, never from a request. With a `synthesis` registry, `_build_api` starts from `synthesis.api_options()`, so `targets=` (the synthesis registry itself) and `tools=` are passed on the first attempt. Without one, `targets=` (the executable registry) is added only after a `MissingExecutorError` for kind `call` and only with `--library` or attached executables; then `_unresolved_refusal` refuses by name a `call` target the registry answers with no frame (a `ValueError`; a Steps tool preset gets the text that sends the user to the Builder's Steps mode). A `synthesize` state is loaded as `call` states, so with attached executables and no library it launches on this retry, with no synthesis registry or synthesis tools; with neither a library nor attached executables it is refused.
- An instance with no `synthesis` registry runs `finish_calls` after the start and after each message. An instance with one never runs `finish_calls` and gets no driving after the start; only `send_message` drives it, through `_step_on` after `api.converse`.
- `_synthesis_of` returns a registry only with a library and a definition that has a `synthesize` state: library at `<library>/synthesis`, `max_synthesis_seconds=SYNTHESIS_MAX_SECONDS` (90), no reviewer, no simulator.
- A pipeline run is registered with no role catalog and no synthesis; its tools come only from the operator source `self.tools` through `pipeline_targets`. The step hook runs on the run thread between steps: it raises the private `_Cancelled` when `run.cancel` is set, else `_copy_progress`. `_copy_progress` reads the root only when `api.get_stack_depth(...) == 1` and takes `step_<n>_result` records with status `ok`, `failed` or `aborted`.
- Handlers are observe-only (`execute` returns `{}`). State names reach `execute` through the `_HANDLER_STATES` ContextVar, because core passes them only to `should_execute` and a timed handler runs on a worker thread. Do not replace it with `threading.local`.
- Handler registration is idempotent per (api, collector). Core has no unregister, so unregister sets `active = False`. Priority is `MONITOR_HANDLER_PRIORITY` (9999); agent context-capture handlers use 9998.
- `snapshot_from_api` defaults to `show_internal_keys=False` (fail closed). Redaction goes through `collector.redact_context`; the `_cut_off` record is read from the raw context before redaction.
- Usage is read through `usage()` only, never `reset_usage()`, de-duplicated by `id()` of the interface. `attach_roles` keeps replaced catalogs (up to `MAX_RETIRED_ROLE_CATALOGS`, 16) and reads them live; do not fold a replaced catalog at the swap.
- The `config` setter registers the new log sink before removing the old one and assigns `_config` last; a closed manager gets no sink.
- `_successor()` carries config, event log, library, role catalog, operator tools, knowledge roots, dashboard config and an attached (not self-built) registry. Instances and the attached API are not carried.
- `attach_library` drops a self-built registry; a registry given to `attach_executables` is never dropped.
- `roles.py`: an `api_key_env` variable is read at the first use of its connection, never at build time.

## Dependencies

- `fsm_llm`: `API`, `LLMUsage`, `RoleCatalog`, `HandlerTiming`, `LiteLLMInterface`.
- `fsm_llm.handlers`: `BaseHandler`, `HandlerExecutionError`.
- `fsm_llm.llm`: `resolve_model`; `fsm_llm.llm.usage.add_usage`.
- `fsm_llm.agents`: `create_agent`, `ToolDefinition`, `ToolRegistry`, `agents.host_tools.applies_host_tools`.
- `fsm_llm.engine.executables` and `engine.executables.directory`: registry types and loading; `engine.api.chat_calls.finish_calls`.
- `fsm_llm.core`: `fsm_library` (`load_fsm`, `save_fsm`, `LibraryError`), `executable_library` (`executables_path`, `load_executable_doc`, `save_executable`), `results.RunResult`, `codes` (`MessageSource`, `message_source`), `definitions` (`MissingExecutorError`, `RunBudgetExceededError`, `CONTEXT_KEY_CUT_OFF`, `executable`, `executable_instance`, `role`), `verify.check.check_fsm`, `verify.role_file.read_role_file`.
- `fsm_llm.meta.builders.executables`: `default_registry` (in `registry.py`), `answer_key` (in `pipeline.py`).
- `fsm_llm.synthesis` (lazy), `fsm_llm.policy.HumanInTheLoop`, `fsm_llm.tools`, `fsm_llm.runtime.EventLog`, `fsm_llm.fileio`, `fsm_llm.security`, `fsm_llm.text`, `fsm_llm.logging`, `fsm_llm.constants`.
- Sibling monitor modules: `..collector`, `..constants`, `..definitions`, `..exceptions`, `..pipeline` (used by `fsm.py` and `pipeline.py`).
- External: pydantic (`TypeAdapter` for agent limit checks), loguru (log sink).

## Failure modes

- Unknown instance id: `KeyError`; wrong instance type: `TypeError`.
- No model configured: `resolve_model` raises `ModelNotConfiguredError`.
- State kind or role the monitor cannot serve: `ValueError` with dashboard wording from `fsm._refusal` or `roles.role_error_text`. Do not pass core's Python-oriented message through.
- Capacity: `MonitorCapacityError`; an FSM refused here has its just-built API closed.
- Concurrent end of one conversation: `ConversationEndingError`.
- A Steps run: `RunBudgetExceededError` ends it `stopped` with the budget named, a cancel `cancelled`, an end in a state other than `done` or any other error `failed` (error text capped at `PIPELINE_ERROR_CHARS`, 1000); a step in flight at the end is marked `aborted` with the run status as its reason. A tool that never returns keeps the thread alive past the run's end (no interrupt); `end_instance` sets the cancel flag and joins for 1.5 s.
- Agent run raising: status `failed`, `error` set to the first 1000 characters, `agent_failed` event at level ERROR (no event if it was cancelled).
- No mid-run agent cancellation: `end_instance` joins the thread for 1.5 s and logs a warning if it is still alive; `close` does not join.
- `snapshot_from_api` returns `None` on any exception (logged at DEBUG).
- Presets: no `examples/` directory or no such `.json` file raises `FileNotFoundError`; an id that escapes the directory raises `ValueError`.
- Role file problems: `ValueError` starting with `role file:`; an unset `api_key_env` variable raises `RoleConnectionError` from the connection factory and logs one WARNING.

## Working here

- Put a method in the mixin that owns its topic; if it calls a method another mixin or the shell defines, declare that method in `surface.py`.
- Mixins, helpers and `surface.py` must not import `manager.py`, and no module here may import `fsm_llm.monitor.server` (contracts `monitor-instance-manager-mixins-do-not-import-the-shell` and `monitor-instance-manager-imports-no-server` in `.importlinter`; every module of this package except `manager.py` must be in both source lists, `pipeline.py` and `registry.py` included). `tests/test_fsm_llm_monitor/test_instance_manager_contracts.py` holds the coverage; check with `make lint-imports`.
- Import private names from their defining module. A test patch aims at the module that performs the lookup, for example `fsm_llm.monitor.instance_manager.lifecycle.logger` or `...agent.create_agent`, never the package.
- Moving `examples.py` to another depth requires changing `parents[4]`; a wrong depth is silent (no presets). `TestFindExamplesDir` in `tests/test_fsm_llm_monitor/test_instance_manager.py` pins it.
- Keep both classes of `managed.py` and their base in one module.
- Anything from a context or trace that reaches the dashboard goes through `redact_context`.
- Read the comments beside the code before editing next to them; they state what not to do.
- Keep `__init__.__all__` a single static list.
- Tests: `.venv/bin/python -m pytest tests/test_fsm_llm_monitor/` (notably `test_instance_manager.py`, `test_instance_concurrency.py`, `test_lifecycle_remainders.py`, `test_agent_launch.py`, `test_agent_types.py`, `test_usage_metrics.py`, `test_roles_wiring.py`, `test_library_synthesis.py`, `test_pipeline_run.py`, `test_pipeline_targets.py`, `test_pipeline_routes.py`). Lint and types: `make lint`, `make type-check`.
