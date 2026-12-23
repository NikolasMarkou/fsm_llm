# fsm_llm.monitor

Path: `src/fsm_llm/monitor`
Purpose: FastAPI web dashboard (REST, WebSocket, framework-free JS page) that launches, observes and drives FSM-LLM FSMs and agents, with optional OpenTelemetry span export.

## Scope

- Subpackage of the `llm-fsm` distribution, imported by name (`fsm_llm.monitor`), never by `import fsm_llm`. Version comes from `fsm_llm.__version__`.
- Extras: `monitor` (fastapi, uvicorn, jinja2) is needed to import the package; `otel` is needed only to construct `OTELExporter`.
- Console script `fsm-llm-monitor = fsm_llm.monitor.__main__:main_cli`. Package data `static/**/*` and `templates/*`.
- Not here: the FSM engine (core `fsm_llm`), agent implementations (`fsm_llm.agents`), the design session logic (`fsm_llm.meta.design`), OKF and Skills file rules (`fsm_llm.okf`, `fsm_llm.skills`), the event log format (`fsm_llm.runtime`).

## Architecture

```mermaid
flowchart TD
    CLI[__main__.main_cli] -->|preflight flags, configure, attach| Server
    Browser[templates/index.html + static/] -->|/api/... REST| Server[server/ FastAPI app]
    Server -->|/ws push every refresh_interval| Browser
    Server --> IM[instance_manager/ InstanceManager]
    Server --> EL[eventlog.py read only]
    Server --> KN[knowledge.py read and write]
    KN --> OKF[fsm_llm.okf]
    KN --> SK[fsm_llm.skills]
    IM --> FSM[ManagedFSM: one API per instance]
    IM --> AG[ManagedAgent: daemon thread, create_agent + run]
    FSM -->|observer handlers| COL[collector.py EventCollector: per instance + global]
    AG -->|observer handlers| COL
    LOG[loguru sink] --> COL
    COL --> Server
    OTEL[otel.py OTELExporter] -. wraps record_event .-> COL
```

How the parts connect:

- `server/` is the only HTTP layer. It reaches running state through `server.get_manager()`, which returns the one `InstanceManager`.
- `eventlog.py` is a module of read-only functions over an `EventLog`; it keeps two module-level caches (usage folds, run rows) under a lock, keyed by log root and id and validated by file mtime and size.
- `knowledge.py` is a module of functions with no routes and no state of its own. It reads OKF bundles and skills folders and also creates, saves and deletes their files, through the writers of `fsm_llm.okf` and `fsm_llm.skills`.
- `instance_manager/` owns instances and everything attached at startup (event log, library root, executable registry, role catalog, OKF and Skills roots). It imports no `server` module (import contract).
- `static/` talks to the server only over `/api/...` and `/ws`. `templates/index.html` supplies the page shell, its static element ids and much of the `data-action` markup. `static/pages/` also create markup and ids at runtime (for example `conv-chat-log` in `conversations.js`, `custom-panels` in `dashboard.js`, the Knowledge editor ids in `knowledge.js`), so not every id a module looks up is in the template.

## Key files

| Path | Role | Notes |
| --- | --- | --- |
| `__init__.py` | Public exports, one static `__all__` | Imports `server`, so importing the package needs the `monitor` extra |
| `__main__.py` | CLI | Order: parse, `--version`/`--info`, `_preflight` (env file, directory flags, executable registry, role file, operator tools of `--tools`), import server, `enable_library_logging()`, `_configure`, `_attach`, `_serve` (`uvicorn.Server`, not `uvicorn.run`, so Ctrl-C exits 130) |
| `collector.py` | `EventCollector`, `redact_context` | One lock, bounded deques; cursor readers for `/ws`; the one dashboard redaction path |
| `constants.py` | Event names, defaults, bounds, `LOG_LEVELS`, `DEFAULT_TRUSTED_HOSTS`, handler name and priority 9999 | Request and buffer limits live here |
| `definitions.py` | Pydantic models for events, snapshots, config and the request bodies of every route group (launch, library, pipeline, builder, knowledge); `model_to_dict` | Models with a `role` or `roles` field omit the key when empty |
| `eventlog.py` | `list_logs`, `timeline`, `runs` | Never appends, forks, resumes or prunes; shows shape fields, names and counts only |
| `exceptions.py` | `MonitorError(FSMError)` and subclasses | `ConversationEndingError` subclasses core `ConversationBusyError`; it and `LibraryNotConfiguredError` are not in the package `__all__` |
| `knowledge.py` | Replies of the Knowledge routes: list, view, validate, save, create, delete | Delegates file rules and writes to `fsm_llm.okf` / `fsm_llm.skills`; makes a missing configured root on the first create; bounded diff with `difflib` |
| `pipeline.py` | The Steps mode of the Builder, pure over the registry: `TOOL_AGENTS`, `load_tools`, `catalog`, `compile_pipeline`, `read_pipeline`, `tool_preset`, `preset_policy`, `check_preset`, `pipeline_targets`, `unresolved_targets` | Interface contract in its module docstring. The one place operator tools meet a model, under the comments beside `check_preset` and `pipeline_targets`; `load_tools` EXECUTES the files of `--tools` |
| `otel.py` | `OTELExporter` | Own `TracerProvider`, never registered globally; fixed span names, ids in attributes |
| `__version__.py` | Re-export of `fsm_llm.__version__` | |
| `server/` | `app`, `configure`, `get_manager`, middleware, routes, `/ws`, builder sessions | Route modules: `routes_monitoring`, `routes_fsm`, `routes_agent`, `routes_visualize`, `routes_builder`, `routes_knowledge`, then `websocket`; import order is route match order |
| `instance_manager/` | `InstanceManager` (shell `manager.py` plus mixins in `fsm`, `agent`, `lifecycle`, `snapshots`, `pipeline`), `registry`, `roles`, `examples`, `handlers`, `managed`, `surface` | Also builds the executable registry and the data-only role catalog for the CLI; `__main__._attach` gives the manager everything through `_attach_all` |
| `static/` | `app.js`, `style.css`, `pages/`, `services/`, `utils/` | ES modules, no build step; `utils/` imports only `utils/`, pages never import `app.js` |
| `templates/index.html` | The one HTML page, served at `/` | No Jinja variables; loads `/static/style.css` and `/static/app.js`. Page divs `page-dashboard`, `-control`, `-visualizer`, `-logs`, `-builder`, `-knowledge`, `-settings`; launch modal, shortcuts overlay, Knowledge confirm, API key modal, mobile nav |

## Public interface

`fsm_llm.monitor.__all__`: `__version__`, `EventCollector`, `InstanceManager`, `app`, `configure`, `OTELExporter`, `model_to_dict`; models `MonitorEvent`, `LogRecord`, `MetricSnapshot`, `ActivityItem`, `ConversationSnapshot`, `FSMSnapshot`, `RoleInfo`, `StateInfo`, `TransitionInfo`, `MonitorConfig`, `InstanceInfo`, `LaunchFSMRequest`, `StartConversationRequest`, `SendMessageRequest`, `EndConversationRequest`, `StubToolConfig`, `LaunchAgentRequest`, `DashboardConfig`, `DashboardPanel`, `DashboardAlert`; constants `DEFAULT_REFRESH_INTERVAL`, `DEFAULT_MAX_EVENTS`, `DEFAULT_MAX_LOG_LINES`, `DEFAULT_LOG_LEVEL`, the `EVENT_*` names, `MONITOR_HANDLER_NAME`, `MONITOR_HANDLER_PRIORITY`; exceptions `MonitorError`, `MonitorInitializationError`, `MetricCollectionError`, `MonitorConnectionError`, `MonitorCapacityError`.

### CLI

```bash
fsm-llm-monitor [--host 127.0.0.1] [--port 8420] [--api-key KEY] [--otel] [--no-browser]
    [--event-log DIR] [--library DIR] [--executables DIR] [--tools DIR] [--okf DIR] [--skills DIR]
    [--roles FILE] [--env-file PATH] [--version] [--info]
```

Also `python -m fsm_llm.monitor`. `--event-log`, `--library`, `--okf`, `--skills`: a path that exists and is not a directory is one stderr line and exit 1; a missing path starts. A bad `--roles` file is one stderr line and exit 1. `--tools DIR` EXECUTES the Python files of DIR at startup (trusted folders only): a DIR that does not exist or is a file is one stderr line and exit 1, a file that does not load is one `warning:` line and is skipped. A wildcard bind sets `trusted_hosts=["*"]`; another non-loopback host is added to the localhost list; a non-loopback bind without a key prints a warning. Exit codes: 0 ok, 1 failure, 130 Ctrl-C.

### Python

- `configure(*, manager=None, cors_origins=None, api_key=None, trusted_hosts=None) -> None`. `ValueError` for a blank `api_key`. Closes the previous manager unless it is the one being installed. The key is re-derived on every call (argument, else `FSM_LLM_MONITOR_API_KEY`, else none). Pass `cors_origins` before the first request (the CORS middleware is fixed then). Env lists `FSM_LLM_MONITOR_CORS_ORIGINS` and `FSM_LLM_MONITOR_TRUSTED_HOSTS` are read at import; the default trusted hosts are `localhost`, `127.0.0.1`, `::1`, `testserver`.
- `InstanceManager(config: MonitorConfig | None = None)`: `launch_fsm`, `start_conversation`, `send_message`, `end_conversation`, `launch_agent`, `cancel_agent`, `get_agent_status`, `get_agent_result`, `agent_types`, `agent_preview`, `end_instance`, `list_instances`, `get_metrics`, `close`, snapshot queries, and `attach_api`, `attach_event_log`, `attach_executables`, `attach_library`, `attach_okf`, `attach_skills`, `attach_roles`, `attach_tools` (takes a `ToolRegistry`, `TypeError` otherwise; the one caller is `InstanceManager._attach_all`, which `__main__._attach` calls with the registry loaded from `--tools`).
- Steps methods of `InstanceManager` (`instance_manager/pipeline.py`, `PipelineMixin`; they need an attached library, else `LibraryNotConfiguredError`): `save_pipeline(name, description, cards) -> {name, presets, warnings}`, `open_pipeline(name) -> {name, description, cards}`, `run_pipeline(library_name, request, *, model, seconds, max_tokens) -> ManagedFSM` (returns before any model call; a daemon thread drives the run), `pipeline_status(instance_id) -> {instance_id, name, status, steps, answer, error, budget}` and `cancel_pipeline(instance_id) -> bool`. A bad request is a `ValueError`; `run_pipeline` raises `MonitorCapacityError` at the running-agents limit.
- `EventCollector(max_events=1000, max_log_lines=5000)`: `record_event`, `record_log`, `get_events`, `get_logs(limit=0, level=None)`, `events_after(cursor, limit=50)`, `logs_after(cursor, limit=50)`, `get_metrics`, `resize`, `clear`, `cleanup`, `forget_conversations`, `create_loguru_sink`, `create_handler_callbacks(state_roles=None, fsm_id=None)`, `create_context_capture_callbacks(sink)`, static `snapshot_context`.
- `redact_context(data, drop_internal=True)` in `collector.py`.
- `OTELExporter(service_name="fsm-llm", exporter=None)`: `enable(collector)`, `disable()`, `shutdown()`, `is_enabled`, `active_conversations`. `ImportError` without opentelemetry.

### HTTP and WebSocket

| Group | Paths | Key needed when configured |
| --- | --- | --- |
| Page and health | `GET /`, `GET /health`, `GET /api/auth`, `/static/...`, `/openapi.json` | no |
| Reads without run data | `GET /api/metrics`, `GET /api/config`, `GET /api/dashboard/config`, `GET /api/info` | no |
| Agent catalog | `GET /api/capabilities`, `GET /api/agent/types`, `GET /api/agent/visualize` (library and executables ids, tool names, document text, role connection names) | yes |
| Visualize and presets | `POST /api/fsm/load`, `POST /api/fsm/visualize`, `GET /api/fsm/visualize/preset/{preset_id:path}`, `GET /api/presets`, `GET /api/preset/fsm/{preset_id:path}` | no |
| Observation | `/api/conversations`, `/api/activity`, `/api/events`, `/api/logs`, `/api/instances...`, `GET /api/eventlog`, `GET /api/eventlog/{id}`, `GET /api/runs` | yes |
| Settings writes | `POST /api/config`, `POST`/`DELETE /api/dashboard/config` | yes |
| FSM and library | `/api/fsm/launch`, `/api/fsm/{id}/start`, `/api/fsm/{id}/converse`, `/api/fsm/{id}/end`, `/api/fsm/{id}/conversations`, `/api/library...`, `/api/fsm/validate` | yes |
| Steps (Builder pipelines, all in `server/routes_fsm.py`; need `--library`, else 404) | `GET /api/pipeline/catalog`, `POST /api/pipeline` (save), `GET /api/pipeline/{name}` (open), `POST /api/pipeline/run`, `GET /api/pipeline/run/{instance_id}`, `POST /api/pipeline/run/{instance_id}/cancel` | yes |
| Agents | `/api/agent/launch`, `/api/agent/{id}/status`, `/api/agent/{id}/result`, `/api/agent/{id}/cancel` | yes |
| Builder | `/api/builder/start`, `send`, `command`, `progress/{id}`, `sessions`, `result/{id}`, `DELETE /api/builder/{id}` | yes |
| Knowledge | `/api/okf...`, `/api/skills...` | yes |
| Live push | `WS /ws` | yes: first message `{"type": "auth", "api_key": ...}` within 5 s |

A key is sent as `Authorization: Bearer <key>` or `X-API-Key`. `/ws` closes with 4401 (unauthorized) or 4403 (Host or Origin refused).

### Builder commands

`POST /api/builder/command` takes `{session_id, command, args}`. Commands (`server/design_wire.py`) with their arguments:

- `show`, `check`, `undo`, `redo` (none); `diff` (`a`, `b`, optional); `goto` (`number`).
- `fix` (exactly one of `numbers`, `all`, `run`); `try` (`messages`, `inputs`, both optional); `adopt` (`document`).
- `save` (`name`, `allow_invalid`, no `overwrite`): writes the current draft to the library. Only a name the session loaded or saved is replaced.
- `save_session` (`name`, optional): keeps the session and its versions in the library.

A command that cannot apply is a 200 with `reply_kind` `refused`. A refused reply may carry a `reason`:

- `invalid`: `save` of a draft with check errors, without `allow_invalid`.
- `exists`: `save` under a saved name this session does not own.
- `changed`: `save` over an owned entry that somebody else changed since it was loaded or saved.
- `bound`: `fix` with `run` when the last test run was stopped by the try's own time bound; no model call is made.

## Data shapes

- `MonitorEvent{event_type, timestamp, conversation_id, source_state, target_state, data, level, message}`. Event types are the `EVENT_*` values: `conversation_start`, `conversation_end`, `state_transition`, `pre_processing`, `post_processing`, `context_update`, `error`, `instance_launched`, `instance_destroyed`, `agent_started`, `agent_completed`, `agent_failed`, `agent_iteration`, `agent_cancelled`, `agent_tool_call`.
- `LogRecord{timestamp, level, message, module, function, line, conversation_id}`.
- `MetricSnapshot{timestamp, active_conversations, total_events, total_errors, total_transitions, events_per_type, states_visited, active_agents, total_agent_iterations, total_tool_calls, usage}`; `usage` is an `LLMUsage` or None.
- `MonitorConfig{refresh_interval=1.0 (0.5..60), max_events=1000, max_log_lines=5000 (both 10..100000), log_level="INFO", show_internal_keys=False, auto_scroll_logs=True, max_instances=200 (1..10000), max_running_agents=8 (1..256)}`, `extra="forbid"`.
- `ConversationSnapshot`: ids, state, `context_data`, `message_history`, `stack_depth`, last extraction/transition/response records, classification records, `cut_off`, `role`.
- `GET /api/library` rows (in `fsms` and `executables`) carry `editable` and `editable_reason`: whether a design session can edit that saved document, and why not. `GET /api/library/{name}` answers both fields too.
- Steps request bounds (`definitions.py`, `constants.py`): `PipelineCard{id, agent, task (at most PIPELINE_MAX_TASK_CHARS = 2000), tools}`, `SavePipelineRequest{name, description (at most 500), cards (1 to PIPELINE_MAX_CARDS = 20)}`, `RunPipelineRequest{name, request (1 to 20000 chars), model?, seconds (default 1800, at most 7200), max_tokens (default 4000, at most 100000)}`; all three are `extra="forbid"`, so a stray field is a 422. Run-wide: `PIPELINE_MAX_STEPS = 2000`, `PIPELINE_SLACK_SECONDS = 120`.
- `/ws` message: `{"type": "metrics", "data", "instances", "events"?, "logs"?, "agent_updates"?, "dashboard_config_version"?}`; events and logs at most 50 per tick.
- Error bodies are `{"detail": ...}`; a knowledge save or validate refused as `invalid` adds `issues`; FastAPI validation failures are 422 with a list in `detail`.

## Invariants and constraints

- Security: one strict CSP on every path (including `/api/docs` and `/redoc`, which therefore render blank); Host check on all requests; Origin check on unsafe methods and on `/ws`; body cap `MAX_REQUEST_BODY_BYTES` (1 MiB). The API key never goes into a URL; the page keeps it in `sessionStorage` or memory only.
- Redaction: anything shown from a context or trace goes through `collector.redact_context`, which uses `has_internal_prefix` and `is_forbidden_context_entry`. Never re-inline a key filter and never call `str(value)` before it. `show_internal_keys=True` still hides secret-looking entries.
- Operator-only inputs: library root, executable targets, synthesis, role catalog, operator tools, OKF and Skills roots come from CLI flags or `attach_*` calls. No request field may supply a root path, an allow-list, roles, a catalog or a tool source (a source-scan test holds it for the Steps request models and the `attach_tools` caller).
- Operator tools (`--tools`, plan 6790f902 D-003): the source is only the flag; a model reaches a tool only inside the configured `Agent` that a Steps Run builds for one step of a pipeline that `read_pipeline` accepts exactly, holding exactly the tools of its preset (each offered and not `requires_approval`). Only the Steps save route writes a tool preset (V7 against an allow-list built from the operator source); `POST /api/library`, the chat Builder and `fsm-llm-meta` keep the empty tool allow-list, and in the shared registry a tool preset is no frame. The monitor builds no approver, so a flagged tool is refused at save and at run. Do not add a path to run a tool preset from the shared registry.
- Knowledge files are written only through `fsm_llm.okf` and `fsm_llm.skills`. Editor text is the stored file exactly; saves carry `expected_digest` (null = exclusive create), deletes carry `digest`; a stale digest is a 409 and there is no overwrite path.
- The event log is read, never appended to, resumed, forked or pruned. Responses carry no blob, ref, prompt, reply or user text.
- Usage is read through `usage()` only; never call `reset_usage()`.
- Handlers are observe-only and return `{}`. Monitor objects and server import must not flip global loguru state; only `__main__` calls `enable_library_logging()`.
- Concurrency: `InstanceManager` uses an `RLock`; LLM calls run outside it; capacity check and insert share one lock scope. Slow route work goes to `asyncio.to_thread`, often under a timeout (120 s for LLM operations, 300 s for builder send and command); a timed-out thread keeps running. Some handlers still do synchronous work on the event loop. The `/ws` gather runs on its own 2-worker pool.
- Agents have no mid-run cancellation: cancel sets a flag, `end_instance` joins for 1.5 s. A Steps run is cancelled the same way: the flag is read between steps (`before_step` of `run_until_terminal`), a model call, tool call or orchestrator round in flight finishes, and a tool with no timeout holds its step until the per-step clock.
- Launchable agent ids come from the executable registry by one rule in `instance_manager/agent.py` and are matched exactly. Do not add a table of agent classes or ids.
- Stub tools are built only for an agent row that takes tools and has tools named by its file or supplied by the launch form. A row served from the library's `executables` folder never takes tools and is launchable only when it needs none. Not every tool of a launched agent is a stub: `reasoning_react` adds a real `reason` tool (`fsm_llm/agents/reasoning_tool.py`) that runs `reasoning.solve` with model calls, unless its tools already hold one named `reason`.
- Read the comments beside the code (Python and JS) before editing next to them.

## Dependencies

- `fsm_llm`: `API`, `LLMUsage`, `RoleCatalog`, handlers, `llm.resolve_model`, `core.visualize`, `core.verify`, `core.fsm_library`, `core.executable_library`, `engine.executables`, `runtime` (event log readers), `okf`, `skills`, `frontmatter`, `text`, `security`, `context.filtering`, `cli_support`, `logging`.
- Other subpackages: `fsm_llm.agents` (`create_agent`, tools for stub agents), `fsm_llm.meta` (Builder sessions and default registry), `fsm_llm.synthesis` (lazy, for `synthesize` states with a library).
- External: fastapi, starlette, uvicorn, jinja2, pydantic v2, loguru; optional opentelemetry-api and opentelemetry-sdk. Browser: web fonts from fonts.gstatic.com.
- `fsm_llm` layers below never import this package.

## Failure modes

- HTTP mapping (`server/support.py` `_raise_http`): `KeyError`/`FileNotFoundError` 404, `LibraryNotConfiguredError` 404, library and knowledge errors by code (400, 404, 409, 500), `ConversationEndingError` and `ConversationBusyError` 409, `MonitorCapacityError` 429, `NotImplementedError` 501, `TypeError`/`ValueError` 400, anything else 500 with a generic text. Route timeouts are 504.
- No model anywhere: `ModelNotConfiguredError`, HTTP 400 on a launch or builder start.
- Without a flag its feature is off: library routes and the Steps routes 404 `library not configured`, a tool step is refused by name without `--tools`, OKF 404 `okf not configured`, Skills 404 `skills not configured`, `GET /api/runs` 404 without an event log.
- A damaged event log line stops the reading there (`skipped` 1, `corrupt_after_seq`).
- No `examples/` directory (wheel install): no presets.
- `snapshot_from_api` returns `None` on any exception (logged at DEBUG).
- Builder sessions are in memory with a one hour TTL; a restart loses those not saved.
- `configure()` with no `api_key` and no env var leaves auth off. It logs a WARNING only when a previously configured key is being cleared by such a call; a first `configure()` with no key logs nothing about auth.

## Working here

- New REST route: the `server/routes_*.py` of its group, or a new module imported in `server/__init__.py` at the position it should match. Gate state changes and run data with `dependencies=_GATED`, map errors with `_raise_http`, keep `detail` in error bodies.
- New manager behavior: the mixin in `instance_manager/` that owns the topic; declare cross-mixin calls in `surface.py`.
- New event type: add `EVENT_*` in `constants.py`, export it in `__init__.__all__`, emit it, handle it in `collector.record_event` if it drives a counter and in `otel._route_event` if it should be a span.
- New live push field: `server/websocket.py`, a branch in `static/services/ws.js`, a handler in `app.js` `registerHandlers({...})`.
- New page: `<div id="page-<name>" class="page">` plus nav buttons in `templates/index.html`, a module in `static/pages/`, and `VALID_PAGES` / `PAGE_REFRESH` entries in `static/app.js`.
- Change element ids and `data-action` names on all sides together (template, `app.js`, `pages/`, including ids a page module generates); a one-sided rename usually fails silently. Escape every interpolated value with `esc()`.
- Server limits mirrored by hand in the template: Max Iterations `max` (= `MAX_AGENT_ITERATIONS`) and the Settings log-level options (= `LOG_LEVELS`, in order), pinned by `TestUiMatchesServerLimits` in `test_app.py`.
- Path depth matters: `server/` resolves `static` and `templates` one level above itself; `instance_manager/examples.py` finds `examples/` with `parents[4]`.
- A test patch targets the module that performs the lookup (for example `fsm_llm.monitor.server.routes_visualize.build_fsm_graph`), never a package facade.
- `tests/test_fsm_llm_meta/test_design_docs.py` reads this file and asserts that it names every builder reply `reason`, the `save` arguments and the `editable` fields of the library rows. Run it after editing this file.
- Commands from the repo root: `.venv/bin/python -m pytest tests/test_fsm_llm_monitor/`, `make lint`, `make type-check`, `make lint-imports`, `make monitor`. JS probes in `tests/test_fsm_llm_monitor/static_probes/` run through `test_static_js.py` and need node 18 or newer (skipped locally without it).
