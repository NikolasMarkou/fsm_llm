# fsm_llm.monitor.server

Path: `src/fsm_llm/monitor/server`
Purpose: The FastAPI app of the FSM-LLM monitor dashboard: security middleware, REST routes and the `/ws` live push, over an `InstanceManager`.

## Scope

- Here: the `app`, `configure`, request guards, route handlers, HTTP error mapping, the builder session table, the `/ws` loop.
- Not here (siblings in `src/fsm_llm/monitor/`): running FSMs and agents (`instance_manager/`), event buffers (`collector.py`), event log readers (`eventlog.py`), OKF and Skills replies (`knowledge.py`), request/response models (`definitions.py`), bounds (`constants.py`), the CLI (`__main__.py`), the frontend (`static/`, `templates/`).
- Design session logic lives in `fsm_llm.meta.design`; this package only parses commands and shapes replies.

## Architecture

```mermaid
flowchart TD
    Req[HTTP request] --> Cap[_BodyCapMiddleware, outermost]
    Cap --> NC[no_cache_static]
    NC --> Cnt[_count_requests]
    Cnt --> Guard[_security_guard: Host, Origin on unsafe methods, Content-Length, headers]
    Guard --> CORS[CORSMiddleware]
    CORS --> Gate[_GATED: _require_api_key, gated routes only]
    Gate --> Route[routes_* handler]
    Route -- slow calls --> Thread[asyncio.to_thread, often under _bounded]
    Thread --> IM[get_manager -> InstanceManager]
    Route -- direct calls on the loop --> IM
    Route -- failure --> Map[support._raise_http]
    WS[/ws/] --> Auth[_ws_authorized]
    Auth --> Loop[sleep refresh_interval]
    Loop --> Tick[_gather_tick on the 2-worker tick pool]
    Tick --> IM
    Tick --> Loop
```

Builder slot lifecycle (`builder_sessions.BuilderSessions`):

```mermaid
stateDiagram-v2
    [*] --> Starting: reserve -> token
    Starting --> [*]: drop_start
    Starting --> Detached: detach_start (504 or cancel)
    Detached --> [*]: worker thread ends
    Starting --> Idle: commit -> session_id
    Idle --> Busy: claim
    Busy --> Idle: release, or release_when_done after a timeout
    Idle --> [*]: delete, sweep (TTL), evict_completed
    Busy --> Orphan: delete force=True
    Orphan --> [*]: worker thread ends
```

## Key files

| File | Role | Notes |
| --- | --- | --- |
| `__init__.py` | Facade and route registration | Import order = route match order: `routes_monitoring`, `routes_fsm`, `routes_agent`, `routes_visualize`, `routes_builder`, `routes_knowledge`, `websocket`, under `# isort: off` |
| `application.py` | `app`, middleware, `configure`, `get_manager`, auth, `/`, `/health`, `/api/auth` | Owns `_manager`, `_api_key`, `_CORS_ORIGINS`, `_CORS_ORIGIN_REGEX`, `_TRUSTED_HOSTS`, `_requests_processed`, `_tick_pool` |
| `support.py` | `_raise_http`, `_bounded`, `_json_body`, `_GATED`, `library_root`, `role_facts`, `timeout_detail`, `_clean_detail` | `_LLM_OPERATION_TIMEOUT = 120.0` |
| `routes_monitoring.py` | Metrics, conversations, activity, events, logs, config, dashboard config, info, capabilities, instances, event log, runs | Conversation reads run in a worker thread (they wait on a turn) |
| `routes_fsm.py` | FSM launch and conversation routes, library routes, `/api/fsm/validate`, the Steps routes `/api/pipeline*` | Library policy and allow-list come from the server's registry, never the request; the Steps tool source, targets and allow-list are the manager's (D-003 of plan 6790f902), so no Steps request model has a path, `tools`, `targets`, `allow` or `catalog` field and no route calls `attach_tools` |
| `routes_agent.py` | Agent launch, types, status, result, cancel | Thin wrappers over `InstanceManager` |
| `routes_visualize.py` | FSM load/visualize, presets, agent preview graph | Graph from `fsm_llm.core.visualize.build_fsm_graph`; owns `_preset_cache` (TTL 60 s) |
| `routes_builder.py` | Builder HTTP side and worker threads | `_BUILDER_OPERATION_TIMEOUT = 300.0`; `_claim_session`, `_await_slot`, `_release_slot` hold the slot rules |
| `builder_sessions.py` | `BuilderSessions` slot state machine; `_builder_store` the one instance | No HTTP; `SESSION_TTL_SECONDS = 3600.0` |
| `design_wire.py` | `COMMANDS`, `parse_command`, `design_body`, `RelativeSavePort` | Pure; `RelativeSavePort` makes save replies name the file relative to the library |
| `routes_knowledge.py` | `/api/okf*`, `/api/skills*` | Replies built by `monitor/knowledge.py` |
| `websocket.py` | `/ws` endpoint, `_gather_tick`, `_gather_tick_async` | Sweeps stale builder sessions every 60 cycles |

## Public interface

`__all__`: `STATIC_DIR`, `TEMPLATE_DIR`, `app`, `configure`, `get_manager`.

- `configure(*, manager: InstanceManager | None = None, cors_origins: list[str] | None = None, api_key: str | None = None, trusted_hosts: list[str] | None = None) -> None`. Raises `ValueError` for an empty or whitespace-only `api_key` before any global changes. Closes the previous manager unless it is the one being installed. `api_key` and `trusted_hosts` take effect at once, and so does `cors_origins` for the Origin check (`_origin_allowed` reads `_CORS_ORIGINS` on every unsafe request and every `/ws` connection). Only the `CORSMiddleware` setup (CORS response headers and preflights) is fixed when Starlette builds it on the first request, so pass `cors_origins` before then.
- `get_manager() -> InstanceManager`: creates a default manager on first use.
- Env vars: `FSM_LLM_MONITOR_API_KEY`, `FSM_LLM_MONITOR_CORS_ORIGINS`, `FSM_LLM_MONITOR_TRUSTED_HOSTS` (the last two comma-separated, read at import).

### Routes

`K` = `dependencies=_GATED` (needs `Authorization: Bearer <key>` or `X-API-Key` when a key is configured, else 401).

| Module | Open | Gated (K) |
| --- | --- | --- |
| `application` | `GET /`, `GET /health`, `GET /api/auth` | |
| `routes_monitoring` | `GET /api/metrics`, `GET /api/config`, `GET /api/dashboard/config`, `GET /api/info` | `GET /api/capabilities`, `GET /api/conversations`, `GET /api/conversations/{conversation_id}`, `GET /api/activity`, `GET /api/events`, `GET /api/logs`, `POST /api/config`, `POST`/`DELETE /api/dashboard/config`, `GET /api/instances`, `GET`/`DELETE /api/instances/{instance_id}`, `GET /api/instances/{instance_id}/events`, `GET /api/eventlog`, `GET /api/eventlog/{conversation_id}`, `GET /api/runs` |
| `routes_fsm` | | `POST /api/fsm/launch`, `POST /api/fsm/{instance_id}/start`, `.../converse`, `.../end`, `GET /api/fsm/{instance_id}/conversations`, `GET`/`POST /api/library`, `GET /api/library/{name}`, `POST /api/fsm/validate`, `GET /api/pipeline/catalog`, `POST /api/pipeline`, `POST /api/pipeline/run`, `GET /api/pipeline/run/{instance_id}`, `POST /api/pipeline/run/{instance_id}/cancel`, `GET /api/pipeline/{name}` (registered in this order: the fixed paths before `{name}`) |
| `routes_agent` | | `GET /api/agent/types`, `POST /api/agent/launch`, `GET /api/agent/{instance_id}/status`, `GET /api/agent/{instance_id}/result`, `POST /api/agent/{instance_id}/cancel` |
| `routes_visualize` | `POST /api/fsm/load`, `POST /api/fsm/visualize`, `GET /api/fsm/visualize/preset/{preset_id:path}`, `GET /api/presets`, `GET /api/preset/fsm/{preset_id:path}` | `GET /api/agent/visualize` |
| `routes_builder` | | `POST /api/builder/start`, `POST /api/builder/send`, `POST /api/builder/command`, `GET /api/builder/progress/{session_id}`, `GET /api/builder/sessions`, `GET /api/builder/result/{session_id}`, `DELETE /api/builder/{session_id}` |
| `routes_knowledge` | | `GET`/`POST /api/okf`, `GET /api/okf/{bundle}`, `GET`/`POST`/`DELETE /api/okf/{bundle}/concept`, `POST /api/okf/{bundle}/validate`, `GET`/`POST /api/skills`, `GET /api/skills/{folder}`, `GET`/`POST`/`DELETE /api/skills/{folder}/file`, `POST /api/skills/{folder}/validate` |
| `websocket` | | `WS /ws` (first message `{"type": "auth", "api_key": ...}` within 5 s when a key is set) |

FastAPI also serves `/api/docs`, `/redoc`, `/openapi.json` and the static mount `/static`.

## Data shapes

- Error bodies raised by this package are `{"detail": str}`, with two other shapes: a knowledge save or validate call refused with code `invalid` answers 400 `{"detail", "issues"}` (at most `MAX_KNOWLEDGE_ROWS` issues), and a FastAPI request validation failure (a body model, a bound such as `Query(ge=1, ...)`) answers 422 with `detail` as a list of error objects. No `RequestValidationError` handler is registered.
- `/ws` message: `{"type": "metrics", "data", "instances", "events"?, "logs"?, "agent_updates"?, "dashboard_config_version"?}`. Events and logs: at most 50 per tick from cursors, newest first. Serialized with `redacting_json_default`.
- `/ws` close codes: 4401 unauthorized, 4403 Host or Origin refused.
- Builder reply of a `DesignSession` (`design_wire.design_body`): `is_complete`, `internal_state`, `design`; with a reply also `reply`, `response`, `reply_kind` and optional `reason`; with a draft also `artifact`, `artifact_json`, `artifact_type`, `is_valid`, `runnable`, `validation_errors`, `validation_warnings`, `repair_rounds_used`. Start adds `session_id`; result adds `session_id` and `busy` (`{session_id, busy: true}` only, while busy).
- Builder commands (`design_wire.COMMANDS`): `show`, `diff`, `check`, `undo`, `redo`, `goto`, `fix`, `try`, `adopt`, `save`, `save_session`.
- Visualize payload: `{"fsm": FSMSnapshot, "nodes": [...], "edges": [{"from", "to", "label", "priority"}]}`; a node has a `role` key only when it wears a role.

## Invariants and constraints

Read the `# DECISION` anchors in the file before editing next to them.

- Names that `configure()` rebinds (`_manager`, `_api_key`, `_CORS_ORIGIN_REGEX`) are read only in `application.py`. A `from .application import _api_key` elsewhere binds a stale copy.
- `_api_key` is re-derived on every `configure()` call (argument, else env var, else `None`). Do not switch it to the "only overwrite if not None" rule that `_CORS_ORIGINS` uses.
- Keep the Host check and the Origin check on `POST`/`PUT`/`PATCH`/`DELETE`. `/ws` does its own Host and Origin check because browsers apply no CORS to WebSockets. The API key never goes into a URL.
- One strict CSP on every path (`_SECURITY_HEADERS`). Do not relax it for `/api/docs` or `/redoc`: they share the origin that holds the dashboard's API key in `sessionStorage`.
- `_BodyCapMiddleware` is added last so it is outermost; it caps bodies with no `Content-Length`. `_security_guard` caps the declared length.
- Route registration order is match order and is pinned by `TestRegistrationOrder` in `tests/test_fsm_llm_monitor/test_server_package.py`.
- `STATIC_DIR` and `TEMPLATE_DIR` are `Path(__file__).parent.parent / ...`, one level above this package.
- Put new blocking work in `asyncio.to_thread`, with `_bounded` when it needs a time limit. Not every `to_thread` call has a limit (for example the launch routes, including the library file read of `POST /api/fsm/launch` with `library_name`; `GET /api/agent/types`, `GET /api/agent/visualize` and `GET /api/capabilities`, which may load the executable registry with the library's `executables` folder; the `/api/presets` scan; the `/api/eventlog` listing; the conversation and activity reads). A timed-out thread cannot be stopped and keeps running.
- Some synchronous work does run on the event loop today: `api_fsm_visualize_preset` and `api_preset_fsm` read the preset file there (`_read_preset_json`), graph building in `_fsm_viz_or_400` runs there, and several handlers call the manager directly (for example `GET /api/metrics`, `/api/events`, `/api/logs`, `/api/instances`). Do not assume a handler is off the loop.
- The `/ws` gather is one call to the dedicated tick pool (`monitor-ws-tick`, 2 workers, created on first tick, shut down in `_lifespan`). Do not move it to the loop or the default executor.
- `_lifespan` replaces a closed `_manager` with `_manager._successor()` at startup and closes `_manager` at shutdown.
- Builder: cap check and slot reservation share one lock block. A start in flight, a timed-out start and a force-deleted build stay counted until their thread ends. A session stays busy until its worker really ends, including after a 504 or a cancel. A completed session is kept until TTL, delete or eviction at the cap; only idle completed sessions are evicted.
- Builder: a real `MetaBuilderAgent` is stored wrapped in a `DesignSession`; any other object is stored as is and gets replies with no `design`. `parse_command` runs before the slot is claimed. `GET /api/builder/progress/{session_id}` never claims the slot and never calls the agent.
- Library: allow-list and bases come from `save_policy` over the server's registry. Never read `allow`, `bases` or a path from a request. A resume by name is looked up before the session slot is reserved.
- Steps: every route is `_GATED`; save, open, catalog and run need a library (404 `library not configured`). `POST /api/pipeline/run` returns at once with the instance id and the run thread outlives the request; the status route copies from memory and never waits on a turn. `SavePipelineRequest` refuses the name `catalog` (it would shadow the catalog route). A refused save or run is a 400 naming the step and the agent or tool, a name that is not a Steps pipeline is a 409 on save and a 400 on open.
- Roles: role facts come only from `support.role_facts()` (the catalog attached at startup), names and flags only. Never add a `roles` or `catalog` request field.
- Knowledge: roots come only from `InstanceManager.okf_root` and `skills_root`. Never join a request value onto a root here; the package readers check names. Saves carry `expected_digest` (null = exclusive create), deletes carry `digest`.
- `POST /api/config` merges only the fields the body sent over the live config, with no `await` between read and write.
- `POST /api/dashboard/config` takes a `MonitorBuilder.to_dict()` body, bare or wrapped as `{"config": ...}`; a malformed body is a 400, never stored. It sets `InstanceManager.dashboard_config`; `/ws` sends `dashboard_config_version` when it moves.
- The preset scan (`_scan_fsm_presets`) reads only the `examples/` categories `basic`, `intermediate`, `advanced`, `classification` and `reasoning`, and caches the result for `_PRESET_CACHE_TTL` (60 s).
- `/ws` serializes with `redacting_json_default`, never `default=str`.

## Dependencies

- `..instance_manager`: `InstanceManager` and the preset helpers `find_examples_dir`, `load_preset_json`, `read_json_file`.
- `..definitions`, `..constants`, `..exceptions`, `..__version__` (the monitor's own version), `..eventlog`, `..knowledge`.
- `..pipeline`: `catalog`, imported by `routes_fsm.py` for `GET /api/pipeline/catalog`.
- `fsm_llm.__version__` (the core version), imported by `routes_monitoring.py` as `core_version` for `GET /api/info`.
- `fsm_llm.core`: `definitions` errors, `visualize.build_fsm_graph`, `verify.check` (`check_fsm`, `check_executable`), `verify.roles.RoleFacts`, `fsm_library`, `executable_library`, `definitions.executable.adapter_label`.
- `fsm_llm.meta`: `MetaBuilderAgent`, `MetaBuilderConfig`, `ArtifactType`, `design` (`DesignSession` and the library lookups), `builders.executables.bases_lookup`, `output.format_artifact_json`.
- `fsm_llm.engine.executables.ExecutableRegistry`, `fsm_llm.llm.resolve_model`, `fsm_llm.security` (API key helpers), `fsm_llm.context.filtering.redacting_json_default`, `fsm_llm.logging.logger`.
- External: fastapi, starlette, pydantic, jinja2 (through `Jinja2Templates`). The `monitor` extra provides them.

## Failure modes

`support._raise_http` mapping:

| Exception | Status |
| --- | --- |
| `KeyError`, `FileNotFoundError` | 404 `not found` |
| `LibraryNotConfiguredError` | 404 `library not configured` |
| core `LibraryError` | by code: `bad_name`, `invalid`, `unsafe_path` 400; `exists` 409; `not_found` 404; other 500 `library I/O error` |
| other `LibraryFailure` (synthesis store) | 500 `synthesis library error` |
| `OKFError`, `SkillError` | by `details["code"]` (`_KNOWLEDGE_STATUS`); `io` 500 `knowledge I/O error`; no code 400 `the knowledge request was refused` |
| `ConversationEndingError` | 409 `conversation is already being ended` (checked before its base) |
| `ConversationBusyError` | 409 `conversation is busy with another turn` |
| `MonitorCapacityError` | 429 |
| `NotImplementedError` | 501 |
| `TypeError`, `ValueError` | 400, pydantic URL and input echo stripped |
| anything else | 500 `Internal server error`, text logged only |

Other:

- `_bounded` turns a timeout into 504 with the caller's detail text.
- Builder: 404 unknown session, 409 busy, 429 at `MAX_BUILDER_SESSIONS` or `MAX_ABANDONED_BUILDERS`, 501 without the meta-builder, 400 with no model resolvable, 504 past 120 s on start and 300 s on send or command. A design command that cannot apply is a 200 with `reply_kind` `refused`.
- `GET /api/logs` answers 422 for a `level` not in `LOG_LEVELS`.
- Without an event log: `GET /api/eventlog` answers `{"available": false, "conversations": []}`; `GET /api/eventlog/{id}` and `GET /api/runs` answer 404.
- A `/ws` error other than a disconnect is logged at DEBUG and the socket is closed.

## Working here

- New route: put it in the `routes_*.py` of its group, or a new module imported in `__init__.py` at the position it should match. Gate anything that changes state or returns run data with `dependencies=_GATED`. Keep `detail` in error bodies.
- New builder command: add it to `COMMANDS` and to `_PARSERS` or `_PLAIN_CALLS` in `design_wire.py`, and update the module docstring contract.
- A test patch targets the module that performs the lookup (for example `fsm_llm.monitor.server.routes_visualize.build_fsm_graph`), not the package facade.
- Run from the repo root with the project venv: `.venv/bin/python -m pytest tests/test_fsm_llm_monitor/`. Closest files: `test_server_package.py`, `test_server_security.py`, `test_server_consistency.py`, `test_csp.py`, `test_builder_sessions.py`, `test_builder_design.py`, `test_library_routes.py`, `test_knowledge_routes.py`.
- Lint and types: `make lint`, `make type-check`.
