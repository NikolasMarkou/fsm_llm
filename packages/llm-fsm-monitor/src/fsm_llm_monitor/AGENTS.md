# fsm_llm_monitor

Path: `packages/llm-fsm-monitor/src/fsm_llm_monitor` (distribution `llm-fsm-monitor`, released with `llm-fsm` at the same version)
Purpose: The web dashboard of FSM-LLM (`fsm-llm-monitor`): a FastAPI server (REST routes and a `/ws` push) and a framework-free browser page that launch, observe and drive FSMs and agents, host the meta-builder, edit OKF and Agent Skills files and read event logs. Optional OpenTelemetry span export.

## Scope

- Here: the CLI, the HTTP layer, the in-process manager of launched instances, the event and log buffers, the Steps mode of the Builder, the Knowledge replies, the read-only event log views, the front end.
- Not here: the engine (`fsm_llm.engine`), agent patterns (`fsm_llm.agents`), the design session (`fsm_llm_design`), the file rules of OKF and Skills (`fsm_llm_okf`, `fsm_llm_skills`), the event log format (`fsm_llm.runtime`).
- Imported by name (`fsm_llm_monitor`), never by `import fsm_llm`; no layer below imports it. The import needs the `monitor` extra (fastapi, uvicorn, jinja2); constructing `OTELExporter` needs the `otel` extra.
- `static/**/*` and `templates/*` ship as package data. No bundler, npm or transpile: the files are served as written.

## Layout

| Path | Holds |
| --- | --- |
| `__main__.py` | `main_cli`: parse, `_preflight` (env file, directory flags, executable registry, role file, `--tools`), import the server, `enable_library_logging()`, `_configure`, `_attach`, `_serve` |
| `server/` | The one HTTP layer. `application.py` (`app`, middleware, `configure`, `get_manager`, the key and `/ws` authorisation, `/`, `/health`, `/api/auth`), `support.py` (`_raise_http`, `_bounded`, `_GATED`, `library_root`, `role_facts`), `routes_monitoring.py`, `routes_fsm.py` (FSM, library, `/api/pipeline*`), `routes_agent.py`, `routes_visualize.py`, `routes_builder.py` with `builder_sessions.py` (the slot table) and `design_wire.py` (`COMMANDS`, `parse_command`, `design_body`), `routes_knowledge.py`, `websocket.py` |
| `instance_manager/` | `InstanceManager`: the shell `manager.py` plus the mixins of `fsm.py`, `agent.py`, `pipeline.py`, `lifecycle.py`, `snapshots.py`; `managed.py` (`ManagedFSM`, `ManagedAgent`, `PipelineRun`), `feed.py` (`LogFeed`: the live events, read from an event log by `seq`), `registry.py` (`build_executable_registry`), `roles.py` (`build_role_catalog`), `examples.py` (presets), `surface.py` (type declarations of the names the mixins share) |
| `collector.py` | `EventCollector` (bounded buffers, cursor readers for `/ws`, the sources it pulls before a read) and `redact_context` |
| `eventlog.py` | Read-only functions over an `EventLog`: `list_logs`, `timeline`, `runs` |
| `knowledge.py` | The replies of the Knowledge routes over `fsm_llm_okf` and `fsm_llm_skills`: list, view, validate, save, create, delete |
| `pipeline.py` | Steps mode: `load_tools`, `catalog`, `compile_pipeline`, `read_pipeline`, `tool_preset`, `check_preset`, `pipeline_targets` |
| `otel.py` | `OTELExporter` |
| `definitions.py`, `constants.py`, `exceptions.py` | Request, snapshot and config models; event names and bounds; `MonitorError` and its subclasses |
| `templates/` | `index.html`, the one page, served at `/`: the shell, its element ids and `data-action` markup; no Jinja variable |
| `static/` | `app.js` (boot, navigation, the one delegated click listener and its `ACTIONS` table, shortcuts, polling) and `style.css` |
| `static/pages/` | One module per screen or panel: `dashboard.js`, `control.js`, `conversations.js`, `launch.js`, `visualizer.js`, `builder.js`, `builder_design.js`, `builder_steps.js`, `builder_steps_run.js`, `logs.js`, `eventlog.js`, `runs.js`, `knowledge.js`, `knowledge_views.js`, `settings.js` |
| `static/services/` | `api.js` (`fetchJson`, `postJson`), `auth.js` (the API key), `state.js` (the shared `state`, `scheduleRefresh`), `ws.js` (`connectWS`, `registerHandlers`) |
| `static/utils/` | `dom.js` (`esc`, dialogs, toasts, `pager`, `fillSelect`), `format.js`, `markdown.js`, `json_highlight.js`, `json_copy.js`, `graph.js` |

## Rules

Read the one-line comments beside the code (Python and JS) before editing next to them.

Server guards:

- Never relax a check of `server/application.py`: one strict CSP on every path (`/api/docs` and `/redoc` included, they share the origin that holds the key), the Host allow-list on every request, the Origin check on `POST`, `PUT`, `PATCH`, `DELETE` and on `/ws`, the body cap `MAX_REQUEST_BODY_BYTES` (a declared length in `_security_guard`, an undeclared one in `_BodyCapMiddleware`, which stays the outermost layer).
- A route that changes state or returns run data carries `dependencies=_GATED`. The key arrives as `Authorization: Bearer <key>` or `X-API-Key` and is compared by `security.api_key_matches`; it never goes into a URL. A blank `api_key` is a `ValueError`, never "no key".
- `configure()` derives `_api_key` again on every call (the argument, else `FSM_LLM_MONITOR_API_KEY`, else none). The names it rebinds (`_manager`, `_api_key`) are read only in `application.py`: an import of one elsewhere binds a stale copy.
- Route modules register on import and FastAPI matches in registration order: do not reorder the imports of `server/__init__.py` (`TestRegistrationOrder`), and register a fixed path before a `{name}` path of the same prefix.

What a request may never supply or run:

- The library root, the executable registry, synthesis, the role catalog, the tool source, the OKF and Skills roots and the event log come only from the CLI flags or the `attach_*` calls. No request field, document or model reply supplies a file-system path, an allow-list, call targets, roles, a catalog or a tool source.
- `--tools DIR` executes the Python files of DIR at startup, before the server listens: trusted folders only. It is the only Python the monitor loads from a directory flag; no file of a skill folder, an OKF bundle or the library is imported or run as code.
- A model reaches an operator tool only inside the per-run `Agent` that `pipeline.pipeline_targets` builds, in a new registry, for one step of a saved Steps pipeline that `read_pipeline` accepts exactly. Only the Steps save route writes a tool preset; `POST /api/library` and the chat Builder keep the empty tool allow-list. Do not add a path that runs a tool preset from the shared registry.
- The monitor builds no approver: a tool with `requires_approval` is refused at save and at run, never asked about, and a role file may only name approvals of mode `none`. Launch-form tools are stubs that return canned text; a tool of a `--roles` file is an inert stub that never runs. `reasoning_react` still adds its own real `reason` tool.
- A model-written library document is saved at origin `model` against the allow-list and bases of the server's registry (`routes_fsm.py`): never at origin `operator`, never trusting the request `kind`.
- Launchable agent ids come from the executable registry by the one rule in `instance_manager/agent.py` and are matched exactly. Do not add a table of agent classes or ids. `create_agent` gets settings, an event log, the registry, tools and a `RunContext` that holds only the cancel token: no approver, no `initial_context`, no `llm_interface`.

What the dashboard shows and writes:

- Everything shown from a context, a trace or a run result goes through `collector.redact_context` (it uses `has_internal_prefix` and `is_forbidden_context_entry`): never re-inline a key filter, never call `str(value)` before it. `/ws` serializes with `redacting_json_default`, never `default=str`. `show_internal_keys=True` still hides secret-looking entries, and `snapshot_from_api` hides internal keys unless told otherwise.
- The event log is read only: `eventlog.py` never appends, forks, resumes, prunes or locks, and a reply carries shape fields only (no blob, ref, prompt, reply or user text). It reads the files of a directory log: `InstanceManager.event_log` is `None` for a log in memory, which every `API` has by default, so the pages answer as with no log.
- Knowledge files are written only by the writers of `fsm_llm_okf` and `fsm_llm_skills`, which confine the names; never join a request value onto a root here. A save carries `expected_digest` (null is an exclusive create) and a delete carries `digest`; a stale digest is a 409 and there is no overwrite path. The editor text is the stored file byte for byte.
- An error body is `{"detail": ...}`. A message that may name a path is logged and answered with a fixed text; never widen `_raise_http` to return exception `details`.
- Usage is read through `usage()` only; never call `reset_usage()`.

Runtime:

- The monitor hooks no turn. A launched FSM or agent writes an `EventLog()` the monitor made for it, and a `LogFeed` turns its new lines into `MonitorEvent` records when a collector is read (`EventCollector.pull`) and at the manager's own drive points. A feed only reads; its one write is the `drop` of an ended tree in a log the monitor owns.
- An attached `API` is followed through `api.event_log` and `list_active_conversations()`: a conversation that starts and ends between two reads is not shown, and an `API` with its own log in memory loses the lines between the last read and the end. An error event carries the exception type name of the failed turn (`turn/end.error_type`), never its text; the text is in the log pane.
- Only `__main__` calls `enable_library_logging()`. An `InstanceManager` or the server import never changes global loguru state, and `OTELExporter` never registers a global tracer provider.
- `InstanceManager._lock` is never held across a model call, `api.end_conversation`, an eviction or a thread join; a capacity check and its insert share one `_lock` scope; `_catalog_lock` is a leaf, never held with `_lock`.
- No module of `instance_manager/` imports `server`, and no mixin, helper or `surface.py` imports the shell `manager.py` (two contracts of `.importlinter`): a new module there joins both contract source lists, and a name one mixin calls on another is declared in `surface.py`.
- Blocking work of a route goes to `asyncio.to_thread`, under `support._bounded` when it needs a limit. A timed-out thread keeps running, so a builder slot stays busy until its worker really ends. The `/ws` gather runs on its own tick pool, never on the loop or the default executor.
- Cancel sets a `CancelToken` that both an agent run and a Steps run read between steps; a model or tool call in flight is not interrupted.
- Path depth: `server/` finds `static/` and `templates/` one level above itself and `instance_manager/examples.py` finds `examples/` with `parents[5]`; a wrong depth is silent (no presets).

Wire strings, never renamed with an identifier:

- The `/api/...` paths of `server/routes_*.py`, `/health`, `/ws`; the env names `FSM_LLM_MONITOR_API_KEY`, `FSM_LLM_MONITOR_CORS_ORIGINS`, `FSM_LLM_MONITOR_TRUSTED_HOSTS`.
- `/ws`: the first client frame `{"type": "auth", "api_key": ...}` within `_WS_AUTH_TIMEOUT`; the push `{"type": "metrics", "data", "instances", "events"?, "logs"?, "agent_updates"?, "dashboard_config_version"?}`; the close codes 4401 (unauthorized) and 4403 (Host or Origin refused), mirrored in `static/services/ws.js`.
- The event types (the `EVENT_*` values of `constants.py`), the instance `status` and `instance_type` values, the field names of the request and snapshot models of `definitions.py` (`max_iterations` included).
- Builder: the commands `show`, `diff`, `check`, `undo`, `redo`, `goto`, `fix`, `try`, `adopt`, `save`, `save_session`; the reply fields of `design_wire.design_body`; `reply_kind` `refused` with `reason` `invalid`, `exists`, `changed` or `bound`.
- The refusal codes that are the keys of `support._LIBRARY_STATUS` and `_KNOWLEDGE_STATUS`.
- The `sessionStorage` keys `fsmMonitorApiKey` and `fsmMonitorPipelineRun:<name>`.

Front end:

- No framework, no build step, no npm package. The only external host is fonts.gstatic.com (the web fonts of `style.css`); the CSP allows no other (`TestEveryExternalHostIsCovered` in `test_csp.py`).
- No inline script and no `onclick`: one `document` listener routes `data-action` through `ACTIONS` in `app.js`.
- Layering: `utils/` imports only `utils/` and makes no request; `services/` imports `services/` and `utils/dom.js`; a page never imports `app.js` (functions arrive through `setDeps` and `setHost`).
- Every interpolated value goes through `esc()` or a whitelist. Markdown goes only through `renderMarkdown`, which escapes first; `json_highlight.js` and `fillSelect` write `textContent` only; stored text enters a textarea as `.value`.
- These helper arguments are not escaped, so pass constants or pre-escaped text only: `showStatus` `color`, `pager` and `renderPagination` `action`, `chatBubble` `body` and `cls`, `jsonViewHtml` `tag`, `renderGraph` `svgId` and `opts`.
- The API key lives only in `sessionStorage` or a module variable (`services/auth.js`): never in a URL, `localStorage` or a log line. A request goes through `fetchJson` or `postJson`, so the key header and the one retry after a 401 apply.
- Element ids and `data-action` names are a contract between `templates/index.html`, `app.js` and `pages/` (a page also creates ids at runtime): rename on every side, because a one-sided rename fails silently.
- An async path that paints compares its token or sequence number first, on success and on failure.
- `state` is a plain object with no change events: the writer triggers the redraw, and a scheduled callback reads the selection from `state` when it fires, never from a value captured when it was scheduled.
- Open and close a dialog with `openDialog` and `closeDialog` as a pair: one hidden through `style.display` keeps trapping Tab.
- A conversation with no known owning instance is read only: no chat input, no End, never bound to a guessed FSM.
- A Knowledge save sends the digest the document opened with; a 409 keeps the user's text and there is no Overwrite control. A Steps run reads the saved pipeline, so Run stays off while the form is dirty.
- The server limits the template repeats by hand (the Max Iterations `max`, the log-level options) are pinned by `TestUiMatchesServerLimits`.

## Failure modes

Exceptions: `MonitorError(FSMError)` with `MonitorInitializationError`, `MetricCollectionError`, `MonitorConnectionError`, `MonitorCapacityError` and `LibraryNotConfiguredError`; `ConversationEndingError(ConversationBusyError)`; `instance_manager.roles.RoleConnectionError(ValueError)`.

`support._raise_http` is the one mapping of every route:

| Exception | Status |
| --- | --- |
| `KeyError`, `FileNotFoundError` | 404 `not found` |
| `LibraryNotConfiguredError` | 404 `library not configured` |
| core `LibraryError` | by code: `bad_name`, `invalid`, `unsafe_path` 400; `not_found` 404; `exists` 409; any other 500 `library I/O error` |
| another `LibraryFailure` (the synthesis store) | 500 `synthesis library error` |
| `OKFError`, `SkillError` | by `details["code"]` (`_KNOWLEDGE_STATUS`): 400, 404, 409; `io` 500 `knowledge I/O error`; no code 400 with a fixed text |
| `ConversationEndingError`, `ConversationBusyError` | 409 |
| `MonitorCapacityError` | 429 |
| `NotImplementedError` | 501 |
| `TypeError`, `ValueError` (`ModelNotConfiguredError` is one) | 400, the pydantic URL and input echo stripped |
| anything else | 500 `Internal server error`, the text logged only |

- Before any route: 400 `invalid host header`, 403 `cross-origin request refused`, 413 `request body too large`, 401 `missing or invalid API key`. A request model failure is FastAPI's 422 with a list in `detail`.
- A `_bounded` timeout is a 504. Builder: 404 unknown session, 409 busy, 429 at `MAX_BUILDER_SESSIONS` or `MAX_ABANDONED_BUILDERS`; a design command that cannot apply is a 200 with `reply_kind` `refused`.
- A feature whose flag was not given answers 404: `library not configured`, `okf not configured`, `skills not configured`, `no event log` (`GET /api/runs`, `GET /api/eventlog/{id}`).
- CLI: a directory flag that names a file, a bad `--roles` file or a `--tools` path that is no directory is one stderr line and exit 1; a tool file that does not load is one `warning:` line and is skipped; Ctrl-C exits 130.
- `snapshot_from_api` returns `None` on any exception. A damaged event log line stops the reading there (`corrupt_after_seq`).
- Builder sessions and launched instances live in memory: a restart loses what was not saved to the library.
- `/ws` closes with 4401 or 4403 and the page then does not reconnect (after 4401 until a key is saved); any other close is retried with a growing delay.

## Testing

```bash
.venv/bin/python -m pytest tests/test_fsm_llm_monitor/                    # server, manager, collector, routes
.venv/bin/python -m pytest tests/test_fsm_llm_monitor/test_static_js.py   # the JS probes
fsm-llm-monitor [--library DIR] [--event-log DIR] [--okf DIR] [--skills DIR] [--roles FILE] [--tools DIR] [--api-key KEY]
make monitor                                                              # the same with --env-file .env
```

- The JS probes are `tests/test_fsm_llm_monitor/static_probes/*.mjs`, run by `test_static_js.py` on a DOM stand-in (`stub.mjs`); they need node 18 or newer and skip without it. Each prints one JSON line that must equal its entry in `static_probes/expected.json`; `python -m tests.test_fsm_llm_monitor.test_static_js` writes that file again after a change you meant, and its diff is the review. A probe answers with replies the server sends (`draftReply` and `collecting` of `stub.mjs` for the Builder). Add a probe for a front-end behaviour fix.
- A test patch aims at the module that performs the lookup (`fsm_llm_monitor.server.routes_visualize.build_fsm_graph`, `fsm_llm_monitor.instance_manager.agent.create_agent`), never at a package `__init__`.
- The dashboard is at `http://127.0.0.1:8420` (`--host`, `--port`); `python -m fsm_llm_monitor` is the same entry. It starts without a model: a launch names one, else `LLM_MODEL`, else it answers 400.
- `make lint-imports` checks the import contracts of `instance_manager/` and `server/`.
