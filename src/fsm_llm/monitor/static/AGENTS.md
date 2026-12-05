# static

Path: `src/fsm_llm/monitor/static`
Purpose: Framework-free browser frontend of the FSM-LLM Monitor dashboard (JS ES modules, one CSS file, pattern graph data).

## Scope

Everything served under `/static/` by `src/fsm_llm/monitor/server/` (`application.py`: `STATIC_DIR = Path(__file__).parent.parent / "static"`, `app.mount("/static", StaticFiles(directory=str(STATIC_DIR)))`). The monitor is the `fsm_llm.monitor` subpackage of the `fsm-llm` distribution (FastAPI dashboard, command `fsm-llm-monitor`). The HTML shell is `src/fsm_llm/monitor/templates/index.html` (served at `/`, not in this folder); it loads `/static/style.css` and `<script type="module" src="/static/app.js">`. No bundler, no npm, no transpile. Shipped in the wheel via `pyproject.toml` package-data `"fsm_llm.monitor" = ["static/**/*", "templates/*"]` (recursive, so `pages/`, `services/`, `utils/` ship too). REST routes and WebSocket broadcast live in the package `server/`, not here.

## Architecture

```mermaid
flowchart TD
    Index[templates/index.html] -->|type=module| App[app.js]
    App -->|import * as| Pages[pages/*.js]
    App --> WS[services/ws.js]
    App --> State[services/state.js]
    App --> Auth[services/auth.js]
    Pages --> API[services/api.js]
    Pages --> Utils[utils/*.js]
    API --> Auth
    WS -->|registerHandlers table| Pages
    API -->|/api/...| Server[server/]
    WS -->|/ws| Server
    Server -->|_load_flows| Flows[flows.json]
```

Layering: `utils/` imports only `utils/` (`markdown.js` and `graph.js` import `esc` from `dom.js`, and `dom.js` imports the class name from `json_highlight.js`, which imports nothing); `services/` imports `utils/` (`ws.js` uses `hashInstances`, `$`; `auth.js` uses `openDialog`); `pages/` import `services/`, `utils/`, and a few sibling pages; `app.js` imports everything. Pages never import `app.js`. It injects functions with `setDeps(...)` (builder, control, conversations, launch) and `dashboard.setNavigateToInstance(control.navigateToInstance)`. Direct page-to-page imports: `control.js` takes `showConversationInDrawer` (conversations) and `refreshInstances` (dashboard); `builder.js` takes `addTypingIndicator`/`removeTypingIndicator` (conversations).

Control flow in `app.js`:

- Boot order: `checkAuthRequired()` (forced key modal when the server needs a key and none is stored), `onApiKeyChange` hook (on a saved key: `refreshInstances` plus `PAGE_REFRESH[currentPage]`), `connectWS()`, `settings.loadSettings()`, `dashboard.loadDashboardConfig()`, `dashboard.refreshInstances()`, `dashboard.refreshActivityTable()`, `visualizer.initVizDivider()`, 1 s clock (`#clock`, `#footer-clock`), `navigateFromHash()`.
- `showPage(page)`: toggles `.page.active` and the `active` class on sidebar and `.mobile-nav-btn` buttons, sets `state.currentPage`, `history.replaceState` to `#page`, closes the drawer when leaving `control`, then runs `PAGE_REFRESH[page]` (dashboard: `loadDashboardConfig` + `refreshActivityTable`; logs: `onShowLogs` and `eventlog.loadEventLogs`; settings: `loadSettings`; control: `refreshControlCenter`; builder: `onShowBuilder`; knowledge: `loadKnowledge`, the list of the active tab). The visualizer re-renders the active agent or workflow tab.
- Click delegation: one `document` `click` listener finds `closest('[data-action]')`, stops propagation when that element sits inside another `[data-action]`, and calls `ACTIONS[action](el, event)`. No inline `onclick`. Unknown actions are ignored.
- `input` delegation by id: `inst-search`, `activity-search`, `ctrl-search`, `log-filter`. `change` delegation: `viz-preset-select`, `viz-agent-type`, `viz-wf-type`, `launch-agent-type`, `launch-fsm-source`, `knowledge-okf-type` (the OKF type filter). An `input` on an id that starts with `knowledge-` goes to `knowledge.onInput` (it acts on the editor `knowledge-<tab>-editor` and the name of a new document `knowledge-<tab>-ref` only: the dirty mark and the debounced validate). The generic `switch-tab` also loads the Knowledge list of a `knowledge-tab-*` tab it shows; moving to the other Knowledge tab while the one left holds unsaved edits asks first (`knowledge.afterLeave`).
- Keys: in inputs, Enter without Shift sends in `conv-message-input` and `builder-message-input`, refreshes logs in `log-filter`, saves in `apikey-input` and `set-api-key`, searches the open bundle in `knowledge-okf-q`, creates a bundle or a skill in `knowledge-okf-new` and `knowledge-skills-new`. Ctrl+S (or Cmd+S) on the Knowledge page saves its open document (`knowledge.save`, `preventDefault`, so the browser's own save never runs there; on other pages the key is the browser's). `Escape` closes only the API key modal when it is open, else only the Knowledge confirm (`#knowledge-confirm`, answered no) when it is open, otherwise the shortcuts overlay, launch modal, and drawer. Enter or Space on a focused non-native `[data-action]` element dispatches a click. Outside inputs and with no key modal and no Knowledge confirm open: `1`..`7` switch pages (`pageKeys`; `7` is Knowledge), `?` toggles `#shortcuts-overlay`. Every page change from a sidebar or mobile button, a number key or a hash change goes through `navigate(page)`: it answers an open Knowledge confirm no first (a Back while Delete asks deletes nothing), then leaving the Knowledge page with unsaved edits asks first (`knowledge.afterLeave`), a no stays and puts the hash back to `#knowledge` (`history.replaceState`), a yes discards the edits; `beforeunload` asks the browser's own question while `knowledge.isDirty()`. While a modal or the drawer is open, Tab and Shift+Tab wrap inside the top one (`utils/dom.js`, `openDialog`).
- Backdrop actions (`close-modal-backdrop`, `close-shortcuts-backdrop`, `close-apikey-backdrop`) act only when `e.target` is the overlay element itself; the listener is on `document`, so `e.currentTarget` never matches.
- Poll every 10 s: on dashboard or control `refreshInstances()` (plus `refreshControlCenter()` on control, `refreshActivityTable()` on dashboard); on logs `syncLogs()` (append-only, de-duplicated, respects pause).
- Live pushes: `services/ws.js` parses each message and calls handlers that `app.js` registered via `registerHandlers({...})`.

## Key files

| File | Role | Notes |
| --- | --- | --- |
| `app.js` | Boot, navigation, delegation, polling | `VALID_PAGES = dashboard, control, visualizer, logs, builder, knowledge, settings`; exports nothing |
| `style.css` | Theme and components | Design tokens on `:root` (`--bg`, `--surface`, `--primary`, `--primary-dim`, `--success`, `--warning`, `--danger`, `--info`, `--text*`, `--space-*`, `--radius-*`, `--shadow-*`, `--font-body`, `--font-mono`) |
| `flows.json` | Workflow graphs for the Visualizer | Hand-maintained; `workflows` only, agent graphs come from `GET /api/agent/visualize`; schema under Data shapes |
| `pages/` | Screen modules | `dashboard`, `control`, `conversations`, `launch`, `visualizer`, `builder`, `logs`, `knowledge`, `settings` |
| `services/` | `api.js`, `auth.js`, `state.js`, `ws.js` | REST client, API key, shared state, WebSocket |
| `utils/` | `dom.js`, `format.js`, `markdown.js`, `json_highlight.js`, `graph.js` | `esc()`, formatting, safe Markdown subset, JSON colouring, BFS SVG layout |

## Public interface

`app.js` is the entry point and exports nothing. What the child modules export:

`pages/` (one module per screen, HTML built as strings):
- `dashboard.js`: metric cards, event feed (max 50), instance grid (12/page), activity table (20/page), optional custom panels and alerts from `/api/dashboard/config`. Exports include `refreshInstances` (shared by several pages), `updateMetrics`, `updateEvents`, `renderInstanceGrid`, `refreshActivityTable`, `loadDashboardConfig`, `setNavigateToInstance`.
- `control.js`: unified instance table (25/page) and right-side drawer with per-type detail (FSM, workflow, agent), agent tool calls, workflow Send Event form, cancel and destroy. Exports include `refreshControlCenter`, `renderUnifiedTable`, `updateRunningAgents`, `refreshDetailPanel`, `openDrawer`, `closeDrawer`, `navigateToInstance`, `setDeps`. The drawer polls every 2000 ms through `state.detailPollTimer`; refreshes are token-guarded so only the latest paints.
- `conversations.js`: conversation detail and chat in the drawer, End conversation; `showConversationInDrawer`, `showConversationDetail`, `addTypingIndicator`, `removeTypingIndicator`, `setDeps`. `_detailRequestId` drops stale responses, success and failure alike. The owner of a conversation is the explicit instance id of the entry, else the `instance_id` of its snapshot, else it is read-only (`state.selectedConvReadOnly`: no chat input, no End); an attached-API conversation (activity row with an empty `instance_id`) opens that way and is never bound to a managed FSM (D-010 of plan 9283c1fd). A failed chat send is always a toast; the error bubble and the restored text need the conversation to be the one shown, and typed text is never overwritten.
- `launch.js`: launch modal for FSMs (preset or pasted JSON), workflow presets, agents with stub tools (`TOOL_TEMPLATES`): the agent select is filled by `fillSelect` from the launchable rows of `loadAgentTypes()` (optgroups `Needs tools` and `No tools needed`), the tools form shows for a row that `takes_tools`, and a `needs_tools` row with no tool is refused before any request. Launch FSM also starts one conversation and opens it in the drawer after 500 ms, only while the launching modal is still open (an epoch counter); a created-but-not-started instance is reported as launched, never as `Launch failed`. The FSM tab also lists the library (`GET /api/library`, plan 276ef57a step 8): one row per FSM with its state count, a valid mark and a Launch (`POST /api/fsm/launch {library_name}`) and a Validate (`POST /api/fsm/validate {library_name}`) button; a 404 (no `--library DIR`) is the line `No library configured`, an empty list `Library is empty`, never an error. Below the FSM rows the same list shows the saved workflows and agents (`executables` rows `{name, kind, valid}`, step 16.4): one text input (`#launch-library-input`: an agent's task, or a workflow's inputs as a JSON object) and a Launch (a workflow by `POST /api/workflow/launch {library_name, initial_context, label, model}`, an agent by `POST /api/agent/launch {agent_type: <name>, task, tools: [], label, model}`; an empty task or inputs that are not a JSON object send nothing) and a Validate (`POST /api/fsm/validate {library_name, kind}`) per row; the model field is that of the FSM tab.
- `visualizer.js`: FSM, agent, and workflow graphs through `utils/graph.js` (`showAgentGraph()` fills the agent select from the drawable rows and draws the selected id, `react` by default; `app.js` calls it when the Agents tab or the Visualizer page opens, so the registry loads when the page is used, not at startup), preset dropdown, resizable split pane (`initVizDivider`).
- `builder_design.js`: the design workspace of the Builder (tabs Draft, Diagram, Diff, Checks, Try, Versions; command chips; typed `/command`; suggestion cards; stage line; Open saved and Resume), drawn only for a reply that carries a `design` object; see `pages/AGENTS.md`. `app.js` routes one action, `data-action="design"` with `data-design="<name>"`, to its `onAction`.
- `knowledge.js` and `knowledge_views.js`: the Knowledge page (`#knowledge`, `fsm-llm-monitor --okf DIR --skills DIR`), tabs OKF and Skills; `knowledge.js` is the controller (lists, the open bundle or skill folder, the open document and its editor: validate, save, reload, delete, create, the confirm modal and the leave guard, one request token per pane) and `knowledge_views.js` holds the two format adapters (URLs, write URLs and bodies, list rows, views, issue cards and diff rows). `app.js` routes one action, `data-action="knowledge"` with `data-k="<name>"`, to `knowledge.onAction`, plus `knowledge-confirm-backdrop` (the confirm's backdrop, answered no). See `pages/AGENTS.md`.
- `builder.js`: chat with the meta-builder (`/api/builder/start`, `/send`, DELETE with `?force=true`), Cancel (abort controller; plus a force delete for a build with no version yet, a design session is kept) with an elapsed-seconds status, result summary, Edit JSON then Apply, copy, download (`artifact.json`), launch. A workflow or agent the server calls `runnable` is an executable document: Save to library posts `{name, kind, document, overwrite}` and Launch is disabled with the note `Save it to the library, then launch it from the Launch dialog (Library).` (one with `runnable` false is an invalid draft: no save panel, `This draft is not valid yet, so it cannot be saved or run as it is. Describe a change below to fix it.`). A spec workflow cannot be launched, and neither can an agent type that is no own member of `/api/capabilities` `agent_types`; the Builder posts its agent id as it is and requires a tool for a `needs_tools` row (the refusal names Edit JSON, the only way to add one here). The FSM and the agent launch share one guard, `_launching`: the button is disabled from the click until the 500 ms redirect and freed at once by a refused launch; the redirect (and the new conversation of an FSM launch) happens only while `_sessionToken` and `state.currentPage` are those of the click.
- `logs.js`: `appendLogs`, `syncLogs`, `onShowLogs`. Level pills, search over the shown text (module, conversation id, message) with highlight, pause buffer (cap 5000), DOM cap 1000, de-dup by `timestamp|level|module:line|message`, sidebar error badge, Clear that survives a pill toggle (cleared keys).
- `settings.js`: `loadSettings`. Config form (`/api/config`, client bounds `refresh_interval` 0.5..60, `max_events` and `max_log_lines` 10..100000), API key field, system info (`/api/info`).

`services/`:
- `api.js`: `loadAgentTypes()` (one shared fetch of `GET /api/agent/types`, cached on `state.agentTypes`; a failed or malformed answer shows one toast and caches nothing, so the next call asks again), `agentRow(id)`, `toolsRequired(id)` (a `needs_tools` row with no `tool_names`), `listLibrary()` (`{configured, fsms, executables}`, a 404 is `configured: false`), `saveToLibrary(name, definition, overwrite, kind='fsm')` (an FSM goes in `fsm_json`, a workflow or agent in `document` with its `kind`; the flag is always sent), `validateFsm(source)`, `listOkfBundles()` and `listSkills()` (the Knowledge lists; only a 404 whose detail is `okf not configured` or `skills not configured` gives `configured: false`), `fetchJson(url, opts)`, `postJson(url, data)`, Adds `X-API-Key` when a key is stored; on 401 prompts once and retries once; a non-OK response throws `Error(detail)` with `.status` and `.body` (the parsed error body).
- `auth.js`: `getApiKey`, `setApiKey`, `clearApiKey`, `onApiKeyChange`, `checkAuthRequired()` (GET `/api/auth`, returns `true|false|null`), `requestApiKey({force, message})` (one shared pending prompt), `submitApiKeyModal`, `cancelApiKeyModal`, `isApiKeyModalOpen`.
- `state.js`: `state` (a plain shared object, with `agentTypes`, the cached rows of `GET /api/agent/types`), `scheduleRefresh(key, fn, ms)` (run-once-after-delay guard), `cancelRefresh(...keys)`, `WS_MAX_DELAY = 30000`, `DEFAULT_AGENT_TYPE = 'react'` (the server's default id).
- `ws.js`: `connectWS()` (same host `/ws`, `ws:` or `wss:` by page protocol), `registerHandlers(handlers)`. Handler names `app.js` registers: `updateMetrics`, `updateEvents`, `renderInstanceGrid`, `renderUnifiedTable`, `updateRunningAgents`, `appendLogs`, `refreshActivityTable`, `showConversationDetail`, `refreshDetailPanel`, `dashboardConfigChanged`.

`utils/`:
- `dom.js`: `fillSelect(select, groups, emptyText, preferred)` (options built with `createElement` and `textContent` only; keeps the current choice, else `preferred`; no rows leaves one disabled option reading `emptyText`), `esc`, `findingsHtml(title, items, max=20)` (a titled `ul` of escaped findings, capped), `$`, `showError`, `showStatus`, `showToast`, `levelClass`, `statusBadge`, `openDialog`/`closeDialog` (focus restore), `renderResultBanner`, `renderLLMData`, `jsonViewHtml`, `highlightText`, `renderPagination(el, page, totalPages, action)`, `showDrawerDetailView`, `hashInstances` (hash over `instance_id:status:conversation_count:active_workflows`), `numVal`, `intVal`, `copyToClipboard`, `isObject`/`asObject`/`asArray` (the shape guards: a plain object, the object or `{}`, the array or `[]`), `roleUsageHtml(by_role)` (one escaped `By role: name N calls, M tokens; ...` span, `''` when the record has none).
- `format.js`: `formatTime`, `relativeTime`, `formatNumber`.
- `markdown.js`: `renderMarkdown(text)`; escapes first, then a fixed regex sequence (code, blockquotes, GFM tables, headings as bold, bold, italic, rules, lists). No links or images. A table row is split once and a table draws at most 64 columns (`MAX_TABLE_COLUMNS`), so a wide or long table renders in linear time.
- `json_highlight.js`: `tokenizeJson(text)`, `renderJson(el, text)`, `highlightJsonIn(root)`; colours JSON text by building `span.json-key|string|number|bool|null|punct` nodes with `textContent` only (never `innerHTML`), so the element's text stays the input byte for byte. A text that does not parse, or is over `JSON_HIGHLIGHT_MAX_CHARS` (200000), stays plain. The colours are the `--json-*` variables of `style.css`.
- `graph.js`: `renderGraph(svgId, {nodes, edges}, opts)`; BFS layers from the first `is_initial` node, rows of at most 5 columns (a row starts below the tallest layer of the row before), writes `x`/`y` onto the passed nodes. A node with `role` also gets a pill (`rect.role-pill` and `text.role-pill-text`, the name clipped to 14 characters with the whole name in a `title`) on its bottom edge; a node with no role adds no byte and the box never changes size, so the SVG of a role-free graph keeps its pinned sha1 (`test_static_js.py`).

Server endpoints the frontend relies on (defined in `server/`): `GET /api/auth`, `/api/config`, `/api/info`, `/api/dashboard/config`, `/api/instances`, `/api/activity`, the `/api/fsm/...`, `/api/workflow/...`, `/api/agent/...`, `/api/builder/...` routes, `GET /api/agent/types`, `GET /api/agent/visualize?agent_type=` (an executable id, default `react`), `GET /api/workflow/visualize?workflow_id=` (default `order_processing`), the Knowledge routes `/api/okf/...` and `/api/skills/...` (listed in `pages/AGENTS.md`), and `WS /ws`. Error bodies carry `detail`.

## Data shapes

- API key storage: `sessionStorage['fsmMonitorApiKey']`, with an in-memory fallback when sessionStorage is unavailable.
- WebSocket auth frame (client to server, always the first frame, empty key when none is stored): `{"type": "auth", "api_key": "<key or empty>"}`.
- WebSocket push (server to client), fields read by `ws.js` `onmessage`:
  - `type === 'metrics'` -> `updateMetrics(data.data)`.
  - `events` -> `updateEvents(events)`.
  - `instances` -> hashed with `hashInstances`; on change stored in `state.instances`, then `renderInstanceGrid()` and, on the control page, `renderUnifiedTable()`.
  - `agent_updates` -> `updateRunningAgents(...)` (per running agent: progress fields and `log_entries`, a change signal).
  - `workflow_updates` (ids of running workflows) -> schedules `refreshActivityTable` (key `dash-activity-wf`, 3000 ms) on dashboard, or `refreshDetailPanel(id, 'workflow')` (key `ctrl-detail-wf`, 2000 ms) when a workflow is selected on control.
  - `logs` (non-empty) -> `appendLogs(logs)`.
  - `dashboard_config_version` -> `dashboardConfigChanged()` (refetches `/api/dashboard/config`).
- Main page-level payloads: instance (`instance_id`, `instance_type` fsm|workflow|agent, `label`, `status`, `source`, `conversation_count`, `agent_type`, `task`, `active_workflows`, `created_at`); activity row (`item_type` fsm_conversation|agent_task|workflow_instance, `item_id`, `instance_id`, `label`, `current_step`, `detail`, `status`, `is_terminal`); config (`refresh_interval`, `max_events`, `max_log_lines`, `log_level`, `show_internal_keys`, `auto_scroll_logs`); log record (`timestamp`, `level`, `module`, `line`, `message`, `conversation_id`).
- `flows.json`: `{workflows: {<id>: {name, description, nodes[], edges[]}}}` (no `agents` key since plan 659c07c3: an agent graph is `{fsm, nodes, edges}` from `GET /api/agent/visualize?agent_type=<id>`). Node `{id, label, description, is_initial, is_terminal}` (workflow nodes also carry `step_type`). Edge `{from, to, label}`.
    - Workflows: `order_processing`, `data_pipeline`, `approval_flow`, `parallel_processing`, `timer_wait`.
  - `server/application.py` `_load_flows()` reads it into `_flows` inside `configure()`, and again in `get_flows()` when `_flows` is empty (a missing file gives `{"workflows": {}}`). Served by the workflow visualize route; an unknown name gives 404 with `detail`. Also reachable raw at `/static/flows.json`.

## Invariants and constraints

- XSS: build HTML with `esc()` on every interpolated value; Markdown only through `renderMarkdown` (escapes first); server enum-like values in class attributes go through a whitelist (`levelClass`, `safeClass`, page-level sets). `showStatus` `color` and `renderGraph` `opts` are not escaped: pass constants only.
- Element ids and `data-action` names are a contract between `templates/index.html`, `app.js`, and `pages/`. Renaming one side silently breaks the feature (lookups are null-guarded).
- The server's `no_cache_static` middleware sets `Cache-Control: no-cache, no-store, must-revalidate` on `/static/` paths, so there is no cache-busting in file names.
- WebSocket endpoint is `/ws` on the same host; REST is `/api/...`. The auth frame must be the first frame the client sends. Only one live socket: `connectWS` detaches the old one's handlers first.
- The API key lives only in `sessionStorage` (or memory); never in URLs, `localStorage`, or logs.
- `state` fires events only on top-level assignment; nested mutation is silent.
- `closeDrawer` must clear `state.detailPollTimer`; `openDrawer` replaces any existing timer.
- `hashInstances` covers `instance_id:status:conversation_count:active_workflows`, so a change of a count alone re-renders the grid and the table; a change to only `label` (immutable after launch) does not, until a filter, search, or page change. `refreshInstances` takes a request id before its await: a superseded reply assigns, toasts and clears nothing, and the latest request removes the "Loading instances..." spinner after every outcome.
- `flows.json` is hand-maintained and holds the workflows only, not derived from `src/fsm_llm/workflows`; update it by hand when a workflow's step graph changes. Do not put an agent graph or a list of agent ids back into the page: the selects fill from `GET /api/agent/types` (`test_agent_selects.py`).

## Dependencies

- Browser only: ES modules, `fetch`, `WebSocket`, `sessionStorage`, Clipboard API.
- External: `Inter` 400/500/600/700 and `JetBrains Mono` 400 from fonts.gstatic.com via `@font-face` URLs in `style.css` (`font-display: swap`, system font fallbacks). The CSP names that one host in `font-src`; a font, stylesheet or script URL on another host is blocked, and `test_csp.py` fails when `style.css` or `index.html` names a host the policy does not cover (add the host to `_SECURITY_HEADERS` in `server/application.py` only with a decision, D-011 and D-016 of plan bae35b90).
- Server side: `fastapi.staticfiles.StaticFiles`, the Jinja2 template, `flows.json` read by `server/application.py`. The server accepts the key as `X-API-Key` (or `Authorization: Bearer`) and gates mutating routes; `/api/auth` is never gated.

## Failure modes

- Server unreachable: WebSocket status shows "Reconnecting..." and retries indefinitely with backoff 3 s doubling to 30 s plus up to 1 s jitter; REST calls show toasts or inline errors and log to `console.error`.
- 401: one shared key prompt, one retry. After the user cancels, non-forced 401s do not reopen the prompt until a key is saved. WebSocket close 4401 stops reconnecting and opens the key prompt, unless the user already dismissed it (a late close never re-opens a cancelled prompt, plan 9283c1fd G7; the way back in is the API key field of Settings, a saved key resumes reconnecting). Close 4403 (Host/Origin refused) stops reconnecting too and shows "Host or origin refused".
- Unknown `data-action`: ignored silently. Invalid hash: `navigateFromHash` ignores hashes not in `VALID_PAGES`.
- Bad WebSocket message: parse error caught and logged; the socket stays up.
- `renderGraph` with an empty `nodes` array clears the svg and writes no viewBox.

## Working here

- New page: add `<div id="page-<name>" class="page">` and a sidebar button with `data-action="show-page" data-page="<name>"` in `templates/index.html`, a module in `pages/`, the import, `VALID_PAGES` entry, and `PAGE_REFRESH` hook in `app.js`, and a number key in `pageKeys` if wanted.
- New action: emit `data-action` (plus `data-*` args) in markup, add it to `ACTIONS` in `app.js`. Non-button clickable elements get `tabindex="0"` (and `role="button"` when they hold no nested buttons).
- New live push: add the field in the `server/websocket.py` broadcast, a branch in `services/ws.js` `onmessage`, and a handler in the `registerHandlers({...})` call in `app.js`.
- New REST call: add the route in the `server/routes_*.py` module of its group first; keep `detail` in error bodies so `fetchJson` can show it.
- New shared state: add the field with a default to `_target` in `services/state.js`. New debounced refresh: distinct `scheduleRefresh` key, cancelled where its selection is cleared.
- New launchable agent type: nothing here; a pattern file the registry rule accepts is listed by `GET /api/agent/types` and drawn by `GET /api/agent/visualize` (see `monitor/AGENTS.md`).
- Styling: reuse `:root` tokens in `style.css`; do not hardcode colors in JS except the existing inline fallbacks.
- Settings fits one screen with no vertical scroll from 1280x720 up (measured in headless Chromium): two panels in `.settings-grid` (Monitor Settings with System Info and Connection; API Key with Keyboard Shortcuts), the form is the `.settings-form` grid (label, input, hint; `.form-row` is `display: contents`), the shortcuts a grid of columns. Add a setting as one more `.form-row` in that grid; a new section goes where it keeps both panels under the fold line, and `TestSettingsPageFitsOneScreen` pins the structure.
- New files ship automatically (`static/**/*`); `tests/test_packaging.py` checks every static file is covered by package data. `tests/test_fsm_llm_monitor/test_app.py` lists served JS modules and checks that `style.css`, `app.js`, `flows.json` exist and are served; update it when renaming or removing files.
- JS tests are node probes, not a framework: `tests/test_fsm_llm_monitor/test_static_js.py` runs `tests/test_fsm_llm_monitor/static_probes/*.mjs` against a copy of this folder on a small DOM stand-in (`stub.mjs`), with no bundler, npm or network. They skip when `node` 18 or newer is not on PATH and fail on a Linux GitHub Actions leg without it; add a probe per behaviour fix, and a pure-Python source regex where a probe is not practical. Run `pytest tests/test_fsm_llm_monitor/`, then verify by running `fsm-llm-monitor` (http://127.0.0.1:8420) and watching the browser console.
