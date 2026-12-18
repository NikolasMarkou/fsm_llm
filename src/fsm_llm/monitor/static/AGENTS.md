# static

Path: `src/fsm_llm/monitor/static`
Purpose: Framework-free browser frontend of the FSM-LLM Monitor dashboard: ES modules and one stylesheet.

## Scope

The monitor is the `fsm_llm.monitor` subpackage of the `llm-fsm` distribution: a FastAPI dashboard, started with `fsm-llm-monitor`, that launches, observes and drives FSM (finite state machine) conversations and agents. This folder is everything served under `/static/` (`src/fsm_llm/monitor/server/application.py`: `STATIC_DIR`, `app.mount("/static", ...)`). No bundler, npm or transpile. It ships in the wheel through `pyproject.toml` package data `"fsm_llm.monitor" = ["static/**/*", "templates/*"]`.

Not here: the HTML shell with the static element ids (`src/fsm_llm/monitor/templates/index.html`; page modules create further ids at runtime, for example `conv-chat-log` in `pages/conversations.js` and `custom-panels` in `pages/dashboard.js`; the shell is served at `/` and loads `/static/style.css` and `/static/app.js` as a module), REST routes and the WebSocket server (`src/fsm_llm/monitor/server/`), presets and agent definitions (the server supplies them; agent graphs come from the executable registry over REST).

## Architecture

```mermaid
flowchart TD
    Index[templates/index.html] -->|type=module| App[app.js]
    App -->|"import * as, ACTIONS, PAGE_REFRESH, setDeps"| Pages[pages/*.js]
    App -->|connectWS, registerHandlers| WS[services/ws.js]
    App --> Auth[services/auth.js]
    App --> State[services/state.js]
    App -->|initJsonCopy, dom helpers| Utils[utils/*.js]
    Pages --> API[services/api.js]
    Pages --> State
    Pages --> Utils
    API --> Auth
    WS --> Auth
    WS --> State
    WS -->|dispatch table| Pages
    API -->|/api/...| Server[monitor server/]
    WS -->|/ws| Server
```

Layering:

- `utils/` imports only `utils/`. No network calls.
- `services/` imports `services/` and `utils/dom.js`.
- `pages/` import `services/`, `utils/` and a few siblings: `control.js` uses `conversations.js` and `dashboard.js`; `builder.js` uses `conversations.js`, `builder_design.js` and `builder_steps.js` (which uses `builder_steps_run.js`); `knowledge.js` uses `knowledge_views.js`.
- Pages never import `app.js`. `app.js` injects functions with `setDeps(...)` (builder, control, conversations, launch) and `dashboard.setNavigateToInstance(...)`. `builder_design.js` reaches `builder.js` through an object given to its `setHost`, so there is no cycle.

## Control flow in `app.js`

- Boot: `checkAuthRequired()` (forced key modal when a key is required and none is stored), an `onApiKeyChange` hook (on a saved key: `refreshInstances` plus `PAGE_REFRESH[currentPage]`), `connectWS()`, `settings.loadSettings()`, dashboard config, instances and activity loads, `visualizer.initVizDivider()`, `visualizer.initVizEditor()`, `initJsonCopy()`, a 1 s clock, the 10 s poll, then `navigateFromHash()`.
- `showPage(page)`: toggles the `active` classes, sets `state.currentPage`, replaces the hash, closes the drawer when leaving `control`, runs `PAGE_REFRESH[page]` (`logs` loads the stream, the Runs panel and the Event log panel), and calls `visualizer.showAgentGraph()` when the Visualizer opens on its Agents tab.
- `navigate(page)`: the path for sidebar and mobile buttons, number keys and hash changes. It answers an open Knowledge confirm no, and leaving Knowledge with unsaved edits asks first through `knowledge.afterLeave` (a no puts the hash back to `#knowledge`). `beforeunload` asks while `knowledge.isDirty()`.
- Clicks: one `document` listener finds `closest('[data-action]')`, stops propagation when that element is nested in another `[data-action]`, and calls `ACTIONS[action](el, event)`. No inline `onclick`. Pages take one action each and sub-route it by a data attribute (see below).
- Backdrop actions (`close-modal-backdrop`, `close-shortcuts-backdrop`, `close-apikey-backdrop`, `knowledge-confirm-backdrop`) act only when `e.target` is the overlay itself; `e.currentTarget` is `document`.
- `input` routing by id: `inst-search`, `activity-search`, `ctrl-search`, `log-filter`, any id starting `knowledge-` to `knowledge.onInput`, and any id starting `steps-` to `steps.onInput` (a Steps form field marks the form unsaved; the Run panel's own `steps-run-` ids do not).
- `change` routing by id: `viz-preset-select`, `viz-agent-type`, `launch-agent-type`, `launch-fsm-source`, `knowledge-okf-type`, and ids starting `steps-agent-` to `steps.onChange`.
- Three actions take a sub-route from a data attribute: `design` (`data-design`), `steps` (`data-steps`) and `knowledge` (`data-k`). `builder-mode` (`data-mode`) switches the Builder between Chat and Steps.
- `switch-tab` is generic; showing a `knowledge-tab-*` tab loads its list, and leaving a Knowledge tab with unsaved edits asks first.
- Keys: Ctrl/Cmd+S saves on the Knowledge page only. Escape closes only the API key modal if open, else only the Knowledge confirm if open, else the shortcuts overlay, launch modal and drawer. Enter without Shift submits in the chat, builder, log filter, API key, OKF search and Knowledge create inputs. Enter or Space clicks a focused non-native `[data-action]` element. Outside inputs and with no key modal or confirm open: `1` dashboard, `2` control, `3` visualizer, `4` logs, `5` builder, `6` settings, `7` knowledge, `?` shortcuts.
- Poll every 10 s: instances on dashboard and control (plus control center or activity table), `logs.syncLogs()` on logs.

## Key files

| Path | Role | Notes |
| --- | --- | --- |
| `app.js` | Boot, navigation, delegation, shortcuts, polling | Exports nothing. `VALID_PAGES` = dashboard, control, visualizer, logs, builder, knowledge, settings |
| `style.css` | Dark theme and all component styles | Tokens on `:root` (`--bg`, `--surface`, `--primary`, `--text*`, `--json-*`, `--space-*`, `--radius-*`, `--shadow-*`, `--font-body`, `--font-mono`); `@font-face` rules at the top |
| `pages/` | One module per screen or panel | See child interface below |
| `services/` | REST client, API key, shared state, WebSocket | `api.js`, `auth.js`, `state.js`, `ws.js` |
| `utils/` | Escaping, dialogs, formatting, Markdown, JSON views, SVG graphs | `dom.js`, `format.js`, `markdown.js`, `json_highlight.js`, `json_copy.js`, `graph.js` |

## Public interface

`pages/` (HTML built as strings; `onX`/`loadX` functions called from `app.js`):

| Module | Owns | Main exports | Server routes |
| --- | --- | --- | --- |
| `dashboard.js` | Metrics, event feed, instance grid, activity, custom panels | `refreshInstances`, `updateMetrics`, `updateEvents`, `renderInstanceGrid`, `refreshActivityTable`, `loadDashboardConfig` | `/api/instances`, `/api/activity`, `/api/dashboard/config` |
| `control.js` | Instance table and detail drawer (2 s poll) | `openDrawer`, `closeDrawer`, `navigateToInstance`, `refreshDetailPanel`, `refreshControlCenter`, `updateRunningAgents` | `/api/instances/...`, `/api/fsm/...`, `/api/agent/...` |
| `conversations.js` | Conversation detail and chat in the drawer | `showConversationInDrawer`, `showConversationDetail`, `sendChatMessage`, `endConversation` | `/api/conversations/{id}`, `/api/fsm/{id}/converse`, `/end` |
| `launch.js` | Launch modal: FSM, agent with stub tools, library | `showLaunchModal`, `doLaunchFSM`, `doLaunchAgent`, `doLaunchLibraryFSM`, `doLaunchLibraryExecutable`, `validateLibraryFSM` | `/api/fsm/launch`, `/api/agent/launch`, `/api/library`, `/api/fsm/validate` |
| `visualizer.js` | FSM and agent graphs | `visualizeFSM`, `visualizeGraph`, `showAgentGraph`, `initVizDivider`, `initVizEditor` | `/api/fsm/visualize`, `/api/agent/visualize?agent_type=` |
| `builder.js` | Meta-builder chat, result, save, launch | `startBuilderSession`, `sendBuilderMessage`, `saveBuilderToLibrary`, `launchBuilderResult` | `/api/builder/start`, `/send`, `DELETE /api/builder/{id}` |
| `builder_steps.js`, `builder_steps_run.js` | Steps mode of the Builder: the card editor (add, remove, reorder, Save, Open) and its Run panel (start, poll, Cancel, reattach) | `onShow`, `onAction`, `onInput`, `onChange`, `isDirty`, `onPageShow`; `setHost`, `refresh`, `resume`, `start`, `cancel`, `attachStored` | `/api/pipeline/catalog`, `/api/pipeline`, `/api/pipeline/{name}`, `/api/pipeline/run`, `/api/pipeline/run/{id}`, `.../cancel` |
| `builder_design.js` | Design workspace, on for replies with a `design` object | `setHost`, `applyReply`, `runCommand`, `onAction` | `/api/builder/command`, `/api/builder/progress/{id}`, `/api/builder/sessions` |
| `logs.js` | Live log stream | `appendLogs`, `syncLogs`, `onShowLogs`, `refreshLogs` | `/api/logs` |
| `eventlog.js` | Read-only Event log panel | `loadEventLogs`, `openEventLog`, `loadMoreEventLog` | `/api/eventlog`, `/api/eventlog/{id}` |
| `runs.js` | Read-only Runs panel | `loadRuns` | `/api/runs` |
| `knowledge.js`, `knowledge_views.js` | OKF bundle and Agent Skills viewer and editor; views holds the two format adapters | `loadKnowledge`, `onAction`, `onInput`, `save`, `afterLeave`, `isDirty`, `answerConfirm` | `/api/okf/...`, `/api/skills/...` |
| `settings.js` | Monitor config, system info, API key field | `loadSettings`, `saveSettings`, `resetSettings` | `/api/config`, `/api/info` |

`services/`:

- `api.js`: `fetchJson(url, opts)`, `postJson(url, data, opts)` (add `X-API-Key`, prompt and retry once on 401, throw `Error(detail)` with `.status` and `.body`), and helpers `loadPresets`, `launchAndStart`, `loadAgentTypes`, `agentRow`, `toolsRequired`, `listLibrary`, `saveToLibrary`, `validateFsm`, `listOkfBundles`, `listSkills`.
- `auth.js`: `getApiKey`, `setApiKey`, `clearApiKey`, `onApiKeyChange`, `checkAuthRequired`, `requestApiKey({force, message})`, `submitApiKeyModal`, `cancelApiKeyModal`, `isApiKeyModalOpen`.
- `state.js`: `state`, `scheduleRefresh(key, fn, delayMs)`, `cancelRefresh(...keys)`, `WS_MAX_DELAY = 30000`, `DEFAULT_AGENT_TYPE = 'react'`.
- `ws.js`: `connectWS()`, `registerHandlers(handlers)`. `app.js` registers `updateMetrics`, `updateEvents`, `renderInstanceGrid`, `renderUnifiedTable`, `updateRunningAgents`, `appendLogs`, `refreshActivityTable`, `showConversationDetail`, `refreshDetailPanel`, `dashboardConfigChanged`.

`utils/`:

- `dom.js`: `esc`, `$`, toasts and status lines, `statusBadge`, `openDialog`/`closeDialog` (focus trap and restore), `pager`, `fillSelect`, `jsonViewHtml`, `copyToClipboard`, shape guards `isObject`/`asObject`/`asArray`, and other markup helpers.
- `format.js`: `formatTime`, `relativeTime`, `formatNumber`.
- `markdown.js`: `renderMarkdown(text)`; escapes first; no links or images.
- `json_highlight.js`: `tokenizeJson`, `renderJson`, `highlightJsonIn`, `attachJsonOverlay`; renders with `textContent` only.
- `json_copy.js`: `initJsonCopy()`; one floating Copy button for all JSON views.
- `graph.js`: `renderGraph(svgId, {nodes, edges}, opts)`; BFS layered SVG, writes `x`/`y` onto the passed nodes.

## Data shapes

- WebSocket first frame, client to server: `{"type": "auth", "api_key": "<key or empty>"}`.
- WebSocket push fields read by `ws.js` (any subset): `type: "metrics"` with `data`, `events`, `instances` (applied only when `hashInstances` changed), `agent_updates`, `logs`, `dashboard_config_version`.
- Instance: `instance_id`, `instance_type` (`fsm|agent`), `label`, `status`, `source`, `conversation_count`, `agent_type`, `task`, `created_at`.
- Activity row: `item_type` (`fsm_conversation|agent_task`), `item_id`, `instance_id`, `label`, `current_step`, `detail`, `status`, `is_terminal`.
- Log record: `timestamp`, `level`, `module`, `line`, `message`, `conversation_id`.
- Graph node: `id`, `label`, `is_initial`, `is_terminal`, `step_type`, `description`, `role`; edge: `{from, to, label?}`.

## Invariants and constraints

- XSS: every interpolated value goes through `esc()` or a whitelist; Markdown only through `renderMarkdown`. Not escaped by the helpers, so pass constants or pre-escaped text only: `showStatus` `color`, `renderPagination`/`pager` `action`, `chatBubble` `body` and `cls`, `jsonViewHtml` `tag`, `renderGraph` `svgId` and `opts`.
- Element ids and `data-action` names are a contract between `templates/index.html`, `app.js` and `pages/`. An id may be defined in the template or in markup a page module writes at runtime, so search both before renaming one. Lookups are mostly null-guarded, so a one-sided rename usually breaks a feature silently.
- Async paths that paint compare a token or sequence number first, on success and on failure.
- `state` is a plain object with no proxy and no change events; the writer must trigger any redraw.
- One live socket: `connectWS` detaches the previous one first. The auth frame is the first frame sent.
- The API key lives only in `sessionStorage['fsmMonitorApiKey']` or a module variable; never in URLs, `localStorage` or logs.
- `closeDrawer` must clear `state.detailPollTimer`. Scheduled refresh callbacks read the selection from `state` when they fire.
- Dialogs are opened and closed with `openDialog`/`closeDialog` as a pair; hiding one through `style.display` keeps trapping Tab.
- A read-only conversation (no known owning instance) has no chat input and no End, and is never bound to a guessed FSM.
- Knowledge saves carry the digest the document opened with; a 409 keeps the user's text; there is no Overwrite control.
- After a launch succeeded, a failure to start the first conversation is not reported as `Launch failed` (a retry would create a second instance).
- A node with no `role` adds no byte to the graph SVG.
- The server sends `Cache-Control: no-cache, no-store, must-revalidate` for `/static/`, so file names carry no cache-busting.

## Dependencies

- Browser APIs only (ES modules, `fetch`, `WebSocket`, `sessionStorage`, Clipboard API). No npm packages.
- External host: fonts.gstatic.com for Inter and JetBrains Mono (`@font-face` in `style.css`). The server CSP allows that one host in `font-src`; `tests/test_fsm_llm_monitor/test_csp.py` checks hosts named by `style.css` and `index.html`.
- Server: REST under `/api/...`, `WS /ws`. Error bodies carry `detail`, which `fetchJson` shows.

## Failure modes

- Server unreachable: the socket retries with a delay from 3 s doubling to 30 s plus up to 1 s jitter; REST failures show a toast or inline status.
- 401: one shared key prompt, one retry. After a cancel, non-forced 401s do not reopen the prompt until a key is saved.
- WebSocket close 4401: no reconnect until a key is saved; the prompt opens unless it was dismissed. Close 4403 (Host or Origin refused): no reconnect.
- Unparsable WebSocket message: caught and logged, the socket stays open.
- Unknown `data-action` or a hash not in `VALID_PAGES`: ignored.
- Optional server features that are off: `/api/runs` 404 hides the Runs panel; `/api/library` 404 and `okf not configured` / `skills not configured` show an empty state.

## Working here

- New page: a `<div id="page-<name>" class="page">` and nav button (`data-action="show-page" data-page="<name>"`) in `templates/index.html`, a module in `pages/`, then the import, `VALID_PAGES` entry, `PAGE_REFRESH` hook and optionally a `pageKeys` entry in `app.js`.
- New action: emit `data-action` plus `data-*` args and add it to `ACTIONS`. Clickable non-button elements get `tabindex="0"`, and `role="button"` only when they hold no nested buttons.
- New live push: add the field to the broadcast in `server/websocket.py`, a branch in `services/ws.js` `onmessage`, and a handler in the `registerHandlers({...})` call in `app.js`.
- New REST call: add the route in the matching `server/routes_*.py` first and keep `detail` in error bodies.
- New shared state: add the field with its default to the `state` object literal in `services/state.js`.
- New JSON panel: write it with `jsonViewHtml` and call `highlightJsonIn` after assigning `innerHTML`.
- A new launchable agent pattern needs no change here; the selects fill from `GET /api/agent/types`.
- Styling: reuse the `:root` tokens in `style.css`. The Settings page is built to fit one screen; `TestSettingsPageFitsOneScreen` in `tests/test_fsm_llm_monitor/test_app.py` pins its structure.
- Read `// DECISION plan-.../D-NNN` comments before editing next to them.
- New files ship automatically; `tests/test_packaging.py` checks package data coverage. `test_app.py` holds lists of served and existing JS files; update them on a rename or removal.
- Test from the repo root: `.venv/bin/python -m pytest tests/test_fsm_llm_monitor/`. `test_static_js.py` runs the node probes in `tests/test_fsm_llm_monitor/static_probes/` on a DOM stand-in (`stub.mjs`); without node 18 or newer they skip locally and fail on a Linux GitHub Actions leg. Add a probe for a behavior fix, and check UI changes in a browser with `fsm-llm-monitor` at `http://127.0.0.1:8420`.
