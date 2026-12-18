# pages

Path: `src/fsm_llm/monitor/static/pages`
Purpose: Page-level ES modules of the FSM-LLM Monitor browser dashboard (vanilla JS, no build step). Each renders a screen or panel as HTML strings and calls the monitor REST API.

## Scope

The Monitor is the `fsm_llm.monitor` subpackage of the `llm-fsm` distribution: a FastAPI dashboard started with `fsm-llm-monitor`. This folder holds the page modules served under `/static/pages/`.

Here: Dashboard, Control Center (table and detail drawer), Conversations (drawer sub-view), Launch modal, Visualizer, Builder (Chat mode with the design workspace, and Steps mode with its Run panel), Logs, Event log panel, Runs panel, Knowledge (OKF bundles and Agent Skills folders), Settings.

Not here: routing, click delegation, the `ACTIONS` map and the 10 s poll (`src/fsm_llm/monitor/static/app.js`); HTTP helper, shared state, auth, WebSocket (`src/fsm_llm/monitor/static/services/`); escaping, formatting, Markdown, JSON colouring, graph drawing (`src/fsm_llm/monitor/static/utils/`); markup and element ids (`src/fsm_llm/monitor/templates/index.html`); styles (`static/style.css`); REST routes (`src/fsm_llm/monitor/server/`).

## Architecture

```mermaid
flowchart TD
    App[static/app.js] -- "setDeps, ACTIONS, PAGE_REFRESH" --> Pages[pages/*.js]
    WS[services/ws.js] -- "registerHandlers table in app.js" --> Pages
    Pages -- "fetchJson / postJson" --> API["/api/... on the monitor server"]
    Pages -- "read/write" --> State[services/state.js state]
    B[builder.js] -- "setHost(host)" --> D[builder_design.js]
    B -- "import * as design" --> D
    B -- "import * as steps" --> S[builder_steps.js]
    S -- "import * as run, setHost" --> R[builder_steps_run.js]
    K[knowledge.js] -- "ADAPTERS" --> KV[knowledge_views.js]
    C[control.js] --> CV[conversations.js]
    C --> DB[dashboard.js]
    B --> CV
```

- Pages never import `app.js`. Functions from other layers arrive by `setDeps(deps)` (`builder`, `control`, `conversations`, `launch`) and `dashboard.setNavigateToInstance(fn)`.
- Direct page-to-page imports: `control.js` takes `showConversationInDrawer` and `refreshInstances`; `builder.js` takes `addTypingIndicator`, `removeTypingIndicator`, `showConversationInDrawer`, all of `builder_design.js` and all of `builder_steps.js`; `builder_steps.js` takes all of `builder_steps_run.js`; `knowledge.js` takes `knowledge_views.js`. `builder_design.js` imports only `services/api.js` and `utils/dom.js` and reaches `builder.js` through the object given to `setHost`, so there is no import cycle. `builder_steps_run.js` gets the form's name, dirty flag and busy flag through its own `setHost`, which `builder_steps.js` calls at import.
- Page-local state is module-level `let`. Cross-page state is on `state`: `currentPage`, `instances`, `selectedDetailId`, `selectedDetailType`, `selectedConvId`, `selectedConvInstanceId`, `selectedConvReadOnly`, `detailPollTimer`, `capabilities`, `agentTypes`, `autoScrollLogs`, `_lastContextData`.

## Key files

| File | Role | Notes |
| --- | --- | --- |
| `dashboard.js` | Metric tiles, usage tiles, event feed (50 entries), instance grid (12/page), activity table (20/page), custom panels and alerts | `refreshInstances` is shared and carries a request id; a superseded reply changes nothing |
| `control.js` | Instance table (25/page), drawer, FSM and agent detail, agent tool calls, cancel and destroy | Drawer polls every 2000 ms while on Control and no conversation is selected. `_isActState` is the one place that maps `act` and `run_*` state names to a tool state |
| `conversations.js` | Conversation detail and chat in the drawer, End conversation | `_detailRequestId` drops stale replies; owner is the explicit instance id, else the snapshot's `instance_id`, else read-only |
| `launch.js` | Launch modal: FSM (preset or JSON), agent with stub tools, library list (FSMs, saved agents and workflows) | `TOOL_TEMPLATES` holds the stub tools; `_modalEpoch` cancels the post-launch redirect if the modal was closed or reopened |
| `visualizer.js` | FSM and agent graphs, Roles tab, preset dropdown, split pane | `_vizSeq` per type drops late replies |
| `builder.js` | Meta-builder chat session, result panel, Edit JSON, Save to library, launch, Chat/Steps mode switch (`setBuilderMode`) | `_sessionToken` drops replies of abandoned sessions; `_beginRequest` is the one request slot for sends and design commands |
| `builder_steps.js` | Steps mode of the Builder: cards (add, remove, reorder), agent and tool pickers from the served catalog, Save, Open, dirty flag | Card text is set as `.value`; every interpolated value goes through `esc()`; tokens `_gate` (Save, Open), `_catGate` (catalog), `_listGate` (Open list); `MAX_CARDS` = 20 mirrors the server's `PIPELINE_MAX_CARDS` |
| `builder_steps_run.js` | Run panel of the Steps mode: Start, status poll, one Cancel, reattach | `_runGate` token drops late replies; poll is a timeout chain every 2000 ms (`POLL_MS`); the last run id per pipeline is kept in `sessionStorage` under `fsmMonitorPipelineRun:` plus the name; settings left blank use the server defaults |
| `builder_design.js` | Design workspace: tabs Draft, Diagram, Diff, Checks, Try, Versions; `/command` bar; suggestion cards; stage-progress poll; Open saved and Resume | Active only for a reply with a `design` object. Moves `#builder-result-graph`, `#builder-result-panel`, `#builder-status` into the workspace on mount and puts them back on unmount. Registers its own `keydown`, `input`, `change` listeners on `document` at import |
| `logs.js` | Log stream: pills, search, pause, clear, error badge | Pause buffer 5000, DOM 1000, de-dup set 10000, key `timestamp\|level\|module:line\|message` |
| `eventlog.js` | Read-only Event log panel of the Logs page | Pages with `?since_seq=`; stops at `EVENTLOG_MAX_ROWS` (2000); `_token` bumped by every open |
| `runs.js` | Read-only Runs panel of the Logs page (`loadRuns`) | One `GET /api/runs`; a 404 hides `#runs-panel`; `_token` drops stale replies |
| `knowledge.js` | Knowledge page controller: lists, browse area, document view and editor, save/delete/create, confirm modal, leave guard | One record per tab (`okf`, `skills`), one request token per pane (`list`, `browse`, `detail`, `check`) |
| `knowledge_views.js` | The `OKF` and `SKILLS` format adapters, `issuesHtml`, `diffHtml` | URLs, bodies, list rows and views only; no state |
| `settings.js` | Monitor config form, system info, role catalog line, API key field | Client bounds in `LIMITS`; Reset values in `DEFAULTS` |

## Public interface

Exports used by `app.js`, `ws.js` or sibling pages:

- `dashboard.js`: `loadDashboardConfig`, `clearDashboardConfig`, `updateMetrics(m)`, `updateEvents(events)`, `renderInstanceGrid`, `refreshInstances`, `refreshActivityTable`, `toggleActivityEnded`, `onInstSearchInput`, `onActivitySearchInput`, `instPagePrev/Next`, `activityPagePrev/Next`, `navigateToInstance` (let), `setNavigateToInstance(fn)`.
- `control.js`: `setDeps({showPage})`, `filterControlInstances(filter, btn)`, `onCtrlSearchInput`, `refreshControlCenter`, `renderUnifiedTable`, `ctrlPagePrev/Next`, `openDrawer(id, type, {fetchDetail})`, `closeDrawer`, `navigateToInstance(id, type)`, `refreshDetailPanel(id, type)`, `updateRunningAgents(updates)`, `startConversationOn(id)`, `destroyInstance(id)`, `cancelAgent(id)`.
- `conversations.js`: `setDeps(deps)`, `showConversationInDrawer(instanceId, convId)` (empty `instanceId` = read-only attached-API conversation), `drawerBack`, `showConversationDetail(convId)`, `endConversation(instanceId, convId)`, `copyContextData`, `sendChatMessage`, `addTypingIndicator(el)`, `removeTypingIndicator()`.
- `launch.js`: `setDeps(deps)`, `showLaunchModal`, `closeLaunchModal`, `toggleLaunchFSMSource`, `filterPresets(cat)`, `selectPreset(card)`, `doLaunchFSM(btn)`, `loadLibrary`, `doLaunchLibraryFSM(btn)`, `doLaunchLibraryExecutable(btn)`, `validateLibraryFSM(btn)`, `addToolFromTemplate`, `addStubTool`, `onAgentTypeChange`, `doLaunchAgent(btn)`.
- `visualizer.js`: `visualizeGraph(type, typeValue)` -> `true` ok, `false` failed (toast), `null` nothing to draw or superseded; `showAgentGraph()`, `visualizeFSM`, `switchVizDetail(tab, btn)`, `useFSMPreset(id)`, `initVizDivider`, `initVizEditor`.
- `builder.js`: `setDeps(deps)`, `onShowBuilder`, `setBuilderMode(mode)` (`'steps'` shows the Steps form, anything else Chat), `startBuilderSession(extra)`, `sendBuilderMessage`, `cancelBuilderSend`, `editBuilderResult`, `copyBuilderResult`, `downloadBuilderResult`, `saveBuilderToLibrary`, `launchBuilderResult`, `resetBuilder`, `builderJumpToLatest`, `onBuilderScroll`.
- `builder_steps.js`: `onShow`, `onAction(el)`, `onInput(el)`, `onChange(el)`, `onPageShow`, `isDirty`.
- `builder_steps_run.js`: `setHost(host)` (`{name(), dirty(), busy()}`), `refresh`, `resume`, `start`, `cancel`, `attachStored(name)`, `onPageShow`.
- `builder_design.js`: `setHost(host)`, `applyReply(data)` (true when the workspace is on), `runCommand(command, args, {echo, verb})`, `parseCommand(text)`, `interceptInput(text)`, `adoptEdit(doc)`, `canAdopt`, `saveDraft(name, allowInvalid)`, `canSave`, `canSaveInvalid(kind)`, `savePrefill(artifact)`, `summaryCardsHtml(artifact, kind)`, `runReportHtml(run, canFix)`, `onAction(el)`, `onInput(e)`, `onChange(e)`, `onTryKey(e)`, `onTabKeydown(e)`, `loadStartLists`, `reset`, `isActive`, `isReadOnly`, `TABS`, and request/paint hooks (`onRequestStart`, `onRequestEnd`, `onSessionEnded`, `setInternalState`, `afterPaint`, `showSuggestions`, `placeholder`, `completeStatus`).
- `logs.js`: `toggleLogPill(btn)`, `onLogSearchInput`, `logJumpToLatest`, `onLogScroll`, `toggleLogPause`, `clearLogs`, `appendLogs(logs)`, `onShowLogs`, `syncLogs`, `refreshLogs`.
- `eventlog.js`: `loadEventLogs`, `openEventLog(convId)`, `loadMoreEventLog`.
- `runs.js`: `loadRuns`.
- `knowledge.js`: `loadKnowledge(tab?)`, `openGroup(tab, name, filter?)`, `openDoc(tab, ref)`, `search`, `onAction(el)` (routed by `data-k`), `onInput(el)`, `validate(tab)`, `save(tab?)`, `createGroup(tab)`, `activeTab`, `openDocument(tab)`, `isDirty(tab?)`, `answerConfirm(yes)`, `confirmOpen`, `afterLeave(go, stay?, tabs?)`.
- `knowledge_views.js`: `OKF`, `SKILLS`, `ADAPTERS`, `issuesHtml(issues, truncated)`, `diffHtml(reply)`.
- `settings.js`: `loadSettings`, `saveSettings`, `resetSettings`, `saveApiKeySetting`, `clearApiKeySetting`.

`data-action` values emitted directly in this folder's markup: `open-drawer`, `start-conv`, `cancel-agent`, `destroy-instance`, `go-to-conv`, `end-conversation`, `copy-context`, `navigate-instance`, `activity-row-click`, `clear-dashboard-config`, `filter-presets`, `select-preset`, `remove-stub-tool`, `launch-library-fsm`, `launch-library-executable`, `validate-library-fsm`, `open-eventlog`, `eventlog-more`, `design` (with `data-design`), `steps` (with `data-steps`), `knowledge` (with `data-k`). Pagination actions (`ctrl-page`, `inst-page`, `activity-page`, each with `-prev` and `-next`) are emitted by `pager()` in `utils/dom.js`. The `builder-mode` buttons (`data-mode`) are in `templates/index.html`.

## REST endpoints used

| Caller | Method and path |
| --- | --- |
| dashboard, control | `GET /api/instances`, `DELETE /api/instances/{id}`, `GET /api/instances/{id}/events?limit=100`, `GET /api/activity`, `GET`/`DELETE /api/dashboard/config` |
| control, conversations | `GET /api/fsm/{id}/conversations`, `POST /api/fsm/{id}/start`, `/converse` `{conversation_id, message}`, `/end` `{conversation_id}`, `GET /api/conversations/{id}`, `GET /api/agent/{id}/status`, `POST /api/agent/{id}/cancel` |
| launch, builder | `POST /api/fsm/launch` (through `launchAndStart`), `POST /api/agent/launch`, `GET /api/capabilities`, `GET`/`POST /api/library`, `POST /api/fsm/validate` (through `services/api.js`), `GET /api/presets`, `GET /api/agent/types` |
| visualizer, builder | `POST /api/fsm/visualize`, `GET /api/fsm/visualize/preset/{id}`, `GET /api/preset/fsm/{id}`, `GET /api/agent/visualize?agent_type=<id>` |
| builder | `POST /api/builder/start`, `POST /api/builder/send`, `DELETE /api/builder/{id}?force=true` |
| builder_steps | `GET /api/pipeline/catalog`, `POST /api/pipeline`, `GET /api/pipeline/{name}`, `GET /api/library` |
| builder_steps_run | `POST /api/pipeline/run`, `GET /api/pipeline/run/{id}`, `POST /api/pipeline/run/{id}/cancel` |
| builder_design | `POST /api/builder/command` `{session_id, command, args}`, `GET /api/builder/progress/{id}`, `GET /api/builder/sessions` |
| knowledge | `/api/okf`, `/api/okf/{bundle}`, `/api/okf/{bundle}/concept`, `/api/okf/{bundle}/validate`, `/api/skills`, `/api/skills/{folder}`, `/api/skills/{folder}/file`, `/api/skills/{folder}/validate` (GET, POST, DELETE as the adapters build them) |
| logs, eventlog, runs | `GET /api/logs?limit=&level=`, `GET /api/eventlog`, `GET /api/eventlog/{id}[?since_seq=]`, `GET /api/runs` |
| settings | `GET`/`POST /api/config`, `GET /api/info`, `GET /api/capabilities` (the `roles` names), `GET /api/auth` (through `services/auth.js`) |

## Data shapes

- Instance: `instance_id`, `instance_type` (`fsm|agent`), `label`, `status`, `source`, `conversation_count`, `agent_type`, `task`, `created_at`.
- Activity row: `item_type` (`fsm_conversation|agent_task`), `item_id`, `instance_id`, `label`, `current_step`, `detail`, `status`, `is_terminal`.
- Conversation detail: `conversation_id`, `instance_id`, `current_state`, `state_description`, `is_terminal`, `stack_depth`, `role`, `context_data`, `message_history`, `last_extraction`, `last_transition`, `last_response`, `classification_results`, `transition_classification`, `cut_off{reply, fields}`.
- Builder reply: `session_id`, `reply` or `response`, `reply_kind` (`command` renders as preformatted text, `refused` is a refused command), `reason`, `internal_state`, `is_complete`, `artifact`, `artifact_json`, `artifact_type`, `is_valid`, `runnable`, `validation_errors`, `validation_warnings`, `repair_rounds_used`, `error`, `design`.
- `design` object fields read: `active`, `kind`, `editable`, `editable_reason`, `loaded_name`, `session_name`, `model_label`, `banner`, `versions[{number, current, is_valid, source, change, warning_count}]`, `can_undo`, `can_redo`, `suggestions`, `check{errors, warnings, info, is_valid}`, `diff{from, to, changes, text}`, `run`.
- Design commands sent: `show`, `diff`, `check`, `undo`, `redo`, `goto`, `fix`, `try`, `adopt`, `save`, `save_session`.
- Steps catalog (`GET /api/pipeline/catalog`): `{agents: [{id, label, description, group, takes_tools}], tools: [{name, description, flagged}], tools_available}`. Agent groups the select shows, in order: `With tools`, `Decompose and reason`, `Reasoning`, `Other`; a card whose agent is no longer offered goes in a last group.
- Steps pipeline (`POST /api/pipeline` body, `GET /api/pipeline/{name}` reply): `{name, description, cards: [{id, agent, task, tools}]}`; the save reply carries `name` and `warnings`.
- Steps run: start body `{name, request, model?, seconds?, max_tokens?}`, reply `instance_id`; status reply `{status, steps: [{id, status, reason, answer}], budget, error, answer}` where `status` `running` keeps the poll going; cancel reply `{cancelled}`.
- Knowledge document record: `{ref, label, text, digest, editable, reason, viewHtml, eol}`; `ref` is `{bundle, id}` or `{folder, path}`; save body carries `expected_digest` (`null` creates).

## Invariants and constraints

- Escape every interpolated value with `esc()`. User chat text is escaped; assistant text goes through `renderMarkdown` (escapes first). Class names built from server values go through a whitelist (`levelClass`, `_INSTANCE_TYPES`, `_pick` in `builder_design.js`, `pick` and `DIFF_KINDS` in `knowledge_views.js`). Numbers placed in `style` are coerced and clamped.
- Async paths compare a token or sequence number before painting, on success and on failure. Keep this for any new request that paints.
- Drawer: `refreshDetailPanel` allows one request in flight per `type:id` and queues one more; `openDrawer`/`closeDrawer` call `_resetDetailRequests`. `closeDrawer` must clear `state.detailPollTimer`. Detail HTML is rewritten only when it changed, keeping drawer and `.chat-container` scroll.
- Conversations: a read-only view (`selectedConvReadOnly`) has no chat input and no End button, and `sendChatMessage`/`endConversation` refuse before any POST. Never bind a conversation to a guessed FSM. One chat send at a time; a re-render of the conversation being answered is deferred until the send ends, but only while the DOM already shows it.
- `renderUnifiedTable` updates the filter chip counts before its hash early return (the counts read the unfiltered list). `hashInstances` gates re-render of grid and table.
- Launch: a launch button stays disabled for the 500 ms window after success; the redirect to Control runs only if the modal epoch (launch.js) or the session token and current page (builder.js) are unchanged. Builder FSM and agent launches share the `_launching` guard.
- Builder: a finished build keeps its session and a new message is a refine. `cancelBuilderSend` keeps the server session when the build is complete and the design workspace is active (`KEPT_CANCEL_NOTE`); otherwise it force-deletes the session and hides the input. Leaving a session force-deletes it when it is unfinished, a design session, or has a send in flight (`_discardable`).
- Builder: Edit JSON Apply only parses the text. In a design session it sends `adopt`, and a `refused` reply keeps the editor open. Launch and Save wait while the editor is open. The agent launch model comes from the Builder model field, never from `artifact.config.model`. A runnable agent document has a disabled Launch and a note that sends the user to the library.
- Builder: a design session with a draft saves through the `save` command; the page sends no `overwrite` there. Only `fix` is in `MODEL_COMMANDS` (refused client-side on a read-only draft); undo, redo, goto and adopt stay allowed. A button carrying `data-version` of another version never sends.
- Builder graph: each request and each `_hideGraph` takes the next `_graphSeq`; a reply paints only if its number is the latest.
- Steps: the form is read back into `_cards` by `_sync()` before every edit, save and catalog reload. A flagged tool (`flagged: true`) has a disabled checkbox and is never read as chosen. Save needs a name and at least one card. Open of a file the Steps compiler did not write shows the server's 400 text plus a hint to use Chat. A 404 from the catalog shows "Steps needs a library".
- Steps Run: Run is disabled while the form is dirty, a Save or Open is in flight, a run is running or no name is set, because a run reads the SAVED pipeline. Cancel is one POST per run (a failed one may be retried). A 404 on the status poll clears the stored run id. The poll stops when the page is not Builder or Steps mode is hidden; `resume()` and `onPageShow()` start it again.
- Logs: Clear remembers seen keys (`_clearedKeys`) and a server timestamp of any level (`_clearedBefore`); `refreshLogs` waits up to 3000 ms for that cursor. Search, filters and highlight all read `_logText(r)`. The sidebar badge counts ERROR/CRITICAL lines received. `state.autoScrollLogs` gates auto-scroll.
- Knowledge: stored text goes into the textarea as `.value`, never through markup. A save carries the digest the document opened with; a 409 keeps the user's text; there is no Overwrite control. A CR LF file is normalized for the dirty check and re-encoded to CR LF on validate and save; a mixed-ending file opens view only. After a 200 the textarea is not rebuilt (`_adopt`). `index.md`, `log.md` (OKF) open view only; `SKILL.md` is never deletable.
- Settings validates `refresh_interval` 0.5..60 and `max_events`/`max_log_lines` as integers 10..100000 before POST. The API key is stored through `services/auth.js` only.
- Read the `// DECISION plan-.../D-NNN` comments in `builder.js`, `builder_design.js` and `knowledge.js` before editing next to them; they state what not to do.

## Dependencies

- `../services/api.js`: `fetchJson`, `postJson`, `launchAndStart`, `loadPresets`, `loadAgentTypes`, `agentRow`, `toolsRequired`, `listLibrary`, `saveToLibrary`, `validateFsm`, `listOkfBundles`, `listSkills`. `listLibrary` turns a 404 into `{configured: false}`.
- `../services/state.js`: `state`, `scheduleRefresh`, `cancelRefresh`, `DEFAULT_AGENT_TYPE`.
- `../services/auth.js`: key helpers and `checkAuthRequired` (settings only).
- `../utils/`: `dom.js` (`$`, `esc`, `pager`, `openDialog`/`closeDialog`, toasts, status helpers, shape guards `isObject`/`asObject`/`asArray`, others), `format.js`, `markdown.js`, `json_highlight.js`, `graph.js`. A page that emits `jsonViewHtml` must call `highlightJsonIn` after assigning `innerHTML`.
- Element ids from `templates/index.html`. Lookups are mostly null-guarded, so a renamed id usually breaks a feature silently.

## Failure modes

- REST failures show a toast (`showToast`) or inline status (`showError`, `showStatus`), and several log to `console.error`.
- An instance missing from the cached list triggers one `refreshInstances`; if still missing, the drawer closes.
- A failed conversation load shows the server reason and hides the chat input.
- A failed Builder graph render writes to `#builder-result-graph-error` and keeps `#builder-result-svg` in the DOM.
- A 404 from `/api/runs` hides the Runs panel; no library (`configured: false`) shows the "start with --library DIR" text in Launch, Builder save and Open; a 404 from `/api/builder/progress/{id}` stops the stage poll; `okf not configured` / `skills not configured` give a one-line empty state.

## Working here

- New page or panel: add the module here, markup in `templates/index.html`, and the import, `ACTIONS` entries and `PAGE_REFRESH` hook in `static/app.js`. WebSocket pushes go through the `registerHandlers({...})` call in `app.js`.
- New button: emit `data-action="<name>"` plus `data-*` args and add it to `ACTIONS`. No inline `onclick`. Clickable non-button elements get `tabindex="0"`; add `role="button"` only when they hold no nested buttons.
- Steps form fields use ids starting `steps-`; `app.js` routes their `input` events to `builder_steps.onInput` (ids starting `steps-run-` are the Run panel's own and do not mark the form dirty) and `change` events of `steps-agent-` ids to `onChange`.
- New REST call: add the server route first and keep `detail` in error bodies, which `fetchJson` shows.
- No bundler, npm or transpile. Files are served as written.
- Test: `pytest tests/test_fsm_llm_monitor/test_static_js.py` runs node probes from `tests/test_fsm_llm_monitor/static_probes/*.mjs` on a DOM stand-in (skipped without node 18 or newer). Add a probe for a behaviour fix. Run `pytest tests/test_fsm_llm_monitor/` for the server side, and check UI changes by hand with `fsm-llm-monitor` at `http://127.0.0.1:8420`.
