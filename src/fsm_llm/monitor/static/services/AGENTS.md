# services

Path: `src/fsm_llm/monitor/static/services`
Purpose: Shared browser modules of the FSM-LLM Monitor dashboard: REST client, API key handling, shared state object, WebSocket manager.

## Scope

Four ES modules: `api.js`, `auth.js`, `state.js`, `ws.js`. No build step, no framework, no npm. They are served under `/static/services/` by the FastAPI server of `fsm_llm.monitor` (command `fsm-llm-monitor`) and shipped as package data (`static/**/*`).

Not here: page rendering (`static/pages/*.js`), DOM helpers (`static/utils/*.js`), boot and event wiring (`static/app.js`), server routes (`src/fsm_llm/monitor/server/`), modal markup (`src/fsm_llm/monitor/templates/index.html`). The only DOM this folder touches is the socket status (`#ws-status`, `#ws-dot`, `#conn-status`), the key modal (`#apikey-modal`, `#apikey-modal-msg`, `#apikey-status`, `#apikey-input`), and what the `utils/dom.js` helpers `showError`, `showStatus`, `showToast` draw for `api.js`.

## Architecture

```mermaid
sequenceDiagram
    participant App as app.js
    participant P as page modules
    participant API as api.js
    participant A as auth.js
    participant WS as ws.js
    participant S as state.js
    participant Srv as monitor server
    P->>API: fetchJson / postJson / helpers
    API->>A: getApiKey()
    API->>Srv: fetch with X-API-Key
    Srv-->>API: 401
    API->>A: requestApiKey({message})
    API->>Srv: retry once if a key was saved
    App->>WS: registerHandlers({...}), connectWS()
    WS->>S: state.ws = new WebSocket(/ws)
    WS->>Srv: onopen: {"type":"auth","api_key": key or ""}
    loop each message
        Srv-->>WS: JSON push
        WS->>S: state.instances, scheduleRefresh(...)
        WS->>P: _dispatch.<handler>?.(payload)
    end
    alt close 4401
        WS->>A: requestApiKey({message}), not forced
        A-->>WS: onApiKeyChange listener calls connectWS()
    else close 4403
        WS->>WS: stop, no reconnect
    else any other close
        WS->>WS: setTimeout(connectWS, delay + jitter)
    end
```

## Key files

| File | Role | Notes |
| --- | --- | --- |
| `api.js` | fetch wrapper and named request helpers | Imports `auth.js`, `state.js`, and `launchedNotStartedText`, `showError`, `showStatus`, `showToast` from `../utils/dom.js` |
| `auth.js` | API key storage and key-entry modal | Imports `$`, `openDialog`, `closeDialog` from `../utils/dom.js` |
| `state.js` | shared state object, debounce timers, two constants | No imports |
| `ws.js` | socket lifecycle and message dispatch | Imports `state.js`, `auth.js`, and `hashInstances`, `$` from `../utils/dom.js` |

## Public interface

### `api.js`

- `fetchJson(url, opts?, _retried = false): Promise<any>`: copies `opts`, sets `X-API-Key` from `getApiKey()` (deletes the header when there is no key), any method. Non-OK: on a 401 with `_retried` false, awaits `requestApiKey({message})` and retries once if a key was saved; otherwise throws `Error(detail)` with `.status` and `.body` (parsed error body, `null` if not JSON). OK: returns `resp.json()`.
- `postJson(url, data, opts?): Promise<any>`: `fetchJson` with `method: 'POST'`, `headers: {'Content-Type': 'application/json'}`, `body: JSON.stringify(data)`. `opts` is spread first, so it can add things like `signal` but cannot replace method, headers or body.
- `loadPresets(use): Promise<void>`: calls `use` with the answer of `GET /api/presets`, cached on `state.presets` once fetched (a cached value is used at once). No shared in-flight promise, so two calls before the first answer fetch twice; rejects if the fetch fails.
- `launchAndStart(body, startBody, statusId, okText, onLaunched): Promise<null | {data, startData}>`: posts `/api/fsm/launch`, shows `okText(data)` in `statusId`, calls `onLaunched?.()`, then posts `/api/fsm/<instance_id>/start`. Launch failure: `showError` and `null`. Start failure: `showError` plus an error toast with `launchedNotStartedText(data, e)` and `{data, startData: null}`.
- `loadAgentTypes(): Promise<rows>`: `GET /api/agent/types`, rows with a string `id` cached on `state.agentTypes`; concurrent callers share one in-flight fetch. A rejected fetch shows one toast, caches nothing and resolves `[]`. A 2xx answer with no `agent_types` array is cached as `[]` with no toast.
- `agentRow(id)`: the cached row with that `id`, or `undefined`.
- `toolsRequired(id): boolean`: true for a cached row with `needs_tools` and no (or empty) `tool_names`.
- `listLibrary(): Promise<{configured, fsms, executables}>`: `GET /api/library`, rows filtered to those with a string `name`. Any 404 resolves `{configured: false, fsms: [], executables: []}`; other failures throw.
- `saveToLibrary(name, definition, overwrite, kind = 'fsm')`: `POST /api/library` with `{name, fsm_json, overwrite}` for `kind === 'fsm'`, else `{name, kind, document, overwrite}`. `overwrite` is always sent, true only for a strict `true`.
- `validateFsm(source)`: `POST /api/fsm/validate` with `source` as the body (`{fsm_json}` or `{library_name}`).
- `listOkfBundles(): Promise<{configured, bundles, skipped}>`: `GET /api/okf`; `skipped` is coerced to a number.
- `listSkills(): Promise<{configured, skills, truncated, hidden, incomplete, skipped, issues}>`: `GET /api/skills`; `skills` rows need a string `folder`; `incomplete` and `skipped` are strings or `null`.
- For the two Knowledge lists, only a 404 whose message is exactly `okf not configured` or `skills not configured` gives `configured: false` (with empty fields). Any other failure, including another 404, throws.

Module-private: `formatErrorDetail(detail, fallback)`. `null` or `''` gives `fallback || 'Request failed'`; a string is returned as is; a FastAPI 422 list becomes `"loc.path: msg; ..."` with `body`, `query`, `path` removed from `loc`; an object gives `msg`, `message`, or its JSON.

### `auth.js`

- `getApiKey(): string | null`: `sessionStorage['fsmMonitorApiKey']`, or the module variable `_memKey` when storage throws.
- `setApiKey(key)`: trims; empty calls `clearApiKey()`; otherwise stores, resets the dismissed flag, notifies listeners.
- `clearApiKey()`: removes from storage and memory, notifies listeners. Does not reset the dismissed flag.
- `onApiKeyChange(fn): () => boolean`: subscribes to save and clear; returns the unsubscribe function. A throwing listener is logged without its error object and skipped.
- `checkAuthRequired(): Promise<true | false | null>`: `fetch('/api/auth')`, reads `auth_required`; `null` on network error or non-OK.
- `isApiKeyModalOpen(): boolean`: true while a prompt is pending.
- `requestApiKey({force = false, message = ''} = {}): Promise<boolean>`: opens `#apikey-modal` with `openDialog(modal, 'flex', input)`. A pending prompt is shared (a later `message` is ignored). Resolves `false` without opening after a dismissal (unless `force`) or when `#apikey-modal` is missing.
- `submitApiKeyModal()`: empty input shows `Enter a key, or Cancel.` in `#apikey-status`; otherwise clears the input, calls `setApiKey`, resolves `true`.
- `cancelApiKeyModal()`: with a pending prompt, sets the dismissed flag and resolves `false`; with none, only closes the dialog.

`app.js` wires these to `data-action` values `apikey-save`, `apikey-cancel`, `close-apikey-backdrop` and to Escape. `pages/settings.js` uses get, set, clear and `checkAuthRequired`.

### `state.js`

- `state`: one plain object, no proxy and no change events.
- `scheduleRefresh(key, fn, delayMs)`: no-op while `state.refreshTimers[key]` is set; the key is cleared before `fn` runs.
- `cancelRefresh(...keys)`: clears the pending timers for those keys.
- `WS_MAX_DELAY = 30000`.
- `DEFAULT_AGENT_TYPE = 'react'`: the preferred choice of the agent selects in `pages/launch.js` and `pages/visualizer.js`.

### `ws.js`

- `registerHandlers(handlers)`: shallow-merges into the module dispatch table.
- `connectWS()`: clears a pending reconnect timer, detaches and closes the previous `state.ws`, opens `ws:` or `wss:` (by `location.protocol`) at `//<location.host>/ws`, stores it in `state.ws`.
- Importing the module registers an `onApiKeyChange` listener that reconnects when the last close was 4401 and a key is now stored.

## Data shapes

Initial `state`:

| Field | Initial | Field | Initial |
| --- | --- | --- | --- |
| `ws` | `null` | `selectedConvId` | `null` |
| `currentPage` | `'dashboard'` | `selectedConvInstanceId` | `null` |
| `presets` | `null` | `selectedConvReadOnly` | `false` (open conversation with no owner instance) |
| `agentTypes` | `null` | `selectedDetailId` | `null` |
| `wsRetryDelay` | `3000` | `selectedDetailType` | `null` |
| `capabilities` | `{fsm: true, agents: true}` (advisory) | `detailPollTimer` | `null` |
| `instances` | `[]` | `refreshTimers` | `{}` |
| `autoScrollLogs` | `true` | `_lastContextData` | `null` |

WebSocket push fields read by `onmessage` (any subset per message):

| Field | Handler called |
| --- | --- |
| `type === 'metrics'` | `updateMetrics(data.data)` |
| `events` | `updateEvents(events)`, plus the scheduled refreshes below |
| `instances` | only when `hashInstances` (over `instance_id:status:conversation_count`) changed: sets `state.instances`, calls `renderInstanceGrid()`, and `renderUnifiedTable()` on the control page |
| `agent_updates` | `updateRunningAgents(agent_updates)` |
| `logs` (non-empty) | `appendLogs(logs)` |
| `dashboard_config_version` (defined) | `dashboardConfigChanged()` |

Events with `event_type` in `conversation_start`, `conversation_end`, `state_transition`, `post_processing`, `agent_started`, `agent_completed`, `agent_failed` schedule:

| Page | Key | Delay | Handler | Condition |
| --- | --- | --- | --- | --- |
| dashboard | `dash-activity` | 3000 ms | `refreshActivityTable()` | none |
| control | `conv-detail` | 2000 ms | `showConversationDetail(state.selectedConvId)` | `selectedConvId` set, rechecked when it fires |
| control | `ctrl-detail` | 2000 ms | `refreshDetailPanel(selectedDetailId, selectedDetailType)` | both set, rechecked when it fires |

## Invariants and constraints

- One live socket. `connectWS` nulls all four handlers on the old socket before replacing it, and `onclose` returns early for a socket that is no longer `state.ws`.
- The auth message is the first frame sent, with `api_key: ''` when no key is stored. The status shows `Connected` on open, before the server has judged the key.
- Close 4401 (`WS_AUTH_FAILED`) and 4403 (`WS_FORBIDDEN`) must equal the server's `_WS_CLOSE_UNAUTHORIZED` and `_WS_CLOSE_FORBIDDEN` in `src/fsm_llm/monitor/server/application.py`. Neither schedules a reconnect.
- The 4401 prompt is not forced: a close that arrives after the user cancelled the modal must not reopen it.
- Backoff: `wsRetryDelay + Math.random() * 1000`, then `wsRetryDelay = min(2x, WS_MAX_DELAY)`; `onopen` and a resume after 4401 reset it to 3000. `onerror` only calls `close()`.
- Scheduled refresh callbacks read the selection from `state` when they fire. Do not capture ids at schedule time.
- One pending key prompt at a time; concurrent 401s await the same promise and each retries at most once.
- The key is read on every request and stored only in `sessionStorage` or `_memKey`. Never put it in a URL, `localStorage` or a log line.
- In `launchAndStart`, a failure after the launch succeeded must not be reported as `Launch failed`: the instance exists and a retry would create a second one.
- `saveToLibrary` always sends `overwrite`, so a save never replaces a file by omission.

## Dependencies

- `../utils/dom.js`: `$`, `openDialog`, `closeDialog`, `hashInstances`, `launchedNotStartedText`, `showError`, `showStatus`, `showToast`.
- Server: `GET /api/auth`, `GET /api/presets`, `POST /api/fsm/launch`, `POST /api/fsm/{id}/start`, `POST /api/fsm/validate`, `GET /api/agent/types`, `GET` and `POST /api/library`, `GET /api/okf`, `GET /api/skills`, `WS /ws`, plus any path pages pass to `fetchJson` or `postJson`. Error bodies carry `detail`.
- Browser APIs: `fetch`, `Headers`, `WebSocket`, `sessionStorage`.

## Failure modes

- Non-OK response: `Error(detail)` with `.status` and `.body`; the caller decides how to show it.
- Non-JSON 2xx body: `resp.json()` rejects.
- Network failure: the `fetch` rejection propagates, with no `.status`. `checkAuthRequired` is the exception and returns `null`.
- Unparsable WebSocket message or a handler that throws synchronously: caught in `onmessage`, logged as `WS message parse error:`; the socket stays open.
- Missing dispatch handler: skipped silently (all calls use optional chaining).
- Server down: reconnects indefinitely, at most about every 31 s.

## Working here

- New WebSocket payload field: add a branch in `ws.js` `onmessage`, call `_dispatch.<name>?.(...)`, and register the handler in the `registerHandlers({...})` call in `static/app.js`.
- New shared state: add the field with its default to the `state` object literal in `state.js`.
- New debounced refresh: use a distinct `scheduleRefresh` key and cancel it with `cancelRefresh` where the selection it depends on is cleared (`pages/control.js` cancels `ctrl-detail` and `conv-detail`).
- New request used by more than one page: add a helper to `api.js` on top of `fetchJson` or `postJson`, so the key header and the 401 retry apply. `auth.js` `checkAuthRequired` is the one direct `fetch` here.
- Renaming or removing a file: `tests/test_fsm_llm_monitor/test_app.py` lists `services/state.js`, `services/api.js` and `services/ws.js` as served modules.
- Tests: `.venv/bin/python -m pytest tests/test_fsm_llm_monitor/`. `test_static_js.py` runs the node probes in `tests/test_fsm_llm_monitor/static_probes/`, several of which import these modules (for example `dialog_focus.mjs` imports `auth.js` and `ws.js`, `instance_list.mjs` imports `ws.js`); skipped without node 18 or newer. Beyond them, run `fsm-llm-monitor` and watch the browser console.
