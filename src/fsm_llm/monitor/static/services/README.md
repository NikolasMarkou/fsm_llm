# services

Browser-side plumbing for the FSM-LLM Monitor web dashboard, in `src/fsm_llm/monitor/static/services`: the HTTP client, the API key handling, the shared page state, and the WebSocket connection to the monitor server.

## What it is for

The FSM-LLM Monitor is a web dashboard served by the `fsm_llm.monitor` Python package (FastAPI) and started with the `fsm-llm-monitor` command. Its frontend is plain JavaScript ES modules (files loaded by the browser with `import`), with no framework and no build step. The page code lives in `static/pages/` and is booted by `static/app.js`; this folder holds what those files share. REST calls go through one wrapper so the API key and error messages are handled in one place. Live updates come over one WebSocket (a connection the server can push messages on). Values that several pages need are kept on one shared object.

## How it works

```text
              page modules (static/pages/*.js) and app.js
                                 │
               ┌─────────────────┴─────────────────┐
               ▼                                   ▼
       ┌───────────────┐                   ┌───────────────┐
       │ api.js        │                   │ ws.js         │
       │ REST calls    │                   │ live updates  │
       └───────────────┘                   └───────────────┘
               │     \                     /       │
               │      \  key, key prompt  /        │
               │       ▼                 ▼         │
               │        ┌───────────────┐          │
               │        │ auth.js       │          │
               │        │ key + modal   │          │
               │        └───────────────┘          │
               ▼                                   ▼
         /api/... routes                      /ws socket
               └─────────────────┬─────────────────┘
                                 ▼
                          monitor server

    state.js: one plain object that api.js, ws.js and the pages read
```

- A page calls `fetchJson` or `postJson`. The stored API key, if any, is sent as the `X-API-Key` header. A non-2xx answer throws an `Error` built from the server's `detail` field. On a 401 the user is asked for a key and the request is retried once.
- `app.js` registers one handler per kind of update with `registerHandlers`, then calls `connectWS()`. The socket sends `{"type": "auth", "api_key": ...}` first, and each incoming message is split by field (metrics, events, instances, agent updates, logs, dashboard config) and passed to those handlers.
- If the socket closes, `ws.js` reconnects with a growing delay. It does not reconnect after code 4401 (bad or missing key, until a key is saved) or code 4403 (Host or Origin header refused).

## Files

- `api.js` - `fetchJson`, `postJson`, and named helpers for presets, FSM launch plus first conversation, agent types, the library of saved FSMs and executables, FSM validation, and the OKF bundle and Agent Skills lists.
- `auth.js` - get, set and clear the API key, change listeners, the `GET /api/auth` check, and the key-entry modal (`#apikey-modal` in `templates/index.html`).
- `state.js` - the shared `state` object, the `scheduleRefresh` and `cancelRefresh` timer helpers, and the constants `WS_MAX_DELAY` and `DEFAULT_AGENT_TYPE`.
- `ws.js` - `connectWS()` and `registerHandlers(handlers)`.

## How to use it

From a module in `src/fsm_llm/monitor/static/`:

```js
import { fetchJson, postJson } from './services/api.js';
import { state } from './services/state.js';
import { connectWS, registerHandlers } from './services/ws.js';
import { checkAuthRequired, getApiKey, requestApiKey } from './services/auth.js';

checkAuthRequired().then(required => {
    if (required && !getApiKey()) requestApiKey({ force: true });
});

registerHandlers({ updateMetrics: (m) => console.log(m, state.currentPage) });
connectWS();

const instances = await fetchJson('/api/instances');
const verdict = await postJson('/api/fsm/validate', { library_name: 'my_bot' });
```

To run the dashboard itself: `fsm-llm-monitor`, then open `http://127.0.0.1:8420`.

## Things to know

- `state` is a plain object. Assigning to it notifies nobody; code that needs to redraw has to do so itself.
- `scheduleRefresh(key, fn, delayMs)` runs `fn` once after the delay. Further calls with the same key are ignored until it has fired or was cancelled.
- The reconnect delay starts at 3 s, doubles on each close up to 30 s, and gets up to 1 s of random jitter. A successful open resets it to 3 s.
- The API key is kept in the tab's `sessionStorage`, or in a module variable when storage is unavailable. It is not put in URLs, `localStorage` or logs.
- If the user cancels the key modal, later 401s do not open it again until a key is saved or a caller passes `force: true`.
- `listLibrary()`, `listOkfBundles()` and `listSkills()` answer `configured: false` when the monitor was started without `--library`, `--okf` or `--skills`.
- Many node probes under `tests/test_fsm_llm_monitor/static_probes/` import these modules (for example `dialog_focus.mjs` and `instance_list.mjs`); they run through `tests/test_fsm_llm_monitor/test_static_js.py` and are skipped without node 18 or newer.
- `auth.js` and `ws.js` share one rule: `ws.js` asks for a key after close 4401 without `force`, so a user who cancelled the modal is not asked again until a key is saved.
