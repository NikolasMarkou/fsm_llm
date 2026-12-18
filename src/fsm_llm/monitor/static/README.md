# static

The browser half of the FSM-LLM Monitor, in `src/fsm_llm/monitor/static`: all of the dashboard's JavaScript and its stylesheet. There is no build step; the monitor server hands these files to the browser as they are.

## What it is for

FSM-LLM is a Python framework that runs chatbots as finite state machines (FSMs: a set of named states and rules for moving between them), driven by a language model. The Monitor (`fsm-llm-monitor`) is its web dashboard. From it you launch FSM chatbots and agents, chat with them, watch events and logs live, draw state graphs, design new ones with an AI builder and edit knowledge files. This folder is the code that runs in the browser to do that. It is plain JavaScript modules with no framework and no npm.

## How it works

```text
             templates/index.html (served at /)
                             │
                             ▼
                  ┌─────────────────────┐
                  │ app.js              │
                  │ boot, routing,      │
                  │ clicks, shortcuts   │
                  └─────────────────────┘
                             │
              ┌──────────────┴──────────────┐
              ▼                             ▼
     ┌────────────────┐            ┌────────────────┐
     │ pages/         │            │ services/      │
     │ one module per │───────────▶│ REST, API key, │
     │ screen         │            │ state, socket  │
     └────────────────┘            └────────────────┘
              │                             │
              ▼                             ▼
     ┌────────────────┐            ┌────────────────┐
     │ utils/         │            │ monitor server │
     │ escaping, JSON,│            │ /api/... REST  │
     │ graphs, format │            │ /ws WebSocket  │
     └────────────────┘            └────────────────┘
```

1. The server returns one HTML page, which loads `style.css` and `app.js`.
2. `app.js` checks whether an API key is needed, opens the WebSocket, loads the first data and hands the page modules the functions they need from each other.
3. A click on any element with a `data-action` attribute goes to one handler in `app.js`, which calls the matching function in `pages/`.
4. A page fetches data through `services/api.js`, builds HTML as a string (escaping values with helpers from `utils/`) and writes it into the page.
5. Live updates (metrics, events, logs, instance changes) arrive over the WebSocket in `services/ws.js`, which calls the page functions `app.js` registered. A 10-second poll in `app.js` covers instances, activity and logs as well.

## Files

- `app.js` - entry point: navigation by URL hash, click and input routing, keyboard shortcuts, boot sequence, 10-second polling.
- `style.css` - the whole dark theme: color, spacing and font tokens, layout and every component style.
- `pages/` - the screens: Dashboard, Control Center with a detail drawer and chat, Launch modal, Visualizer, Builder (a Chat mode with a design workspace, and a Steps mode that saves and runs a pipeline of agent cards), Logs with the Event log and Runs panels, Knowledge (OKF bundles and Agent Skills folders), Settings.
- `services/` - the REST client (`api.js`), API key handling (`auth.js`), shared state (`state.js`) and the WebSocket with automatic reconnect (`ws.js`).
- `utils/` - HTML escaping and UI helpers (`dom.js`), time and number formatting (`format.js`), a small safe Markdown renderer (`markdown.js`), JSON colouring (`json_highlight.js`), a Copy button for JSON views (`json_copy.js`) and an SVG graph drawer (`graph.js`).

## How to use it

```bash
pip install "llm-fsm[monitor]"
fsm-llm-monitor
# open http://127.0.0.1:8420
```

Some screens need a flag: `--library DIR` for saved FSMs and agents and for the Steps mode of the Builder, `--tools DIR` to let Steps cards pick tools from Python files in DIR (it executes those files, so use trusted folders only), `--event-log DIR` for the Event log and Runs panels, `--okf DIR` and `--skills DIR` for the Knowledge page.

Keyboard shortcuts, outside of text fields: `1` Dashboard, `2` Control Center, `3` Visualizer, `4` Logs, `5` Builder, `6` Settings, `7` Knowledge, `?` shows the shortcuts. `Esc` closes an open dialog or the drawer. `Ctrl+S` saves the open file on the Knowledge page. The current page is kept in the URL hash, for example `#logs`.

To check a change, from the repo root:

```bash
.venv/bin/python -m pytest tests/test_fsm_llm_monitor/
```

## Things to know

- Element ids and `data-action` names are shared between `templates/index.html`, `app.js` and `pages/`. Most ids are in the template, but pages also create some while running (for example `conv-chat-log` and `custom-panels`). Renaming one side usually breaks the feature silently.
- Most of the text shown comes from users or models. Every value put into HTML must go through `esc()` from `utils/dom.js`, unless it is a constant or already escaped.
- If the server is started with an API key, the page asks for it. The key is kept in the browser tab's sessionStorage and is never put in a URL.
- If the server goes away, the WebSocket keeps retrying, waiting from 3 up to 30 seconds. It does not retry after a rejected key (until a new one is saved) or a refused Host or Origin.
- Leaving the Knowledge page or tab with unsaved edits asks for confirmation.
- Fonts come from fonts.gstatic.com, the only external host the server's Content Security Policy allows for fonts. Offline, the browser uses system fonts.
- The server sends no-cache headers for `/static/`, so a normal reload picks up edits.
- The JavaScript tests are small node scripts run by pytest on a DOM stand-in. They are skipped locally without node 18 or newer. Check anything they do not cover by using the page.
