# pages

The screens of the FSM-LLM Monitor web dashboard, in `src/fsm_llm/monitor/static/pages`. Each JavaScript file renders one page, modal or panel and handles what you do on it.

## What it is for

FSM-LLM is a Python framework that runs chatbots as finite state machines (FSMs: a fixed set of states with rules for moving between them), driven by a language model. The Monitor is its browser dashboard. From it you launch FSM chatbots and agents, chat with them, read logs and events, draw state diagrams, build new definitions with an AI assistant or from a form of steps, and edit knowledge files. This folder is the code for those screens. It is plain JavaScript with no build step.

## How it works

`app.js`, one folder up, imports every page and routes clicks to it. A page builds HTML as a string, asks the monitor server for data under `/api/...`, and writes the result into elements defined in `templates/index.html`. Live updates arrive over a WebSocket and are handed to page functions such as `updateMetrics` or `appendLogs`.

```text
          click in the browser          push from the server
                   │                             │
                   ▼                             ▼
          ┌────────────────┐            ┌────────────────┐
          │ app.js         │            │ services/ws.js │
          │ ACTIONS table  │            │ WebSocket      │
          └────────────────┘            └────────────────┘
                   │                             │
                   └──────────────┬──────────────┘
                                  ▼
                        ┌───────────────────┐
                        │ pages/*.js        │
                        │ render and act    │
                        └───────────────────┘
                                  │
                   ┌──────────────┴──────────────┐
                   ▼                             ▼
          ┌────────────────┐            ┌────────────────┐
          │ REST /api/...  │            │ DOM in         │
          │ monitor server │            │ index.html     │
          └────────────────┘            └────────────────┘
```

## Files

- `dashboard.js` - counters, event feed, grid of running instances, activity table, optional custom panels and alerts.
- `control.js` - the Control Center: a table of FSM and agent instances and a side drawer with details, events, cancel and destroy.
- `conversations.js` - one conversation inside the drawer: state, context, last LLM calls, message history and a chat box.
- `launch.js` - the Launch modal: start an FSM from a preset, pasted JSON or the library, or start an agent with stub tools (fake tools that return a fixed string).
- `visualizer.js` - draws an FSM definition or an agent as a graph.
- `builder.js` - the Builder page. Its Chat mode talks to the meta-builder to create an FSM, workflow or agent definition, then edit, save, download or launch it. It also switches between Chat and Steps mode.
- `builder_design.js` - the two-pane design workspace of the Builder chat: draft, diagram, diff, checks, a test run ("Try") and version history, plus typed `/commands`.
- `builder_steps.js` - the Steps mode of the Builder: a form of step cards (an agent, a task, optional tools per step) that is saved to the library as one FSM. No model is needed to save.
- `builder_steps_run.js` - the Run panel under the Steps form: start a saved pipeline in the background, watch its status, cancel it, pick it up again after a reload.
- `logs.js` - the live log stream with level filters, search, pause and clear.
- `eventlog.js` - read-only view of the durable event log, one conversation at a time, on the Logs page.
- `runs.js` - read-only table of the runs in the event log (status, what they wait for, spawned runs, notices), on the Logs page.
- `knowledge.js` - the Knowledge page: browse and edit OKF bundles (Open Knowledge Format, folders of Markdown concept files) and Agent Skills folders, one file at a time.
- `knowledge_views.js` - the OKF-specific and Skills-specific URLs and views used by `knowledge.js`.
- `settings.js` - monitor configuration, system info, the role catalog line and the API key field.

## How to use it

Start the monitor and open it in a browser:

```bash
fsm-llm-monitor
# open http://127.0.0.1:8420
```

Some screens need a flag:

```bash
fsm-llm-monitor --library ./library --tools ./tools --event-log ./events \
  --okf ./bundles --skills ./skills
```

- `--library DIR` turns on saving and launching saved FSMs and agents, and the Steps mode of the Builder.
- `--tools DIR` lets Steps cards pick tools from the Python files in DIR. Without it the tool box of a step shows a hint to start the monitor with `--tools DIR`.
- `--event-log DIR` fills the Event log and Runs panels on the Logs page.
- `--okf DIR` and `--skills DIR` fill the two tabs of the Knowledge page.

To check a change to these files, run the node probes and then try the page by hand:

```bash
pytest tests/test_fsm_llm_monitor/test_static_js.py
```

## Things to know

- Every value put into HTML must go through `esc()` from `utils/dom.js`. Most of the text shown here comes from users or models.
- Requests can finish out of order. The pages use tokens or counters so an old reply does not paint over a newer one. Keep that when you add a request.
- The drawer re-fetches its content every 2 seconds while open on the Control Center, except while a conversation is shown in it.
- A conversation with no known owning instance opens read-only: no chat box and no End button.
- A workflow built in the Builder chat cannot be launched from the dashboard; save it and run it with `fsm-llm-run`. A valid agent document is saved to the library and launched from the Launch modal.
- Steps mode runs the saved pipeline, not the form. Run stays off while the form has unsaved changes. A tool that needs approval is shown but cannot be chosen, because the monitor has no approver. A pipeline holds at most 20 steps.
- A Steps run cannot be stopped in the middle of a model or tool call. Cancel takes effect before the next step.
- Knowledge saves are refused if the file changed on disk after you opened it; your text stays in the box. Files with mixed line endings open view only.
- The API key entered in Settings is kept in the browser tab's sessionStorage. The id of the last Steps run of each pipeline is kept there too.
- The node probes are skipped when node 18 or newer is not installed.
