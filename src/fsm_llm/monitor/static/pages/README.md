# pages

The screens of the FSM-LLM Monitor web dashboard, in `src/fsm_llm/monitor/static/pages`. Each JavaScript file renders one page (or modal) of the dashboard and handles the buttons on it.

## What it is for

The FSM-LLM Monitor is a browser dashboard for the FSM-LLM framework. FSM-LLM runs chatbots as finite state machines (FSMs: a fixed set of states with rules for moving between them) driven by a language model. From the dashboard you can launch FSM chatbots, agents, and workflows, chat with running conversations, watch events and logs as they happen, draw state diagrams, and build new definitions with an AI assistant. This folder holds the code for each of those screens. The pages build HTML strings, fetch data from the monitor server's REST API under `/api/...`, and react to live updates the server pushes over a WebSocket.

## How it works

`src/fsm_llm/monitor/static/app.js` imports every page module, wires them together, and routes clicks to them. Pages do not import `app.js`. Instead `app.js` hands the pages that need other pages' functions (such as `showPage`) a `setDeps(...)` call (the dashboard has `setNavigateToInstance(...)`). Buttons in the generated HTML carry a `data-action="..."` attribute, and `app.js` maps each action name to a page function. Live data arrives through the WebSocket manager in `static/services/ws.js`, which calls page functions such as `updateMetrics` or `appendLogs`. `app.js` also runs a 10 second timer: on the Dashboard it refreshes instances and the activity table, on the Control Center it refreshes instances and the table, and on the Logs page it calls `syncLogs`.

```mermaid
flowchart LR
    App[static/app.js] -- setDeps, data-action clicks --> Pages[pages/*.js]
    WS[services/ws.js] -- live pushes --> Pages
    Pages -- fetchJson / postJson --> API[monitor server /api/...]
```

| Page | What you do there |
| --- | --- |
| Dashboard | See counters, the event feed, a grid of running instances, and an activity table |
| Control Center | A filterable table of all instances; click one to open a side drawer with details, events, and actions |
| Conversations | Inside the drawer: read an FSM conversation's state, context, last LLM calls, and chat with it |
| Launch modal | Start an FSM (from a preset or pasted JSON), a workflow preset, or an agent with stub tools |
| Visualizer | Paste or pick an FSM definition and see it drawn as a graph, or pick an agent (drawn from its pattern's preview FSM) or a workflow pattern (its hand-drawn flow) |
| Builder | Chat with the meta-builder agent to create an FSM, workflow, or agent definition, then launch it |
| Logs | Live log stream with level filters, search, pause, and jump-to-latest |
| Settings | Monitor refresh rate, buffer sizes, log level, API key, and system info |

## Files

- `dashboard.js` - metric cards, event feed, instance grid, activity table, optional custom dashboard panels and alerts.
- `control.js` - instance table, detail drawer for FSM, workflow, and agent instances, agent tool calls, workflow Send Event form, cancel and destroy actions.
- `conversations.js` - conversation detail view and chat box inside the drawer, End conversation; its typing indicator is reused by the builder.
- `launch.js` - launch modal for FSMs, workflows, and agents, including ready-made stub tool templates.
- `visualizer.js` - FSM, agent, and workflow graph drawing, preset dropdown, resizable split pane.
- `builder_design.js` - the design workspace of the Builder: a chat on the left and the tabs Draft, Diagram, Diff, Checks, Try and Versions on the right, with command chips, suggestion cards, a typed `/command` bar, a stage line while a model call runs, and Open saved and Resume. It shows only when a reply carries a `design` object; otherwise the Builder looks as it always did.
- `builder.js` - chat session with the meta-builder (with Cancel and an elapsed-time status), internal state panel, result summary, Edit JSON, copy, download, and launch (model, label and limits editable).
- `eventlog.js` - the Event log panel of the Logs page (read only).
- `knowledge.js` - the Knowledge page: OKF bundles and Agent Skills folders in two tabs, a list, the concepts or files of the open one, and the open document shown rendered beside its stored text. The text box edits the stored text: a pause in typing checks it (issues and a diff against the stored file), Save or Ctrl+S writes it with the digest it was opened with (a file changed on disk meanwhile is refused and the text stays), and leaving an edited document asks first. Create bundle, Create skill, New concept, New file and Delete (with a confirm) are here too.
- `knowledge_views.js` - the OKF and Skills adapters of the Knowledge page: their URLs (read, validate, save, delete, create), list rows and views, and the issue cards and diff rows.
- `logs.js` - log stream with pause buffer, level pills, search highlight, sidebar error badge.
- `settings.js` - load, save, and reset monitor configuration; save or clear the API key.

## How to use it

Start the dashboard and open it in a browser:

```bash
fsm-llm-monitor
# then open http://127.0.0.1:8420
```

Every page is reachable from the sidebar. To launch something, open the Launch modal, pick an FSM preset, and press Launch FSM. The monitor starts one conversation and opens it in the Control Center drawer.

## Things to know

- An agent whose registry row needs tools (the launch form groups them as `Needs tools`) needs at least one tool at launch. The monitor only offers stub tools that return a fixed string you type in.
- A workflow or agent built in the Builder is an executable document the server checked; a result with `runnable` false (an invalid draft) carries "This draft is not valid yet, so it cannot be saved or run as it is". A runnable workflow or agent document is saved to the library and launched from the Launch dialog (the Builder's Launch is disabled and says so); a spec (`runnable` false) cannot be launched from here (a spec workflow never: download it; Launch on a spec agent starts the built-in agent of that type with stub tools, not the spec).
- A valid FSM built in the Builder has a Save to library box when the monitor was started with `--library DIR`; without it the box says how to turn it on. A message to a finished build is a refine (the change is applied to the built artifact and the result is painted again); Start a new build begins another session. The FSM tab of the Launch modal lists the library (name, state count, valid mark) with a Launch and a Validate button per FSM.
- The drawer re-fetches its content every 2 seconds while it is open on the Control Center, except while a conversation is shown in it.
- The Logs page only draws new entries while you are on it. On other pages it still updates the error badge and level counts, and it reloads the latest 500 entries from the server when you come back.
- While logs are paused, up to 5,000 new entries are buffered and older ones are dropped. The visible stream keeps at most 1,000 entries.
- Custom dashboard panels only appear when a dashboard config has been set on the server (`POST /api/dashboard/config`).
- The API key entered in Settings is kept in the browser tab's sessionStorage only.
- A few node probes cover the chat switch, the Send Event targets, the custom panels, the launch modal and the builder launch, cancel, edit and start requests (`tests/test_fsm_llm_monitor/test_static_js.py`); the rest of these pages has no automated test, so check changes by running `fsm-llm-monitor` and using the page.
