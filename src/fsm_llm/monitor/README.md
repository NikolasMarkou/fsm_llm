# fsm_llm.monitor

A web dashboard for FSM-LLM, in `src/fsm_llm/monitor`. It lets you launch, watch, and talk to FSM chatbots, agents, and workflows from a browser, and it can also export events to OpenTelemetry.

## What it is for

FSM-LLM is a Python framework that builds chatbots as finite state machines (FSMs: a fixed set of named states plus rules for moving between them), with a large language model (LLM) doing the talking and the data extraction. When such a bot runs, a lot happens out of sight: which state it is in, what data it pulled from each message, why it moved to another state, what went wrong. This package makes that visible. It runs a small web server with a single-page dashboard that shows live counters, events, logs, and conversation details, and lets you start new FSMs, agents, and demo workflows with a few clicks.

It is the `fsm_llm.monitor` subpackage of the `llm-fsm` distribution. The `monitor` extra installs its web dependencies (fastapi, uvicorn, jinja2); the `otel` extra adds OpenTelemetry.

## How it works

```mermaid
flowchart LR
    Browser[Browser dashboard: static/ + templates/index.html] -- REST /api --> Server[server/ FastAPI app]
    Browser <-- WebSocket /ws every refresh_interval --> Server
    Server --> Manager[InstanceManager]
    Manager --> FSMs[FSM API instances]
    Manager --> Agents[Agents in background threads]
    Manager --> Workflows[Workflow engines]
    FSMs & Agents -- handler hooks --> Collectors[EventCollector per instance + global]
    Workflows -- engine hook --> Collectors
    Loguru[loguru logs] -- sink --> Collectors
    Collectors --> Server
    Collectors -. optional .-> OTEL[OTELExporter spans]
```

1. `fsm-llm-monitor` starts a FastAPI server (default `http://127.0.0.1:8420`) and opens your browser once the port is listening.
2. The server keeps one `InstanceManager`. It creates FSM instances (from example presets or pasted JSON), agents (an executable id of the pattern registry, run in background threads with stub tools), and small demo workflows.
3. Every instance gets observer hooks. They record events (conversation start and end, state transitions, pre and post processing, context updates, errors, instance launch and destroy, workflow steps, agent start, iteration, tool call and result) into a per-instance `EventCollector` and a global one. Log output from the `fsm_llm` logger is captured too.
4. The browser page is one HTML file (`templates/index.html`) plus plain JavaScript modules in `static/`, with no build step. It calls REST endpoints for actions and details and keeps a WebSocket open. Every `refresh_interval` seconds (1 by default) the server pushes metrics, new events, new logs, the instance list, and progress for running agents and workflows.
5. Everything shown on the page that comes from a conversation context or an agent trace goes through one redaction function first, so secret-looking values never reach the browser.

## Files

- `__main__.py` - the `fsm-llm-monitor` command: `--host`, `--port`, `--api-key`, `--otel`, `--no-browser`, `--executables`, `--library`, `--event-log`, `--okf`, `--skills`, `--roles`, `--version`, `--info`; then runs uvicorn.
- `server/` - FastAPI app (a package: `application.py` holds the app, `configure` and the security checks; the route modules and `websocket.py` register on it): HTML page, REST API, WebSocket, optional API key, meta-builder chat sessions.
- `instance_manager/` - (a package) creates, runs, queries, and destroys FSM, agent, and workflow instances; attaches the observer hooks; `attach_api` shows an `API` object you already have (its events and conversations; one at a time).
- `collector.py` - `EventCollector` (thread-safe bounded store of events and logs, metric counters, hook callbacks) and `redact_context`.
- `otel.py` - `OTELExporter`: mirrors collector events as OpenTelemetry spans.
- `knowledge.py` - the answers of the Knowledge routes: lists, views, validate (issues and a line diff), save, create and delete, all through `fsm_llm.okf` and `fsm_llm.skills`.
- `definitions.py` - Pydantic models for events, logs, metrics, snapshots, config, and request bodies.
- `constants.py` - event type names, defaults and limits, hook name and priority.
- `exceptions.py` - `MonitorError` and its subclasses.
- `__init__.py`, `__version__.py` - public exports, version (shared with `fsm_llm`).
- `static/` - the browser app: `app.js` (boot, navigation, click routing), `style.css` (dark theme), `flows.json` (five hand-drawn illustrative workflow graphs for the Visualizer, none of them a launchable preset; agent graphs are drawn from the registry), and the `pages/`, `services/`, `utils/` module folders.
- `workflows/` - `demo_linear.json` and `demo_branching.json`, the two workflow presets as `workflow` executable documents (package data); the named functions their steps use are in `instance_manager/workflow_presets.py`.
- `templates/index.html` - the single HTML page. It holds the markup for every screen (Dashboard, Control Center, Visualizer, Logs, Builder, Knowledge, Settings), the launch dialog, the API key dialog, and the mobile nav, and loads `/static/style.css` and `/static/app.js`.

## How to use it

Run the dashboard:

```bash
pip install "llm-fsm[monitor]"
fsm-llm-monitor                       # opens http://127.0.0.1:8420
fsm-llm-monitor --port 9000 --no-browser
fsm-llm-monitor --env-file .env       # launch requests find LLM_MODEL in that file
fsm-llm-monitor --executables DIR   # your pattern files (*.json) become launchable agent ids
fsm-llm-monitor --library DIR       # save, list, validate and launch FSMs, workflows and agents by name (DIR/fsms and DIR/executables)
fsm-llm-monitor --okf DIR --skills DIR2   # browse and edit OKF bundles and Agent Skills folders on the Knowledge page
fsm-llm-monitor --roles FILE        # a data-only role file: FSMs whose roles name those connections launch, and the Builder may write roles
python -m fsm_llm.monitor --info
```

The dashboard starts without a model. A launch (FSM, agent or builder) uses the model its request names, else `LLM_MODEL` (the `--env-file` file can supply it), else the launch route answers 400 with the `ModelNotConfiguredError` message (there is no default model; `make monitor` passes `--env-file .env`). The command exits with 0 after `--version` and `--info`, and with 1 if `fastapi`, `uvicorn` or `jinja2` is missing. The health route is `GET /health`; the FSM routes are under `/api/fsm/...`. The OpenAPI document (`/openapi.json`, UI at `/api/docs`) reports the package version. Other flags: `--host` (default `127.0.0.1`), `--api-key` and `--otel` (below).

Screens: Dashboard (metrics, events, instances, activity), Control Center (instance table with a detail drawer and chat), Visualizer (FSM graphs from core `build_fsm_graph`; agent graphs from the preview FSM of a registry id through the same builder; workflow graphs from `flows.json`), Logs, Builder (design an FSM, workflow or agent by chatting with a meta-builder agent and keep changing it after the first build: versions with undo and redo, a diff, the checker's suggestions, a try of the draft, an Auto try with simulated users for an FSM, a question about the draft, Open saved for a saved artifact and Resume for a kept session; cancel a running build, edit the JSON, save to the library, launch the result with its own model, label and limits), Knowledge (OKF bundles and Agent Skills folders, below), Settings. Keys `1` to `7` switch screens, `?` shows the shortcuts.

Watch an `API` object from your own program:

```python
import uvicorn
from fsm_llm import API, setup_logging
from fsm_llm.monitor import InstanceManager, app, configure

setup_logging()  # library logging is off by default; the Logs page stays empty without this
api = API.from_file("examples/basic/simple_greeting/fsm.json", model="ollama_chat/qwen3.5:4b")
manager = InstanceManager()
manager.attach_api(api)
configure(manager=manager)   # call before the first request
uvicorn.run(app, host="127.0.0.1", port=8420)
```

`configure()` also takes `api_key=`, `cors_origins=` and `trusted_hosts=` (environment variables `FSM_LLM_MONITOR_API_KEY`, `FSM_LLM_MONITOR_CORS_ORIGINS`, `FSM_LLM_MONITOR_TRUSTED_HOSTS`). Call it with the same `api_key` every time: a later call without one clears a key set earlier (and logs a warning).

Export events to OpenTelemetry (needs the `otel` extra):

```python
from fsm_llm.monitor import EventCollector, OTELExporter

collector = EventCollector()
otel = OTELExporter(service_name="my-bot")   # prints spans to the console by default
otel.enable(collector)
```

`fsm-llm-monitor --otel` does the same for the dashboard's own collector.

Require an API key:

```bash
fsm-llm-monitor --api-key secret
# or: FSM_LLM_MONITOR_API_KEY=secret fsm-llm-monitor
# REST clients send:  Authorization: Bearer secret   or   X-API-Key: secret
```

## Things to know

- Importing `fsm_llm.monitor` needs `fastapi`, `uvicorn`, and `jinja2`. `OTELExporter` needs the `otel` extra only when you create one.
- With an API key set, every route that changes something and every route that shows conversation, event, log, agent, or workflow data needs the key. The WebSocket needs `{"type": "auth", "api_key": "..."}` as its first message within 5 seconds, or the server closes it with code 4401 (code 4403 for a refused Host or Origin). With no key set, no first message is needed. Instance lists and details (`GET /api/instances`, `GET /api/instances/{id}`) need the key too, because they show each agent's task and label. Health, `GET /api/auth`, metrics, config reads, presets, and visualizations stay open. The REST routes for events, logs and an instance's events take `limit` from 1 to 1000 (a 422 outside it), so a REST read never returns more than 1000 records whatever `max_events` is set to; the WebSocket and the in-process collector are unchanged.
- The server only answers requests whose Host header is `localhost`, `127.0.0.1`, or `::1` by default, refuses state-changing requests from other web origins, and caps request bodies at 1 MiB. Binding to another address with `--host` adds it to the Host list (a wildcard such as `0.0.0.0` turns the Host check off); doing so without an API key prints a warning.
- FSM presets are read from the repository's `examples/` folder (the `basic`, `intermediate`, `advanced`, `classification` and `reasoning` categories). In an installed wheel without that folder, the preset list is empty. A preset id must name an existing `.json` file there: a folder, an empty id or another file type is a 404.
- An agent is launched by executable id. The launch and Visualizer selects list what `GET /api/agent/types` returns: the `pattern` executables whose only input is `task`, that need at most tools and are not conversational (every built-in pattern except `evaluator_optimizer`, `maker_checker`, `prompt_chain`, `swarm`, `meta_builder`, `orchestrator` and `reasoning.solve`). `fsm-llm-monitor --executables DIR` adds your own pattern files that meet the same rule. A pattern that needs tools (the form says which) needs at least one; tools are stubs that return a fixed text you type in. At most 8 agents run at once and 200 instances exist at once by default.
- The Builder is the [design chat](../../../docs/cli.md#the-design-chat) of `fsm-llm-meta` in a page: after the first build the input makes one change per message and the right pane has the tabs Draft, Diagram, Diff, Checks, Try and Versions. The routes (`POST /api/builder/start|send|command`, `GET /api/builder/result|progress|sessions`, `GET /api/library/{name}`) are in the [API reference](../../../docs/api_reference.md#design-routes-of-the-builder). Open saved and Resume need `--library DIR`, and a start that names a saved artifact or a kept session also needs a model named (the Model field, `LLM_MODEL` or the `--env-file` file), because the session resolves one for its later edits: with none the start answers 400 after the lookup. Keep as (`save_session`) writes `DIR/design/NAME.json` and Resume reopens it. The page was driven in headless Chromium against the 27b only, and no other browser or model was read.
- With `--library DIR` the Builder saves a valid FSM under a name (Save to library), the FSM tab of the Launch dialog lists the saved FSMs with Launch and Validate, and a saved FSM runs from a terminal with `fsm-llm --library DIR --name NAME`. The routes are `GET` and `POST /api/library`, `POST /api/fsm/validate` and `library_name` on `POST /api/fsm/launch`; without the flag each use of the library answers 404 `library not configured` (`POST /api/fsm/validate` with `fsm_json` needs no library). An FSM with a `call` state is a 400 on launch that says why (run the target with `fsm-llm-run` or as a workflow step), and one with a `synthesize` state launches only with `--library` (the server builds the executor: the launch model, a store at `DIR/synthesis`, a 90 second compile budget, no reviewer). The same library holds workflows and agent presets (`DIR/executables/<name>.json`): `GET /api/library` lists them beside the FSMs, `POST /api/library` and `POST /api/fsm/validate` take a `kind` (`workflow` or `agent`) and a `document`, and a library agent is listed by `GET /api/agent/types` and launches by its id; `POST /api/workflow/launch` with a `library_name` starts a saved workflow in the background. The dashboard does all of it: the Builder saves a workflow or agent the build marks runnable (Save to library), and the Launch dialog's Library list shows the saved workflows and agents with one input (an agent's task, or a workflow's inputs as a JSON object), Launch and Validate. A completed Builder session stays readable until its one hour TTL (`GET /api/builder/result/{sid}` answers 200, a further send answers 409); a build that is not runnable is labelled a spec. The dashboard pages were checked by script probes and HTTP, not in a browser.
- With `--okf DIR` and `--skills DIR` the Knowledge page (key `7`) browses and edits OKF bundles (each real subfolder of DIR is one bundle) and Agent Skills folders (each subfolder holding `SKILL.md` is one skill). A bundle shows its `index.md`, its issues and its concepts with a type filter and a search; a concept shows its fields (trust is "claimed by bundle"), its body and its links, which open the linked concept in the page. A skill shows its frontmatter (`allowed-tools` is reported, never enforced), its body and its files. Beside the view, a text box holds the stored file exactly as it is on disk; a pause in typing checks the text (the format's issues and a diff against the stored file), and Save or Ctrl+S writes exactly that text with the digest the file was opened with. If the file changed on disk since you opened it, the save is refused, your text stays in the box and Reload shows the stored file; there is no Overwrite. A save the format would not load back is refused with its issues. The page also creates a bundle, a concept, a skill (a folder and a template `SKILL.md`) and a skill file, and deletes one concept or one skill file after a confirm (never `SKILL.md`, never a folder). Leaving an edited document, tab or page asks first. View only: `index.md` and `log.md`, a file that is not UTF-8, a read-only file or folder, a file with mixed line endings (a browser text box cannot keep them), and a skill reached through a symbolic link. Nothing in a skill folder is ever run. Without a flag the tab says the format is not configured; a missing DIR starts, and the first create makes it. The lock that makes the digest check and the write one step holds in this process only: an external editor that writes between them wins. The routes are in the [API reference](../../../docs/api_reference.md#knowledge-page-okf-and-skills).
- Workflows are limited to the two built-in demos (`demo_linear`, `demo_branching`), which are `workflow` documents in `monitor/workflows/` read through a registry of the monitor's own. Pasted workflow JSON is rejected, a workflow file of `--executables DIR` is not offered, and a workflow saved in the library (`--library DIR`) launches by name from the Library list.
- Cancelling an agent sets a flag, but an agent run cannot be interrupted mid-flight. Destroying it waits 1.5 seconds and then leaves the thread running.
- Secret-looking context values are always hidden. Internal keys (prefixes `_`, `system_`, `internal_`, `__`) are hidden unless `show_internal_keys` is turned on in Settings.
- The workflow graphs in `static/flows.json` are drawn by hand and can drift from the real workflow code. An agent graph is the pattern's file machine with `<name>` placeholders (`native_fc` draws five states where a default run builds three), and `swarm` and `reasoning.solve` have no graph.
- The page loads its fonts (Inter, JetBrains Mono) from fonts.gstatic.com, which the Content-Security-Policy allows through `font-src`; offline, the browser falls back to system fonts. There is one CSP for every path, with `script-src 'self'`. The docs pages `/api/docs` (Swagger UI) and `/redoc` load scripts from cdn.jsdelivr.net, which that policy blocks, so they render blank in a browser; they share the dashboard's origin, where the API key sits in `sessionStorage`, so no CDN may run there (D-011 and D-016 of plan bae35b90). Read `/openapi.json` instead.
