# fsm_llm.monitor

A web dashboard for FSM-LLM, in `src/fsm_llm/monitor`. From a browser you can launch FSM chatbots and agents, talk to them, watch what they do, design new ones and edit knowledge files. It can also export events to OpenTelemetry.

## What it is for

FSM-LLM is a Python framework that runs chatbots as finite state machines (FSMs: named states plus rules for moving between them), with a large language model (LLM) writing the replies and extracting data. While such a bot runs, a lot happens out of sight: which state it is in, what it pulled from a message, why it changed state, what failed. This package shows that live. It is one FastAPI web server with a single-page dashboard. It ships in the `llm-fsm` distribution; the `monitor` extra installs fastapi, uvicorn and jinja2, and the `otel` extra adds OpenTelemetry.

## How it works

```text
         Browser: templates/index.html + static/ (plain JavaScript)
                                  │  REST /api/...  and  WebSocket /ws
                                  ▼
                     ┌──────────────────────────┐
                     │ server/                  │
                     │ security checks, routes, │
                     │ live push, builder chat  │
                     └──────────────────────────┘
                                  │
         ┌────────────────────────┼────────────────────────┐
         ▼                        ▼                        ▼
┌─────────────────┐     ┌──────────────────┐     ┌─────────────────┐
│ knowledge.py    │     │ instance_manager/│     │ eventlog.py     │
│ OKF and Skills  │     │ launches FSMs    │     │ read-only view  │
│ files           │     │ and agents       │     │ of event logs   │
└─────────────────┘     └──────────────────┘     └─────────────────┘
                                  │  hooks and log records
                                  ▼
                     ┌──────────────────────────┐
                     │ collector.py             │
                     │ events, logs, counters,  │──▶ otel.py (optional)
                     │ redaction                │    spans
                     └──────────────────────────┘
```

1. `fsm-llm-monitor` starts the server at `http://127.0.0.1:8420` and opens the browser once the port accepts connections.
2. The page asks the server to launch an FSM or an agent. The server hands that to one `InstanceManager`, which builds the FSM's `API` object or starts the agent in a background thread.
3. Observer hooks on every instance record events (state transitions, processing, errors and so on) into an `EventCollector`. Log output goes there too.
4. Every `refresh_interval` seconds (1 by default) the server pushes metrics, new events, new log lines and the instance list over the WebSocket.
5. Context data shown on the page passes through one redaction function first, which drops secret-looking entries.

## Files

- `__main__.py` - the `fsm-llm-monitor` command: parses flags, checks them, attaches what they name and runs uvicorn.
- `__init__.py` - public exports: `InstanceManager`, `app`, `configure`, `EventCollector`, `OTELExporter`, models, constants, exceptions.
- `collector.py` - `EventCollector` (thread-safe bounded store of events and logs, metric counters, hook callbacks) and `redact_context`.
- `constants.py` - event type names, defaults, size and length limits, the trusted host names.
- `definitions.py` - Pydantic models for events, logs, metrics, snapshots, config and request bodies.
- `eventlog.py` - read-only browse of a durable FSM-LLM event log: conversations, one timeline, and the runs the log holds.
- `exceptions.py` - `MonitorError` and its subclasses.
- `knowledge.py` - list, view, validate, save, create and delete OKF bundle documents (Open Knowledge Format) and Agent Skills files.
- `otel.py` - `OTELExporter`: mirrors collector events as OpenTelemetry spans.
- `__version__.py` - the version, imported from `fsm_llm`.
- `server/` - the FastAPI app: security middleware, REST routes by topic, builder sessions and the `/ws` live push.
- `instance_manager/` - `InstanceManager`: launching, tracking, querying and ending FSM and agent instances.
- `static/` - the browser app: `app.js`, `style.css` and the `pages/`, `services/`, `utils/` module folders. No build step, no npm.
- `templates/index.html` - the one HTML page, with the markup of every screen and dialog. It has no template variables and loads `/static/style.css` and `/static/app.js`.

## How to use it

Run the dashboard:

```bash
pip install "llm-fsm[monitor]"
fsm-llm-monitor                              # http://127.0.0.1:8420
fsm-llm-monitor --port 9000 --no-browser
fsm-llm-monitor --env-file .env              # launches find LLM_MODEL in that file
fsm-llm-monitor --api-key secret             # require a key
fsm-llm-monitor --library ./lib              # save and launch FSMs and agents by name
fsm-llm-monitor --executables ./patterns     # your pattern files as agent types
fsm-llm-monitor --event-log ./events         # Event log and Runs panels, read only
fsm-llm-monitor --okf ./bundles --skills ./skills   # Knowledge page
fsm-llm-monitor --roles roles.json           # model connections for FSM roles
fsm-llm-monitor --otel                       # print OpenTelemetry spans
python -m fsm_llm.monitor --info
```

The screens are Dashboard, Control Center (instances, chat), Visualizer (FSM and agent graphs), Logs, Builder (design an FSM, workflow or agent by chatting), Knowledge and Settings. Keys `1` to `7` switch screens and `?` shows the shortcuts.

Show an `API` object from your own program:

```python
import uvicorn
from fsm_llm import API, setup_logging
from fsm_llm.monitor import InstanceManager, app, configure

setup_logging()  # library logging is off by default
api = API.from_file("examples/basic/simple_greeting/fsm.json", model="ollama_chat/qwen3.5:4b")
manager = InstanceManager()
manager.attach_api(api)
configure(manager=manager)
uvicorn.run(app, host="127.0.0.1", port=8420)
```

Export events to OpenTelemetry (needs the `otel` extra):

```python
from fsm_llm.monitor import EventCollector, OTELExporter

collector = EventCollector()
otel = OTELExporter(service_name="my-bot")  # console exporter by default
otel.enable(collector)
```

Test a change, from the repo root:

```bash
.venv/bin/python -m pytest tests/test_fsm_llm_monitor/
```

## Things to know

- There is no default model. The dashboard starts without one; a launch uses the model its request names, else `LLM_MODEL`, else it is refused with HTTP 400. `make monitor` passes `--env-file .env`.
- Without an API key (`--api-key` or the `FSM_LLM_MONITOR_API_KEY` env var) there is no authentication. With a key, routes that change state or show conversations, events, logs, instances, library or knowledge data need it, and so do the agent types, capabilities and agent visualization routes; health, metrics, presets and FSM visualizations stay open. Calling `configure()` again without a key clears it unless the env var is set.
- The server answers only allowed `Host` headers (localhost names by default), refuses state-changing requests from other web origins and caps request bodies at 1 MiB. `--host 0.0.0.0` turns the Host check off.
- At most 200 instances and 8 running agents by default.
- The tools you add in the launch form are stubs: nothing runs, and each call returns the text you typed for that tool (`Tool executed successfully` by default). A tool that a pattern file names and you did not fill in gets a stub too. A pattern can still bring real tools of its own: `reasoning_react` adds a `reason` tool that runs a structured reasoning solve with real model calls (unless a tool named `reason` is already among its tools). An agent saved in the library is never given stub tools, and can be launched only if it needs none.
- Some agent patterns are listed but not launchable, for example `orchestrator` and patterns that need Python objects.
- Cancelling an agent sets a flag. A run already in progress is not interrupted.
- A request that times out gets a 504, but the model call behind it keeps running.
- FSM presets come from the repository's `examples/` folder, so a wheel install has none.
- Builder sessions live in memory, expire an hour after last use and are lost on restart unless saved.
- Knowledge saves are refused when the file changed on disk since it was opened. An external editor that writes between that check and the write still wins.
- Internal context keys are hidden unless `show_internal_keys` is on in Settings. Secret-looking values are hidden either way.
- `/api/docs` and `/redoc` render blank because the Content-Security-Policy blocks their CDN scripts. Use `/openapi.json`.
- The page loads its fonts from fonts.gstatic.com; offline it uses system fonts.
