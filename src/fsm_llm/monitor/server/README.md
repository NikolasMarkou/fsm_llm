# fsm_llm.monitor.server

The web server of the FSM-LLM monitor, at `src/fsm_llm/monitor/server/`. It is one FastAPI app that serves the dashboard page, a REST API and a WebSocket that pushes live updates to the browser.

## What it is for

FSM-LLM runs chatbots defined as finite state machines (FSMs: named states with transitions between them) and LLM agents. The monitor is a browser dashboard to launch them, talk to them and watch them. This package is the HTTP layer of that dashboard. It checks requests, calls an `InstanceManager` (the object in `fsm_llm.monitor.instance_manager` that owns the running FSMs and agents) and turns the results or errors into HTTP answers. It also serves a chat-based builder for new FSMs, a Steps editor that compiles a list of agent cards into a saved pipeline and runs it, and an editor for OKF bundles (folders of Open Knowledge Format documents) and Agent Skills folders.

## How it works

```text
          Browser or HTTP client             Browser, /ws
                    │                             │
                    ▼                             ▼
        ┌───────────────────────┐     ┌───────────────────────┐
        │ application.py        │     │ websocket.py          │
        │ body cap, Host check, │     │ Host, Origin and key  │
        │ Origin check, headers │     │ check, then a loop    │
        └───────────────────────┘     └───────────────────────┘
                    │                             │
                    ▼                             │
        ┌───────────────────────┐                 │
        │ routes_*.py           │                 │
        │ API key on gated      │                 │
        │ routes, then handler  │                 │
        └───────────────────────┘                 │
                    │                             │
                    └──────────────┬──────────────┘
                                   ▼
                      ┌────────────────────────┐
                      │ InstanceManager        │
                      │ FSMs, agents, events,  │
                      │ library, event log     │
                      └────────────────────────┘
```

Model calls for conversations and the builder run in worker threads with a time limit (120 seconds, 300 seconds for a builder send or command), so one slow reply does not freeze the server. A request that runs out of time gets a 504, but the thread behind it keeps running until it finishes. The `/api/library` routes, `/api/fsm/validate`, the Steps routes and the Knowledge routes also do their file work under a time limit. Not all file reads have one. These run in a worker thread with no time limit: `POST /api/fsm/launch` (which reads the preset file, or with `library_name` the saved FSM from the library), the agent launch, agent list, agent preview and capabilities routes (the first one to need the executable registry loads it, including the library's `executables` folder), the `/api/presets` scan and the `/api/eventlog` listing. The two routes that return or draw one preset by id read the file on the event loop (the loop that serves all requests).

The WebSocket sends one message per refresh interval: metrics, new events, new log lines, the instance list and a progress signal for running agents. Every 60 cycles it also drops builder sessions that have been idle for over an hour.

## Files

- `__init__.py` - imports the route modules in a fixed order and re-exports `app`, `configure`, `get_manager`, `STATIC_DIR`, `TEMPLATE_DIR`.
- `application.py` - the `app` object, middleware, `configure()`, API key and origin checks, and the routes `/`, `/health`, `/api/auth`.
- `support.py` - helpers for all routes: exception to HTTP status mapping, awaiting with a timeout, the JSON body reader, the library root and role facts readers, the API key dependency list `_GATED`.
- `routes_monitoring.py` - metrics, conversations, events, logs, settings, dashboard config, instances, event log and runs (read only).
- `routes_fsm.py` - launch and chat with an FSM; list, read, save and validate documents in the library (the folder given with `--library`); the Steps pipeline routes (`/api/pipeline...`).
- `routes_agent.py` - launch an agent, list launchable agent types, read an agent's status and result, cancel it.
- `routes_visualize.py` - graph data for FSM definitions and agents, and the example FSMs under `examples/` as presets.
- `routes_builder.py` - builder sessions: start, send a message, run a design command, poll progress, read the result, list kept sessions, delete.
- `builder_sessions.py` - the in-memory table of builder sessions: which exist, which are busy, how many are allowed. No HTTP code.
- `design_wire.py` - checks the arguments of a builder command and shapes the reply fields. No routes.
- `routes_knowledge.py` - read, validate, save, create and delete OKF concept files and Agent Skills files.
- `websocket.py` - the `/ws` live push.

## How to use it

From a shell, with the `monitor` extra installed:

```bash
fsm-llm-monitor                 # http://127.0.0.1:8420
fsm-llm-monitor --api-key secret --library ./mylib
```

From Python:

```python
from fastapi.testclient import TestClient
from fsm_llm.monitor.server import app, configure

configure(api_key="secret")
client = TestClient(app)

client.get("/health").json()                                   # {'status': 'ok'}
client.get("/api/auth").json()                                 # {'auth_required': True}
client.get("/api/instances").status_code                       # 401
client.get("/api/instances", headers={"X-API-Key": "secret"})  # 200
```

## Things to know

- With no API key (no `api_key=` and no `FSM_LLM_MONITOR_API_KEY` env var) there is no authentication at all.
- Calling `configure()` again without `api_key` clears a key set earlier, unless the env var is set.
- Only requests whose `Host` header is allowed are answered. The default is localhost; set `trusted_hosts` or `FSM_LLM_MONITOR_TRUSTED_HOSTS` to serve on another name.
- Request bodies over `MAX_REQUEST_BODY_BYTES` (1 MiB) are refused with a 413.
- `/api/docs` and `/redoc` render blank in a browser because the Content-Security-Policy blocks their CDN scripts. Use `/openapi.json`.
- Library and Steps routes answer 404 without `--library`, OKF routes without `--okf`, skills routes without `--skills`.
- Builder sessions live in memory. They expire an hour after last use and are lost on restart unless saved with the `save_session` command.
- A cold local model can take longer than the 120 second limit on its first call. Wait a moment and retry.
