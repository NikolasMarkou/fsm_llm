# engine/executables

Path: `src/fsm_llm/engine/executables`
Purpose: Executables served and run by id: the protocol, FSM-body and code-backed adapters, the registry, and `Runner`, the one host of resumable and spawned runs.

## Scope

- In: `Executable`/`Instance` protocols, `GraphExecutable` (labels `fsm`, `strategy`, `procedure`), `CodeBackedExecutable`, `ToolExecutable`, `ExecutableRegistry`, aliases, the `executable_kinds` and `executable_sources` namespaces, `Runner` with its parts, team tools.
- Out: envelope models and validation (`fsm_llm.core.definitions.executable*`, `fsm_llm.core.verify.executable`), `RunContext`/`CancelToken` (`fsm_llm.engine.context`), the `API` and `settle` including spawn settling (`fsm_llm.engine.api`), state-kind executors (`fsm_llm.engine.kinds`), the event log itself (`fsm_llm.runtime`), agent patterns and reasoning (extension packages that register sources).
- Terms: an *executable* is something runnable by id that returns a `RunResult`. A *template* is the executable as served (document or code); an *instance* is one instantiation of it, built per run and never retained by a registry. A *handle* is the conversation id of a run. A *leg* is one stretch of work on a run between two stops. A run is *open* when its event log holds `run/start` and no `run/end`. A *spawned child* is a run another run started with a `call` state that has `spawn`.
- The engine peers below this package import none of it (`.importlinter` contract `engine-below-executables-imports-no-executables-or-context`). This package imports no extension package. `import fsm_llm` loads none of it.

## Architecture

```mermaid
flowchart TD
    subgraph serve[serving]
        registry[ExecutableRegistry] --> reading[ReadingMixin: files, sources, snapshot]
        registry --> resolution[ResolutionMixin: call targets, aliases]
        registry --> mount[ToolMount overlay]
        registry --> ns[namespaces: kinds, sources]
    end
    subgraph run[running]
        graph_exe[GraphExecutable] --> inst[FsmInstance._drive]
        inst --> outcome[RunOutcomeMixin + run/start, run/end]
        code[CodeBackedExecutable.execute]
    end
    subgraph host[Runner]
        runner[Runner] --> table[RunTable, leaf lock]
        runner --> children[ChildHost]
        runner --> spawns[Spawns]
        runner --> ends[RunEnds]
        runner --> tree[TreePolicy or TeamTree]
        runner --> board[TeamBoard]
    end
    registry --> graph_exe
    registry --> code
    runner -->|arun / aresume| graph_exe
    runner --> registry
```

Life of a resumable run:

```mermaid
stateDiagram-v2
    [*] --> Held: arun(resumable=True) writes run/start
    Held --> Detached: suspension (running) or stop (aborted/reason)
    Detached --> Held: aresume takes the writer lock via API.resume
    Held --> Ended: terminal, error, asyncio cancel, prompt_too_large (run/end)
    Detached --> Ended: body no longer rebuilds on aresume (failed/run_lost)
    Detached --> Ended: spawner ended or team_cancel (aborted/cancelled)
    Ended --> [*]
```

## Key files

| File | Role | Notes |
| --- | --- | --- |
| `__init__.py` | Package surface, static `__all__` | Does not export `ToolExecutable`, `ToolMount` or `directory`; import those by module |
| `protocol.py` | Protocols, errors, `check_input_keys`, `require_callables`, `refuse_resume`, `NonResumableMixin` | `DEFAULT_EXECUTABLE_MAX_STEPS = 100` |
| `adapters.py` | `GraphExecutable`, `FsmInstance` (`arun`, `_resume`, `_drive`), three adapter factories | Read the comments above `aresume` and `_drive` and beside the seams before editing |
| `run_outcome.py` | `RunOutcomeMixin`, `record_end`, `taken`, `open_run`, `close_lost`, marks, leg seams, `RunHeldError` | Read the comments above `taken` and `_cancel_view` before editing |
| `code_backed.py` | `CodeBackedExecutable`, `CodeBackedInstance`, `STOP_ERRORS`, `stop_of`, `cause_chain` | `stop_of` is the one mapping of a stopping error to status and reason |
| `primitives.py` | `ToolExecutable`, `ToolMount`, `OUTPUT_KEY = "value"` | Flagged tools refused; no grant parameter may be added |
| `registry.py` | `ExecutableRegistry`, `ReloadReport`, `MAX_RETAINED_TEMPLATES = 256` | Contract for reload, preset binding and residual layouts is in its docstring |
| `reading.py` | `ReadingMixin`, `_in_rounds`, `_assemble`, `_Snapshot`, `MAX_DOCUMENT_BYTES = 2 MiB` | A registered entry precedes a file; a base that fails hard is served from its kept entry |
| `resolution.py` | `ResolutionMixin`, `Resolution` | `resolve_target`, `non_frame_kind`, `resolve_primitive`, `set_alias`, `resolve` |
| `aliases.py` | `AliasSpec`, `make_alias`, `is_template_identity`, `pick_route` | Pure: sha256 of `experiment:conversation_id`, no randomness |
| `namespaces.py` | `EXECUTABLE_KINDS`, `EXECUTABLE_SOURCES`, `adapter_for` | Entry-point groups `fsm_llm.executable_kinds`, `fsm_llm.executable_sources` |
| `directory.py` | `load_directory_registry`, `with_directories` | Built-ins registered first; bad files are one stderr warning line each |
| `runner.py` | `Runner` public surface and leg logic | One holder per run |
| `runner_table.py` | `RunTable`, `Run`, `Host`, `Driver` protocol, `NOT_FOR_RUNS` | `RunTable.lock` is a leaf lock |
| `runner_children.py` | `ChildHost`: hosting, `call_done` delivery, drain, stop | Children run in a fresh `contextvars.Context` |
| `runner_sites.py` | `Spawns`: `aspawn`, `aspawn_all`, `drop_runs`, inline graphs, roles | The Runner owns the child's task or thread; `MAX_SPAWN_START_SECONDS = 600.0` |
| `runner_ends.py` | `RunEnds`: `stop_run`, `close_ending`, `leg_over`, `orphaned` | A spawned run never outlives its spawner's `run/end` |
| `runner_trees.py` | `TreePolicy`: tree roots, roster keys for a Runner without teams | Roster key is `<root>/<member>` |
| `team.py` | `TeamTree`, `TeamBoard`, `team_tools` | A model names a run by roster name only; roster key is the member name alone |

## Public interface

```python
class GraphExecutable(envelope, *, tools=None, pins=None, approver=None, roles=None)
    instantiate(options=None, variables=None) -> FsmInstance
    rebuild(record, expected_instance_identity) -> FsmInstance
    run / arun(inputs, *, context: RunContext | None = None) -> RunResult
    resume / aresume(handle, *, context=None, message: str | None = None) -> RunResult

class FsmInstance
    run / arun(inputs, *, context=None, seed=None, setup=None, finish=None,
               seconds_exempt_states=(), resumable=False, handle=None, on_start=None) -> RunResult

class CodeBackedExecutable(*, id, kind, impl, contract, requires=None, capabilities=(),
                           optional_inputs=(), optional_callables=(), version="1")
    async execute(inputs, objects, context, identity) -> RunResult   # abstract hook
    run / arun(inputs, *, context=None) -> RunResult
    resume / aresume(handle, ...)   # both raise ExecutableError

class ExecutableRegistry(paths=(), *, kinds=None, sources=None, max_retained_templates=256)
    # every method is sync; there are no `a` twins
    from_paths(paths, **options)
    add_document(data, *, variables=None, resolver=None) -> Executable
    register(executable) -> Executable
    load_sources() -> ReloadReport
    reload() -> ReloadReport
    get(id, version=None); get_by_template(identity); source_of(id) -> str | None
    list(kind=None, capability=None, launchable=None)
    resolve_target(target_id, *, conversation_id=None) -> ResolvedTarget | None
    resolve_primitive(target_id, *, conversation_id=None) -> ResolvedPrimitive | None
    non_frame_kind(target_id) -> str | None
    mount_tools(tools) -> ToolMount; mounted_tools (property)
    set_alias(name, routes, *, target=None)
    resolve(name, *, experiment=None, conversation_id=None, pinned_template_identity=None) -> Resolution
    pin(executable); unpin(executable)
    rebuild(template_identity, record, expected_instance_identity) -> Instance

class Runner(registry, *, context: RunContext, max_live=DEFAULT_MAX_LIVE_RUNS, team=False)
    start / astart(executable_id, inputs=None) -> RunResult
    resume / aresume(handle, *, message=None) -> RunResult
    notify / anotify(handle, notice, payload=None, *, correlation=None, source=MessageSource.USER) -> RunResult | None
    publish / apublish(notice, payload=None, *, correlation=None, source=MessageSource.USER) -> dict[str, RunResult | Exception]
    expire / aexpire() -> dict[str, RunResult | Exception]
    load / aload(*, drive=True) -> {"loaded", "left", "lost", "failed"}  # lists of handles
    drain / adrain(max_seconds=None) -> bool
    close() -> None; async aclose() -> None   # separate bodies, see below
    list_waiting() -> dict[str, dict]                 # sync only
    take_result(handle) -> RunResult | None           # sync only
    drop_runs(handles) -> None                        # sync only
    async aspawn(parent_handle, executable_id, inputs, *, handle, inbox=(), member=None, context=None, site=None) -> Reason | None
    async aspawn_all(parent_handle, requests, *, context=None) -> list[Reason | None]
```

`DEFAULT_MAX_LIVE_RUNS` is 256 (`fsm_llm.constants`).

Sync and async:
- Where a `run`, `resume`, `start`, `notify`, `publish`, `expire`, `load` or `drain` method does work, the sync name is `run_sync` over its `a` twin. The `resume`/`aresume` of a code-backed executable both refuse directly.
- `Runner.close` and `Runner.aclose` share the shutdown steps but `close` is not `run_sync` over `aclose`: `close` calls `ChildHost.stop` (joins threads, waits for tasks of another thread's loop), `aclose` calls `ChildHost.astop` (joins threads, awaits and then cancels tasks).
- `Runner.list_waiting`, `Runner.take_result`, `Runner.drop_runs` and all `ExecutableRegistry` methods have no `a` twin. `Runner.aspawn` and `Runner.aspawn_all` have no sync name.

`load_directory_registry(directory, builtins, *, prog, lazy=()) -> ExecutableRegistry` and `with_directories(base, directories, library, *, prog) -> ExecutableRegistry` are imported from `fsm_llm.engine.executables.directory`.

## Data shapes

- `RunResult` (from `fsm_llm.core.results`): `status`, `reason`, `outputs`, `answer`, `detail`, `identity`, `handle`. Results built by the adapters and by the Runner's start refusal put `kind` in `detail`, but `kind` is not guaranteed: `Runner._drive` returns `detail={"delivered": True}` alone when a notice was delivered and another caller took the run before its leg, the `max_live` refusal puts `kind` and `max_live`, and a `finish` seam returns its own `RunResult`. Library code never branches on `detail`.
- `Identity`: `template_identity` (digest of the canonical envelope, or of a code-backed executable's claims) and `instance_identity` (digest of the instantiated definition; `None` for code-backed).
- `ReloadReport`: `ids` (tuple of `(id, version)`), `failed` (label to messages), `collisions`.
- `run/start` event: `target`, both identities, `source` (`run` when the context names a `parent`, else `user`), `parent`, `depth` when not 0, `site` for a site-spawned run, `record_ref` on a values log.
- `run/end` event: `target`, `status`, `reason`, both identities, and `outputs_ref` for a spawned run with outputs on a values log.
- `decision` marks of a spawned run: `needs_user_input` (`WAITS_FOR_USER`), `spawn_abandoned` (`SPAWN_ABANDONED`).
- Spawn site: `{"state": <state id>, "branch": <index or null>}`. Nothing of the graph or role is stored; both are re-read from the spawner's definition at spawn and at `load`.
- Inline graph executable id: `graph.<first 32 hex of the canonical digest of the generated document>`.
- `call_done` payload: `{handle, status, reason, outputs}` (plus `outputs_cut: True` with `outputs: None` when over the notice cap), correlation the child handle, source `run`.
- `list_waiting` entry: `{target, reason, notice, correlation}`; `notice` is a name or a list of names.
- Team tools (`team_tools`): `team_notify`, `team_publish`, `team_remember`, `team_recall`, `team_forget`, `team_list_memories`, `team_claim`, `team_update_if`, `team_status`, `team_cancel`.

## Invariants and constraints

Adapters:
- A run owns its `API` and conversation. The conversation is ended or detached once, in the `finally` of `_drive`, through `_release`, which never raises an `Exception`. Do not catch `BaseException` or `CancelledError` there.
- Only a top-level `GraphExecutable.arun` (context with an event log and no `parent`) is resumable by default. A spawned child is made resumable explicitly by `Runner._begin`.
- A stop of a held run on a values log (cancel token, spent budget, provider failure) detaches it as `aborted/<reason>` with its handle and writes no `run/end`. `prompt_too_large` ends it.
- A suspension maps after `context.raise_if_stopped()`: a cancel or spent ledger wins over a suspension. No `finish` call for a stopped or suspended run.
- Whether a run continues is decided by the logged body rebuilding to the logged instance identity, never by the template identity. Only `aresume` closes a lost run; `Runner` take-backs pass `close=False`.
- A leg's `API` gets only the cancel token of the context (`_cancel_view`; the shared ledger rides as `run_ledger` for counting child runs, and a held leg also carries `held`). Do not pass the whole context to it.
- Seams `seed`, `setup`, `finish` are the host widening of `FsmInstance.arun` (beside `handle` and `on_start`, which are for the `Runner`'s spawn). A seed merges under the inputs and never satisfies a declared input. Do not add a fourth seam.

Registry:
- `_lock` is a leaf lock over dict and counter work only: no file read, loader, validation, logging or callback under it. `_load_lock -> _lock` is the only nesting order.
- `reload` validates first, then swaps one immutable `_Snapshot`. Templates are retained (bounded LRU, pinned exempt); instances are never retained.
- `_assemble` puts memory (registered) entries before file entries and keys entries on `(id, version)`. An id that a memory entry holds (a built-in, or anything added by `register` or `add_document`) is closed to files: a file with that id is refused and reported whatever version it declares. Memory entries of one id may hold several versions, and so may files of an id no memory entry holds; `get(id)` serves the greatest.
- Ids differing only in case are refused. A non-numeric version label is allowed only as the sole version of its id.
- One namespace for tools and executables: a name clash raises `NameCollisionError` at mount, at `register` and at lookup.
- A `DEPRECATED` executable and a `pattern` or `primitive` without a `frame_program` resolve to `None` as a call target. A mounted tool is never a frame.

Runner:
- One caller holds a run at a time (`Run.busy`, under `RunTable.lock`). Never hand a notice to the API of a run another caller drives, and never queue notices in the Runner.
- `RunTable.lock` is a leaf: nothing is awaited, written to the event log or locked while it is held.
- A probe or `load` take-back takes no step and asks no approver. `load(drive=False)` makes no model call. `load()` hosts a leg for an open spawned child that waits for nothing and whose spawner is open, and delivers owed `call_done` notices, which gives a parent they wake one leg.
- Background legs are hosted by `ChildHost.launch`: an asyncio task (async caller) or daemon thread (sync caller, `aio.SYNC` set), started in a fresh `contextvars.Context`. There are four: a spawned child's first leg (`Spawns` calls `launch` with `ChildHost.run_child`), and three that go through `Runner._resume_open_child` and `ChildHost.host_resumed`: the leg of an open child `load` resumes, the leg of an indexed child woken when a retried spawn sends it an inbox notice its log lacked (`Spawns._queue_missing`), and the leg of a run a team notice woke (`TeamBoard._host_leg`). No timers or polls for deadlines: `expire()` is the host's sweep.
- A run that ends ends its spawned descendants `aborted/cancelled`. A run that only stops leaves them open. Never write `run/end` for a run a leg still holds.
- `aspawn` is idempotent per handle. Cheap refusals come before `RunBudget.charge_run()`; a charge is never given back.
- `call_done` delivery is at least once, and is never sent to a parent waiting for its approver or user (`NOT_FOR_RUNS`).
- Team tools accept only roster names or `parent`, never handles, and send only with source `run`. `team_cancel` works only on a run whose `run/start` names the caller as `parent`. A team tool parameter naming a memory entry is `entry`, not `key`.

## Dependencies

- `fsm_llm.core`: envelope models, instantiation and identities, `load_executable`, `executable_library`, `RunResult`, codes, `NameRegistry`.
- `fsm_llm.engine.api`: `API`, `settle`, notices (`awaited`, `deadline`, `matches`, `notice_entry`), event helpers (`record_run_end`, `close_run`, `arecord_run_start`), `run_suspension`, `team_memory`, `parallel_spawn.was_dropped`.
- `fsm_llm.engine.context`: `RunContext`, `CancelToken`, `RunCancelledError`.
- `fsm_llm.engine.kinds`: `filter_caller_inputs`, `check_tools`, `check_approver`, `with_private_tools`, `ResolvedTarget`, `ResolvedPrimitive`, `tighter`, `wait.expired`.
- `fsm_llm.engine.roles`: `AmbientRole`, `ambient_role`.
- `fsm_llm.runtime`: `EventLog`, `run_marks`, `filter_context`, `LANE_WAIT_SECONDS`.
- `fsm_llm.llm.failures`: `reason_of_llm_error`.
- Kernel: `aio` (`run_sync`, `aoffload`, `SYNC`), `constants`, `logging`, `memory`, `fileio`, `security.resolve_within`, `text`, `cli_support`.
- `fsm_llm.tools` is imported lazily inside functions only (`primitives.py`, `team.py`) so loading this package does not load the tool layer.
- No third-party imports are made directly.

## Failure modes

- `ExecutableError` (an `FSMError`) and subclasses: `ExecutableNotFoundError`, `ExecutableCollisionError`, `ExecutableKindError`, `ExecutableEvictedError`, `RunHeldError`.
- `ValueError`: undeclared or internal-prefixed input keys; `resumable=True` with no event log; `handle`/`on_start` without `resumable`; `Runner` with no values-storing log, a context naming a `parent`, or a bad `max_live`/`team`; invalid alias routes; an unseeded multi-route alias.
- Result values, not exceptions: `failed/inputs_missing`, `failed/return_keys_missing`, `failed/provider_error`, `failed/prompt_too_large`, `failed/run_lost`, `aborted/budget_spent`, `aborted/cancelled`, `aborted/needs_user_input`, `running/<reason>`, `failed/push_failed` (Runner at `max_live`), `failed/approval_required` (a flagged `ToolExecutable`), `failed/unexpected_error` (a failed or timed out tool in `ToolExecutable`).
- `resume` before the run is held raises `ExecutableError` for: no log, no such run, an ended run, another executable's run, a `shape` run, or a lock held elsewhere (`RunHeldError`).
- A closed `Runner` raises `ExecutableError` from `start`, `notify`, `publish`, `load` and the rest; a handle that is not indexed raises it too.
- A failing source factory or unreadable file is reported in `ReloadReport.failed` and logged; it is not raised. A failed file keeps its previous entries.
- `Runner.load` leaves a run it cannot index in the log and lists it under `failed`; a run whose body changed is listed under `lost` and stays open.
- Known limits: preset base binding can stay on an entry the registry does not serve in the three layouts listed in the `registry.py` docstring (pinned by `TestDocumentedResidualsOfPresetBinding` in `tests/test_fsm_llm_agents/test_presets.py`); spawned children of a sync caller are daemon threads.

## Working here

- Read the comments next to the code before editing it. They state what not to do.
- Each module docstring is its interface contract. Update it in the same change as the behavior. (`runner.py` had drifted: it claimed every method is `run_sync` over its `a` twin, which is not true of `close`, `list_waiting`, `take_result` or `drop_runs`; fixed.)
- Where a method has an `a` twin and does work, new async logic goes in the `a` method and the sync name stays a `run_sync` wrapper (`close` is the exception). Offload log reads and writes from async code with `aoffload`.
- New code-backed executable: subclass `CodeBackedExecutable`, implement `execute`, register it through `EXECUTABLE_SOURCES` from the owning package. Do not import that package here.
- New document kind: register an adapter factory in `EXECUTABLE_KINDS` (one distinct function per name).
- New `Runner` behavior goes in the part that owns it (`runner_children`, `runner_sites`, `runner_ends`, `runner_trees`, `team`); parts reach the `Runner` only through the `Driver` protocol in `runner_table.py`.
- Source modules are capped at 800 physical lines by `tests/test_fsm_llm_regression/test_module_size_guard.py`; `runner.py` and `adapters.py` are the largest here. Split in a pure-move commit before adding code to one near the cap.
- `tests/test_fsm_llm_regression/test_import_laziness.py` pins what imports load; keep lazy imports lazy (`primitives` from `registry`/`resolution`, `fsm_llm.tools`, `fsm_llm.text` in `team.py`).
- Run from the repo root with the project virtualenv:

```bash
.venv/bin/python -m pytest tests/test_fsm_llm/test_executable_adapters.py tests/test_fsm_llm/test_executable_resume.py tests/test_fsm_llm/test_executable_load.py
.venv/bin/python -m pytest tests/test_fsm_llm/test_runner_spawn.py tests/test_fsm_llm/test_team_primitives.py tests/test_fsm_llm/test_notices.py
.venv/bin/python -m pytest tests/test_fsm_llm/test_target_resolver.py tests/test_fsm_llm/test_one_graph_namespace.py
make lint-imports
```
