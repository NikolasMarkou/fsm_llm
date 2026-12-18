# fsm_llm

Path: `src/fsm_llm` (relative to the git root; this directory is the import package)
Purpose: The FSM-LLM import package (distribution `llm-fsm`): JSON-defined finite state machines run by an LLM through a 2-pass turn pipeline, in layered core packages, with agents, reasoning, workflows, synthesis, meta-builder, monitor, eval and test-double subpackages on top.

## Scope

- This directory IS the package `fsm_llm` (src layout). `pyproject.toml` finds it with `[tool.setuptools.packages.find]` (`where = ["src"]`), so a new subpackage needs no list entry. Non-Python runtime files are listed in `[tool.setuptools.package-data]`.
- Outside this directory, at the git root: `tests/`, `examples/`, `scripts/`, `evaluation/`, `docs/`, `.importlinter`, `Makefile`, `pyproject.toml`, `constraints.txt`, `CHANGELOG.md`.
- Version 0.16.0 in `__version__.py`; `agents`, `eval`, `monitor`, `reasoning`, `synthesis`, `testing` and `workflows` re-export it through their own `__version__.py`, the other packages here have no `__version__`. Python 3.11 to 3.15.
- `__init__.py` loads only `core`, `engine`, `handlers`, `context`, `llm`, `runtime`, `security` and the kernel modules `aio`, `constants`, `env`, `fileio`, `logging`, `memory`. It never imports a subpackage, `okf`, `skills`, `tools` or `policy`; do not add eager imports or a module `__getattr__`. Pinned by `tests/test_fsm_llm_regression/test_import_laziness.py`.
- `core/__init__.py` and `engine/__init__.py` are empty files: import from the module or child package by name.
- Never put `src/fsm_llm/` itself on `sys.path`: its `logging.py` shadows the stdlib.

## Architecture

Allowed import direction (`.importlinter`, contract `layers-section-5-2`): a row imports only rows below it, names joined by `|` are independent siblings.

```mermaid
flowchart TD
    L7["monitor | eval"] --> L6b[meta]
    L6b --> L6["agents | synthesis | workflows | reasoning"]
    L6 --> L5[simulation]
    L5 --> L4[engine]
    L4 --> L4h[handlers]
    L4h --> L3p[policy]
    L3p --> L3["context | okf | skills | tools"]
    L3 --> L2[runtime]
    L2 --> L1[llm]
    L1 --> L0[core]
    K["kernel: aio, cli_support, constants, env, fileio, frontmatter, logging, memory, security, text"]
    L0 -.-> K
```

Kernel modules import no layer package and are importable from anywhere (contract `kernel-imports-no-layer`). `testing` is imported by no library module. The entry modules `__main__`, `runner`, `run_cli` are imported by nothing in the layers.

One turn (`API.converse` / `aconverse`):

```mermaid
flowchart TD
    A["API (engine/api): settle call frames"] --> B["FSMManager (engine/fsm): TurnGate, turn budget, event-log turn/start"]
    B --> C["MessagePipeline (engine/turn): PRE_PROCESSING handlers"]
    C --> D["Pass 1: executor_for(state).extract (engine/kinds)"]
    D --> E["commit context + CONTEXT_UPDATE handlers"]
    E --> F["TransitionEvaluator (core)"]
    F -->|"tie at lowest priority"| G["Classifier over LLMInterface"]
    F -->|"one winner"| H["state transition: handlers, clear/set arrival effects"]
    G --> H
    F -->|"none pass"| I["stay"]
    H --> J["POST_PROCESSING, then Pass 2 reply from the post-transition state"]
    I --> J
    J --> K["commit, turn/end, release gate"]
    K --> L["settle: run call / parallel / wait records after the commit"]
```

## Subpackages

| Dir | Role | Entry points | Connects to |
| --- | --- | --- | --- |
| `core/` | FSM language: models, load rules, state kinds (`state_kinds.py`), JsonLogic, transition ranking, verification, diagrams, plain-file libraries (`fsm_library.py`, `executable_library.py`, `design_library.py`), executable envelope 2.0. Children `definitions/`, `expressions/`, `verify/`, `visualize/` | `FSMDefinition`, `TransitionEvaluator`, `FSMValidator`, `check_fsm`, `check_executable`; `fsm-llm-validate`, `fsm-llm-visualize` | Bottom layer; imports only the kernel. Holds the seams `tool_observer` and `codes` that upper layers share |
| `llm/` | Model layer | `LLMInterface`, `LiteLLMInterface`, `LiteLLMEmbedder`, `resolve_model`, `tool_exchange` | The only litellm import (`llm/providers/litellm.py`); `runtime` hooks in through `llm/observer.py` |
| `runtime/` | Opt-in event log: JSONL per conversation tree plus sha256 blobs, lanes, folds | `EventLog`, `fold_session`, `fold_stack` | Engine writes through a `TurnScope`; `tools` and `policy` reach it only through `core.tool_observer` |
| `context/` | Context filters, commit with rollback, compaction, prompt builders (`layout/`) | `ContextCompactor`, `clean_context_keys`, `filtering.redacting_json_default` | Called by `engine` and `handlers`; imports no engine module |
| `tools/` | Tool models and execution | `ToolRegistry`, `@tool`, `ToolDefinition`, `ToolResult` | Applied by engine `call`/`parallel` settle and by agents. Stores `requires_approval`, never enforces it |
| `okf/` | Open Knowledge Format bundles | `load_bundle`, `write_bundle`, single-file editor; `fsm-llm-okf` | Used by `agents`, `monitor`, `engine/okf_bridge.py` (the engine's one edge into it) |
| `skills/` | Agent Skills folders | `load_skills`, `SkillCatalog`, single-file editor; `fsm-llm-skills` | Used by `agents` and `monitor`; nothing in a skill is executed |
| `policy/` | Approval vocabulary | `HumanInTheLoop`, `ApprovalRequest` | Sits above `tools`; given to `API(approver=)` or `Agent(hitl=)`. Grants are made by the engine |
| `handlers/` | Lifecycle hooks | `HandlerSystem`, `HandlerBuilder`, `create_handler`, `HandlerTiming` | Fired by the engine, which merges the returned delta |
| `engine/` | Runtime: `api/`, `fsm/`, `turn/`, `kinds/`, `executables/` plus `classification.py`, `context.py`, `roles.py`, `session.py`, `okf_bridge.py` | `API`, `FSMManager`, `Classifier`, `RunContext`, `ExecutableRegistry`, `Runner`, `RoleCatalog`, session stores | Composes every layer below; subpackages above run through it |
| `simulation/` | Scripted runs and statistics | `play`, `Simulator`, `write_scenarios`, `pass_rate` | Used by `synthesis` (gate G6b), `eval`, `meta` design try |
| `agents/` | Agent patterns as JSON files (`patterns/`, 19 files) run by one class; tools, memory, MCP, A2A server, shipped team documents (`teams/`) | `create_agent`, `Agent` -> core `RunResult` | Runs on `engine` executables; re-exports `tools` and `policy` names; imports no `reasoning` and no `meta` |
| `reasoning/` | Nine reasoning strategies plus an orchestrator and a classifier, as JSON files in `strategies/` (11 files) | `solve`, `asolve`; `python -m fsm_llm.reasoning` | Serves `reasoning.*` executables through the `fsm_llm.executable_sources` entry point |
| `workflows/` | Builder that writes an FSM plus tools; no engine of its own | `Workflow` | Output is run by `API` |
| `synthesis/` | A model compiles a goal into an FSM, gates G1 to G7, content-addressed library | `SynthesisRegistry`, `FSMLibrary`, `SynthesisPolicy` | Serves the `synthesize` derived form through `API(**registry.api_options())`; uses `simulation`; imports no `agents` or `eval` |
| `meta/` | Meta-builder (`builder/`, `builders/`) and design session (`design/`) | `MetaBuilderAgent`, `DesignSession`; `fsm-llm-meta` | Above `agents`; read by `monitor` and by `run_cli` / `runner` for the default registry |
| `monitor/` | FastAPI dashboard, REST and WebSocket, OTEL export; Builder chat and Steps mode (`pipeline.py`); Knowledge page | `app`, `configure`, `InstanceManager`; `fsm-llm-monitor` | Launches FSMs and agents, hosts the meta Builder, edits `okf` / `skills` files, reads `runtime` logs |
| `eval/` | Example scoring and dataset runs | `run_dataset`, `EvalConfig`; `fsm-llm-eval` | Uses `simulation.play` and engine executables |
| `testing/` | Public test doubles and assertions | `ScriptedLLM`, `MockLLM2Interface`, `ScriptedUser`, `assert_*` | Imports core, llm, engine API and handlers; never pytest or litellm |
| `security/` | Kernel package: internal-key test, secret-looking entry filter, `resolve_within`, API-key compare | `has_internal_prefix`, `is_forbidden_context_entry` | Stdlib only; re-exported in part by `constants` |

## Key files (direct)

| File | Role | Notes |
| --- | --- | --- |
| `__init__.py` | Public surface of `import fsm_llm`, one static `__all__`, `disable_warnings` | Pinned by `tests/fixtures/api_snapshot.txt` |
| `__main__.py` | `fsm-llm` (`main_cli`): `--mode run\|validate\|visualize`, `--library` with `--list` or `--name`, `--executables`, `--style`, `--history-size`, `--message-length`, `--model`, `--env-file` | `--fsm` is required unless `--library DIR --name NAME` supplies the file or `--library DIR --list` prints the library and returns before the `--fsm` check. `--model` and `--env-file` apply to `--mode run` only |
| `runner.py` | Chat REPL behind `--mode run` (`main`) | File logging to `logs/` through `setup_file_logging`; product output by `print`; no role catalog; `call` states run only with `--executables` or `--library`; reads `LLM_TEMPERATURE`, `LLM_MAX_TOKENS`, `FSM_PATH` |
| `run_cli.py` | `fsm-llm-run`: one executable by id; with `--event-log DIR` hosted by a `Runner` (`--resume`, `--notify`, `--list-waiting`, `--expire`) | Gets its registry from `meta.builders.executables.default_registry`; `--max-seconds` defaults to `DEFAULT_RUN_MAX_SECONDS` (900) |
| `aio.py` | `run_sync`, `iterate_sync`, `acall`, `acall_stream`, `aiterate`, `aoffload`, `aoffload_all`, `asteps`, `SYNC`, `NOT_RUN`, `async_name` | The async body is the one body; the sync name wraps it. A coroutine that suspends in sync mode raises `SuspendedInSyncModeError`. `aoffload_all` is the one fan-out of the library |
| `cli_support.py` | `run_cli`, `exit_main`, `add_env_file`, `apply_env_file`, `load_env_file`, `add_max_seconds`, `positive_seconds`, `report_error`, `report_issues`, `escape_unencodable_output` | The one place an unreadable `--env-file` becomes a one-line failure |
| `constants.py` | Defaults, limits, env names, reserved keys, JsonLogic allow-list and bounds, notice and spawn constants, CLI exit codes, log constants | Re-exports public `security` names |
| `env.py` | `load_env(path=None, *, override=False) -> Path \| None` | The only python-dotenv import. Search starts at the cwd. A blank process variable counts as unset |
| `fileio.py` | `atomic_write`, `replace_with_retry`, `read_bytes`, `open_bytes`, private helpers shared by the OKF and Skills editors | The one temp + fsync + publish body; do not write a local copy at a save site |
| `frontmatter.py` | `split_frontmatter`, `load_yaml`, `read_bytes`, `lone_surrogate` | The one YAML loader: no aliases or anchors, timestamps stay strings, size and depth bounded |
| `logging.py` | `setup_logging`, `setup_file_logging`, `setup_cli_logging`, `enable_debug_logging`, `reset_handlers` | `logger.disable("fsm_llm")` at import covers all subpackages |
| `memory.py` | `WorkingMemory`, `MISSING`, `BUFFER_*` | One non-reentrant lock; never make it an `RLock`; `set_if` is compare-and-set; hidden buffers (`metadata` by default) stay out of `get_all_data` and `search` |
| `text.py` | `strip_unsafe_text`, `capped_line`, `safe_text`, `text_page`, `capped_issues`, `capped_note`, `iso_utc`; also `shown`, `capped_lines` by name | `safe_text` is the one defang of model-authored text for `simulation` and `synthesis` |
| `__version__.py`, `py.typed` | The version string; the typing marker | Version is also pinned in `pyproject.toml` and two tests (see Working here) |

## Public interface

From `import fsm_llm` (the rest is imported by module or subpackage name):

- Conversation: `API` (`from_file`, `from_definition`, `start_conversation`, `converse`, `advance`, `run_until_terminal`, their stream forms and `a` twins, `push_fsm`/`pop_fsm`, `update_context`, `get_data`, `notify`, `register_handler`, `save_session`/`restore_session`, `fork`/`resume`, `end_conversation`), `FSMManager`, `ContextMergeStrategy`, `AdvanceResult`, `RoleCatalog`.
- Definitions: `FSMDefinition`, `State`, `Transition`, `TransitionCondition`, `LLMStateConfig`, `typed_field_extraction`, `load_fsm_from_file`, `load_fsm_definition`, `evaluate_logic`, `FSMValidator`, `build_fsm_graph`, `to_mermaid`, `to_dot`.
- Models: `LLMInterface`, `LiteLLMInterface`, `LiteLLMEmbedder`, `CompletionRequest`, `CompletionResponse`, `LLMUsage`, `Classifier`, `HierarchicalClassifier`, `IntentRouter`.
- Hooks and data: `create_handler`, `HandlerTiming`, `HandlerErrorMode`, `clear_keys_on_entry`, `ContextCompactor`, `WorkingMemory`, `FileSessionStore`, `SessionStore`.
- Other: `load_env`, `setup_logging`, `enable_debug_logging`, `disable_warnings`, the exception classes.

Model resolution everywhere: `model=` argument, then env `LLM_MODEL`, then `ModelNotConfiguredError`. There is no built-in chat model. `--env-file PATH` fills only variables the process has not set (a blank one counts as unset). Other environment variables: `LLM_TEMPERATURE`, `LLM_MAX_TOKENS`, `FSM_PATH` (the `fsm-llm` chat), `FSM_LLM_LOG_LEVEL`, `FSM_LLM_LOG_FORMAT` (`setup_logging`), `FSM_LLM_MONITOR_API_KEY` (monitor).

Console scripts (`pyproject.toml`): `fsm-llm`, `fsm-llm-validate`, `fsm-llm-visualize`, `fsm-llm-run`, `fsm-llm-meta`, `fsm-llm-monitor`, `fsm-llm-eval`, `fsm-llm-okf`, `fsm-llm-skills`. `python -m fsm_llm.reasoning` and `python -m fsm_llm.agents` (`--info`, `--version`) have no console script; `python -m fsm_llm.monitor` and `python -m fsm_llm.eval` run the same entries as their scripts. `fsm-llm-monitor` flags: `--host`, `--port`, `--no-browser`, `--api-key`, `--otel`, `--env-file`, `--event-log`, `--executables`, `--library`, `--okf`, `--skills`, `--roles`, `--tools`, `--info`, `--version`. Exit codes: 0 ok, 1 failure, 130 Ctrl-C, 2 for an argparse usage error; `fsm-llm-eval` exits 1 for a usage error and 2 only below `--fail-under`.

## Data shapes

- FSM definition: `{name, description, initial_state, states: {id: State}, persona?, version (default "5.0"), handler_only_keys?, roles?}`. `state.id` equals its key; a reachable terminal state is required; a state without transitions is terminal.
- State kinds: `conversation` (default), `llm`, `call`, `parallel`, `wait`, selected by which config field the state holds. `synthesize` is not a kind: it expands into `call` states at load.
- Transition: `target_state`, `description`, `priority` (default 100), `conditions` with JsonLogic `logic`.
- Result records of `call`, `parallel`, `wait` states live at the state's result key with a `status` (`core.codes.Status`) and a `reason` when set (`core.codes.Reason`).
- A run of an executable, an agent or a reasoning solve returns `core.results.RunResult(status, reason, outputs, answer, detail, identity, handle)`; `success` is derived.
- Handler delta: `dict` where a `None` value deletes the key.
- Libraries under one root (`core/*_library.py`): `fsms/<name>.json`, `executables/<name>.json`, `design/<name>.json`.

## Invariants and constraints

Flow:
- Unique lowest `priority` among passing transitions wins; a tie at the lowest priority across targets is ambiguous and goes to the classifier; none passing means stay. `required_context_keys` guides extraction only and gates nothing.
- Pass 2 runs on the post-transition state. A state with empty `response_instructions` makes no Pass-2 call, replies `""` (`advance` returns `response=None`) and adds nothing to history.
- `advance` is the same turn with `user_message=None`. Never drive a run with a synthetic user message.

Turn atomicity and concurrency:
- A failure in POST_PROCESSING or Pass 2, a cancel or an interrupt restores the whole turn snapshot and the manager pops the user message. An `Exception` inside Pass 1 keeps Pass 1's own partial commits. External side effects of handlers are never undone.
- One turn per conversation: a concurrent or re-entrant turn raises `FSMError` and never waits. Lock order is `FSMManager._lock` then the conversation's `TurnGate` (`tests/test_fsm_llm/test_fsm_lock_order.py`).
- `call`/`parallel`/`wait` executors only write records; tools and child frames run in settle after the commit, re-derived from the definition and context, never from the record. A record marked `started` is never re-run (`failed/run_lost`).
- Async twin of `x` is `ax`; the sync public method is `run_sync` or `iterate_sync` over the async body, except the default `a*` methods of `LLMInterface`, which offload a sync-only interface to a worker thread. A cancelled await does not stop such a thread.

Security:
- Internal keys (`_`, `system_`, `internal_`, `__`) only through `constants.has_internal_prefix`; secret-looking entries only through `constants.is_forbidden_context_entry`. Never re-inline either check.
- Paths from models or files are confined with `security.resolve_within`. Files are written only through `fileio.atomic_write`.
- Approval fails closed. A flagged tool in a `call` state runs only on a grant from the host's `API(approver=)`; a `parallel` state asks the same approver about each tool branch, one call at a time, and a branch it denies is its own failed entry. A grant is in memory and never comes from context, a document, a snapshot or an event.
- Text from OKF bundles, skills, other runs and model-written documents is untrusted: capped, control-stripped and labelled, never a tool description, `instructions`, persona or state instruction. A role in a definition is a claim, never an authorization.
- Never `str()` or `repr()` a non-JSON context value on its way to a prompt, disk or socket; use `context.filtering.redacting_json_default`.

Layering and code shape:
- One LLM layer: litellm is imported in exactly one module, `llm/providers/litellm.py`. No second request builder, send path or provider call.
- One evaluator: agents, reasoning, workflows and synthesis run on the engine. Do not add a second state loop, step counter or workflow runtime.
- `FSMValidator.validate()` is never stricter than the loader; stricter rules go in `core/verify/check.py` and its siblings.
- `fsm_id` hashes the non-default fields of a definition. A new model field needs a default that keeps existing ids and an entry in `core/definitions/schema.py`.
- With the event log off (the default), no events or blobs are written.
- Library logging stays off until `setup_logging()` or `enable_debug_logging()`. A subpackage never calls `logger.disable`; `setup_cli_logging` is for process entry points only.
- No module is over 800 physical lines (`tests/test_fsm_llm_regression/test_module_size_guard.py`). Split in a pure-move commit before adding code to one near the cap. A moved module leaves no shim.

## Dependencies

- Core: loguru, litellm (>=1.109.0,<2.0), pydantic (>=2.11,<3), python-dotenv (only in `env.py`), pyyaml (imported in `frontmatter.py` and `okf/writer.py`), tenacity (needed by litellm's retry path; unimported here, do not remove). Exact pins in `constraints.txt`.
- Extras: `reasoning`, `agents`, `meta`, `eval`, `synthesis`, `workflows`, `testing` add nothing; `monitor` adds fastapi, uvicorn, jinja2; `mcp`, `otel`, `a2a` are optional integrations. Every subpackage ships in every install.
- Cross-package wiring by name: the entry point group `fsm_llm.executable_sources` (`reasoning`, `meta`) serves their executables without an import. After changing entry points run `.venv/bin/pip install -e . --no-deps`.

## Failure modes

- Root exception is `FSMError`; the subpackage error roots derive from it (`AgentError` is defined in core, `MetaBuilderError` derives from it, plus `ReasoningError`, `WorkflowError`, `SynthesisError`, `EvalError`, `MonitorError`). Not every raised class does: `aio.SuspendedInSyncModeError` and `eval._pool.PoolInterrupted` are `RuntimeError`, `monitor.instance_manager.roles.RoleConnectionError` is a `ValueError`, `testing.doubles.UnscriptedCallError` is an `AssertionError`, and argument checks raise plain `ValueError`.
- `ModelNotConfiguredError` (also a `ValueError`): no model named. CLIs print one stderr line and exit 1; a monitor launch answers HTTP 400.
- `MissingExecutorError`: a definition needs an executor, target resolver or role the `API` was not given (for example a `call` state with no `targets=` or `tools=`). `fsm-llm` reports it in one line and exit 1.
- `ConversationBusyError`: a read or end from a sibling task during an async turn on the same conversation.
- `RunBudgetExceededError`: `max_steps` or `max_seconds` spent. Executables, agents and `solve` map this to `aborted/budget_spent` instead of raising.
- Classifier outage or unreadable reply: `ClassificationError`; the tie-break soft-fails and the conversation stays.
- A reply cut at `max_tokens` is not an exception: `truncated` on the response and the internal context key `_cut_off` for that turn.

## Working here

- Run everything from the git root with the project virtualenv (`.venv/bin/python`).

```bash
make test            # pytest
make lint            # ruff check src/ tests/
make format          # ruff format src/ tests/
make type-check      # python -m mypy -p fsm_llm
make lint-imports    # .importlinter contracts
make api-snapshot    # regenerate tests/fixtures/api_snapshot.txt, then review the diff
make decision-check  # decision anchors against plans/ANCHORS.md
make build           # wheel and sdist
.venv/bin/python -m pytest tests/test_fsm_llm/          # core layers
.venv/bin/python -m pytest tests/test_fsm_llm_agents/   # one folder per subpackage
.venv/bin/python -m pytest tests/test_fsm_llm_regression/
```

- Read the `# DECISION plan-<id>/D-NNN` comments next to code before editing it; they say what not to do. Keep them with their code (`test_decision_anchor_multiset.py` counts them).
- Import a private name from its defining module. A test patch aims at the module that performs the lookup, never at a package `__init__` that re-exports the name (`test_patch_targets.py`).
- Module moves are recorded in `tests/fixtures/module_path_map.json` (`test_module_path_map.py`).
- A public rename or removal is a clean break: no alias, a `**BREAKING:**` entry in `CHANGELOG.md`, and examples under `examples/` updated in the same commit (`tests/test_examples/`).
- New state kind: config model in `core/definitions/`, `KindSpec` in `core/state_kinds.py`, executor in `engine/kinds/`, settle side in `engine/api/`.
- New JsonLogic operator: `core/expressions/` dispatch plus `ALLOWED_JSONLOGIC_OPERATIONS` in `constants.py`.
- New layer package: add it to the layers contract and the kernel contract in `.importlinter` and to `LAYER_PACKAGES` in `tests/test_packaging.py`. New subpackage: add it to `_EXPECTED_SUBPACKAGES` there and give it an extra.
- `tests/test_fsm_llm/test_docs_snippets.py` loads the FSM JSON example in this directory's `README.md`; keep it a valid definition. `tests/test_fsm_llm_regression/test_release_version.py` pins the version wording in this file's Scope and in that README's Files list; change both on a release.
- A behavior change needs a test that fails on the parent commit. Default tests make no network or model call.
- No emoji and no em dash in text written here.
