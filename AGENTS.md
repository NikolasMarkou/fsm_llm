# FSM-LLM

Path: repository root (`.`)
Purpose: Python framework (v0.17.0, Apache-2.0, Python 3.11-3.15) for stateful conversational AI: JSON-defined finite state machines (FSMs) driven by an LLM through a 2-pass pipeline, shipped as one package `fsm_llm` with its subpackages.

The target design is `docs/idea.md` (one page, eight laws). Read it before designing a change. Where this file or the code disagrees with it, `docs/idea.md` is the target: say where they differ, do not edit it to match the code.

## Scope

The kernel and its library are one distribution: `llm-fsm` on PyPI (`pip install llm-fsm`; `fsm-llm` on PyPI is a different project, never install that name). Its import package `fsm_llm` is `src/fsm_llm/` (setuptools, src layout). What `docs/idea.md` does not name is a distribution of its own under `packages/`, released with the kernel at the same version and pinned to it: `llm-fsm-design` (import `fsm_llm_design`, the design chat around the meta-builder), `llm-fsm-monitor` (import `fsm_llm_monitor`, the dashboard), `llm-fsm-okf` (import `fsm_llm_okf`) and `llm-fsm-skills` (import `fsm_llm_skills`). `fsm_llm` imports none of them. Always use the project virtualenv: `.venv/bin/python`.

- In: `src/fsm_llm/`, `packages/`, `tests/`, `examples/`, `docs/idea.md`, `scripts/`, `evaluation/`, `.github/workflows/`, root build and policy files.
- Out: `build/`, `dist/`, `logs/`, `src/fsm_llm.egg-info/`. `plans/` is gitignored.

## Architecture

```mermaid
flowchart TD
    subgraph sub[subpackages: imported by name, never by import fsm_llm]
        eval[eval]
        meta[meta]
        agents[agents]
        synthesis[synthesis]
        workflows[workflows]
        reasoning[reasoning]
        testing[testing]
    end
    subgraph layers[layer packages: ship with the core, a row imports only the rows below it]
        simulation[simulation: Simulator, play and Trial, scenario writer, Roles, stats]
        engine[engine: API, FSMManager, turn, state kinds, classifier]
        policy[policy: approval, HITL]
        tools[tools]
        siblings[context]
        runtime[runtime: event log, JSONL and blob stores, turn scope]
        llm[llm: LLMInterface, the one litellm import]
        core[core: definitions, expressions, verify, visualize]
    end
    kernel[kernel: aio, constants, logging, security, text, env, fileio, frontmatter, memory, cli_support]
    meta --> agents
    eval --> engine
    eval --> simulation
    agents --> engine
    reasoning --> engine
    workflows --> engine
    synthesis --> engine
    synthesis --> simulation
    simulation --> engine
    testing --> engine
    agents --> policy
    engine --> policy
    engine --> siblings
    engine --> runtime
    policy --> tools
    tools --> runtime
    siblings --> runtime
    runtime --> llm
    llm --> core
    layers -.-> kernel
```

An arrow is an allowed import direction, and so is a path of arrows; the kernel is importable from anywhere; a pair with no downward path is forbidden. The rules are `.importlinter`, run by `make lint-imports`. `import fsm_llm` loads only the core (`core`, `engine`, `context`, `llm`, `runtime`, `security` and the kernel modules `aio`, `constants`, `env`, `fileio`, `logging`, `memory`); `tests/test_fsm_llm_regression/test_import_laziness.py` pins that set. `fsm_llm/__init__.py` never imports a subpackage: import one by name (`from fsm_llm.agents import create_agent`).

One turn (`src/fsm_llm/engine/turn/`): Pass 1 extracts data (LLM), the context is updated, transitions are evaluated by JsonLogic (an LLM classifier only on a tie at the lowest priority), the state moves, Pass 2 writes the reply (LLM) from the new state. A state with no conversation, or with empty `response_instructions` in it, makes no Pass 2 call. `API.advance` runs the same turn with no user message; `run_until_terminal` loops it. Agents, reasoning and workflows run on that loop: nothing outside the engine steps states or holds a stack.

Async: the async body is the one body (`ax` is the twin of `x`), and the sync name is a thin `run_sync` wrapper over it (`src/fsm_llm/aio.py`). One turn per conversation at a time: a second turn is refused with `FSMError`, never queued (`engine/fsm/gate.py`). A cancelled or interrupted turn is rolled back whole.

## Where things are

Each package has one `AGENTS.md` with its rules. Read it, and the one-line rule comments beside the code, before editing.

| Path | Holds |
| --- | --- |
| `core/` | The language: definitions (pydantic models), JsonLogic expressions, the template expander, the checkers (`verify/`), diagrams (`visualize/`), the plain-file libraries |
| `llm/` | `LLMInterface`, `LiteLLMInterface`, the embedder. litellm is imported in exactly one module, `llm/providers/litellm.py` |
| `runtime/` | The event log, in memory unless `API(event_log=)` names a directory: line and blob stores, folds, privacy, usage |
| `context/` | Prompt builders and context filters |
| `tools/`, `policy/` | `ToolRegistry`, `@tool`; the approval vocabulary and `HumanInTheLoop` |
| `engine/` | `API`, `FSMManager`, the turn pipeline, the state kinds (`kinds/`), settle of `call`, `parallel` and `wait` (`api/`), executables, the registry and the `Runner` (`executables/`) |
| `simulation/` | The generic simulator and its statistics |
| `security/`, `constants.py`, `aio.py`, `env.py`, `fileio.py`, `logging.py`, `memory.py`, `text.py`, `frontmatter.py`, `cli_support.py` | The kernel: standard library only, importable from anywhere |
| `agents/` | Agent patterns as JSON files (`patterns/`) plus their primitives, MCP, A2A, memory |
| `reasoning/`, `workflows/`, `synthesis/` | Strategies as JSON files; the workflow builder; runtime FSM synthesis behind gates G1 to G7 |
| `meta/`, `eval/`, `testing/` | The meta-builder; conversation evals; public test doubles |
| `packages/` | The distributions on top of the kernel: `llm-fsm-design` (the design chat), `llm-fsm-monitor` (the FastAPI dashboard), `llm-fsm-okf`, `llm-fsm-skills`. Each has its own `AGENTS.md` beside its code |
| `__main__.py`, `runner.py`, `run_cli.py` | The entry modules of `fsm-llm` and `fsm-llm-run`; nothing imports them |
| `tests/fixtures/api_snapshot.txt` | The public API snapshot: regenerate with `make api-snapshot` and review the diff, never edit by hand |

## Public interface

`API` (`from_file`, `from_definition`, `start_conversation`, `converse`, `advance`, `run_until_terminal`, `get_data`, `fork`/`resume`, `detach`, `notify`, `get_suspension`, each with an `a` twin where it calls a model), `FSMManager`, `LiteLLMInterface`, `Classifier`, `RoleCatalog`, `WorkingMemory`, `load_env`, the graph exports `to_mermaid` and `to_dot`. The full list is `tests/fixtures/api_snapshot.txt`.

Model resolution: the `model=` argument, then env `LLM_MODEL`, then `ModelNotConfiguredError`. No code or command has a built-in default model. `import fsm_llm` loads no `.env`; a file is read only by `fsm_llm.load_env()` or `--env-file PATH`.

```bash
fsm-llm --fsm <path.json> [--model M] [--env-file PATH]   # run an FSM as a chat
fsm-llm-run ID [--library DIR] [--input KEY=VALUE ...]    # run a built-in or saved executable by id
fsm-llm-validate --fsm <path.json>                        # validate a definition or an executable document
fsm-llm-visualize --fsm <path.json> [--format ascii|mermaid|dot]
fsm-llm-meta [--request TEXT --type fsm|workflow|agent]   # build an artifact with a model
fsm-llm-design [--edit NAME | --resume NAME]              # the design chat (distribution llm-fsm-design)
fsm-llm-monitor [--library DIR] [--event-log DIR] [--okf DIR] [--skills DIR]   # dashboard at http://127.0.0.1:8420 (distribution llm-fsm-monitor)
fsm-llm-eval run <dataset>                                # run conversation evals
fsm-llm-okf <validate|list|show|search|export>            # Open Knowledge Format bundles (distribution llm-fsm-okf)
fsm-llm-skills <validate|list|show> PATH...               # Agent Skills folders (distribution llm-fsm-skills)
```

Exit codes: 0 ok, 1 failure, 2 usage error (argparse; `fsm-llm-eval` exits 1 for it and 2 only below `--fail-under`), 130 Ctrl-C (at the `You:` prompt of `fsm-llm` it ends the chat, exit 0). Every command prints its flags with `--help`.

## Data shapes

FSM definition (JSON, default `version` 6.0):

```json
{
  "name": "MyBot",
  "description": "What this FSM does",
  "initial_state": "start",
  "persona": "A friendly assistant",
  "states": {
    "start": {
      "id": "start",
      "description": "Brief state description",
      "conversation": {
        "purpose": "What should be accomplished",
        "extraction_instructions": "What data to extract",
        "response_instructions": "How to respond",
        "required_context_keys": ["key1"],
        "classification_extractions": [
          {"field_name": "user_intent",
           "intents": [{"name": "buy", "description": "User wants to purchase"},
                       {"name": "browse", "description": "User is just looking"}],
           "fallback_intent": "browse", "confidence_threshold": 0.7}
        ]
      },
      "transitions": [
        {"target_state": "next", "description": "When this transition should fire", "priority": 100,
         "conditions": [{"description": "Human-readable condition",
                         "requires_context_keys": ["key1"],
                         "logic": {"==": [{"var": "key1"}, "expected_value"]}}]}
      ]
    },
    "next": {"id": "next", "description": "Terminal state",
             "conversation": {"purpose": "Wrap up the conversation",
                              "response_instructions": "Say goodbye"}}
  }
}
```

- `required_context_keys` only tells Pass 1 what to extract; it never blocks a transition. Gate with a condition (`requires_context_keys` + `logic`).
- `intents` and `fallback_intent` sit directly on the `classification_extractions` entry, at least two intents, `fallback_intent` one of them.
- A state without transitions is terminal. `state.id` must equal its key. Load needs a reachable terminal state and no orphaned states.
- Among passing transitions the unique lowest `priority` wins; a tie at the lowest priority goes to the classifier with only the tied targets; none passing stays in the state.
- A state takes at most one form field: `conversation` (one turn with a person: extract, route, reply, `core/definitions/conversation.py`), `llm` (one model call, `core/definitions/llm_state.py`), `call` (apply one executable, a tool or a frame, `core/definitions/kinds.py`), `parallel` (`parallel.py`), `wait` (`wait.py`). A state with none only binds (`clear`, `set`) and routes: it makes no model call but a tie-break and says nothing. `synthesize` and `retry` are derived forms expanded at load (`synthesize_form.py`, `retry_form.py`); a top-level `template` key is expanded by `expand.py`.
- In a `conversation`, `response_instructions` left out gives the default reply prompt and `""` a silent state; `say` is a static reply with no model call. A setting written flat on the state (the shape before 6.0) is refused by name; `scripts/convert_to_conversation_form.py` rewrites a file.
- Arrival fields: `clear`, then `set` (JsonLogic over the context), and `result` on a terminal state (`core/definitions/arrival.py`). `visits.<state_id>` reads the per-state counter.
- Every form writes its record to its `result_key` (a `conversation` only when it names one: `value.extracted` holds the names of the extracted keys); transitions route on `<result_key>.status`. A failure is a value, never an exception across states.
- `roles` and `State.role` hold names and operator text only: a role is a claim, authority is the host's `RoleCatalog` (`engine/roles.py`).
- An executable is an envelope 2.0 document around a graph body (`core/definitions/executable.py`), loaded by `load_executable` (checks V1 to V7).

## Invariants

- Internal context keys (prefixes `_`, `system_`, `internal_`, `__`) are matched only through `fsm_llm.constants.has_internal_prefix`. Never re-inline `startswith("_")`.
- Secret-looking context entries are decided only by `constants.is_forbidden_context_entry(key, value)`; matching entries stay out of prompts and logs.
- Path confinement goes through `security.resolve_within`. Atomic saves go through `fileio.atomic_write`.
- One LLM layer: no second request builder, send path or provider call outside an `LLMInterface`. `grep -rnE "import litellm|from litellm" src` hits one module.
- No hook: nothing runs host code at a timing of a turn. An effect is a `call` on a primitive or a `set` or `clear` binding of a state; an observer reads the event log (`API.event_log`). `API` refuses a handler keyword (`handlers`, `handler_system`, `handler_error_mode`, `handler_timeout`) by name; the `handler_timeout` of `Agent` is the seconds a host callable of a pattern may take.
- One evaluator: no package outside `engine/` loops over states or holds a stack. Agents never send a synthetic user message.
- One namespace: a tool and an executable never share a name (`NameCollisionError`).
- Text from a model, a document, an OKF bundle, a skill folder or another run is data, never a tool description, `instructions`, persona or state instruction. A model-written graph runs only after the gates (`core/verify/eval_gate.py`, `synthesis/gates.py`).
- Approval: a tool with `requires_approval` runs only when the approver the host gave (`API(approver=)`) granted that exact call, or its policy answered `False` (no other falsy value waives the ask). No document, role, context key or caller input makes a grant. Everything fails closed (`engine/api/primitive_approval.py`).
- A caller's `initial_context` never sets run-output keys or a result key of the FSM; a child frame is handed only its declared inputs (`engine/kinds/call_inputs.py`).
- Library logging is off until `setup_logging()` or `enable_debug_logging()`. Never add a per-subpackage `logger.disable`.
- Every `API` has an event log: its own in memory by default (it holds the latest finished turn of a live conversation, not its history, and forgets a conversation that ends), files when the host names a directory. The log never changes what is sent to a model. In a directory log a line is written and fsynced before the model call it announces; order is `seq`, never `ts`.
- `FSMValidator.validate()` is never stricter than the loader; `check_fsm` is the stricter check.
- No module holds more than 800 lines of code (`test_module_size_guard.py`).
- A rule beside code is one plain comment line saying what not to do there and why. No plan id, no decision number. Read the comments before editing nearby.
- Nothing is added without deleting what it replaces (law 8). No shim or alias at an old path or name.
- `examples/` follow the live API: an example that calls a removed or renamed API is updated in the commit that breaks it.

## Naming

- Ids are `<thing>_id`, spelled out (`conversation_id`, never `conv_id`).
- Time is seconds as a float with the unit in the name: `timeout_seconds` for one call, `max_seconds` for a run budget, `max_steps` for a step budget.
- Constants: `DEFAULT_*` a default, `MAX_*` a hard cap, `CONTEXT_KEY_*` a context key; unit suffix `_SECONDS` or `_BYTES`.
- A closed vocabulary is a `str, Enum` with UPPER members and a `from_string` that refuses unknown values. In messages use `.value`.
- `create_<thing>` returns an object, `build_<thing>` returns data or text.
- Exceptions: the root of a package is `<Pkg>Error(FSMError)`; message first, extras keyword-only.
- The async twin of `x` is `ax`; the sync method is the wrapper.
- One parameter name per concept: `llm_interface`, `path`, `model`, `definition`.
- A removed keyword must raise, not be dropped (`extra="forbid"` on pydantic models).
- Do not rename a wire or persisted string with an identifier. A rename is a clean break with one `**BREAKING:**` line in `CHANGELOG.md`.

## Dependencies

Core: loguru, litellm, pydantic (>=2.11), python-dotenv, pyyaml, tenacity (needed by litellm, do not remove). Extras add third-party packages (`mcp`, `a2a`, `dev`) or a sibling distribution at the exact version (`design`, `monitor`, `okf`, `skills`, and `otel`, which is `llm-fsm-monitor[otel]`); `all` is their union. Every subpackage under `src/fsm_llm/` ships in every install. `constraints.txt` pins every direct dependency exactly and `tests/test_packaging.py` holds the ranges to the pins.

## Working here

```bash
make test           # pytest -v
make lint           # ruff check src/ packages/ tests/
make format         # ruff format src/ packages/ tests/
make type-check     # mypy over fsm_llm and every package of packages/
make lint-imports   # the import contracts of .importlinter
make api-snapshot   # regenerate tests/fixtures/api_snapshot.txt
make changelog-check
make build          # wheel and sdist
make audit          # python scripts/audit_pth.py, after installing new packages
pytest tests/test_fsm_llm/            # one suite; the folders are tests/test_fsm_llm_<subpackage>/
pytest -m "not slow"
```

- Default test runs make no network or LLM call; the doubles come from `fsm_llm.testing`.
- No document states a count of tests, modules or lines: measure it.
- A behaviour change needs a test that fails on the parent commit.
- Style: ruff (py311, line 88), mypy with the pydantic plugin, `from fsm_llm.logging import logger`, one static `__all__` per `__init__.py`. No emoji and no em dash in text this repository writes.
- New subpackage: under `src/fsm_llm/`, add it to `_EXPECTED_SUBPACKAGES` in `tests/test_packaging.py`, give it a same-named extra, never import it from `fsm_llm/__init__.py`. A new layer package goes into `LAYER_PACKAGES` and `.importlinter` instead.
- New distribution: `packages/<name>/pyproject.toml` and `packages/<name>/src/<import_name>/`, pinned to `llm-fsm==<version>`, with a same-named extra in the root `pyproject.toml`. Name it in the install lines, the mypy and coverage lines, `.importlinter` (`root_packages` and the contract that keeps `fsm_llm` off it) and `MODULES` of `scripts/api_snapshot.py`; `tests/test_packaging.py` fails on a miss. It imports no underscore name of `fsm_llm`.
- CI (`.github/workflows/python-package.yml`): a `lint` job, a `supply-chain` job, a `dependency-review` job and a `test` matrix (Linux on Python 3.11 to 3.15, Windows on 3.11 and 3.15); every leg runs pytest `-m "not slow and not real_llm and not integration"` with no deselect. Every `uses:` is a 40-hex commit SHA with its release tag in a trailing comment.
- Release: one pushed tag `vX.Y.Z` runs `.github/workflows/release.yml`; the version is in `pyproject.toml` and `src/fsm_llm/__version__.py`. The steps are in `CONTRIBUTING.md`, "Releasing". Add an `Unreleased` entry to `CHANGELOG.md` for every public removal or rename.
- The examples scorer is `scripts/eval_examples.py` (`make eval-examples`), not in the wheel. Its scores are comparable only within one scorer version and one model; the run log is `EVALUATE.md`.
