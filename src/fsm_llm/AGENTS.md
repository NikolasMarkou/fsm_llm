# fsm_llm

Path: `src/fsm_llm`
Purpose: The import package of the distribution `llm-fsm`. The repository root `AGENTS.md` is the index of its packages and invariants; this file covers only the modules directly in this folder: the kernel modules and the entry modules.

## Scope

- In: the kernel modules (importable from anywhere, they import no layer package and no subpackage), the entry modules of `fsm-llm` and `fsm-llm-run`, the package `__init__` and the version.
- Out: every package below this folder. Each has its own `AGENTS.md`; `security/` is the one kernel package.
- Version 0.16.0 in `__version__.py`; the same string is in `pyproject.toml` (the source the release tests compare with), the root `README.md` badge, the root `AGENTS.md`, the `README.md` of this folder and the newest `CHANGELOG.md` section, and is a literal in `tests/test_fsm_llm_regression/test_release_version.py`, `tests/test_fsm_llm_regression/test_regression_cli_and_exports.py` and `tests/test_fsm_llm_monitor/test_app.py`.

## Layout

| Path | Holds |
| --- | --- |
| `__init__.py` | The public surface of `import fsm_llm`: one static `__all__`, `disable_warnings` |
| `__version__.py`, `py.typed` | The version string; the typing marker |
| `aio.py` | The sync and async seam: `run_sync`, `iterate_sync`, `acall`, `acall_stream`, `aiterate`, `aoffload`, `aoffload_all`, `asteps`, `async_name`, `SuspendedInSyncModeError` |
| `constants.py` | Defaults, hard caps, environment names, reserved context keys, the JsonLogic allow-list, CLI exit codes; re-exports the public filter names of `security` |
| `env.py` | `load_env(path=None, *, override=False)`: the one `.env` reader |
| `fileio.py` | `atomic_write`, `replace_with_retry`, `read_bytes`, `open_bytes`, and the private helpers the OKF and Skills editors share |
| `frontmatter.py` | `split_frontmatter`, `load_yaml`, `lone_surrogate`: the one YAML loader |
| `logging.py` | `logger`, `setup_logging`, `setup_file_logging`, `setup_cli_logging`, `enable_debug_logging` |
| `memory.py` | `WorkingMemory` (named buffers, `set_if` compare-and-set, hidden buffers), `MISSING`, the `BUFFER_*` names |
| `text.py` | Text hygiene of every output path: `strip_unsafe_text`, `capped_line`, `safe_text`, `text_page`, `capped_issues`, `capped_note`, `iso_utc` |
| `cli_support.py` | The shared CLI skeleton: `run_cli`, `exit_main`, `add_env_file`, `apply_env_file`, `add_max_seconds`, `report_error`, `report_issues` |
| `__main__.py` | The `fsm-llm` command (`main_cli`): run, validate or visualize an FSM file or a library entry |
| `runner.py` | The chat loop behind `fsm-llm` |
| `run_cli.py` | The `fsm-llm-run` command: one executable by id, hosted by a `Runner` with `--event-log` |

## Rules

- `__init__.py` imports no subpackage, neither `tools` nor `policy`, and no distribution of `packages/`: no eager import and no module `__getattr__` loader. `tests/test_fsm_llm_regression/test_import_laziness.py` pins the loaded set.
- A kernel module imports no layer package, subpackage, `testing` or entry module (`.importlinter`, contract `kernel-imports-no-layer`). Nothing imports an entry module (`__main__`, `runner`, `run_cli`).
- Never put this folder itself on `sys.path`: its `logging.py` would shadow the standard library module.
- `aio.py`: the async body is the one body and the sync name is the `run_sync` or `iterate_sync` wrapper, never the reverse. A coroutine that really suspends in sync mode raises `SuspendedInSyncModeError`. `aoffload_all` is the one fan-out of the library.
- `aio.py`: a cancelled `aoffload` returns at once and its worker thread keeps running; no thread is ever interrupted.
- `env.py` is the one module that imports python-dotenv. Loading is opt-in only: no call at import, no implicit load, the search starts at the working directory. A blank process variable counts as unset.
- `cli_support.load_env_file` is the one place a bad `--env-file` becomes a one-line failure. Never echo a byte of the file.
- `fileio.atomic_write` is the one temp-file, fsync and publish body: no local copy and no retry loop at a save site. A store that reads a file by a derived or listed name reads with `regular_only` (a FIFO would block a plain `open`).
- `frontmatter.py` is the one YAML loader: no aliases or anchors, timestamps stay strings, size and depth are bounded. Do not add a second loader.
- `logging.py`: one `logger.disable("fsm_llm")` at import covers every subpackage; never disable or enable a sub-name. No handler is added at import. `setup_cli_logging` is called only from a process entry point.
- `logging.py`: never serialise a record with `default=str`, and never log from inside a sink.
- `memory.py`: one non-reentrant lock guards the buffers; never make it an `RLock`, never run `str(value)` or a method of a caller's object under it. Hidden buffers (`metadata` by default) stay out of `get_all_data` and `search`, and the hidden set is immutable.
- `text.safe_text` is the one defang of model-written text. Do not add a second.
- `constants.py`: `DEFAULT_*` is a default, `MAX_*` a hard cap, `CONTEXT_KEY_*` a context key. The names of a subpackage live in its own `constants.py`.
- No built-in model: `runner.py` and `run_cli.py` resolve the model through `llm.resolve_model` and exit 1 with its one message when none is set. A `.env` file is read only on `--env-file`.
- `runner.py` prints the product of the CLI with `print`, not through the logger, and writes context values to its log only through `redacting_json_default`, never `default=str`.
- `runner.py` has no role catalog and no target resolver unless the user named `--executables` or `--library`.
- `run_cli.py` treats `--input KEY=VALUE` as data, never as a variable or instruction text.

## Failure modes

- `SuspendedInSyncModeError` (a `RuntimeError`): a coroutine really suspended under `run_sync`.
- `FileNotFoundError`: `load_env` with an explicit path that does not exist. A CLI turns a missing, unreadable or non-UTF-8 `--env-file` into one stderr line and exit 1.
- `ModelNotConfiguredError` (an `FSMError` and a `ValueError`): no model named; a CLI prints it and exits 1.
- CLI exit codes: 0 ok, 1 failure, 2 usage error, 130 Ctrl-C. `fsm-llm-run` exits 0 only for status `ok` (and for `running` when hosted with `--event-log`).

## Testing

- `pytest tests/test_fsm_llm/` holds the tests of these modules (for example `test_aio.py`, `test_frontmatter.py`, `test_memory.py`, `test_load_env.py`, `test_env_file_flag.py`, `test_logging_unit.py`, `test_runner_unit.py`, `test_run_cli.py`).
- `tests/test_fsm_llm_regression/test_release_version.py` pins the version line of this file and the version phrase of the `README.md` beside it: change both on a release.
- `tests/fixtures/api_snapshot.txt` pins the public surface: regenerate it with `make api-snapshot`.
