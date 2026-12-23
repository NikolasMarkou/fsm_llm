# tests

Path: `tests`
Purpose: The pytest tree of the repository: one suite folder per part of the `fsm_llm` package, the repository-wide test files, the shared `conftest.py` and the fixtures. This is the one document of the tree.

## Layout

| Path | Holds |
| --- | --- |
| `test_fsm_llm/` | The core and the layer packages: `core`, `llm`, `runtime`, `context`, `engine`, `simulation`, `security`, the kernel modules and the `fsm-llm` and `fsm-llm-run` commands; also the distributions `llm-fsm-okf` and `llm-fsm-skills` (the `test_okf*`, `test_agent_skills*`, `test_skills_editing` and `test_editing_shared_rules` files) |
| `test_fsm_llm_agents/` | `fsm_llm.agents`, and the `tools` and `policy` layers (registry, timeouts, HITL) |
| `test_fsm_llm_meta/`, `test_fsm_llm_monitor/`, `test_fsm_llm_reasoning/`, `test_fsm_llm_workflows/`, `test_fsm_llm_eval/`, `test_fsm_llm_synthesis/`, `test_fsm_llm_testing/` | The subpackage of the same name; `test_fsm_llm_eval/` also tests the examples scorer `scripts/eval_examples.py`, loaded by its `support.py` |
| `test_fsm_llm_regression/` | Repository-wide safety nets: the API snapshot, import contracts and laziness, the module size cap, patch targets, the em dash ratchet, the release version, CI and supply-chain pins, and regressions by behaviour |
| `test_examples/` | `examples/` against the live API: every FSM loads and validates, calls bind to real signatures, imports resolve |
| `test_packaging.py` | Package wiring: the packages on disk, extras, pins against `constraints.txt`, wheel and sdist contents |
| `test_coverage_ratchet.py` | Offline checks of `scripts/coverage_ratchet.py` |
| `test_integration_ollama.py` | Live end-to-end runs against a local Ollama |
| `conftest.py`, `clocks.py`, `cputime.py` | The shared fixtures, fake clocks and the CPU timer |
| `state_shapes.py` | `raw_state(settings)`: a raw state from one flat table of settings, for the `_state(...)` helper of a test module |
| `run_context_rig.py`, `executables_corpus.py`, `pattern_*.py`, and the other modules at this level | Helpers and corpora shared by more than one suite; they hold no tests |
| `fixtures/` | Goldens, generated fixtures and test data shared across suites (`fixtures/knowledge/` is OKF and Agent Skills test data) |

A suite folder may hold its own `conftest.py`, a `support.py` of shared `_` helpers, corpus modules and a `fixtures/` folder.

## Markers

- `slow`: a test that sleeps about a second or more, builds a wheel or needs a model. `pytest -m "not slow"` skips them.
- `integration` and `real_llm`: a test that reaches a real model or the network. A default run skips them when no model server answers (`ollama_available`).
- `examples`: the tests of `test_examples/`.
- CI runs `-m "not slow and not real_llm and not integration"` with no deselect.
- One opt-in by environment: `FSM_LLM_REAL_SKILLS=1` arms the Agent Skills test against the real home directory.

## Shared fixtures (`conftest.py`)

- `LLM_MODEL` is set to `test/model` for every test by an autouse fixture, because the library has no default model. A test that needs it unset deletes it with `monkeypatch.delenv`.
- `block_network(monkeypatch, node)` makes IPv4 and IPv6 connects raise unless the test is marked `real_llm` or `integration`; the agents, meta and synthesis suites apply it to every test.
- Fixtures: `mock_llm_interface` (a `Mock(spec=LLMInterface)` with a working `extract_field`), `mock_llm2_interface`, `sample_fsm_definition`, `sample_fsm_definition_v2`, `test_fixtures_root`, `timing_factor`, `reloadable_logging_module`. `configure_mock_extract_field(mock, data)` gives a plain mock a working `extract_field`.
- Clocks: `EveryReadLater` (a `time` stand-in that is later on every read) and `bind_api_clock(monkeypatch, fake)`, which binds a fake clock in every module of `fsm_llm.engine.api` that reads the time. `cpu_timer()` measures CPU time.
- Portability helpers: `posix_only(reason)`, `skip_if_root()`, `symlink_or_skip(...)` (the one way a test makes a symlink), `run_unless_fifo_blocks(...)`, `write_if_creatable(...)`, `skip_if_backslash_separates(...)`.
- `refuse_end_once(manager, conversation_id)` makes the first `end_conversation` of an id raise `ConversationBusyError`.
- `ollama_available(tag)` is the one probe of a local model server; `OLLAMA_MODEL_TAG` is the one place the live tag is written.
- Hooks: a failed `==` on huge operands is explained in linear time, a long parameter gets a short id, and a node id over 4,000 characters fails collection.
- `pyproject.toml` sets `asyncio_mode = "auto"`, a stack dump after 240 s inside one test and a hard limit of 300 s per test.

## Goldens and generated fixtures

Written from the working tree. Run the command, then review the diff in the same commit; never edit one by hand.

| Fixture | Command |
| --- | --- |
| `fixtures/api_snapshot.txt` | `make api-snapshot` |
| `fixtures/em_dash_allowlist.json` | `python -m tests.test_fsm_llm_regression.test_em_dash_ratchet --write` |
| `fixtures/executables/` (the corpus, its index, and the shipped schema `src/fsm_llm/core/definitions/schemas/executable.schema.json`) | `python -m tests.executables_corpus --write` |
| `fixtures/request_rows_golden.json` | `python -m tests.test_fsm_llm.request_rows_corpus --write`, only when a request or an outcome is meant to change |
| `fixtures/executables/builtin_pin.json` | `python -m tests.test_fsm_llm_agents.test_builtin_pin --write` |
| `test_fsm_llm_agents/fixtures/shipped_pattern_findings.json` | `python -m tests.test_fsm_llm_agents.test_shipped_pattern_findings --write` |
| `src/fsm_llm/reasoning/strategies/classifier.json` (one state of it) | `python -m tests.test_fsm_llm_reasoning.classifier_file --write` |
| `coverage-baseline.json` (repository root) | `python scripts/coverage_ratchet.py update COVERAGE_JSON`, from the Linux, Python 3.12 run only |

Parity goldens record what the code answered before a refactor. They are written on the parent commit of that refactor, never from the tree that is being judged, and never to make a failure go away: a difference is a behaviour change to explain.

- `test_fsm_llm/fixtures/kind_equality_baseline.json`: `python -m tests.test_fsm_llm.kind_corpus --write` on the parent of a state-kind refactor (`--show CASE` prints one record).
- `test_fsm_llm/fixtures/event_log_parity_golden.json`: `python -m tests.test_fsm_llm.event_log_parity_cells --write PATH`, run from a copy of the parent.
- `fixtures/builder_prompt_bytes.json` and `fixtures/role_overlay_request_bytes.json`: `python -m tests.test_fsm_llm_meta.builder_bytes_corpus --write --parent COMMIT` and `python -m tests.test_fsm_llm.role_overlay_corpus --write --parent COMMIT`, run on an extracted copy of the parent.
- `fixtures/conversation_list_golden.json`: `python -m tests.test_fsm_llm_monitor.conversation_list_corpus --write PATH` from an archive of its base commit; the tree never rewrites it.
- `fixtures/agent_preview_golden.json`: `python tests/test_fsm_llm_agents/agent_preview_cells.py --write PATH`, run with `PYTHONPATH` on an archive of the parent.
- `fixtures/run_context_parity_golden.json`, `test_fsm_llm_agents/fixtures/native_fc_golden_requests.json`, and the records `fixtures/executables/graph_mode_expected.json` and `handler_expected_wave2.json` (read by `handler_frozen.py` and `wave2_frozen.py`) have no command in this tree: they are not regenerated and never edited by hand.
- The golden table of the examples scorer's rubric (`test_fsm_llm_eval/test_scoring.py`) is edited only for a deliberate rubric change.

The secret-filter corpora (`test_fsm_llm/fixtures/context_key_corpus.py`, `holdout_key_corpus.py`, `census_key_corpus.py`) are hand-written labelled data, each with a role stated in its docstring and asserted by `test_context_unit.py`. They must not import the filter they measure. Do not delete, relabel or regenerate a row to improve a rate, do not merge the corpora, and add names from real vocabulary, never from the filter's own word lists. Credential values are synthetic.

## Working here

- Run from the repository root with `.venv/bin/python -m pytest`: `tests` is a package and files import `tests.conftest`.
- A test goes in the suite folder of the package it tests; a repository-wide check goes in `test_fsm_llm_regression/` or at this level.
- Files are `test_<module>.py` or `test_<module>_elaborate.py`, classes `Test<Feature>`, helpers start with `_`. A regression is a class in the file that owns the behaviour; never a file named for an audit, a review round or a date.
- No network and no model call in a default run. Use a double from `fsm_llm.testing` (`MockLLM2Interface`, `PromptGroundedLLM`, `ScriptedLLM`); a test module never imports a double from `tests.conftest`.
- A seam test patches the module that performs the lookup, `fsm_llm.llm.providers.litellm.completion`, never a package `__init__` that re-exports the name (`test_patch_targets.py`), or injects an interface with `llm_interface=`.
- Never use `caplog` for library logs: the library logs through loguru and is disabled at import. Enable `fsm_llm`, add a sink, then remove it and disable again.
- A test that changes a process global (the working directory, an environment variable, `sys.modules`, logging) restores it.
- Time: a budget about computation is measured with `cpu_timer`; a budget about a wait or a deadline is multiplied by `timing_factor`; a ratio of two timings is never scaled. Never skip or deselect a test for being slow.
- A test that needs a spent deadline, an idle sweep or a timestamp that moved injects a clock (`EveryReadLater`, `bind_api_clock`). A real tiny budget depends on the clock tick, which is 15.6 ms on Windows before Python 3.13.
- A table of rows that share one body is one test that loops with the `subtests` fixture; keep `parametrize` for rows that need their own fixture or timeout.
- A behaviour change needs a test that fails on the parent commit. A failing regression class is a regression in `src/` unless the fix was reversed on purpose: do not weaken or delete it.
- No document states a count of tests: measure with `pytest --collect-only -q`.
- A new subpackage is added to `_EXPECTED_SUBPACKAGES` in `test_packaging.py`; a new layer package to `LAYER_PACKAGES`.
