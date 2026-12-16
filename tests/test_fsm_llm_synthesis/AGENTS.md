# test_fsm_llm_synthesis

Path: `tests/test_fsm_llm_synthesis`
Purpose: Offline pytest suite for `fsm_llm.synthesis` (gates G1 to G7, library, the compile document and its repair loop, the `synthesize` derived form on a host, the graph and library tools).

## Scope

Covers `fsm_llm.synthesis` (`policy`, `gates`, `dryrun`, `simulation`, `host`, `compile_primitives`, `primitives`, `procedures`, `prompts`, `reply`, `library`, `constants`, `exceptions`). Core pieces it relies on are tested elsewhere: the `synthesize` form and `SynthesizeConfig` in `tests/test_fsm_llm/test_synthesize_field.py`, `fsm_llm.core.verify.flow` in `tests/test_fsm_llm/test_flow_analysis.py`, the `stop` hook of `eval.cases.run_case_trial` in `tests/test_fsm_llm_eval/test_cases.py`.

No test calls a real LLM, a model server or the network. Not covered here: the retired synthesis bench (blocks s0 to s2 were run by hand, all INCONCLUSIVE, and deleted with their rows), the rest of `fsm_llm`.

## Architecture

Doubles and helpers (`conftest.py` unless named):

| Double | What it does |
| --- | --- |
| `fsm_llm.testing.ScriptedLLM(replies)` (not in `conftest.py`) | The compiler and scenario writer. `complete` pops a queue (text, `CompletionResponse` or an exception to raise); keeps `requests`; an exhausted queue raises `UnscriptedCallError`; metered (set `llm.usage = None` for a model with no meter) |
| `ScriptedRunnerLLM(extraction_data, responses)` | The cheap model under a pushed child and on the host (a `MockLLM2Interface` subclass on purpose: no bulk extraction, no `complete`). Extracts a fixed dict, replies per state (`<current_state>` tag), `usage()` counts recorded requests, `count(kind, state)` and `shown(kind, state)` read the history |
| `ByTurn` | An honest executor: extracts a key only if the current turn says `<key> is <value>`, typed by the field type |
| `good_fsm()`, `valid_fsm()`, `stuck_fsm()` | A fresh compile that passes G1 to G5 for `return_keys=("answer",)`; a stuck one whose edge needs a value nothing extracts |
| `host_fsm(...)` | A host: greet, a `synthesize` state, ok on `status == ok`, fail on `status in [failed, aborted]` |
| `_offline_network` (autouse) | `tests.conftest.block_network`: refuses every IPv4 and IPv6 connect, loopback too |
| `foreign_calls` | Fails on any `LiteLLMInterface` built or provider call made; the test asserts the list is empty |

Layout: most files test one module, named `test_<module>.py`. Cross-module files are `test_synthesize_host.py` (the whole form on real `API` objects over a `SynthesisRegistry`) and `test_happy_path.py` (G6b with an honest executor).

## Key files

| File | Covers |
| --- | --- |
| `test_policy.py` | `SynthesisPolicy` validation, G5 allow-list (a table pinning allowed plus refused keys against the core model) |
| `test_gates.py` | gate order proven with spies, `GateReport.verdicts`, `repair_text`, `verify_stored`, hostile names |
| `test_dryrun.py` | G6a fixture table (what is reported and, as hard, what stays silent), seeded differential against a brute-force oracle, the over-cap witness search, a speed bound |
| `test_simulation.py` | G6b verdict rule, stuck and forged procedures, bounds read between turns, replay |
| `test_happy_path.py` | the happy path built from the definition, an honest executor, value-typed edges |
| `test_synthesizer.py` | a compile through `SynthesisRegistry.obtain` (the `synthesis.compile` document): compile and repair rounds, cut or malformed replies, outage, the goal fence read from the REAL request, approval, reuse, simulation |
| `test_synthesize_host.py` | a `synthesize` state in a running conversation: the outcome in `synthesis_result`, the replies, what the pushed procedure is handed and shown, what is refused |
| `test_graph_primitives.py` | the six tools of `create_graph_tools` over gates, patch applier, simulator and library |
| `test_procedure_source.py` | `procedure_source`: which stored procedures a registry may serve as executables |
| `test_near_miss.py` | the library near miss shown in a compile request as fenced untrusted data |
| `test_fallback_witness.py` | the best-effort witness of an edge outside the G6a fragment |
| `test_prompts_classification.py` | the classification rule of the compile prompt |
| `test_library.py` | digest, lifecycle `_EDGES`, atomic write, corruption never overwritten, search |
| `rig.py` | The rig of the host rows: a real `API` on a host with one `synthesize` state and a `SynthesisRegistry` (`make_rig`), and what a row reads back |
| `reference_tasks.py`, `test_reference_tasks.py` | the 16 reference tasks of the retired synthesis bench, their `hand_fsm` and `host_definition`, the scripted `User`, the grader and `drive_fsm`; the hand arm runs every task offline with no strong call |
| `test_roles.py` | the roles of a simulated compile: where they appear and where the judge refusal is raised |

## Public interface under test

The package exports (`fsm_llm.synthesis.__all__`), the reason codes (`core.codes.Reason`), finding codes per gate, and the result shape `{status, procedure_id, version, reason}`.

## Data shapes

- A `SimulationReport` is a frozen dataclass; the tests build procedures that are stuck, forged or half-finished and read its finding codes.
- A library root holds `definitions/` and `records/`; tests use `tmp_path` and never share a directory between tests.

## Invariants and constraints

- Every gate test has a case that must pass and one that must fail, so a gate that checks nothing is caught. A silent case (what a gate must NOT report) is as hard a pin as a finding.
- Fence and defang tests read the REAL request (`CompletionRequest.model_dump_json()`), not the helper output.
- No test puts a goal, reply or provider text where an exception message, finding or result is read without asserting it is absent.
- No test uses a marker; none is `slow`.

## Dependencies

- `fsm_llm.synthesis` and its submodules, core (`core.definitions`, `engine.api`, `core.verify` (the validator and `flow`), `core.transition_evaluator`), `fsm_llm.agents` (`HumanInTheLoop`), `fsm_llm.eval`.
- `tests.conftest` (`block_network`), `fsm_llm.testing` (`MockLLM2Interface`, `ScriptedLLM`, `state_in_prompt`).
- pytest only; no network.

## Failure modes

- Run outside the repository root: `from tests...` imports fail.
- A test that builds a real `LiteLLMInterface` fails through `foreign_calls`; give it a double.

## Working here

- Name a test after the defect it guards; many docstrings start `Guards:` or name a review finding.
- Prefer REAL objects (`API`, `FSMLibrary`) with scripted models over mocks of internals.
- A new gate needs a test where it fails a compile and one where it stays silent. A new reason code is a member of `core.codes.Reason` and gets a test that branches on the code, not the message.
- No document states this suite's test count; measure it with `.venv/bin/python -m pytest tests/test_fsm_llm_synthesis --collect-only -q | tail -1`.
- Run: `.venv/bin/python -m pytest tests/test_fsm_llm_synthesis/`; lint `.venv/bin/python -m ruff check tests/test_fsm_llm_synthesis`.
