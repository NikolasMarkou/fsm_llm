# test_fsm_llm_synthesis

The pytest suite for `fsm_llm.synthesis`, the runtime FSM synthesis package of the FSM-LLM repository. It lives at `tests/test_fsm_llm_synthesis/`. No test count is written here; measure it with `.venv/bin/python -m pytest tests/test_fsm_llm_synthesis --collect-only -q | tail -1`.

## What it is for

`fsm_llm.synthesis` has a model write a finite state machine (FSM) for a goal, judges it with gates, stores it in a library and runs it as a child of a host conversation. A wrong judgement is costly: a procedure that passes the gates is reused by many conversations. These tests check each gate against hand-built procedures that are good, stuck, forged or hostile, the library and its lifecycle, the compile document with its repair loop, a `synthesize` state on a host, the graph and library tools, and the goal fence. No test calls a real model and none opens a network connection.

## How it works

- The strong model is `fsm_llm.testing.ScriptedLLM`: it answers `complete` from a queue of replies, keeps every request, and raises `UnscriptedCallError` on an exhausted queue. It is metered; a test that needs a model with no meter sets `llm.usage = None`.
- The cheap model that runs the host and the pushed child is `ScriptedRunnerLLM` (a subclass of `fsm_llm.testing.MockLLM2Interface`, kept apart from `ScriptedLLM` because it has no bulk extraction and no `complete`): it extracts a fixed dict, writes a reply per state, and has a `usage()` meter that a simulator can read. `ByTurn` is the honest variant: it extracts a key only if the user's turn says `<key> is <value>`.
- Most tests run on REAL `API`, `FSMLibrary`, `SynthesisRegistry` and `Simulator` objects, so a claim such as "a stored procedure with the removed abort state is not reused" is proven through the real pipeline.
- An autouse fixture blocks every IPv4 and IPv6 connect for the test (`tests.conftest.block_network`), loopback included, because a live model is a local Ollama. The `foreign_calls` fixture also fails a test that builds a `LiteLLMInterface` or makes a provider call.

## Files

- `__init__.py` - package marker.
- `conftest.py` - the network block, `foreign_calls`, `ScriptedRunnerLLM`, `ByTurn`, and the FSM builders `good_fsm`, `stuck_fsm`, `valid_fsm`, `host_fsm`.
- `test_policy.py` - `SynthesisPolicy`, G5 (`check_policy`, `needs_approval`).
- `test_gates.py` - gate order, `GateReport`, the repair text, `verify_stored`.
- `test_dryrun.py` - G6a: the fixture table of reported and silent edges, the search against a brute-force oracle, and a speed bound.
- `test_simulation.py` - G6b: the verdict rule over trial results, stuck and forged procedures.
- `test_happy_path.py` - the G6b happy path built from the definition, with an honest executor.
- `test_synthesizer.py` - a compile through `SynthesisRegistry.obtain`: the repair loop, the strong-model contract, the goal fence, approval, reuse.
- `test_synthesize_host.py` - a `synthesize` state inside a running conversation: what the host sees and what is refused.
- `test_graph_primitives.py` - the six graph and library tools a `call` state applies.
- `test_procedure_source.py` - stored procedures served to an `ExecutableRegistry`.
- `test_near_miss.py` - the stored near miss shown in a compile request as data.
- `test_fallback_witness.py` - the best-effort witness for the happy path of G6b.
- `test_prompts_classification.py` - the classification rule of the compile prompt.
- `test_library.py` - the content-addressed store, the lifecycle edge table, atomic writes, corruption handling, signature-first search, lineage.
- `rig.py` - the rig of the host rows (an `API` with a `SynthesisRegistry`, the doubles).
- `reference_tasks.py`, `test_reference_tasks.py` - the reference tasks of the retired synthesis bench and their user-turn loop, offline.
- `test_roles.py` - the roles of a simulated compile and where the judge refusal is raised.

## How to use it

Run from the repository root with the project virtualenv:

```bash
.venv/bin/python -m pytest tests/test_fsm_llm_synthesis/
.venv/bin/python -m pytest tests/test_fsm_llm_synthesis/test_gates.py -v
```

## Things to know

- Run from the repository root. Several tests import `tests.conftest`, and `test_synthesizer.py` reads the reference children of `reference_tasks.py` (the 16 tasks of the retired synthesis bench; the script and its recorded blocks were deleted, see `docs/synthesis.md` for the results).
- Do not weaken a test to make a gate pass. Every gate test has a case that must pass AND one that must fail, so a gate that checks nothing is caught.
- No test uses a marker (`slow`, `integration`, `real_llm`): the whole suite runs in the default and the CI selection.
