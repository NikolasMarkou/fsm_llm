# synthesis

Path: `src/fsm_llm/synthesis`
Purpose: Runtime FSM synthesis: a model compiles a goal into an FSM, gates judge it, a content-addressed library stores it, and a host conversation runs it as an evaluated graph.

## Scope

- In: the compile document and its private tools, the gates G1 to G6b, the G5 policy, the procedure library, `SynthesisRegistry` (the host entry point) and the public graph and library tools.
- Out: the `synthesize` state field and its expansion (`core/definitions/synthesize_form.py`), the G3 and G4 algorithms (`core/verify/flow.py`), the gate of `call.eval` (`core/verify/eval_gate.py`), frame programs (`engine/kinds/frames.py`), the generic `Simulator` (`fsm_llm.simulation`), any provider module, any CLI.
- A subpackage imported by name (`from fsm_llm.synthesis import SynthesisRegistry`); `import fsm_llm` does not load it and core imports nothing of it. `documents/*.json` ships as package data.
- A host runs a `synthesize` state with `API(**SynthesisRegistry(...).api_options())`: the loader expands the state into `call` states, and this package serves the executable `synthesis.compile` and the tool `synthesis_record_run`.

## Layout

| Path | Holds |
| --- | --- |
| `__init__.py`, `__version__.py` | The import surface (static `__all__`); the package version |
| `host.py` | `SynthesisRegistry` (`api_options`, `drive`, `obtain`/`aobtain`, `admits_graph_value`), `Obtained`: the target resolver of `synthesis.compile` and its frame program |
| `documents/compile.json` | The compile as a `template` FSM document (reuse, prompt, write, judge, repair, simulate, review, approve, store) |
| `compile_primitives.py` | The private tools of that document (`compile_reuse`, `compile_prompt`, `compile_judge`, `compile_repair`, `compile_simulate`, `compile_review`, `approve_procedure`, `compile_store`), `checked_request` |
| `reply.py` | One model reply to one `GateReport`: bracket repair, `normalise_extraction`; no model call |
| `prompts.py` | `system_prompt`, `compile_messages`, `repair_message`, `goal_block`, `reference_block`, `EXAMPLE_FSM` |
| `policy.py` | `SynthesisPolicy`, `check_policy` (G5), `needs_approval`, `PolicyFinding`; pure, no model, no I/O |
| `gates.py` | `run_gates`, `verify_stored`, `GateReport`, `GateFinding`, `GATES`, `simulated` |
| `dryrun.py` | `analyze_dryrun` (G6a) over the real `TransitionEvaluator`, `edge_witnesses`, `fallback_witness` |
| `simulation.py` | `run_g6b` (G6b) over a `fsm_llm.simulation.Simulator`, `SimulationReport`, `happy_path`, `checked_roles` |
| `library.py` | `FSMLibrary`, `LibraryRecord`, `LibraryMatch`, `digest_of` |
| `procedures.py` | `admission` (the one check before a procedure is stored or served), `lifecycle_reason`, `procedure_source` |
| `primitives.py`, `primitive_support.py` | `create_graph_tools`: `graph_check`, `graph_patch`, `graph_simulate`, `library_search`, `library_get`, `library_put` |
| `results.py` | `synthesis_run_result`: the result dict as a core `RunResult` |
| `constants.py` | Caps, lifecycle names, the untrusted labels, `RESULT_CONTEXT_KEY` |
| `exceptions.py` | `SynthesisError`, `SynthesisRefusedError`, `LibraryError` |

## Rules

- A model-written FSM runs only after the gates: G1 loads, G2 structure, G3 data flow, G4 liveness, G5 policy allow-list, G6a dead edges through the real evaluator, G6b bounded simulation, G7 approval.
- `verified` means those gates passed over a model-written spec and model-written scenarios. It is not a proof of correctness. `trusted` (a human approval) is separate provenance.
- Gate order is fixed and every failure is reported together: G1; G2, G3, G4 and G6a only when G1 loaded; G5 always, on the raw dict. Do not stop at the first failing gate and do not make G2 stricter than the loader.
- Model text never becomes a setting. G5 is an allow-list that only gets stricter: it refuses a persona, a `roles` table, a state `role`, an `origin`, a `template`, a classification `model` or `prompt_config`, a regex `pattern`, an llm call setting, an unknown key, a `parallel` or `wait` state, a nested `synthesize`, and a `call` that evaluates, spawns, hands over history or names an executable outside `policy.allowed_executables` (empty by default).
- The predicates G5 shares with the model-origin executable check live once, in `core/verify/executable_model.py`. Edit them there.
- A priority in a compile is a real `int` of 1 or more (`priority-reserved`, `priority-type`). Do not make that rule lenient: a stored procedure that fails it is skipped and compiled again.
- The goal is untrusted caller text. It reaches a model only through `prompts.goal_block` (one defanged, capped line between fixed lines). The system prompt is built from the policy alone and holds no caller text.
- Compiled text, stored goals and names, receipts and approval requests reach a model or a reviewer only under `PROCEDURE_UNTRUSTED_LABEL` or `APPROVAL_UNTRUSTED_LABEL`; never as a tool description, `instructions`, a persona or a state instruction.
- A finding reaches a prompt only through `GateReport.repair_text`, which defangs model text. The fixed ASCII notes and the operator list are never defanged, and the operator list is never hand-copied.
- G6b findings and errors hold no scenario turn, reply or provider text. Keep it so.
- No `litellm` import and no provider call here: every request goes through an `LLMInterface` the caller supplied (`SynthesisRegistry(model=)` builds a `LiteLLMInterface`).
- Imports: `core`, `llm`, `runtime`, `tools`, `policy`, `okf` (text helpers), `engine`, `simulation` and the kernel. Never `fsm_llm.agents` or `fsm_llm.eval`; none of the layers imports this package.
- The synthesis names live in `synthesis/constants.py` and `core/definitions/`, never in `fsm_llm/constants.py`.
- Approval fails closed. The approval of a compile is the fact that the flagged `approve_procedure` body ran in that compile's private tools, kept in memory and read by `compile_store`. Never unflag the tool or carry the approval in a context key, a record or a call input.
- The reviewer of a registry is asked for a compile; the approver of the host `API` never is. A stored hit that the policy needs approved and whose record has no approver is skipped, never reused, and the reviewer is not asked again for it.
- A judge that is not distinct from the strong model is refused before the first model request (`checked_roles`); a required simulation with no simulator is refused on a library miss.
- `procedures.admission` is the first check before a procedure is stored or served: it refuses every `llm`, `parallel` and `wait` state and a `call` whose targets are not all in `policy.allowed_executables`. A compile that fails admission is never stored.
- `policy.require_simulation` binds every path that serves a stored procedure: use `gates.simulated` through `admission`, never an inline copy of the test.
- A reply cut off at `max_tokens` is a failed round and is never parsed. The bracket repair changes only the kind of a wrong closer, once, and every gate still judges the result.
- `normalise_extraction` runs before the gates, so the stored and hashed definition is the normalised one. It never touches `logic`.
- G6a judges only its fragment; anything else is unknown and counts as firing. Do not widen the fragment, do not trim the value pool, and never report a dead edge from a prefix. `fallback_witness` feeds only the G6b happy path.
- G6b expectations are owned by the gate; a generated scenario carries only its kind and turns. The happy path is built from the definition with the G6a witnesses.
- Reuse: an embedder cosine is judged against `policy.reuse_min_score`; a word-overlap score reuses only at 1.0. Never apply one threshold to both scales.
- A near miss is shown to the strong model as compact JSON in a code fence under the procedure label, in the user turn only; never remapped, reused, defanged or cut (too long is not shown).
- `synthesis_record_run` counts only an `ok` or `failed` run of a value this registry handed out, once per handout. A repaired child is never trusted by a run count, only by `approve`.
- Under `require_approval`, `admits_graph_value` lets a `call.eval` run only a graph this registry handed out.
- `library_put` stores a `draft` unless the host switched on `approve_put` or `verified_put`; it never sets `trusted` and never skips the gates. `procedure_source` never offers a `draft` or `deprecated` record and puts no stored goal or name in a document.
- Library writes are atomic, mode 0600 and confined to the root, under one lock per `FSMLibrary`. A corrupt file is never overwritten. Nothing leaves `deprecated`.
- The host result value `{status, procedure_id, version, reason}` and the status and reason strings are a wire contract: do not rename or convert them.
- A change to the inputs or returns of a compile tool is made in `compile_primitives.py` and `documents/compile.json` together. `EXAMPLE_FSM` must keep passing `run_gates`.
- Do not add a stall watch here: `run_until_terminal(dwell_steps=)` owns that rule.

## Failure modes

- In a host conversation a failed compile or run of a `synthesize` state is `{status, reason}` in its result key, so the host FSM routes on it. A provider outage of the strong model's call raises to the host with no retry.
- `SynthesisError` (an `FSMError`): a bad policy value or argument; from `obtain`, a compile that never passed (`details["rounds"]` holds codes, never provider text), a spent budget or an outage (chained from `LLMResponseError`).
- `SynthesisRefusedError(message, code)`: branch on `code` (a `Reason` value or `judge_not_distinct`), never on the message.
- `LibraryError` (a `SynthesisError` and the core `LibraryFailure`): an unreadable or corrupt file, a digest mismatch, an unknown digest, an illegal lifecycle edge, a symlink or a path outside the root.
- `ValueError`: a bad goal or key name in `checked_request` (before any model call); `llm` and `model` together; `obtain` on a registry with neither.
- A compile frame left open across a restart, resume or fork ends `failed/run_lost`. An outage in the G6b step ends the compile `failed/not_simulated` and does not raise.
- The graph tools return a failure as a value `{"status": "failed", "reason": ...}`; a malformed argument raises `ToolArgumentError`.

## Testing

- `pytest tests/test_fsm_llm_synthesis/` (offline: its `conftest.py` blocks the network and the strong model is scripted).
- `tests/test_fsm_llm_synthesis/reference_tasks.py` holds the reference tasks. `tests/test_fsm_llm/kind_corpus.py` reads them into the baseline `tests/test_fsm_llm/fixtures/kind_equality_baseline.json`, so a changed task changes that baseline.
