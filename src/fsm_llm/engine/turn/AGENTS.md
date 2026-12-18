# engine/turn

Path: `src/fsm_llm/engine/turn`
Purpose: `MessagePipeline`, the 2-pass per-turn engine of FSM-LLM (a package where JSON-defined finite state machines are driven by an LLM): Pass 1 (extract, evaluate, transition), Pass 2 (reply from the post-transition state), with turn-level rollback.

## Scope

- In: the turn and stream-turn drivers (message and message-free), the Pass-1 seam, rule evaluation plus classifier tie-break, the state transition and its arrival effects, Pass 2 and the greeting, the handler bridge, the pipeline-side event log records, the rollback snapshot.
- Not here: a conversation state's extraction itself (owned by its executor in `fsm_llm.engine.kinds`), conversation instances, locks and the user-message pop (owned by `FSMManager` in `src/fsm_llm/engine/fsm/`), running `call`/`parallel`/`wait` targets after a turn (owned by `src/fsm_llm/engine/api/`), JsonLogic evaluation (`fsm_llm.core.expressions`), prompt text (`fsm_llm.context.layout`), provider calls (`fsm_llm.llm`).
- `MessagePipeline` is shared across conversations and is stateless about them: the `FSMInstance` is a parameter of every call. Its only mutable members are the classifier cache and `bindings` (frame bindings that `FSMManager` drops with their conversation).

## Architecture

`MessagePipeline` = shell in `message_pipeline.py` + mixins `ArrivalMixin`, `DriverMixin`, `Pass1Mixin`, `TransitionsMixin`, `Pass2Mixin`. Each mixin subclasses `_PipelineSurface` (`surface.py`, `TYPE_CHECKING`-only declarations).

```mermaid
flowchart TD
    A[aprocess / aadvance] --> T[DriverMixin._run_turn]
    S[aprocess_stream / aadvance_stream] --> ST[DriverMixin._stream_turn]
    T --> C[_TurnSnapshot.capture, _clear_turn_records]
    ST --> C
    C --> PRE[PRE_PROCESSING handlers]
    PRE --> P1[_aexecute_extraction_and_transition_pass]
    P1 --> EX[executor_for state: extract]
    EX --> CM[clean if executor.cleans_extracted, commit_with_key_rollback, CONTEXT_UPDATE]
    CM --> EV[TransitionEvaluator.evaluate_transitions]
    EV -->|DETERMINISTIC| TR[_execute_state_transition]
    EV -->|AMBIGUOUS| CL[_aresolve_ambiguous_transition]
    CL -->|target| TR
    CL -->|None: stay| POST
    EV -->|BLOCKED: stay| POST
    TR --> AT[executor_for new state: after_transition, skipped for agent-managed FSMs]
    AT --> POST[POST_PROCESSING handlers]
    POST -->|non-stream| P2[_execute_response_generation_pass]
    POST -->|stream| P2S[_stream_response_generation_pass]
```

State transition order inside `_execute_state_transition`:

```mermaid
sequenceDiagram
    participant T as TransitionsMixin
    participant H as handlers
    participant A as ArrivalMixin
    T->>H: PRE_TRANSITION (old state)
    T->>T: _TurnSnapshot.capture(whole_turn=False)
    T->>T: set current_state, _previous_state, _current_state, _transition_timestamp
    T->>A: apply_arrival: clear, set (+CONTEXT_UPDATE), visit counter
    Note over T,A: exception: snapshot.restore, re-raise
    T->>H: POST_TRANSITION (new state)
    Note over T,H: exception: snapshot.restore, re-raise
    T->>A: blank_stale_record (call, parallel, wait, llm)
```

## Key files

| File | Role | Notes |
| --- | --- | --- |
| `__init__.py` | Re-exports `MessagePipeline` | Patch the module that performs the lookup (e.g. `fsm_llm.engine.turn.transitions.Classifier`), never this package |
| `message_pipeline.py` | Shell: `__init__`, `get_state`, `role_for`, `llm_for`, `role_label`, `ambient_of`, `scope_for`, `frame_interface`, `execute_handlers` | `bindings` is a `FrameBindings`; `tools`, `target_resolver`, `role_catalog` are resolved in `__init__` |
| `driver.py` | `_run_turn` and `_stream_turn`, the two turn bodies, plus the sync/async entries, `_clear_turn_records`, `_logged_as` | Two bodies on purpose (D-025 of plan 07ad3f8c, D-004 of plan e3131cc2); do not merge |
| `pass1.py` | `_aexecute_extraction_and_transition_pass` | The one dispatch seam to the state's `StateExecutor` (via `acall`) |
| `transitions.py` | Evaluation, classifier cache and context, tie-break, `_execute_state_transition` | Cache bounded by `MAX_CLASSIFIER_CACHE_SIZE` (64), guarded by `_classifier_cache_lock` |
| `arrival.py` | `apply_arrival`, `blank_stale_record`, `_refuse_unsafe` | `apply_arrival` is also called by `FSMManager` for the initial state at start; never at restore, `fork` or `resume` |
| `pass2.py` | Reply, greeting, stream, `_say_reply`, `_build_response_request`, `_apply_context_scope` | One request builder for all three Pass-2 sites |
| `events.py` | `executor/start`, `executor/result`, `extraction`, `extraction/miss`, `transition` records | Returns at once with no turn scope bound (log off); imports `core` and `runtime` only |
| `records.py` | `_TurnSnapshot`, `_TurnRecord`, `_is_silent`, `_response_temperature`, `_record_transition_classification` | Helpers that the kind executors also need belong in `engine/kinds/records.py` |
| `surface.py` | `_PipelineSurface` | mypy-only; add a declaration here when a mixin calls a method of another mixin |

## Public interface

Only `MessagePipeline` is exported. It is used by `engine/fsm/` (`manager.py`, `starts.py`, `turns.py`).

```python
MessagePipeline(
    llm_interface, data_extraction_prompt_builder, response_generation_prompt_builder,
    transition_evaluator, handler_system, fsm_resolver,
    field_extraction_prompt_builder=None,
    *, executors=None, targets=None, roles=None, tools=None,
)
```

| Method | Returns | Notes |
| --- | --- | --- |
| `process` / `aprocess(instance, message: str, conversation_id)` | `str` | `""` when the turn ends on a silent state |
| `advance` / `aadvance(instance, conversation_id)` | `AdvanceResult` | `FSMError` before any work if the state is terminal; `result` is the terminal state's `result` when `ended` |
| `process_stream` / `aprocess_stream(instance, message, conversation_id)` | `Iterator[str]` / `AsyncGenerator[str, None]` | Pass 1 completes before the first chunk |
| `advance_stream` / `aadvance_stream(instance, conversation_id)` | same | Terminal check raises at the first step; silent state yields nothing |
| `generate_initial_response` / `agenerate_initial_response(instance, conversation_id)` | `str` | Greeting; no extraction or transition; `""` for a silent initial state |
| `execute_handlers(instance, timing, *, current_state=None, target_state=None, updated_keys=None, error_context=None)` | `None` | Handlers get a deep copy; the returned delta is merged, `None` deletes a key |
| `apply_arrival(instance, conversation_id)` | `None` | Raises `TransitionEvaluationError` |
| `blank_stale_record(instance, conversation_id)` | `None` | Sets the state's own stamped result record to `None` in place |
| `get_state(instance, conversation_id=None)` | `State` | `StateNotFoundError` |
| `role_for(instance, state)` | `Role \| None` | Non-`None` only for `conversation` and `llm` states (the `llm` role is a `<role>` section of its one call); own role overlaid on the frame's ambient role |
| `llm_for(instance, state)` | `LLMInterface` | Interface for extraction and reply calls; never used for classifiers |
| `role_label(instance, state)` | `str \| None` | Role name for the event log, no decision reads it |
| `scope_for(conversation_id)` | `(resolver, tool source)` | Narrowed or replaced by the frame's bindings |

## Data shapes

- `_TurnSnapshot`: `state`, deep copies of `data` and `metadata`; with `whole_turn=True` also `working_memory`, the three `last_*` records (`last_extraction_response`, `last_transition_decision`, `last_response_generation`, kept by reference), a copy of `conversation.exchanges` and `conversation.summary`. `whole_turn=False` is the per-transition form and restores only state, data, metadata.
- `_TurnRecord`: `state_before`, `state_after`, `transition_outcome` (`None` when no evaluation ran), `response` (`None` for a silent state).
- Pass 1 return: `(DataExtractionResponse, transition_occurred: bool, previous_state: str | None)`. The evaluation outcome travels on `_TurnRecord`; do not widen the tuple (D-020 of plan 07ad3f8c).
- Classifier context: `{"history", "purpose", "data"}` from `_build_classifier_context`; history is the last `CLASSIFIER_HISTORY_EXCHANGES` (3) exchanges.
- Transition classification record: stored only in `context.metadata[METADATA_KEY_TRANSITION_CLASSIFICATION]`.
- Event log lines written here: `executor/start`, `executor/result` (key names only), `extraction` (`keys`, `delta_ref` at level `values`), `extraction/miss`, `transition` (`from_state`, `to_state`, `outcome`, `executed`, optional `priority` and `candidates`).

## Invariants and constraints

Rollback on failure:

| Where it fails | `Exception` | `CancelledError`, `KeyboardInterrupt`, `SystemExit` |
| --- | --- | --- |
| PRE_PROCESSING | whole snapshot restored | whole snapshot restored |
| Pass 1 | Pass 1's own partial commits stay; only `last_transition_decision` and `last_response_generation` restored | whole snapshot restored |
| POST_PROCESSING or Pass 2 | whole snapshot restored, Pass 1 included | whole snapshot restored |
| `GeneratorExit` | n/a | `_run_turn`: whole snapshot restored (closed coroutine). `_stream_turn`: nothing restored, partial reply kept |

- The snapshot is taken before `_clear_turn_records`. The clear drops `_cut_off`, the transition classification record, `last_transition_decision`, `last_response_generation`.
- The snapshot already contains the user message of a message turn; the manager pops it, not this package.
- Partial commits inside Pass 1 have three different shapes: scoped key rollback for the extraction commit and its CONTEXT_UPDATE, full snapshot restore for arrival effects and POST_TRANSITION, no pipeline-level restore of an already executed transition. Do not align them (see the anchor in `pass1.py`).
- The transition gate reads committed `instance.context` only; never pass `extracted_data` to `evaluate_transitions` (D-005 of plan 5ed71cf2).
- "Stay" from the tie-break is `None`, never `instance.current_state`; a truthy return runs transition handlers. Explicit self-loops must keep firing.
- Tie-break soft-fails only on `_CLASSIFICATION_SOFT_FAIL_EXCEPTIONS`. Programming errors propagate. A tie set the schema cannot hold becomes `ClassificationError`. A result below the schema's confidence threshold, or the fallback intent, is also a stay.
- Classifier: uses `self.llm_interface` unless a classification entry names a different model; an own-model classifier inherits no credentials. Never route it through `llm_for`. Cache key is schema, prompt config, override model and `id()` of the interface; no per-call context, no connection settings. The tie-break runs under `purpose_scope(Purpose.TIE_BREAK)`.
- `read_keys` of the state's `context_scope` (intersected with the role's, if set) applies first; `context_keys` can only narrow it. `_apply_context_scope` is the one implementation. Rejected corrections are scoped too.
- A silent state (`response_instructions == ""`; `None` is not silent) makes no Pass-2 call, returns or yields nothing and appends nothing. `say` is checked before silence and makes no model call (`_say_reply` adds it to the history); an `llm` state with `llm.say` (5.0) is checked right after the state-level `say` and speaks the `final` text of its own record, likewise with no model call. The turn reads that text through `kind_of(state).say_text(state, context.data)`, a `KindSpec` hook (the `llm` one is `_llm_say_text` in `core/kind_llm.py`), never `state.llm`.
- Structured output format (`CONTEXT_KEY_OUTPUT_RESPONSE_FORMAT`) is applied only on terminal states. A stream asks for plain text unless that format is set.
- Stream persistence: completed or abandoned (`GeneratorExit`) streams store the joined reply if non-empty; any other exception stores nothing. The order of the `except` clauses in `_stream_response_generation_pass` implements this.
- `role_scope` and the logger context are never held across a `yield` (`_logged_as` in `driver.py`, per-chunk scope in `pass2.py`).
- Arrival: every `set` expression is evaluated before the first write; order is `clear`, `set`, visit increment; `set` expressions see counts from before this arrival. Internal, reserved or secret-looking writes are refused at runtime (`_refuse_unsafe`). The counter is kept only if `definition_counts_visits(definition)`.
- `blank_stale_record` runs after POST_TRANSITION handlers and writes `None` in place (the key keeps its slot so prompt bytes do not move). It touches only a record stamped with the state's own id.
- Handler deltas never set or delete keys in `RESERVED_CONTEXT_KEYS`; other internal keys merge. An ERROR handler's delta is never merged. A deleted key's provenance digest is deleted with it. With zero handlers at a timing (`handlers_at`) no context copy is made.
- Post-transition extraction (`after_transition`) is skipped when `_is_agent_managed(context.data)`.
- An executor with `cleans_extracted` false (the `llm` kind) has its data committed as is; do not run it through `clean_context_keys` (D-021 of plan 944e2692).
- Sync names are `run_sync` / `iterate_sync` wrappers over the async bodies. Model-reaching and dual-mode calls go through `acall` / `acall_stream` so a patched sync method still intercepts in sync mode.

## Dependencies

- `fsm_llm.aio`: `acall`, `acall_stream`, `run_sync`, `iterate_sync`, `asteps`.
- `fsm_llm.core`: definitions, `TransitionEvaluator`, `expressions.evaluate_logic`, `state_kinds.kind_of`, `codes.Purpose`.
- `fsm_llm.context` and `context.layout`: `commit_with_key_rollback`, `clean_context_keys`, `record_cut_off`, `was_cut_off`, prompt builders.
- `fsm_llm.engine.kinds`: `executor_for`, executors, `FrameBindings`, targets, primitives, `records` helpers. `engine.kinds` must never import this package.
- `fsm_llm.engine.classification.Classifier`, `fsm_llm.engine.roles`, `fsm_llm.handlers`, `fsm_llm.llm` (`purpose_scope`, `role_scope`, `implements_complete`), `fsm_llm.runtime` (event log scope and `allm_call`).
- Must not import `fsm_llm.engine.fsm` (import contract `engine-turn-imports-no-manager-or-api` in `.importlinter`; `events.py` relies on that split).
- External: `pydantic` (only `ValidationError` in `transitions.py`).

## Failure modes

- `StateNotFoundError`: `current_state` is not in the resolved definition.
- `FSMError`: `advance` on a terminal state; a state naming a role missing from its roles table; a role naming a connection while the pipeline has no role catalog.
- `InvalidTransitionError`: the tie-break classifier returned an intent that is neither the fallback nor a tied target.
- `TransitionEvaluationError`: a `set` expression fails or an arrival write is refused; the transition is rolled back.
- `ClassificationError` and the other soft-fail classes in the tie-break: caught, logged, recorded as `{"error": ..., "fallback": True}`, turn stays.
- Handler exceptions that escape `HandlerSystem.execute_handlers` are re-raised unconditionally after their `partial_context` is merged; the surrounding rollback may then undo the merge.
- Event log: a failing `executor/start` or `executor/result` append raises (`EventLogError`, writer poisoned); `extraction`, `extraction/miss` and `transition` writes only warn.

## Working here

- Read the `# DECISION plan-.../D-NNN` comments around any line before editing it. Keep them with the code they govern when moving code; `tests/test_fsm_llm_regression/test_decision_anchor_multiset.py` fails on a lost or added anchor token.
- A change to rollback in `_run_turn` usually has a mirror in `_stream_turn` (except the `GeneratorExit` rule). Change and test both.
- A change to Pass 2 usually touches three sites: `_execute_response_generation_pass`, `_stream_response_generation_pass`, `agenerate_initial_response`. Put shared logic in `_build_response_request`.
- A new field a turn can mutate on the instance must be added to `_TurnSnapshot.capture` and `restore`.
- A new state kind needs an executor in `engine/kinds/`, not a branch in `pass1.py`. If it has a result record that must reset on re-entry, add it to `blank_stale_record`.
- Modules in `src/fsm_llm` are capped at 800 lines (`test_module_size_guard.py`); `driver.py`, `transitions.py` and `pass2.py` are the largest here; split with a pure move before adding code to one near the cap.
- Tests, from the repo root with the project venv:

```bash
.venv/bin/python -m pytest tests/test_fsm_llm/test_pipeline.py tests/test_fsm_llm/test_pipeline_handler_contract.py
.venv/bin/python -m pytest tests/test_fsm_llm/test_advance.py tests/test_fsm_llm/test_classification_transitions.py
.venv/bin/python -m pytest tests/test_fsm_llm/test_async_engine.py tests/test_fsm_llm/test_async_cancel.py
.venv/bin/python -m pytest tests/test_fsm_llm/test_streaming_history_seam.py tests/test_fsm_llm/test_turn_history_rollback.py tests/test_fsm_llm/test_turn_error_arms.py
make lint && make type-check && make lint-imports
```
