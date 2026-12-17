# kinds

Path: `src/fsm_llm/engine/kinds`
Purpose: State executors (what each state kind does in Pass 1 of a turn) and the engine-side seams for call targets, tools and child frames of the FSM-LLM engine.

## Scope

- In: `StateExecutor` and its bases, the executor registry, the executors of the kinds `conversation`, `llm`, `call`, `parallel`, `wait`, call records and inputs, target and primitive resolution Protocols, frame program types, per-frame bindings, records shared with the turn.
- Not here: the turn driver, commit of Pass 1 data, transitions, Pass 2 (`engine/turn/`); everything `settle` does after the turn, approvals, pushes and pops, notices and the inbox (`engine/api/`); the manager (`engine/fsm/`); the static `KindSpec` registry and definition models (`core/state_kinds.py`, `core/definitions/`); `ExecutableRegistry`, `ToolExecutable`, `Runner` (`engine/executables/`); `ToolRegistry` (`fsm_llm.tools`); the frame programs themselves (`fsm_llm.agents.frames`, `fsm_llm/synthesis/host.py`).
- Child package `conversation/`: Pass 1 of the default kind. Exports `ConversationExecutor` only; combines extraction mixins over `_PipelineServices`.

## Architecture

```mermaid
flowchart TD
    P[engine/turn/pass1.py] -->|executor_for state, executors| R[registry.py]
    R --> C[conversation/ ConversationExecutor]
    R --> L[llm.py LLMExecutor]
    R --> CA[call.py CallExecutor]
    R --> PA[parallel.py ParallelExecutor]
    R --> W[wait.py WaitExecutor]
    C -->|field, classification, bulk model calls| D[DataExtractionResponse]
    L -->|one LLMInterface.complete| D
    CA -->|running request or failed record| D
    PA -->|running or failed record| D
    W -->|running record, optional deadline| D
    D -->|turn commits| S[settle in engine/api/]
    S -->|frame| SF[calls.py, call_push.py, eval_run.py]
    S -->|spawn| SS[spawn_run.py]
    S -->|primitive| SP[primitive_run.py, primitive_approval.py]
    S -->|parallel| SPA[parallel_run.py, parallel_spawn.py]
    S -->|wait| SW[notices.py settle_wait]
    CA -.-> T[targets.py, primitives.py, call_inputs.py, call_records.py]
    PA -.-> T
    B[bindings.py FrameBindings] -.->|scope_for conversation_id| CA
    B -.-> PA
```

Class hierarchy: `StateExecutor` <- `AsyncExtractExecutor` (sync `extract` = `run_sync(aextract)`) <- `AsyncExecutor` (also sync `after_transition` = `run_sync`) <- `RecordExecutor`. `LLMExecutor` is an `AsyncExtractExecutor`; `CallExecutor`, `ParallelExecutor`, `WaitExecutor` are `RecordExecutor`s; `ConversationExecutor` subclasses `StateExecutor` with its own sync route.

## Key files

| File | Role | Notes |
| --- | --- | --- |
| `__init__.py` | Package contract docstring, re-exports | `ParallelExecutor` and `WaitExecutor` are not re-exported; import from their modules |
| `base.py` | `StateExecutor`, `AsyncExtractExecutor`, `AsyncExecutor`, `RecordExecutor` | Default `aextract` offloads sync `extract` through `aoffload` (f150ec28/D-003) |
| `registry.py` | Module table (`NameRegistry("state_kinds")`), `check_executors`, `executor_for`, `register_executor`, `ExecutorsArg` | Anchors d454fd62/D-026, baa37f40/D-041 |
| `services.py` | `_PipelineServices` Protocol | Add a member only when an executor reads it |
| `conversation/` | Conversation-kind Pass 1 and post-transition extraction | Stateless singleton executor; builds `ConversationPass1(pipeline)` per call |
| `llm.py` | `LLMExecutor`, `aturn`/`turn` | Request is `system(instructions)` plus a copy of the transcript, nothing else (944e2692/D-021) |
| `call.py` | `CallExecutor`, `write_call_request`, `write_primitive_request`, `write_eval_request` | Emits `executable/resolve` when a run scope is bound |
| `call_records.py` | Record builders, ownership tests, value caps, `commit_arrival`, `chosen_target` | Anchors baa37f40/D-025, e2f26d0e/D-049. Import from here, not through `call.py` |
| `call_inputs.py` | `call_inputs`, `filter_caller_inputs`, `InputSide` | The one input reader and the one caller-input filter |
| `parallel.py` | `ParallelExecutor`, `branch_plan`, `Branch`, `Plan`, `JoinTally`, `applications`, `has_run_branch`, `parallel_problem`, `PARALLEL_MODE` | `branch_plan` is the one branch derivation; `settle` re-runs it |
| `wait.py` | `WaitExecutor`, `WAIT_MODE`, `now`, `deadline_of`, `expired` | `now()` is the one wait clock; tests bind `time` of this module |
| `targets.py` | `TargetResolver`, `ResolvedTarget`, `PrimitiveResolver`, `ResolvedPrimitive`, `EvalScope`, `RoleBinding`, `role_binding`, `tighter`, `check_targets`, `non_frame_kind` | `ResolvedTarget.mode` can only be `frame` |
| `primitives.py` | `ToolSource`, `ToolTargets`, resolution, narrowing, private tools, approval flag read, input schema check | Anchors e2f26d0e/D-050, e2f26d0e/D-014. Loaded by `import fsm_llm`: must not import `fsm_llm.tools` or `fsm_llm.policy` |
| `frames.py` | `FrameProgram`, `OpenFrame`, `FrameView` Protocols; `FrameResult`, `FrameEnd`, `PushPlan`, `FrameRefusedError`, `admitted`, `private_steps_of` | `FrameProgram` and `OpenFrame` are implemented outside tests by `fsm_llm.agents.frames` and by `fsm_llm/synthesis/host.py` (`SynthesisRegistry.build`, `_CompileFrame`); change a Protocol member with both |
| `bindings.py` | `FrameBindings`: `frames`, `ambient`, `eval_scopes` tables keyed by conversation id | Owned by `MessagePipeline` as `self.bindings`; write only through `bind` and `drop` |
| `records.py` | Provenance digests, classification records, `_CLASSIFICATION_SOFT_FAIL_EXCEPTIONS`, `_is_agent_managed`, `_json_native_values` | Shared with `engine/turn/` |

## Public interface

Nothing is exported from `fsm_llm`. `fsm_llm.engine.kinds.__all__`: `CallExecutor`, `ConversationExecutor`, `ExecutorsArg`, `LLMExecutor`, `StateExecutor`, `check_executors`, `executor_for`, `register_executor`.

`StateExecutor` contract:

- `kind: str | None`: name used by the list form of `executors=`.
- `cleans_extracted: bool`: when true the turn runs `clean_context_keys` on the data before commit. False for `llm` and all `RecordExecutor` kinds.
- `extract(pipeline, instance, user_message: str | None, conversation_id: str, state: State) -> DataExtractionResponse`; must set `instance.last_extraction_response` and take no snapshot. May raise `LLMResponseError`.
- `after_transition(pipeline, instance, user_message, conversation_id, extraction_response, previous_state: str | None, new_state: State) -> None`.
- `aextract`, `aafter_transition`: async twins. The defaults run the sync method on a worker thread.

Registry:

- `executor_for(state, executors=None) -> StateExecutor`: per-pipeline map, then module table, then the `conversation` entry of both, then the built-in conversation executor. A kind whose spec has `requires_executor` gets no fallback and raises `MissingExecutorError`.
- `check_executors(executors) -> Mapping[str, StateExecutor]`: read-only copy. `TypeError` for a bad shape or entry, `ValueError` for an unknown kind, `NameCollisionError` for a kind named twice in a list.
- `register_executor(kind_name, executor) -> None`: process-wide add or replace.

Seams used by `engine/api/`, `engine/executables/` and agents:

- `call_inputs(config: CallApplication, data, *, copy_values=False) -> dict | None`: `None` means an input is missing.
- `filter_caller_inputs(inputs, *, side: InputSide, source: str, owned=(), definition=None, outputs=(), declared_inputs=(), warn=True) -> dict`.
- `branch_plan(config, data, resolver, tools, *, conversation_id) -> Plan | Reason`.
- `chosen_target(config, data) -> str | None`.
- `resolve_primitive(resolver, tools, name, *, conversation_id=None) -> ResolvedPrimitive | None`: raises `NameCollisionError`; `primitive_or_none` returns `None` instead.
- `narrow_scope(resolver, tools, allow: frozenset[str], *, frames=False) -> (resolver, tools)`.
- `FrameBindings.scope_for(conversation_id, targets, tools) -> (resolver, tools)`.
- `check_targets`, `check_tools`, `check_approver`: the checks of `targets=`, `tools=`, `approver=`.

## Data shapes

Records at a state's `result_key`, all stamped with `state` (the id of the state that wrote them):

| Kind and case | Record |
| --- | --- |
| `llm` | `{kind, text, calls, status, state}` plus `reason` and `value` only when set; `malformed` is `failed/malformed_output` |
| `call` refused | `{status: failed, state, reason, target, template_identity, instance_identity}` |
| `call` frame or spawn request | `{status: running, state, target, template_identity, instance_identity, mode: frame or spawn, request}`; plus `program: true` for a program target |
| `call` primitive request | same with `mode: primitive`, `instance_identity: None` |
| `call.eval` request | `mode: frame`, no target, no `request` |
| `parallel` | `{state, status: running or failed, mode: parallel}` plus `reason` when failed |
| `wait` | `{state, status: running, mode: wait}` plus `deadline` (epoch seconds) when `timeout_seconds` is set |
| one parallel branch entry | `{status, reason, value}` plus `truncated: true` when cut (`branch_entry`) |

`request`: `{target, inputs, max_steps, max_seconds}`; an input over 2000 characters of JSON is a marker, an input under a secret-looking name is `<redacted>`.

Caps: `MAX_RETURN_VALUE_CHARS = 8_000` (value in a record), `MAX_PRIMITIVE_RETURN_CHARS = 1_000_000` (value merged through `returns`; `branch_value_limit(count)` shares it between branches).

`InputSide`: `IN_PROCESS` drops only `owned`; `REMOTE` also drops internal-prefixed names; `FRAME` also drops secret-looking names, the callee's result keys (and their first dot segment) and, unless the callee declares them as inputs, its `outputs` and `handler_only_keys`.

## Invariants and constraints

- This package imports no `engine.turn`, `engine.fsm`, `engine.api` or `engine.session` (`.importlinter` contract `engine-kinds-imports-no-turn-or-manager-or-api`). The contract does not see `TYPE_CHECKING` imports; `tests/test_fsm_llm/test_executors.py` scans for them.
- `call`, `parallel` and `wait` executors make no model call and run nothing in Pass 1 or on arrival. They only write a record, which rolls back with the turn. Side effects belong to `settle`.
- `settle` re-derives target, inputs, budgets and role from the parent's own definition and context. A record is evidence, never an instruction. A role is read from the definition's roles table (`role_binding`), never from a record.
- Skip-if-set is by ownership: `record_belongs(record, state_id)` is true for a dict whose `state` equals the id or is absent. Do not skip on any non-None value and do not add a second ownership rule (baa37f40/D-025). Blanking on re-entry uses the stricter `is_own_record` and happens in the turn, not here.
- An `llm` state skips whenever its `result_key` is non-None, and makes no call on arrival.
- A tool turn of an `llm` state needs a user message in its transcript; an unpaired transcript is refused, never trimmed (944e2692/D-021, D-029, D-039).
- A kind with `requires_executor` must not fall back to conversation (baa37f40/D-041). Do not register a kind as an alias of the built-in conversation executor (d454fd62/D-026).
- Module table is process-wide; the `executors=` map belongs to one pipeline and is never written after construction.
- A custom executor with only sync methods keeps running on its worker thread after a cancel and may write into the live instance. A subclass of `ConversationExecutor` or `LLMExecutor` that overrides only a sync method is bypassed in async mode; override the `a` twin too.
- One namespace for tools and executables: a name that is both is refused (`NameCollisionError`, or `unknown_target`). `resolve_target` is never widened to return a primitive; a tool is never a frame.
- `needs_approval` is true if either the resolved primitive or the source that runs the tool flags it, and true when the source cannot answer (e2f26d0e/D-050). Approval itself is decided in `settle`, not here: a `call` state to a tool may ask the host's approver (`engine/api/primitive_approval.py`), a `parallel` state never asks and ends `failed/approval_required` when a branch or the `aggregate` tool is flagged or the approver has a policy (`engine/api/parallel_run.py`).
- Narrowing (ambient role tools, evaluated-graph allow-list) never widens a scope. A role's `tools` bound tools only; an `EvalScope` bounds executables too (`frames=True`). A program's private step stays only when every host tool it runs is allowed (`admitted`).
- Private primitives stay in their own registry and dispatch by name, private first (e2f26d0e/D-014).
- `filter_caller_inputs` is the one filter with three sides. Do not merge the sides or default `side` (e2f26d0e/D-012).
- A merged parallel value is cut only when the whole list is over the cap, per-branch before the join, and a cut is marked `truncated` (e2f26d0e/D-049).
- Classifier soft failure is exactly `ClassificationError` (`records._CLASSIFICATION_SOFT_FAIL_EXCEPTIONS`); do not widen it or inline a second tuple.
- Classification records live in `context.metadata`, written copy-on-write (8a03483a/D-005).

## Dependencies

- `fsm_llm.core`: `definitions` (models, errors, `form_record`, limits), `codes` (`Status`, `Reason`), `state_kinds` (`kind_of`, `get_kind`), `names` (`NameRegistry`, `NameCollisionError`), `expressions.evaluate_logic`, `redaction.REDACTED`.
- `fsm_llm.aio`: `run_sync`, `acall`, `aoffload`.
- `fsm_llm.context`: `commit_with_key_rollback`, `record_cut_off`, `filtering`, prompt builder types.
- `fsm_llm.handlers.HandlerTiming`, `fsm_llm.llm` (`LLMInterface`, `check_tool_transcript`, `purpose`), `fsm_llm.runtime` (`emit`, `allm_call`, `to_jsonable`, scopes), `fsm_llm.constants`, `fsm_llm.logging`.
- `fsm_llm.engine.classification.Classifier` (type in `services.py`), `fsm_llm.engine.roles.AmbientRole` (type only, in `bindings.py`).
- No third-party package besides pydantic (`ValidationError` in `llm.py`).

## Failure modes

| Case | Result |
| --- | --- |
| `call` state, pipeline has no resolver | `MissingExecutorError` |
| `call` target unknown, outside `choose.targets` with no `fallback`, or a tool/executable name collision | final record `failed/unknown_target` |
| `call` target is a code-backed pattern | final record `failed/push_failed` plus a WARNING naming the kind |
| `call` to a tool with a role, `preserve_history` or `spawn`; `spawn` of a program (agent) frame | final record `failed/push_failed` |
| `call` input missing or not fitting the tool schema | final record `failed/inputs_missing` |
| `parallel` with no tool source and no run branch | final record `failed/unknown_target` |
| `parallel` `map.over` not a list or over `PARALLEL_MAX_BRANCHES` items | final record `failed/inputs_missing` |
| `parallel` branch that cannot run | `Branch.reason` set; the other branches still run. An `aggregate` that is no tool fails the whole plan |
| `llm` transcript invalid, response format missing, provider failure, interface without `complete` | `LLMResponseError`; nothing is committed |
| State handed to an executor without its config | `FSMError` |
| CONTEXT_UPDATE handler fails while committing an arrival record | WARNING, only the record keys are rolled back |
| Conversation field or bulk call fails | WARNING, the turn continues; a `ClassificationError` on a required entry fails Pass 1 |

## Working here

- Read the `# DECISION` anchors beside the code before editing. Keep anchor tokens with their code when moving it (`tests/test_fsm_llm_regression/test_decision_anchor_multiset.py`).
- New state kind: add its `KindSpec` in `core/state_kinds.py`, add an executor here (a result-record kind subclasses `RecordExecutor` and defines `_field`, `_who`, `_decide`), register it in `registry.py`, and add the settle side in `engine/api/` if it has one. Do not test a kind's config fields in kind-agnostic pipeline code.
- A helper needed by both an executor and `engine/turn/` goes here; a helper only the turn uses goes in `engine/turn/records.py`.
- A new thing an executor needs from the pipeline is a new member of `_PipelineServices`.
- Import private names from their defining module; patch strings aim at the module that performs the lookup, never at this package.
- Test from the git root:

```bash
.venv/bin/python -m pytest tests/test_fsm_llm/test_executors.py \
  tests/test_fsm_llm/test_executor_map.py \
  tests/test_fsm_llm/test_required_executor.py \
  tests/test_fsm_llm/test_llm_state.py \
  tests/test_fsm_llm/test_call_executor.py \
  tests/test_fsm_llm/test_call_settle.py \
  tests/test_fsm_llm/test_caller_inputs.py \
  tests/test_fsm_llm/test_target_resolver.py \
  tests/test_fsm_llm/test_one_graph_parallel.py \
  tests/test_fsm_llm/test_wait_engine.py
make lint
make type-check
make lint-imports
```
