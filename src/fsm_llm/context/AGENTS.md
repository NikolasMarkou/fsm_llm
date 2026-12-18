# context

Path: `src/fsm_llm/context`
Purpose: FSM-LLM's `context` layer: context-data cleaning and filtering, context writes with rollback, history compaction, and (in `layout/`) the prompt builders for extraction, classification and response calls.

## Scope

In: the depth-bounded context-tree filter, non-JSON leaf redaction, `clean_context_keys`, `ContextCompactor`, the clear-keys delta, commit with key rollback, the cut-off record, and prompt assembly in `layout/`.

Out: running turns, executing handlers, merging handler deltas, deciding which model calls run, applying `context_scope.read_keys`, parsing replies (all in `src/fsm_llm/engine/` or `src/fsm_llm/llm/`). The name rules for internal and secret-looking keys are defined in `fsm_llm.constants`. Redaction by key name is `src/fsm_llm/core/redaction.py`. The handler helper `clear_keys_on_entry` is in `src/fsm_llm/handlers/`.

## Architecture

```mermaid
flowchart TD
    filtering[filtering.py: filter_context_tree, redact_non_json_leaf, redacting_json_default]
    commit[commit.py: clear_keys_delta, commit_with_key_rollback, cut-off record]
    compactor[compactor.py: ContextCompactor, clean_context_keys]
    layout[layout/: prompt builders, sanitizer, prompt-side security filter]
    llm[fsm_llm.llm: LLMInterface]
    compactor --> filtering
    compactor --> commit
    compactor -->|summarize only| llm
    layout -->|redact_non_json_leaf| filtering
    engine[fsm_llm.engine] --> compactor
    engine --> commit
    engine --> filtering
    engine --> layout
    handlers[fsm_llm.handlers] --> commit
```

The three filters are separate policies; do not merge them:

| Filter | Where | Internal keys | Secret-looking entries | Size behavior |
| --- | --- | --- | --- | --- |
| `clean_context_keys` | `compactor.py` | dropped | warned; dropped only with `strip_forbidden_keys=True` | never truncates, result may be committed |
| `filter_context_tree` | `filtering.py` | caller's `should_drop` decides | caller decides | never truncates; raises on pathological cycles |
| `BasePromptBuilder._filter_context_for_security` | `layout/base.py` | dropped | dropped | truncates at `MAX_CONTEXT_FILTER_NODES` with a WARNING |

All three fail closed at `MAX_CONTEXT_FILTER_DEPTH` (16): a deeper container is dropped.

## Key files

| File | Role | Notes |
| --- | --- | --- |
| `__init__.py` | Static `__all__`, re-exports from `commit` and `compactor` | `filtering` and `layout` names are not re-exported here; import those modules. Patch targets and private-name imports aim at the defining module |
| `commit.py` | Context writes and the cut-off record | Imports only `core.definitions` from the package |
| `compactor.py` | `ContextCompactor`, `clean_context_keys` | The only module at this level that imports `fsm_llm.llm` |
| `filtering.py` | Tree walker, cycle pre-scan, leaf redaction, `ContextFilterError` | Read the `# DECISION` notes in `filter_context_tree` before touching memoisation or bounds |
| `layout/` | Prompt builders: `base.py` (sanitizer, security filter, history limits), `extraction.py` (Pass 1 field prompt, bulk source sections), `classification.py` (classifier schema and prompt), `response.py` (Pass 2 prompt) | Import from `fsm_llm.context.layout`. Builds strings and one JSON Schema dict, never calls a model. Many prompt strings are pinned byte for byte by tests |

## Public interface

From `fsm_llm.context` (`ContextCompactor` is also exported by `fsm_llm`):

- `clear_keys_delta(keys: Iterable[str], context: Mapping[str, Any]) -> dict[str, Any]`: `{key: None}` for each listed key whose value is not `None`; absent or `None` keys are left out. `ValueError` when `keys` is `None` or a bare `str`.
- `commit_with_key_rollback(context: FSMContext, committed: dict[str, Any], notify: Callable[[], None], on_failure: Callable[[Exception], None]) -> None`: writes `committed`, calls `notify`; on `Exception` calls `on_failure(error)`, restores or removes each committed key and re-raises. `BaseException` is not caught.
- `was_cut_off(response: Any) -> bool`: true only when `response.truncated is True`. Never raises.
- `record_cut_off(instance: FSMInstance, *, reply: bool = False, field: str | None = None) -> None`: copy-on-write update of `context.data[CONTEXT_KEY_CUT_OFF]`.
- `clean_context_keys(data: dict[str, Any], conversation_id: str, remove_none_values: bool = True, strip_forbidden_keys: bool = False) -> dict[str, Any]`
- `ContextCompactor(transient_keys: set[str] | None = None, prune_on_entry: dict[str, set[str]] | None = None)`
  - `compact(context) -> dict`: delta clearing `transient_keys` (for `PRE_PROCESSING`).
  - `prune(context) -> dict`: delta clearing the keys mapped to `context["_current_state"]` (for `POST_TRANSITION`).
  - `summarize(conversation, llm_interface: LLMInterface | None = None) -> str | None`: sets `conversation.summary` (cut at `CONVERSATION_SUMMARY_MAX_CHARS`) and returns it; `None` with no exchanges. With an interface it calls `generate_response` under `purpose_scope(Purpose.SUMMARIZE)` and falls back to joined previews on any `Exception`.

From `fsm_llm.context.filtering`:

- `filter_context_tree(source: dict, max_depth: int, should_drop: Callable[[Any, Any, str], str | None], on_drop: Callable[[str, str], None] = <no-op>, leaf: Callable[[Any], Any] | None = None) -> dict`: walker-owned drop reasons are `"too_deep"` and `"cycle"`.
- `redact_non_json_leaf(value: Any) -> Any`: keeps `None`, `str`/`int`/`float`/`bool` instances and exact `date`, `datetime`, `time`, `timedelta`, `Decimal`, `UUID`; anything else becomes `"<redacted:TypeName>"`.
- `redacting_json_default(value: Any) -> str`: `json.dumps` `default=` hook with the same keep-set.
- `ContextFilterError(FSMError, ValueError)`.

From `fsm_llm.context.layout`:

- `BasePromptBuilder`, `BasePromptConfig` (frozen dataclass), `HistoryManagementStrategy` (`MESSAGE_COUNT`, `TOKEN_BUDGET`, `HYBRID`).
- `DataExtractionPromptBuilder.build_extraction_source_sections(instance, context) -> list[str]`: context and history sections for bulk extraction on a turn with no user message.
- `FieldExtractionPromptBuilder.build_field_extraction_prompt(instance, field_config, user_message, dynamic_context=None) -> str`
- `ResponseGenerationPromptBuilder.build_response_prompt(instance, state, fsm_definition, ...) -> str`: the Pass 2 system prompt.
- `build_classification_json_schema`, `build_classification_system_prompt`, `build_classification_context_block`, `sanitize_text_for_prompt`.
- Config classes: `DataExtractionPromptConfig`, `FieldExtractionPromptConfig`, `ResponsePromptConfig`.

## Data shapes

- Handler delta: `dict[str, Any]` where `None` means "delete this key". `compact`, `prune` and `clear_keys_delta` only return deltas; the engine applies them.
- Cut-off record under `CONTEXT_KEY_CUT_OFF` (`_cut_off`, internal): `{"reply": True, "fields": [name, ...]}`, each part present only when recorded; `fields` holds each name once. The turn bodies and the greeting remove it before they start, so it describes the current turn only. A streamed reply is never flagged.
- History input to the prompt builders: `list[dict]` of `{role: message}` exchanges.
- `BasePromptConfig` defaults include `max_token_budget=3000`, `history_strategy=HYBRID`, `max_context_keys=200`, `filter_internal_context=True`.

## Invariants and constraints

- Key decisions use `has_internal_prefix` and `is_forbidden_context_entry` from `fsm_llm.constants`. Do not re-inline either check. Non-`str` keys skip the name checks and are logged at WARNING.
- `filter_context_tree` never truncates: its results are returned to hosts, saved or committed. Do not add a node budget to it; the truncating budget belongs to the prompt walker only.
- Aliased acyclic containers are memoised per `(id, depth)`; containers that can reach a cycle are walked per path under a work ceiling. Do not replace the active-path guard with a global `seen` set and do not memoise cycle-reaching containers.
- Depth bound is a security control. Never return an over-deep subtree unfiltered.
- Never `str()` or `repr()` a non-JSON value on its way to a prompt, disk or socket; use `redact_non_json_leaf` or `redacting_json_default`.
- `clear_keys_delta` must return `{}` when there is nothing to clear (agents' fresh-keys handlers rely on it). No "keep" predicate belongs in it.
- `commit_with_key_rollback` is shallow on purpose: no deep copy, no full `context.data` restore. If a handler delta touched a committed key, the rollback wins.
- `ContextCompactor.compact` and `prune` never mutate `context.data` or metadata.
- One cut-off key for all reply kinds; the cut comes from the response's `truncated` flag, never from guessing at text.
- Prompt side: the tag sanitizer is an allow-list (`b`, `i`); newlines are flattened before tag escaping; context is filtered before the key-count cap. `filter_internal_context=False` turns off the whole prompt context filter, including the secret check.
- Prompt side: `user_message=None` (no message this step) and `""` (for example a greeting) select different wording. Never branch on falsiness.
- Prompt side: role text is a `<role>` section of the Pass 2 prompt only.
- Prompt side: Pass 2, bulk source sections and the field prompt limit history themselves; `build_classification_context_block` renders every message it is given, so its caller bounds the list.

## Dependencies

- `fsm_llm.constants`: filter bounds, key predicates, spawned-handle helpers.
- `fsm_llm.core.definitions`: `FSMContext`, `FSMInstance`, `FSMError`, `CONTEXT_KEY_CUT_OFF`, `checked_key_names`, `exchange_preview_lines`, summary limit, request and config models.
- `fsm_llm.core.codes`: `Purpose`.
- `fsm_llm.llm` and `fsm_llm.llm.purpose`: `LLMInterface`, `purpose_scope` (compactor summary call).
- `fsm_llm.logging`: `logger`.
- No third-party imports at this level. `.importlinter` places `context` as a sibling of `okf`, `skills` and `tools`, below `engine`, `handlers` and `policy`; it imports no engine module.
- Main consumers: `engine/turn/`, `engine/fsm/`, `engine/kinds/`, `engine/session.py`, `engine/classification.py`, `handlers/`, `agents/`, `meta/builder/handlers.py`, `monitor/`, and CLI or eval code that uses `redacting_json_default`.

## Failure modes

- `ContextFilterError`: a heavily aliased cyclic input exceeded the walker's work ceiling. No partial value is returned.
- Over-deep or cyclic values are dropped and reported through `on_drop` (or a WARNING), not raised.
- A handler error during `commit_with_key_rollback` propagates unchanged after the keys are rolled back.
- A failing summary model call is logged at WARNING and replaced by the text fallback.
- In `layout/`, a section whose value `json.dumps` cannot serialize is dropped with a WARNING (except `FieldExtractionConfig.validation_rules`, dumped with a bare `json.dumps`); invalid `BasePromptConfig` values raise `ValueError` at construction.

## Working here

- Read the `# DECISION plan-.../D-NNN` comment beside any code you change. Anchor tokens are pinned by `tests/fixtures/anchor_multiset.json`.
- New shared walker behavior goes in `filter_context_tree`; new per-caller policy goes in the caller's `should_drop`, `on_drop` or `leaf`.
- New prompt text from a user, a model or context data must be sanitized or go through the filtered JSON CDATA path in `layout/base.py`. Add new prompt content as a section that emits nothing by default.
- A change to a public signature or `__all__` changes `tests/fixtures/api_snapshot.txt` (`make api-snapshot`, from the repo root).
- `src/fsm_llm` modules are capped at 800 lines by a test.
- Tests, from the repo root:

```bash
.venv/bin/python -m pytest tests/test_fsm_llm/test_context_unit.py \
  tests/test_fsm_llm/test_prompts_unit.py \
  tests/test_fsm_llm/test_prompt_injection_seam.py \
  tests/test_fsm_llm/test_core_hardening_seam.py
make lint-imports
```
