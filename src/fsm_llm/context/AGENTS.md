# context

Path: `src/fsm_llm/context`
Purpose: The context layer: filters for context data, context writes with key rollback, history compaction and, in `layout/`, the prompt builders of the extraction, classification and response calls. It returns data and text; it never runs a turn and `layout/` never calls a model.

## Scope

- In: the depth-bounded tree filter and the redaction of non-JSON leaves, `clean_context_keys`, `ContextCompactor`, the clear delta, the commit with key rollback, the cut-off record, and prompt assembly with its sanitizer and its prompt-side security filter.
- Out: running turns, merging handler deltas, applying `context_scope.read_keys`, choosing a role, sending a request, parsing a reply (`engine/`, `llm/`). The bulk extraction prompt is assembled by the engine; `layout/` gives it only the context and history sections of a step with no user message.
- Out: the rules that name an internal or a secret-looking key (`fsm_llm.constants`, `security/`), redaction by key name (`core/redaction.py`), the handler helper `clear_keys_on_entry` (`handlers/`).
- Imports: the kernel, `core` and, in `compactor.py` only, `fsm_llm.llm` (the summary call). No engine, handlers, policy or subpackage module.

## Layout

| Path | Holds |
| --- | --- |
| `__init__.py` | Static `__all__`: re-exports of `commit` and `compactor`. `filtering` and `layout` are imported by module name |
| `filtering.py` | `filter_context_tree` (the one recursive walker; the caller's `should_drop`, `on_drop` and `leaf` closures hold the policy), `redact_non_json_leaf`, `redacting_json_default` (a `json.dumps` `default=` hook), `ContextFilterError` |
| `compactor.py` | `clean_context_keys` (cleans data that will be stored) and `ContextCompactor` (`compact`, `prune`, `summarize`) |
| `commit.py` | `clear_keys_delta`, `commit_with_key_rollback`, `was_cut_off`, `record_cut_off` |
| `layout/__init__.py` | Static `__all__` of the prompt layout: the builders, their configs, the classification functions |
| `layout/base.py` | `BasePromptBuilder` and `BasePromptConfig`: the tag sanitizer (`_SAFE_TAGS`, `_TAG_PATTERN`), the prompt-side security filter (`_filter_context_for_security`), the key-count cap, the history limits, `_history_messages` (the one role rule), the shared sections |
| `layout/extraction.py` | `FieldExtractionPromptBuilder` (the prompt of one field) and `DataExtractionPromptBuilder.build_extraction_source_sections` (context and history sections of the bulk prompt) |
| `layout/classification.py` | `build_classification_json_schema`, `build_classification_system_prompt`, `build_classification_context_block`, `sanitize_text_for_prompt` |
| `layout/response.py` | `ResponseGenerationPromptBuilder.build_response_prompt`: the Pass 2 system prompt |

The three filters are separate policies over one recursion shape:

| Filter | Internal keys | Secret-looking entries | Size |
| --- | --- | --- | --- |
| `clean_context_keys` | dropped | warned; dropped only with `strip_forbidden_keys=True` | never truncates |
| `filter_context_tree` | the caller's `should_drop` decides | the caller decides | never truncates; raises on a heavily aliased cycle |
| `BasePromptBuilder._filter_context_for_security` | dropped | dropped | past `MAX_CONTEXT_FILTER_NODES` values the rest is dropped with a WARNING |

## Rules

Filters:
- A key is internal or secret-looking only by `has_internal_prefix` and `is_forbidden_context_entry` of `fsm_llm.constants`. Never re-inline either check. A key that is not a `str` skips the name checks and is logged at WARNING.
- Every filter fails closed at `MAX_CONTEXT_FILTER_DEPTH`: a deeper container is dropped, and so is a reference cycle. Never return an over-deep subtree unfiltered and never swap the bound for a `seen` set.
- `filter_context_tree` and `clean_context_keys` never truncate, because their results are stored, committed or returned to a host. Do not give them a node budget: the truncating budget belongs to the prompt walker only.
- In `filter_context_tree` a container that cannot reach a cycle is memoised per `(id, depth)`; one that can is walked per path under a work ceiling. Do not use a global `seen` set (it drops the second occurrence of a shared list) and do not memoise a cycle-reaching container.
- Do not merge the three filters and do not move a caller's policy (`None` stripping, the forbidden-entry check, logging) into the walker: other callers pass a bare internal-prefix predicate.
- Never `str()` or `repr()` a non-JSON value on its way to a prompt, a file or a socket: use `redact_non_json_leaf` or `redacting_json_default`. The keep-set of stdlib value scalars is matched by exact type; do not widen it to `isinstance`.
- The prompt filter is the last filter before context reaches a model. `filter_internal_context=False` returns the context unfiltered: no internal-key drop, no secret check, no leaf redaction.
- The id of a spawned run is hidden from prompts by value (`is_spawned_handle`, `without_spawned_handles`), never by key name, and it stays in the records that settle reads.

Writes:
- `clear_keys_delta` returns `{}` when there is nothing to clear (handlers rely on it) and takes no "keep" predicate. A delta value of `None` means "delete this key"; `compact`, `prune` and `clear_keys_delta` only return deltas and never touch `context.data`.
- `commit_with_key_rollback` is shallow on purpose: it restores or removes exactly the committed keys, takes no deep copy and never restores the whole `context.data`. A value a handler mutated in place is not undone; when a handler delta touched a committed key, the rollback wins. `BaseException` is not caught.
- One cut-off key (`CONTEXT_KEY_CUT_OFF`) for every kind of reply, set only from the `truncated` flag of the response. Never derive a cut from text and never add a second key. The record is a new dict on each call.

Prompts (`layout/`):
- Text from a user, a model or context data enters a prompt only through `_sanitize_text_for_prompt`, or as JSON through `_json_cdata_block` (which escapes with `_escape_cdata`) after `_filter_context_for_security`. Never a bare `json.dumps` of context data.
- The sanitizer is an allow-list (`_SAFE_TAGS`), never a deny-list of structural tags. A new safe tag needs a seam test. Newlines are flattened before tags are escaped: the reverse order makes a live tag.
- `_TAG_PATTERN` runs on user text: keep its bounded arm and its zero-width arms, an unbounded form backtracks quadratically.
- Filter first, then cap by key count: capping first lets dropped secret keys evict real ones. The cap is a key count on purpose, never a token budget (one long value would evict a key a transition needs).
- `<extracted_data>` and `<rejected_corrections>` pass the same security filter as `<current_context>`.
- `user_message=None` (a step with no message) and `""` (a greeting) select different wording in the field, response and classification builders. Branch on `is None`, never on falsiness.
- Role text (`Role.persona`, `Role.instructions`) is a `<role>` section of Pass 2 only, after `<final_state_context>`. It does not replace `<persona>` and never enters a Pass 1 or classifier prompt.
- `Conversation.summary` is raw user and assistant text: it is sanitized, emitted as `<conversation_summary>` outside the history CDATA, and omitted when blank.
- Pass 2, the bulk source sections and the field prompt limit history through `_manage_conversation_history`. `build_classification_context_block` renders every message it is given: its caller bounds the list.
- The closing line of Pass 2 goes only to a state with no transitions of the root frame (`nested_frame=False`); the builder never reads the stack depth.
- There is one Pass 1 bulk prompt, built by the engine. Do not add a second extraction prompt builder here.
- `_BOOL_FIELD_HINT` is added only for a `bool` field on a turn with a user message. Do not add it to another type or to a no-message turn.
- Prompt bytes are a contract: an optional argument that adds nothing leaves the prompt byte for byte as it was. Add new content as a section that emits nothing by default.
- `fsm_llm.testing` doubles read the state id from the `<current_state>` tag of the Pass 2 prompt: changing how that tag is written changes the public test doubles.
- A patch or a private-name import aims at the defining module (`fsm_llm.context.layout.base`), never at a package `__init__` that re-exports the name.

## Failure modes

- `ContextFilterError` (`FSMError` and `ValueError`): `filter_context_tree` met a cyclic input aliased past its work ceiling. No partial value is returned.
- An over-deep or cyclic value is dropped and reported through `on_drop` (a WARNING in `clean_context_keys` and in the prompt filter), never raised.
- `ValueError`: `clear_keys_delta` given `None` or a bare `str` as key names, `ContextCompactor` given a bare `str`; an invalid `BasePromptConfig` value at construction.
- A handler error inside `commit_with_key_rollback` goes to `on_failure`, the committed keys are rolled back, and the error is re-raised unchanged.
- A failing summary call in `ContextCompactor.summarize` is logged at WARNING and replaced by the joined message previews.
- A prompt section whose JSON cannot be dumped is dropped with a WARNING (`_dump_json`) and the rest of the prompt is built. The `validation_rules` of a field are dumped with a bare `json.dumps` and have no such guard.

## Testing

```bash
.venv/bin/python -m pytest tests/test_fsm_llm/test_context_unit.py \
  tests/test_fsm_llm/test_cut_off_record.py \
  tests/test_fsm_llm/test_prompts_unit.py \
  tests/test_fsm_llm/test_prompt_injection_seam.py \
  tests/test_fsm_llm/test_core_hardening_seam.py \
  tests/test_fsm_llm/test_role_prompts.py \
  tests/test_fsm_llm/test_bool_field_hint.py
make lint-imports
```

- `tests/test_fsm_llm/test_role_overlay.py` compares the sha256 of every request of a scripted corpus with `tests/fixtures/role_overlay_request_bytes.json`: a changed prompt byte of a state with no role fails it.
- `tests/test_fsm_llm/test_prompts_unit.py` and `test_prompt_injection_seam.py` assert prompt strings and the sanitizer cases directly.
- The field prompt holds today's date, so its text differs from day to day.
- The import rules are the layers contract of `.importlinter`, also run by `tests/test_fsm_llm_regression/test_import_contract.py`; `test_patch_targets.py` holds the patch-target rule.
- A change to a public signature or to an `__all__` changes `tests/fixtures/api_snapshot.txt` (`make api-snapshot`).
