# context/layout

Path: `src/fsm_llm/context/layout`
Purpose: Prompt builders for FSM-LLM's extraction (Pass 1), classification and response (Pass 2) model calls, including the prompt-side sanitizer and security filter.

## Scope

In: prompt text assembly, the classification JSON Schema, XML-tag sanitization of embedded text, prompt-side context filtering, history and context-key caps.

Out: sending requests, parsing replies, deciding which calls run, applying `context_scope.read_keys`, choosing a state's role. All of that is in `src/fsm_llm/engine/` and `src/fsm_llm/llm/`. The bulk extraction prompt itself is assembled inline by the engine; this package supplies only some of its sections. The context-compaction code and `filter_context_tree` live one directory up in `src/fsm_llm/context/`.

## Architecture

```mermaid
flowchart TD
    base[base.py: BasePromptBuilder, BasePromptConfig]
    ext[extraction.py: DataExtractionPromptBuilder, FieldExtractionPromptBuilder]
    resp[response.py: ResponseGenerationPromptBuilder]
    cls[classification.py: build_classification_*, sanitize_text_for_prompt]
    ext --> base
    resp --> base
    cls --> base
    subgraph filter[context value path]
        a[_filter_context_for_security] --> b[_limit_context_by_key_count] --> c[JSON dump via _dump_json]
    end
    base --> filter
```

Pass 2 section order in `ResponseGenerationPromptBuilder.build_response_prompt`:

```mermaid
flowchart TD
    t[task] --> open[open response_generation] --> p[persona] --> s[final_state_context] --> r[role] --> u[user_message] --> e[extracted_data] --> rc[rejected_corrections] --> h[conversation_summary + conversation_history] --> c[current_context] --> f[response_format] --> g[guidelines] --> close[close response_generation]
```

## Key files

| File | Role | Notes |
| --- | --- | --- |
| `__init__.py` | Static `__all__`, re-exports only | Patch targets and private-name imports aim at the defining module, not here |
| `base.py` | Sanitizer (`_SAFE_TAGS`, `_TAG_PATTERN`), security filter, history management, shared sections, `_history_messages`, `_cap_history_line` | Heavily anchored with `# DECISION` comments; read them before touching the regex or the filter |
| `extraction.py` | Pass-1 builders; `_BOOL_FIELD_HINT` | The field prompt assembles its own context and history text, so caps and sanitization are applied there explicitly |
| `response.py` | Pass-2 builder | Branches on `user_message is None`, `plain_text_response`, `terminal`, `nested_frame`, `role` |
| `classification.py` | Classifier schema, system prompt, `<classification_context>` block, public sanitizer | Module-level `_CLASSIFICATION_CONTEXT_BUILDER = BasePromptBuilder()` supplies sanitizer and filter with the default config |

## Public interface

Import surface: `from fsm_llm.context.layout import ...` (static `__all__`, 13 names). `fsm_llm/__init__.py` also re-exports the three builders, the three configs (`DataExtractionPromptConfig`, `FieldExtractionPromptConfig`, `ResponsePromptConfig`), `build_classification_json_schema` and `build_classification_system_prompt`. `BasePromptBuilder`, `BasePromptConfig`, `HistoryManagementStrategy`, `build_classification_context_block` and `sanitize_text_for_prompt` are not re-exported there.

- `HistoryManagementStrategy(str, Enum)`: `MESSAGE_COUNT`, `TOKEN_BUDGET`, `HYBRID`.
- `BasePromptConfig` (frozen dataclass), `BasePromptBuilder(config: BasePromptConfig | None = None)`.
- `DataExtractionPromptConfig(BasePromptConfig)`: no extra fields.
- `DataExtractionPromptBuilder(config=None)`
  - `build_extraction_source_sections(instance: FSMInstance, context: dict[str, Any]) -> list[str]`: `<current_context>` then summary and history lines, for a bulk extraction with no user message. An empty `context` gives no context section and never falls back to `instance.context.data`.
- `FieldExtractionPromptConfig(BasePromptConfig)`: adds `include_context_data: bool = True`.
- `FieldExtractionPromptBuilder(config=None)`
  - `build_field_extraction_prompt(instance: FSMInstance, field_config: FieldExtractionConfig, user_message: str | None, dynamic_context: dict[str, Any] | None = None) -> str`
- `ResponsePromptConfig(BasePromptConfig)`: adds `include_extracted_data`, `enable_response_guidelines`, `enable_persona_guidance` (all default `True`).
- `ResponseGenerationPromptBuilder(config=None)`
  - `build_response_prompt(instance, state, fsm_definition, extracted_data=None, transition_occurred=False, previous_state=None, user_message: str | None = "", plain_text_response=False, context=None, rejected_corrections=None, extraction_failed=False, nested_frame=False, role: Role | None = None) -> str`
- `build_classification_json_schema(schema: ClassificationSchema, *, multi_intent=False, max_intents=3, include_reasoning=True, include_entities=True) -> dict`
- `build_classification_system_prompt(schema, config: ClassificationPromptConfig | None = None, *, user_message: str | None = "") -> str`
- `build_classification_context_block(context: dict[str, Any] | None, *, user_message: str | None = "") -> str`: reads optional keys `history`, `purpose`, `data`; returns `""` when nothing survives.
- `sanitize_text_for_prompt(text: str | None) -> str`

Consumers (import from this package): `engine/fsm/manager.py`, `engine/turn/message_pipeline.py`, `engine/turn/surface.py`, `engine/kinds/services.py`, `engine/classification.py`, `engine/kinds/conversation/bulk.py`, `agents/okf.py`, `fsm_llm/__init__.py`.

## Data shapes

`BasePromptConfig` fields and defaults:

| Field | Default |
| --- | --- |
| `max_history_messages` | `DEFAULT_MAX_HISTORY_SIZE` (from `fsm_llm.constants`) |
| `max_token_budget` | `3000` |
| `history_strategy` | `HistoryManagementStrategy.HYBRID` |
| `max_context_keys` | `200` |
| `chars_per_token` | `2.5` |
| `token_estimation_factor` | `1.3` |
| `utf8_expansion_factor` | `1.5` |
| `cdata_overhead_tokens` | `50` |
| `include_conversation_history`, `include_persona` | `True` |
| `filter_internal_context` | `True` |
| `internal_key_prefixes` | `list(INTERNAL_KEY_PREFIXES)` |
| `deterministic_output` | `True` |
| `verbose_logging` | `False` |

`__post_init__` raises `ValueError` for negative `max_history_messages` or `max_context_keys`, `max_token_budget` below 100, or `chars_per_token` not above 0.

History input is `list[dict]` of `{role: message}` exchanges. `_history_messages` yields one `(role, message)` pair per key: `user` (case-insensitive) is `"user"`, anything else is `"system"` (with a WARNING unless the key is `system`). Multi-key entries lose nothing.

## Invariants and constraints

- Sanitizer is an allow-list: only `b` and `i` are in `_SAFE_TAGS`, and a safe tag containing a second `<` is still escaped. Do not reintroduce a deny-list of structural tags. A new safe tag needs a seam test in `tests/test_fsm_llm/test_prompt_injection_seam.py`.
- In `_sanitize_text_for_prompt`, newlines are flattened before tag escaping. Reversing the order manufactures live tags.
- `_TAG_PATTERN` runs on user text. Keep its bounded and zero-width arms; unbounded or ambiguous whitespace forms backtrack quadratically.
- `_filter_context_for_security` recurses into dicts, lists and tuples, is bounded by `MAX_CONTEXT_FILTER_DEPTH` (deeper containers dropped) and `MAX_CONTEXT_FILTER_NODES` (rest dropped with a WARNING), drops reference cycles, and replaces non-JSON leaves through `fsm_llm.context.filtering.redact_non_json_leaf`.
- Key decisions use only `has_internal_prefix` and `is_forbidden_context_entry` from `fsm_llm.constants`. Do not re-inline either check. A non-`str` key passes the name checks and is logged at WARNING.
- Spawned run handles are hidden by value, not by key name: an entry that is a handle is omitted (`is_spawned_handle`), a handle inside a leaf is replaced (`without_spawned_handles`).
- `filter_internal_context=False` returns the context unfiltered, so it disables all of the above filtering.
- Filter first, then cap by key count (`<current_context>`, field-prompt context, classifier `data`; `<extracted_data>` and `<rejected_corrections>` are filtered and not capped). The context cap is count-based on purpose; do not make it a token budget.
- JSON placed in CDATA goes through `_escape_cdata` (`]]>` and `</`). `Conversation.summary` is sanitized and emitted as `<conversation_summary>` outside the history CDATA, and omitted when blank.
- `user_message=None` selects no-message wording in the field, response and classification builders. `""` selects the conversational wording. Never key that branch on falsiness.
- Role text (`Role.persona`, `Role.instructions`) is a `<role>` section of Pass 2 only, after `<final_state_context>`. It does not replace `<persona>` and never enters Pass 1 or classifier prompts.
- `<rejected_corrections>` and `<extracted_data>` use the same security filter as `<current_context>`.
- The closing guideline ("This is the last reply") appears only when `not state.transitions and not nested_frame`, on a conversational prompt. A pushed frame's terminal state keeps the follow-up line.
- `<transition_info>` is emitted only with a previous state, `transition_occurred`, and a `user_message` that is not `None`.
- `_BOOL_FIELD_HINT` is appended only for `field_type == "bool"` with a user message.
- There is no second Pass-1 prompt here. `build_extraction_prompt` and `build_refinement_prompt` were deleted; do not restore them.
- History limits differ per prompt. `_build_enhanced_history_section` (Pass 2 and `build_extraction_source_sections`) and the field prompt apply `_manage_conversation_history` (message count, token budget or both). `build_classification_context_block` never calls it: it renders every message in `context["history"]`, so the caller bounds that list.
- History lines in the field prompt and classifier block are capped at `_HISTORY_LINE_CHARS` (150) after sanitization; Pass-2 history lines have no per-line cap. The token-budget limiter always keeps at least the newest entry.

## Dependencies

- `fsm_llm.constants`: prefixes, filter bounds, `has_internal_prefix`, `is_forbidden_context_entry`, spawned-handle helpers, `DEFAULT_MAX_HISTORY_SIZE`, `FIELD_PROMPT_CONTEXT_LABEL`.
- `fsm_llm.context.filtering`: `redact_non_json_leaf`.
- `fsm_llm.core.definitions`: `FSMInstance`, `FSMDefinition`, `State`, `Role`, `FieldExtractionConfig`, `ClassificationSchema`, `ClassificationPromptConfig`.
- `fsm_llm.logging`: `logger`.
- No third-party imports. The `context` layer imports no engine module (checked by `.importlinter`).
- `src/fsm_llm/testing/doubles.py` recognizes the state named in the response prompt, so changing how `<current_state>` is written affects the public test doubles.

## Failure modes

- A value that `json.dumps` cannot serialize inside a context, history, extracted-data or classifier-data section drops that section with a WARNING (`_dump_json` catches `TypeError`, `ValueError`, `OverflowError`); the rest of the prompt is still built. `FieldExtractionConfig.validation_rules` is dumped with a bare `json.dumps` and has no such guard.
- Over-deep, cyclic or over-budget context values are dropped with a WARNING, not raised.
- Invalid config values raise `ValueError` at dataclass construction.

## Working here

- Read the `# DECISION plan-.../D-NNN` comment next to any code you change. They record bypasses and regressions that have already happened. Anchor tokens are pinned by `tests/fixtures/anchor_multiset.json`.
- Prompt bytes are part of the contract: many branches are documented as byte-identical when an optional argument is absent. Add new content as a section that emits nothing by default.
- New text from a user, a model or context data must pass `_sanitize_text_for_prompt` or go through `_json_cdata_block` after `_filter_context_for_security`.
- A change to a public signature or to `__all__` changes `tests/fixtures/api_snapshot.txt` (`make api-snapshot`).
- Modules under `src/fsm_llm` are capped at 800 lines by a test; split in a pure-move commit before growing a module close to the cap.
- Focused tests, from the repo root:

```bash
.venv/bin/python -m pytest tests/test_fsm_llm/test_prompts_unit.py \
  tests/test_fsm_llm/test_prompt_injection_seam.py \
  tests/test_fsm_llm/test_role_prompts.py \
  tests/test_fsm_llm/test_closing_reply_prompt.py \
  tests/test_fsm_llm/test_bool_field_hint.py
```
