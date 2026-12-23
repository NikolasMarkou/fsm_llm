"""Shared prompt machinery: the history and token helpers, the base config and the
base builder (text sanitizer, security filter, context and history sections).
"""

import html
import json
import re
import textwrap
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, ClassVar

from fsm_llm.constants import (
    DEFAULT_MAX_HISTORY_SIZE,
    INTERNAL_KEY_PREFIXES,
    MAX_CONTEXT_FILTER_DEPTH,
    MAX_CONTEXT_FILTER_NODES,
    has_internal_prefix,
    is_forbidden_context_entry,
    is_spawned_handle,
    without_spawned_handles,
)
from fsm_llm.context.filtering import redact_non_json_leaf
from fsm_llm.core.definitions import FSMInstance
from fsm_llm.logging import logger

# Sentinel: a context container past MAX_CONTEXT_FILTER_DEPTH, dropped by the
# caller. Walker-local by design (identity is never compared across modules);
# the DEPTH BOUND itself is the shared value, and it lives in constants.py.
_TOO_DEEP = object()


# Sentinel: the walk's node budget (MAX_CONTEXT_FILTER_NODES) is spent.
_OVER_BUDGET = object()


# Per-line cap for the compact history blocks (field-extraction prompt and the
# classifier's <classification_context>), applied after sanitization.
_HISTORY_LINE_CHARS = 150


def _cap_history_line(text: str) -> str:
    """Cap one already-sanitized history line at ``_HISTORY_LINE_CHARS``.

    Contract: takes the sanitized text; returns it unchanged when short,
    else its first ``_HISTORY_LINE_CHARS`` characters plus ``"..."``. Never
    raises. Shared by the field-extraction history and
    ``build_classification_context_block`` so the two caps cannot drift.
    """
    if len(text) > _HISTORY_LINE_CHARS:
        return text[:_HISTORY_LINE_CHARS] + "..."
    return text


def _history_messages(
    exchanges: Iterable[Mapping[str, Any]],
) -> Iterator[tuple[str, Any]]:
    """The ``(role, message)`` pairs of ``exchanges``, one per message, in order.

    Contract: the one role rule of the three history renderers (Pass-2 history,
    field-extraction history, classifier context). ``role`` is ``"user"`` when
    the key, lower-cased, is ``user``, else ``"system"``; any other key than
    ``system`` is logged at WARNING and treated as ``system``. An entry with
    several keys yields one pair per key (none is lost), and a message is
    passed through untouched (an empty one included; the caller decides).
    """
    for exchange in exchanges:
        for role, message in exchange.items():
            normalised = str(role).lower()
            if normalised == "user":
                yield "user", message
                continue
            if normalised != "system":
                logger.warning(
                    f"Unknown role '{role}' in conversation history, treating as system"
                )
            yield "system", message


class HistoryManagementStrategy(str, Enum):
    """Strategy for managing conversation history."""

    MESSAGE_COUNT = "message_count"  # Limit by number of messages
    TOKEN_BUDGET = "token_budget"  # Limit by estimated token count
    HYBRID = "hybrid"  # Use both limits (whichever is hit first)


@dataclass(frozen=True)
class BasePromptConfig:
    """Base configuration shared between all prompt builders."""

    # History Management
    max_history_messages: int = DEFAULT_MAX_HISTORY_SIZE
    max_token_budget: int = 3000
    history_strategy: HistoryManagementStrategy = HistoryManagementStrategy.HYBRID

    # Context Management
    # Deliberately high: this bounds a pathological tail (runaway context
    # growth), it does not shape the happy path. Real FSMs carry tens of keys.
    max_context_keys: int = 200

    # Token Estimation
    chars_per_token: float = 2.5  # Conservative estimate
    token_estimation_factor: float = 1.3  # Safety factor for overhead
    utf8_expansion_factor: float = 1.5  # UTF-8 multi-byte expansion
    cdata_overhead_tokens: int = 50  # Overhead for CDATA wrapping

    # Content inclusion
    include_conversation_history: bool = True
    include_persona: bool = True

    # Security
    filter_internal_context: bool = True
    internal_key_prefixes: list[str] = field(
        default_factory=lambda: list(INTERNAL_KEY_PREFIXES)
    )

    # Development/Debug Options
    deterministic_output: bool = True  # Sort for consistent testing
    verbose_logging: bool = False

    def __post_init__(self):
        """Validate configuration values."""
        if self.max_history_messages < 0:
            raise ValueError("max_history_messages must be non-negative")
        if self.max_context_keys < 0:
            raise ValueError("max_context_keys must be non-negative")
        if self.max_token_budget < 100:
            raise ValueError("max_token_budget must be at least 100")
        if self.chars_per_token <= 0:
            raise ValueError("chars_per_token must be positive")


class BasePromptBuilder:
    """Base class with shared functionality for all prompt builders."""

    # An ALLOW-list, never a `_CRITICAL_TAGS` denylist (it drifted from the tags the builders emit, a live injection bypass); each `_SAFE_TAGS` addition needs a seam test, and attributes are not inspected.
    _SAFE_TAGS: ClassVar[frozenset[str]] = frozenset({"b", "i"})
    # Both `\s*` around the optional slash are load-bearing (`< task>` and `< /task>` reached the prompt raw); keep `(?:\s*/)?`, since `<\s*/?\s*` backtracks quadratically on user text.
    # The tail is a bounded arm plus a zero-width overflow arm: do NOT go back to `[^<>]*` or an unbounded `[^>]*` (quadratic), use the bounded arm alone (a padded closer regresses) or consume the overflow tail (benign prose got escaped).
    # A name may also start with `_`, `!` or `?`; the zero-width end arm escapes an unclosed CLOSER and keeps an opener raw. Do NOT make it consuming or unbounded (quadratic on `</a</a...`) or keep closers raw.
    _TAG_PATTERN = re.compile(
        r"<(?:\s*/)?\s*([A-Za-z_!?][A-Za-z0-9._:-]*)"
        r"(?:[^>]{0,256}/?>|(?=[^>]{257})|(?=[^>]{0,256}\Z))"
    )

    def __init__(self, config: BasePromptConfig | None = None):
        """Initialize with configuration."""
        self.config = config or BasePromptConfig()
        if self.config.verbose_logging:
            logger.debug(
                f"{self.__class__.__name__} initialized with config: {self.config}"
            )

    # ========================================================================
    # TEXT SANITIZATION AND SECURITY (Enhanced from old version)
    # ========================================================================

    def _sanitize_text_for_prompt(self, text: str | None) -> str:
        """Sanitize text to prevent XML tag confusion in prompts.

        Flattens newlines to spaces, then escapes every XML-like tag except the inert formatting
        tags in ``_SAFE_TAGS``, an allow-list by design (see the comment on it).
        ``None`` gives ``""``.
        """
        if text is None:
            return ""

        # Flatten newlines BEFORE escaping: reversed, `<\ntask>` went unescaped and the strip then made it a live `< task>`.
        flat = text.replace("\n", " ").replace("\r", " ")

        # `last` is the final `>`, found once: the comparison exemption needs NO `>` anywhere after the match (else a padded opener gets through); do NOT test it with a slice per match (quadratic).
        last = flat.rfind(">")

        return self._TAG_PATTERN.sub(
            lambda m: (
                m.group(0)
                if (
                    # An overflow-only match holds no `>`; with a
                    # space after `<`, no `/`, and no `>` anywhere after it,
                    # it is a comparison (`latency < threshold`), not a tag.
                    # An end-arm OPENER stays raw when the old pattern
                    # could not match it at all, i.e. fewer than 257 characters
                    # follow the FIRST name character (the overflow arm used to
                    # backtrack the name to reach 257; that case still escapes).
                    ">" not in m.group(0)
                    and "/" not in m.group(0)
                    and m.end() > last
                    and (m.group(0)[1:2].isspace() or len(flat) - m.start(1) <= 257)
                )
                or (
                    m.group(1).lower() in self._SAFE_TAGS
                    # A safe tag stays raw only if its text holds no second `<` (`<b </task>` matched as one safe tag); do NOT replace this guard with a parser.
                    and "<" not in m.group(0)[1:]
                )
                else html.escape(m.group(0))
            ),
            flat,
        )

    def _escape_cdata(self, text: str) -> str:
        """Escape CDATA end sequences and XML closing tags to prevent breaking CDATA/XML blocks."""
        # Escape CDATA end sequences (including doubled variants like ]]]]>)
        text = text.replace("]]>", "]]&gt;")
        # Escape XML closing tags that could break our prompt structure
        text = text.replace("</", "&lt;/")
        return text

    def _dump_json(self, obj: Any, what: str, **dumps_kwargs: Any) -> str | None:
        """``json.dumps(obj, default=str, **dumps_kwargs)``, or ``None`` with a WARNING.

        Interface contract (every prompt section that embeds a JSON dump):
        ``what`` names the section in the warning. A value that cannot be dumped
        (mixed-type keys under ``sort_keys``, an int past the digit limit) drops
        that one section instead of failing the prompt; this never raises for
        those errors.
        """
        try:
            return json.dumps(obj, default=str, **dumps_kwargs)
        except (TypeError, ValueError, OverflowError) as e:
            logger.warning(f"Failed to serialize {what}: {e}")
            return None

    def _json_cdata_block(self, tag: str, obj: Any, what: str) -> list[str]:
        """``<tag><![CDATA[ pretty JSON of obj ]]></tag>`` plus a blank line, as lines.

        Interface contract: the dump goes through ``_escape_cdata`` so it
        cannot close the block or the prompt's own tags. Returns ``[]`` when
        ``obj`` cannot be dumped (see ``_dump_json``). The caller has already
        applied the security filter and the key cap.
        """
        dumped = self._dump_json(obj, what, indent=1, separators=(",", ": "))
        if dumped is None:
            return []
        return [
            f"<{tag}><![CDATA[",
            self._escape_cdata(dumped),
            f"]]></{tag}>",
            "",
        ]

    # ========================================================================
    # HISTORY MANAGEMENT (From old version)
    # ========================================================================

    def _estimate_token_count(self, text: str) -> int:
        """Estimate token count using conservative estimates."""
        char_count = len(text)
        adjusted_count = (
            char_count
            * self.config.utf8_expansion_factor
            * self.config.token_estimation_factor
        )
        return int(adjusted_count / self.config.chars_per_token)

    def _limit_history_by_message_count(
        self, exchanges: list[dict[str, str]]
    ) -> list[dict[str, str]]:
        """Limit history by maximum number of messages."""
        if self.config.max_history_messages <= 0:
            return []
        if len(exchanges) <= self.config.max_history_messages:
            return exchanges

        result = exchanges[-self.config.max_history_messages :]
        if self.config.verbose_logging:
            logger.debug(
                f"Limited history by message count: {len(exchanges)} -> {len(result)} exchanges"
            )
        return result

    def _limit_history_by_token_budget(
        self, exchanges: list[dict[str, str]]
    ) -> list[dict[str, str]]:
        """Limit history by estimated token budget."""
        if not exchanges:
            return exchanges

        available_tokens = max(
            self.config.max_token_budget - self.config.cdata_overhead_tokens, 1
        )
        result: list[dict[str, str]] = []
        current_tokens = 0

        for exchange in reversed(exchanges):
            exchange_json = json.dumps(exchange, separators=(",", ": "))
            exchange_tokens = self._estimate_token_count(exchange_json)

            if current_tokens + exchange_tokens > available_tokens and result:
                break

            result.insert(0, exchange)
            current_tokens += exchange_tokens

        if len(result) < len(exchanges) and self.config.verbose_logging:
            logger.debug(
                f"Limited history by token budget: {len(exchanges)} -> {len(result)} exchanges"
            )

        return result

    def _manage_conversation_history(
        self, exchanges: list[dict[str, str]]
    ) -> list[dict[str, str]]:
        """Apply the configured history management strategy."""
        if not exchanges:
            return exchanges

        if self.config.history_strategy == HistoryManagementStrategy.MESSAGE_COUNT:
            return self._limit_history_by_message_count(exchanges)
        elif self.config.history_strategy == HistoryManagementStrategy.TOKEN_BUDGET:
            return self._limit_history_by_token_budget(exchanges)
        elif self.config.history_strategy == HistoryManagementStrategy.HYBRID:
            by_count = self._limit_history_by_message_count(exchanges)
            return self._limit_history_by_token_budget(by_count)
        else:
            logger.warning(f"Unknown history strategy: {self.config.history_strategy}")
            return exchanges

    # Cap context by key COUNT, never by token budget: a budget lets one long value evict unrelated keys, and a dropped required key breaks transition evaluation.
    def _limit_context_by_key_count(
        self, context_data: dict[str, Any]
    ) -> dict[str, Any]:
        """Limit context to the most recently written keys.

        Mirrors ``_limit_history_by_message_count``: dicts preserve insertion
        order, so the tail is the most recently written state -- the same
        "keep the newest" rule history already uses.
        """
        if self.config.max_context_keys <= 0:
            return {}
        if len(context_data) <= self.config.max_context_keys:
            return context_data

        kept = list(context_data)[-self.config.max_context_keys :]
        result = {key: context_data[key] for key in kept}
        if self.config.verbose_logging:
            logger.debug(
                f"Limited context by key count: {len(context_data)} -> {len(result)} keys"
            )
        return result

    # The last filter before context reaches the LLM (nothing else filters `initial_context` or `update_context` writes): it must recurse and keep its fail-closed depth bound, never a flat loop.
    def _filter_context_for_security(
        self, context_data: dict[str, Any]
    ) -> dict[str, Any]:
        """Filter context data for security purposes, at every nesting level.

        Removes internal keys (prefixed with _, system_, etc.) and keys
        matching forbidden security patterns (password, secret, token, api_key),
        recursing into nested dicts and into dicts inside lists/tuples so
        ``{"user": {"password": "x"}}`` is filtered like its flat equivalent.
        Recursion is bounded at ``MAX_CONTEXT_FILTER_DEPTH``; a container
        deeper than that is dropped rather than passed through unfiltered.
        JSON-native scalars (including ``0``/``False``/``""``) pass through at
        any depth; any other leaf becomes ``"<redacted:TypeName>"``. A
        container already on the active recursion path (a cycle) is dropped,
        and past ``MAX_CONTEXT_FILTER_NODES`` visited values the rest is
        dropped with a WARNING.

        Non-JSON leaves are redacted through the shared ``context.filtering.redact_non_json_leaf``,
        never passed through (``json.dumps(default=str)`` would print an object's fields, secrets
        included). The active-path cycle guard and the node budget bound the work next to the depth
        bound; shared containers are not memoised (that changes output for shared acyclic data).
        """
        if not self.config.filter_internal_context:
            return context_data

        # One walk = one active-path set and one node counter (a 1-cell list,
        # decremented in place by every value visit).
        return self._filter_context_mapping(
            context_data, 0, {id(context_data)}, [MAX_CONTEXT_FILTER_NODES]
        )

    def _is_forbidden_context_key(self, key: Any, value: Any = None) -> bool:
        """Return True if this context entry must never reach the LLM prompt.

        An entry is forbidden for an internal prefix (``config.internal_key_prefixes``) or when
        ``is_forbidden_context_entry`` says so. *value* matters: for an ambiguous
        ``<qualifier>_key`` name only the value's shape separates ``stripe_key`` from
        ``order_key``. It is optional so that name-only callers keep working.

        A non-``str`` key carries no prefix or pattern to match, so it is never forbidden, but the
        skip is logged at WARNING and never silent: a ``bytes`` key bypasses every name check.
        """
        if not isinstance(key, str):
            logger.warning(
                f"Prompt context key {key!r} ({type(key).__name__}) skipped the "
                "security name checks: only str keys can be matched against "
                "internal prefixes and forbidden patterns"
            )
            return False
        if has_internal_prefix(key, self.config.internal_key_prefixes):
            return True
        return is_forbidden_context_entry(key, value)

    def _filter_context_value(
        self, value: Any, depth: int, active: set[int], budget: list[int]
    ) -> Any:
        """Filter one context value; returns a drop sentinel when it must go.

        ``_TOO_DEEP`` past the depth bound or on a cycle (a container already
        in ``active``, the ids on the current recursion path);
        ``_OVER_BUDGET`` once ``budget[0]`` visits are spent. Containers are
        rebuilt; JSON-native leaves are returned unchanged, others redacted.
        """
        budget[0] -= 1
        if budget[0] < 0:
            if budget[0] == -1:  # log once per walk, at the first overrun
                logger.warning(
                    "Context values dropped from prompt: more than "
                    f"{MAX_CONTEXT_FILTER_NODES} values to security-filter"
                )
            return _OVER_BUDGET
        if not isinstance(value, (dict, list, tuple)):
            return without_spawned_handles(redact_non_json_leaf(value))
        if depth > MAX_CONTEXT_FILTER_DEPTH:
            logger.warning(
                f"Context value dropped from prompt: nested deeper than "
                f"{MAX_CONTEXT_FILTER_DEPTH} levels and cannot be security-filtered"
            )
            return _TOO_DEEP
        if id(value) in active:
            logger.warning("Context value dropped from prompt: reference cycle")
            return _TOO_DEEP
        active.add(id(value))
        try:
            if isinstance(value, dict):
                return self._filter_context_mapping(value, depth, active, budget)

            # Lists/tuples are in scope: `{"users": [{"password": "x"}]}` is
            # the same leak as `{"user": {"password": "x"}}`.
            kept = []
            for item in value:
                if is_spawned_handle(item):
                    continue
                cleaned = self._filter_context_value(item, depth + 1, active, budget)
                if cleaned is _OVER_BUDGET:
                    break
                if cleaned is not _TOO_DEEP:
                    kept.append(cleaned)
            return tuple(kept) if isinstance(value, tuple) else kept
        finally:
            active.discard(id(value))

    def _filter_context_mapping(
        self,
        source: dict[str, Any],
        depth: int,
        active: set[int],
        budget: list[int],
    ) -> dict[str, Any]:
        """Apply the key filter to one mapping level, then recurse into values."""
        # No model sees the id of a spawned run: an entry that IS such an id is left out here. Do NOT hide it by key name or drop it from the records (settle, the join and a wait's correlation read it).
        filtered: dict[str, Any] = {}
        for key, value in source.items():
            if self._is_forbidden_context_key(key, value) or is_spawned_handle(value):
                continue
            cleaned = self._filter_context_value(value, depth + 1, active, budget)
            if cleaned is _OVER_BUDGET:
                break
            if cleaned is _TOO_DEEP:
                continue
            filtered[key] = cleaned
        return filtered

    def _humanize_key(self, key: str) -> str:
        """Convert technical context keys to human-readable descriptions."""
        key_mappings = {
            "email": "email address",
            "phone": "phone number",
            "name": "full name",
            "address": "address",
            "preferences": "preferences",
            "user_id": "user information",
            "date_of_birth": "date of birth",
            "payment_method": "payment information",
        }
        return key_mappings.get(key, key.replace("_", " "))

    def _build_enhanced_context_section(
        self, instance: FSMInstance, context: dict[str, Any] | None = None
    ) -> list[str]:
        """Build enhanced context section with security filtering.

        ``context`` is an optional pre-scoped view of the context (the
        pipeline passes ``context_scope.read_keys``-filtered data). ``None``
        means the full ``instance.context.data``, so callers that do not scope
        get a byte-identical section. The security filter still runs on
        whatever is passed, so a secret-named key inside ``read_keys`` is
        dropped.
        """
        data = instance.context.data if context is None else context
        if not data:
            return []

        # Filter for security FIRST, then cap. Capping first would let filtered-out
        # secret keys consume budget slots and evict legitimate ones.
        user_context = self._filter_context_for_security(data)
        user_context = self._limit_context_by_key_count(user_context)

        if not user_context:
            return []

        return self._json_cdata_block("current_context", user_context, "context")

    # ========================================================================
    # SHARED SECTION FACTORIES (used by all prompt builders)
    # ========================================================================

    @staticmethod
    def _build_task_section(task_description: str) -> list[str]:
        """Build a ``<task>`` section wrapping the given description."""
        return ["<task>", textwrap.dedent(task_description).strip(), "</task>", ""]

    @staticmethod
    def _build_response_format(
        json_schema: str,
        field_descriptions: list[str],
        notes: list[str] | None = None,
    ) -> list[str]:
        """Build a ``<response_format>`` section with schema + field docs.

        Args:
            json_schema: The JSON schema example (will be dedented).
            field_descriptions: Lines describing each field (tab-prefixed).
            notes: Optional extra notes appended after the field descriptions.
        """
        sections = [
            "<response_format>",
            "Your response must be valid JSON with the following structure:",
            textwrap.dedent(json_schema).strip(),
            "",
            "Where:",
        ]
        sections.extend(f"\t- {d}" for d in field_descriptions)
        if notes:
            sections.append("")
            heading = notes[0]
            sections.append(heading)
            sections.extend(f"\t- {n}" for n in notes[1:])
        sections.extend(["</response_format>", ""])
        return sections

    @staticmethod
    def _build_guidelines(guidelines_text: str) -> list[str]:
        """Build a ``<guidelines>`` section wrapping the given text."""
        return [
            "<guidelines>",
            textwrap.dedent(guidelines_text).strip(),
            "</guidelines>",
            "",
        ]

    def _build_summary_block(self, summary: str | None) -> str:
        """Render ``Conversation.summary`` as one sanitized line.

        Contract (shared by the base history section and the per-field
        prompt): returns ``<conversation_summary>...</conversation_summary>``
        with the text passed through ``_sanitize_text_for_prompt`` (tags
        escaped, newlines flattened), or ``""`` for a None/blank summary so
        prompts of conversations that never trimmed history stay
        byte-identical. Never raises.
        """
        # The summary must reach the prompt but is raw user and assistant text: do NOT emit it unsanitized, inside the history CDATA, or as an empty block when there is none.
        if not summary or not summary.strip():
            return ""
        text = self._sanitize_text_for_prompt(summary)
        return f"<conversation_summary>{text}</conversation_summary>"

    def _build_enhanced_history_section(self, instance: FSMInstance) -> list[str]:
        """Build enhanced conversation history section.

        A non-empty ``Conversation.summary`` of trimmed exchanges is emitted
        first as a ``<conversation_summary>`` block.
        """
        summary, recent_exchanges = (
            instance.context.conversation.get_summary_and_recent(
                self.config.max_history_messages
            )
        )
        summary_block = self._build_summary_block(summary)
        summary_lines = [summary_block, ""] if summary_block else []

        if not recent_exchanges:
            return summary_lines

        # Format and manage exchanges
        formatted_exchanges = [
            {role: self._sanitize_text_for_prompt(message)}
            for role, message in _history_messages(recent_exchanges)
        ]

        # Apply history management strategy
        managed_exchanges = self._manage_conversation_history(formatted_exchanges)

        if managed_exchanges:
            block = self._json_cdata_block(
                "conversation_history", managed_exchanges, "conversation history"
            )
            if block:
                return [*summary_lines, *block]

        return summary_lines
