"""
Core classification runtime: Classifier and HierarchicalClassifier (IntentRouter lives in ``engine/intent_router.py``).

Provides LLM-backed intent classification for both standalone use and
as the transition resolution mechanism within the FSM pipeline.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import replace
from typing import Any

from fsm_llm.aio import acall, run_sync
from fsm_llm.constants import (
    MAX_MULTI_INTENTS,
    RESERVED_LLM_CALL_KWARGS,
)
from fsm_llm.context.layout import (
    build_classification_context_block,
    build_classification_json_schema,
    build_classification_system_prompt,
)
from fsm_llm.core.coerce import coerce_confidence
from fsm_llm.core.definitions import (
    ClassificationError,
    ClassificationPromptConfig,
    ClassificationResponseError,
    ClassificationResult,
    ClassificationSchema,
    CompletionRequest,
    CompletionResponse,
    HierarchicalResult,
    HierarchicalSchema,
    IntentScore,
    LLMResponseError,
    MultiClassificationResult,
)
from fsm_llm.llm import (
    DEFAULT_LLM_TIMEOUT_SECONDS,
    LiteLLMInterface,
    LLMInterface,
    cut_off_note,
    implements_complete,
    interface_model,
    resolve_model,
)
from fsm_llm.llm.json_extraction import extract_json_from_text
from fsm_llm.logging import logger
from fsm_llm.runtime import allm_call

# Type alias for intent handler functions
HandlerFn = Callable[[str, dict[str, str | None]], Any]


def _reasoning_text(value: Any) -> str:
    """A model-supplied ``reasoning`` as the required ``str`` field.

    A ``str`` is returned as-is; ``null`` or any other type becomes ``""``, so a bad value never
    leaves ``classify`` as a pydantic ``ValidationError``. Never raises.
    """
    return value if isinstance(value, str) else ""


def _confidence_of(raw: Any) -> float:
    """A model-supplied ``confidence`` as a clamped ``[0, 1]`` float.

    ``NaN`` and infinities become 0.0 (so ``is_low_confidence`` fires, never 1.0; see
    ``core.coerce.coerce_confidence``); a value ``float()`` cannot read (``{...}``, ``null``,
    text) is warned about and becomes 0.0. Never raises.
    """
    try:
        return coerce_confidence(raw, 0.0)
    except (ValueError, TypeError):
        kind = type(raw).__name__
        logger.warning(f"Invalid confidence value (a {kind}), defaulting to 0.0")
        return 0.0


def _entities_of(raw: Any) -> dict:
    """A model-supplied ``entities`` as a ``dict``; anything else becomes ``{}``."""
    return raw if isinstance(raw, dict) else {}


# The old keyword `llm` is refused by name (else `**llm_kwargs` swallows it and a private interface is built); no alias, and no generic unknown-kwarg check.
def _refuse_old_llm_keyword(owner: str, llm_kwargs: dict[str, Any]) -> None:
    """Raise ``TypeError`` when ``llm_kwargs`` holds the keyword ``llm``, which would otherwise be
    swallowed: the parameter is ``llm_interface``.

    Interface contract (callers: ``Classifier.__init__`` and
    ``HierarchicalClassifier.__init__``):
        - ``owner``: the class name used in the message.
        - ``llm_kwargs``: the constructor's ``**llm_kwargs`` (not modified).
        - Returns ``None``; raises ``TypeError`` naming ``llm_interface`` when
          the key ``llm`` is present.
    """
    if "llm" in llm_kwargs:
        raise TypeError(
            f"{owner}() got an unexpected keyword argument 'llm': "
            "the parameter is now 'llm_interface'"
        )


# --------------------------------------------------------------
# Classifier
# --------------------------------------------------------------


class Classifier:
    """
    LLM-backed intent classifier.

    Wraps a ClassificationSchema and an LLM interface to provide a simple
    ``classify()`` / ``classify_multi()`` interface. Every request is one
    ``complete`` call (a ``json_schema`` response format, the prompt config's
    ``temperature`` and ``max_tokens``) on one ``LLMInterface``:

    - ``llm_interface`` given: that interface (its model, connection
      settings, timeout and usage meter). ``model`` defaults to the
      interface's ``model`` attribute; a ``model`` that is not that ``str``
      attribute (an interface without one included), an ``api_key``, any
      ``llm_kwargs``, or an ``llm_interface`` that is not an ``LLMInterface``
      implementing ``complete`` are refused (``ValueError``): the interface
      owns the model and the connection.

    A call fails with ``ClassificationError`` when ``complete`` raises
    ``LLMResponseError`` (an outage, an unreadable reply) or the reply is not
    a classification; any other exception from the interface propagates.
    - ``llm_interface`` omitted: a ``fsm_llm.LiteLLMInterface`` constructed here from
      ``model`` (default env ``LLM_MODEL``, else ``ModelNotConfiguredError``), ``api_key`` and
      ``llm_kwargs`` (``timeout`` defaults to 120 seconds; ``retries`` has
      that interface's meaning; names in ``RESERVED_LLM_CALL_KWARGS`` are
      ignored, the prompt config owns ``temperature`` and ``max_tokens``).
    """

    def __init__(
        self,
        schema: ClassificationSchema,
        model: str | None = None,
        *,
        llm_interface: LLMInterface | None = None,
        api_key: str | None = None,
        config: ClassificationPromptConfig | None = None,
        **llm_kwargs,
    ) -> None:
        if model is not None and not model.strip():
            raise ValueError("model must be a non-empty string")
        _refuse_old_llm_keyword("Classifier", llm_kwargs)

        self.schema = schema
        self.config = config or ClassificationPromptConfig()
        # One `LLMInterface.complete` request per call; never import the provider SDK, rebuild call params or read provider objects here.
        # An injected `llm_interface` is used as is: never merge settings into it, build a second interface or fall back to a private one.
        # An injected interface that does not override `complete` is refused here, and `model` beside it must equal its own; never fail per call (a silent stay).
        self._llm: LLMInterface
        if llm_interface is not None:
            if api_key is not None or llm_kwargs:
                raise ValueError(
                    "Classifier(llm_interface=...) takes no api_key or connection "
                    "kwargs: the injected interface owns its connection settings"
                )
            if not implements_complete(llm_interface):
                raise ValueError(
                    f"Classifier(llm_interface=...) needs an LLMInterface that "
                    f"implements complete; got {type(llm_interface).__name__}"
                )
            injected_model = interface_model(llm_interface)
            if model is not None and model != injected_model:
                raise ValueError(
                    f"Classifier(model={model!r}, llm_interface=...) names a "
                    f"different model than the injected interface "
                    f"({injected_model!r}); omit llm_interface to classify with "
                    "another model"
                )
            self._llm = llm_interface
            self.model: str | None = model if model is not None else injected_model
        else:
            self.model = resolve_model(model)
            connection: dict[str, Any] = {
                "timeout": DEFAULT_LLM_TIMEOUT_SECONDS,
                **{
                    k: v
                    for k, v in llm_kwargs.items()
                    if k not in RESERVED_LLM_CALL_KWARGS
                },
            }
            self._llm = LiteLLMInterface(
                self.model,
                api_key=api_key,
                temperature=self.config.temperature,
                max_tokens=self.config.max_tokens,
                **connection,
            )

        # Pre-build prompts so they're not reconstructed on every call.
        single_config = replace(self.config, multi_intent=False)
        multi_config = replace(self.config, multi_intent=True)

        self._system_prompt = build_classification_system_prompt(schema, single_config)
        self._multi_system_prompt = build_classification_system_prompt(
            schema, multi_config
        )

        self._json_schema = build_classification_json_schema(
            schema,
            multi_intent=False,
            include_reasoning=self.config.include_reasoning,
            include_entities=self.config.include_entities,
        )
        self._multi_json_schema = build_classification_json_schema(
            schema,
            multi_intent=True,
            max_intents=self.config.max_intents,
            include_reasoning=self.config.include_reasoning,
            include_entities=self.config.include_entities,
        )

        logger.bind(package="fsm_llm.classification").info(
            f"Classifier initialized: model={self.model}, "
            f"interface={type(self._llm).__name__}, "
            f"intents={len(schema.intents)}, "
            f"threshold={schema.confidence_threshold}"
        )

    # ----------------------------------------------------------
    # Public API
    # ----------------------------------------------------------

    def classify(
        self, user_message: str | None, context: dict[str, Any] | None = None
    ) -> ClassificationResult:
        """
        Classify a single user message into one intent.

        Args:
            user_message: The message to classify (sent as the user turn), or
                ``None`` when there is no user message: the system prompt
                then asks for a classification of ``context`` alone and the
                user turn is left empty for the LLM layer to fill.
            context: Optional per-call context ``{"history", "purpose",
                "data"}`` rendered, sanitized and security-filtered, into the
                system prompt (see ``build_classification_context_block``).
                None or ``{}`` sends exactly the context-free prompt.

        Returns:
            ClassificationResult with intent, confidence, reasoning, and entities.

        Raises:
            ClassificationError: ``complete`` failed (an outage, an unreadable
                reply).
            ClassificationResponseError: The reply is not a classification
                (it is a ``ClassificationError`` too).
        """
        return run_sync(self.aclassify(user_message, context))

    async def aclassify(
        self, user_message: str | None, context: dict[str, Any] | None = None
    ) -> ClassificationResult:
        """The async twin of ``classify`` and the one body."""
        raw = await acall(
            self, "_call_llm", user_message, multi_intent=False, context=context
        )
        return self._parse_single(raw)

    def classify_multi(
        self, user_message: str | None, context: dict[str, Any] | None = None
    ) -> MultiClassificationResult:
        """
        Classify a message that may contain multiple intents.

        ``user_message`` and ``context`` have the meaning they have in
        ``classify``.

        Returns:
            MultiClassificationResult with a ranked list of IntentScores.
        """
        return run_sync(self.aclassify_multi(user_message, context))

    async def aclassify_multi(
        self, user_message: str | None, context: dict[str, Any] | None = None
    ) -> MultiClassificationResult:
        """The async twin of ``classify_multi`` and the one body."""
        raw = await acall(
            self, "_call_llm", user_message, multi_intent=True, context=context
        )
        return self._parse_multi(raw)

    def is_low_confidence(self, result: ClassificationResult) -> bool:
        """Check if a result falls below the schema's confidence threshold."""
        return result.confidence < self.schema.confidence_threshold

    # ----------------------------------------------------------
    # LLM Communication
    # ----------------------------------------------------------

    def _call_llm(
        self,
        user_message: str | None,
        *,
        multi_intent: bool,
        context: dict[str, Any] | None = None,
    ) -> dict:
        """``run_sync`` over ``_acall_llm``, the one body."""
        return run_sync(
            self._acall_llm(user_message, multi_intent=multi_intent, context=context)
        )

    async def _acall_llm(
        self,
        user_message: str | None,
        *,
        multi_intent: bool,
        context: dict[str, Any] | None = None,
    ) -> dict:
        """Make the LLM call and return the parsed JSON dict.

        ``user_message`` of ``None`` selects the context-only system prompt
        and reaches the LLM layer as ``None`` (no user message); a string,
        ``""`` included, is sent as the user's message.
        """
        start = time.time()

        # Per-call context is appended here to the cached base prompt, never baked into the constructor or the cache key, and always through the shared sanitizer.
        if user_message is None:
            # Built per call: the cached prompts are the message wording, and
            # a message-free call is the rarer path.
            base_prompt = build_classification_system_prompt(
                self.schema,
                replace(self.config, multi_intent=multi_intent),
                user_message=None,
            )
        else:
            base_prompt = (
                self._multi_system_prompt if multi_intent else self._system_prompt
            )
        system_prompt = base_prompt + build_classification_context_block(
            context, user_message=user_message
        )
        request = CompletionRequest(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_message},
            ],
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": "intent_classification",
                    "schema": (
                        self._multi_json_schema if multi_intent else self._json_schema
                    ),
                },
            },
            temperature=self.config.temperature,
            max_tokens=self.config.max_tokens,
            call_type="classification",
        )
        # Only LLMResponseError becomes a ClassificationError (soft fail); never widen to `except Exception`: a bug in the interface must fail the turn.
        try:
            async with allm_call(self._llm, "classification", request) as call:
                response = await acall(self._llm, "complete", request)
                await call.aresponse(response)
        except LLMResponseError as e:
            raise ClassificationError(f"Classification LLM call failed: {e!s}") from e
        logger.debug(f"Classification call completed in {time.time() - start:.2f}s")
        return self._extract_response(response, max_tokens=self.config.max_tokens)

    # ----------------------------------------------------------
    # Response Extraction
    # ----------------------------------------------------------

    @staticmethod
    def _extract_response(
        response: CompletionResponse, max_tokens: int | None = None
    ) -> dict:
        """
        Extract a JSON dict from a classification reply.

        ``response.text`` is the reply content, or the model's reasoning trace
        when the content was empty (recovered by the LLM layer for a reply
        with no tool call). Raises ``ClassificationResponseError`` when there
        is no text or no JSON object in it; when the provider cut the reply
        off at ``max_tokens`` (``response.truncated``) the error says so.
        """
        text = response.text
        cut = f" ({cut_off_note(max_tokens)})" if response.truncated else ""
        if response.kind != "final" or not text:
            raise ClassificationResponseError(f"LLM returned empty content{cut}")
        data = extract_json_from_text(text)
        if data is not None:
            return data
        raise ClassificationResponseError(
            f"Failed to parse LLM JSON{cut}. Reply not shown ({len(text)} chars)"
        )

    # ----------------------------------------------------------
    # Response Parsing
    # ----------------------------------------------------------

    def _resolve_intent(self, raw: Any) -> str | None:
        """Map a model-supplied intent onto a declared intent name.

        Contract: an exact match wins; otherwise a case- and
        surrounding-whitespace-insensitive match is accepted only when it
        folds onto exactly ONE declared name (``"BUY"`` -> ``"buy"``). Returns
        None for a non-``str`` value, an unknown name, or an ambiguous fold,
        so the caller applies the fallback intent. Never raises.
        """
        if not isinstance(raw, str):
            return None
        names = self.schema.intent_names
        if raw in names:
            return raw
        folded = raw.strip().casefold()
        matches = [n for n in names if n.casefold() == folded]
        return matches[0] if len(matches) == 1 else None

    def _parse_single(self, data: dict) -> ClassificationResult:
        raw_intent = data.get("intent", "")
        intent = self._resolve_intent(raw_intent)
        if intent is None:
            logger.warning(
                f"LLM returned unknown intent (a {type(raw_intent).__name__}), "
                f"falling back to '{self.schema.fallback_intent}'"
            )
            intent = self.schema.fallback_intent

        return ClassificationResult(
            reasoning=_reasoning_text(data.get("reasoning")),
            intent=intent,
            confidence=_confidence_of(data.get("confidence", 0.0)),
            entities=_entities_of(data.get("entities")),
        )

    def _parse_multi(self, data: dict) -> MultiClassificationResult:
        raw_intents = data.get("intents", [])
        if not raw_intents:
            raise ClassificationResponseError(
                "Multi-intent response contained no intents"
            )
        if not isinstance(raw_intents, list):
            raise ClassificationResponseError(
                "Multi-intent response 'intents' must be a list, "
                f"got {type(raw_intents).__name__}"
            )

        scored: list[IntentScore] = []
        for item in raw_intents:
            if not isinstance(item, dict):
                logger.warning(
                    "Skipping non-dict item in multi-intent response "
                    f"(a {type(item).__name__})"
                )
                continue
            raw_name = item.get("intent", "")
            name = self._resolve_intent(raw_name)
            if name is None:
                logger.warning(
                    f"LLM returned unknown intent (a {type(raw_name).__name__}) in "
                    f"multi-intent response, falling back to '{self.schema.fallback_intent}'"
                )
                name = self.schema.fallback_intent
            scored.append(
                IntentScore(
                    intent=name,
                    confidence=_confidence_of(item.get("confidence", 0.0)),
                    entities=_entities_of(item.get("entities")),
                )
            )

        # Deduplicate intents (fallback remapping can create duplicates),
        # keeping the highest-confidence entry for each intent name,
        # then re-sort by confidence descending.
        seen: dict[str, int] = {}
        for i, s in enumerate(scored):
            if s.intent not in seen or s.confidence > scored[seen[s.intent]].confidence:
                seen[s.intent] = i
        scored = sorted(
            [scored[i] for i in seen.values()],
            key=lambda s: s.confidence,
            reverse=True,
        )

        if not scored:
            raise ClassificationResponseError(
                "Multi-intent response contained no valid intents after filtering"
            )

        # MultiClassificationResult.intents enforces max_length=MAX_MULTI_INTENTS;
        # keep the highest-scored intents to avoid an uncaught pydantic
        # ValidationError.
        if len(scored) > MAX_MULTI_INTENTS:
            logger.warning(
                "Multi-intent response truncated: discarding "
                f"{len(scored) - MAX_MULTI_INTENTS} of {len(scored)} valid intents "
                f"to fit the max_length={MAX_MULTI_INTENTS} cap "
                f"(max_intents={self.config.max_intents} was requested)"
            )
        scored = scored[:MAX_MULTI_INTENTS]

        return MultiClassificationResult(
            reasoning=_reasoning_text(data.get("reasoning")),
            intents=scored,
        )


# --------------------------------------------------------------
# Hierarchical Classifier
# --------------------------------------------------------------


class HierarchicalClassifier:
    """
    Two-stage classifier for large intent sets (>15 classes).

    Stage 1 classifies the domain, stage 2 classifies the intent within
    that domain using a domain-specific schema. Every stage is a
    ``Classifier`` with the same ``model``, ``llm_interface``, ``api_key``,
    ``config`` and ``llm_kwargs`` (same rules and errors as ``Classifier``) and
    all of them send through ONE interface: the injected ``llm_interface``, or
    the one built for ``model`` (default env ``LLM_MODEL``; unset raises
    ``ModelNotConfiguredError``).
    """

    def __init__(
        self,
        schema: HierarchicalSchema,
        model: str | None = None,
        *,
        llm_interface: LLMInterface | None = None,
        api_key: str | None = None,
        config: ClassificationPromptConfig | None = None,
        **llm_kwargs,
    ) -> None:
        _refuse_old_llm_keyword("HierarchicalClassifier", llm_kwargs)
        self.schema = schema
        self._domain_classifier = Classifier(
            schema=schema.domain_schema,
            model=model,
            llm_interface=llm_interface,
            api_key=api_key,
            config=config,
            **llm_kwargs,
        )
        # One interface (one connection, one usage meter) for every stage: the
        # domain stage built it from `model`/`api_key`/`llm_kwargs` or took the
        # injected `llm_interface`, the intent stages send through the same one.
        self._intent_classifiers: dict[str, Classifier] = {
            domain: Classifier(
                schema=intent_schema,
                llm_interface=self._domain_classifier._llm,
                config=self._domain_classifier.config,
            )
            for domain, intent_schema in schema.intent_schemas.items()
        }

    def classify(
        self, user_message: str | None, context: dict[str, Any] | None = None
    ) -> HierarchicalResult:
        """
        Run two-stage classification: domain then intent.

        If the domain result maps to the fallback and no sub-classifier exists,
        the intent result mirrors the domain result. ``context`` is forwarded
        to both stages (see ``Classifier.classify``).
        """
        return run_sync(self.aclassify(user_message, context))

    async def aclassify(
        self, user_message: str | None, context: dict[str, Any] | None = None
    ) -> HierarchicalResult:
        """The async twin of ``classify`` and the one body."""
        domain_result = await acall(
            self._domain_classifier, "classify", user_message, context
        )

        sub = self._intent_classifiers.get(domain_result.intent)
        if sub is None:
            logger.warning(
                f"No sub-classifier for domain '{domain_result.intent}', "
                f"mirroring domain result as intent"
            )
            return HierarchicalResult(
                domain=domain_result,
                intent=domain_result,
            )

        intent_result = await acall(sub, "classify", user_message, context)
        return HierarchicalResult(
            domain=domain_result,
            intent=intent_result,
        )
