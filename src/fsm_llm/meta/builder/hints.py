"""Keyword hints of the meta-builder agent (``HintsMixin``).

Word-boundary matching over a normalized message: whether it asks for the build
(``_is_build_trigger``, a pure function of one message). ``_turn_hints`` bundles it into the
driver-written context of one turn. The artifact type is the caller's
(``start(artifact_type=)``) and no keyword changes it.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from typing import Any

from fsm_llm.meta.constants import (
    META_BUILD_NEGATION_FILLERS,
    META_BUILD_NEGATIONS,
    META_BUILD_PHRASES,
    META_BUILD_TRIGGERS,
)
from fsm_llm.meta.definitions import ArtifactType
from fsm_llm.meta.prompts import build_response_format

from .names import _K
from .surface import _MetaBuilderSurface

_APOSTROPHES = str.maketrans({"‘": "'", "’": "'"})


def _normalize_message(
    text: str, table: Mapping[int, str | int | None] = _APOSTROPHES
) -> str:
    """``text`` lower-cased, whitespace-collapsed, characters mapped by ``table``.

    The default table writes typographic apostrophes as '.
    """
    return " ".join(text.translate(table).split()).lower()


def _words_pattern(words: Iterable[str]) -> re.Pattern[str]:
    """A pattern matching any of ``words`` as whole words (longest first)."""
    alternatives = "|".join(
        re.escape(w) for w in sorted(set(words), key=len, reverse=True)
    )
    return re.compile(rf"(?<!\w)(?:{alternatives})(?!\w)")


_BUILD_PHRASE_PATTERN = _words_pattern(META_BUILD_PHRASES)
# A negation that governs what follows it: only filler words between it and
# the end of the text before the phrase; "why not" is not a negation.
_GOVERNING_NEGATION = re.compile(
    rf"(?<!\bwhy ){_words_pattern(META_BUILD_NEGATIONS).pattern}"
    rf"(?: {_words_pattern(META_BUILD_NEGATION_FILLERS).pattern})* $"
)
_CLAUSE_BREAK = re.compile(r"[.,;:!?\n]+")
# Closing punctuation a whole-message trigger ignores: "Done." is "done".
_TRAILING_PUNCTUATION = ".,;:!? "


class HintsMixin(_MetaBuilderSurface):
    """The keyword hints of one message and the driver-written turn context."""

    @staticmethod
    def _is_build_trigger(normalized: str) -> bool:
        """True when the normalized message asks for the build.

        A whole-message trigger ("ok", "build it"), or a build phrase that no
        negation governs ("don't build it yet" and "do not ever build it" are
        not one; "it's not perfect but build it" and "why not build it" are).
        """
        # A negation blocks a build phrase only when it governs it (right before it, filler words allowed), not any negation earlier in the clause.
        if normalized.strip().rstrip(_TRAILING_PUNCTUATION) in META_BUILD_TRIGGERS:
            return True
        for clause in _CLAUSE_BREAK.split(normalized):
            for match in _BUILD_PHRASE_PATTERN.finditer(clause):
                if not _GOVERNING_NEGATION.search(clause[: match.start()]):
                    return True
        return False

    def _turn_hints(
        self,
        message: str,
        requirements: list[str],
        artifact_type: ArtifactType,
        *,
        build_requested: bool | None,
    ) -> dict[str, Any]:
        """Driver-written context for the next turn on ``message``.

        ``build_requested`` overrides the keyword trigger (``run`` always
        builds, ``start`` never does); ``None`` reads it from the message.
        """
        if build_requested is None:
            build_requested = self._is_build_trigger(_normalize_message(message))
        # The collect prompt renders the context in insertion order: keep the requirements before the type, or its bytes move.
        hints: dict[str, Any] = {
            _K.REQUIREMENTS: requirements,
            _K.LATEST_REQUEST: message,
            _K.BUILD_REQUESTED: build_requested,
            _K.ARTIFACT_TYPE: artifact_type.value,
            _K.MAX_REPAIR_ROUNDS: self.meta_config.max_repair_rounds,
        }
        if build_requested:
            # A `call` return may write no internal key but a transcript, so the response format of the build comes with the flag that starts it; `roles=None` adds no byte to it.
            hints[_K.BUILD_RESPONSE_FORMAT] = build_response_format(
                artifact_type, self._targets_for(artifact_type), self._roles
            )
        return hints
