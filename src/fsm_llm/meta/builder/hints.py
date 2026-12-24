"""Whether a message asks for the build: word-boundary matching over its normalized text."""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping

from fsm_llm.meta.constants import (
    META_BUILD_NEGATION_FILLERS,
    META_BUILD_NEGATIONS,
    META_BUILD_PHRASES,
    META_BUILD_TRIGGERS,
)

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


def is_build_trigger(message: str) -> bool:
    """True when *message* asks for the build.

    A whole-message trigger ("ok", "build it"), or a build phrase that no
    negation governs ("don't build it yet" and "do not ever build it" are
    not one; "it's not perfect but build it" and "why not build it" are).
    """
    # A negation blocks a build phrase only when it governs it (right before it, filler words allowed), not any negation earlier in the clause.
    normalized = _normalize_message(message)
    if normalized.strip().rstrip(_TRAILING_PUNCTUATION) in META_BUILD_TRIGGERS:
        return True
    for clause in _CLAUSE_BREAK.split(normalized):
        for match in _BUILD_PHRASE_PATTERN.finditer(clause):
            if not _GOVERNING_NEGATION.search(clause[: match.start()]):
                return True
    return False
