"""The payload a waiting state receives of a queued notice (``taken_payload``).

A pure move out of ``notices.py`` (plan b437dce8 step 20: that module was near the size cap).
``taken_payload(entry)`` is the one place a ``run`` notice becomes labelled data; callers are
``notices.py`` only. Its contract is in its docstring. ``NOTICE_CALL_DONE`` (re-exported from
``core.definitions.limits``) is the name of the notice whose engine-owned fields stay unlabelled
(the ``Runner`` sends it).
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

from fsm_llm.constants import MAX_RUN_NOTICE_TEXT_CHARS, RUN_UNTRUSTED_LABEL
from fsm_llm.core.codes import MessageSource, Reason, Status
from fsm_llm.core.definitions.limits import ASCII_IDENTIFIER_PATTERN, NOTICE_CALL_DONE
from fsm_llm.runtime import filter_context

__all__ = ["NOTICE_CALL_DONE", "taken_payload"]

#: The longest key of a ``run`` payload that is kept as written (an ASCII identifier).
_RUN_KEY_MAX = 64
#: The closed vocabularies of the engine-owned fields of a ``call_done`` payload.
_STATUS_VALUES = frozenset(member.value for member in Status)
_REASON_VALUES = frozenset(member.value for member in Reason)


# DECISION plan-2026-12-16T004830-b437dce8/D-016
# Text another run wrote is DATA: a notice whose source is `run` enters a context only through
# `taken_payload` (the filters of the log, then every string leaf control-stripped, defanged, cut
# and under `RUN_UNTRUSTED_LABEL`), and `anotify` refuses it while the conversation waits for an
# approval. Do NOT track provenance per context key (a second system: label at entry, contain, do
# not detect), do NOT label at `notice_entry` (the log and a resume hold the payload as accepted, so
# a rebuilt entry would be labelled twice or never), do NOT let the source decide anything but this
# label and the refusal (an approval is answered by its approver alone, D-033 of plan 9ee64bbc, and
# a notice is never a user message), and do NOT read the message-source scope for it. See D-016.
def taken_payload(entry: Mapping[str, Any]) -> Any:
    """The payload of a queued *entry* as a waiting state receives it (see the module docstring).

    A user notice (and any source but ``run``) is returned as it was accepted, the same object. A
    ``run`` notice gets the log's filters (internal-prefixed keys dropped at every depth,
    secret-looking values redacted: this also bounds the depth the walk below recurses) and then
    each string leaf becomes ``RUN_UNTRUSTED_LABEL`` plus ``safe_text`` of it cut at
    ``MAX_RUN_NOTICE_TEXT_CHARS``. A key is text of the sender too: one that is an ASCII identifier
    of at most 64 characters is kept (so ``value.<field>`` returns read it) and any other becomes
    the label plus ``safe_text`` of it cut at 64. Structure and non-string leaves are kept. In a
    ``call_done`` the engine's own fields ``handle``, ``status`` and ``reason`` stay unlabelled when
    they hold what the engine writes (``_engine_fields``), so a gate reads them with ``==``.
    """
    payload = entry["payload"]
    if entry.get("source") is not MessageSource.RUN:
        return payload
    from fsm_llm.text import safe_text  # here: `import fsm_llm` loads no `text` module

    def marked(text: str, limit: int) -> str:
        return f"{RUN_UNTRUSTED_LABEL} {safe_text(text, limit)}".rstrip()

    def label(value: Any) -> Any:
        if isinstance(value, str):
            return marked(value, MAX_RUN_NOTICE_TEXT_CHARS)
        if isinstance(value, dict):
            labelled: dict[str, Any] = {}
            for key, item in value.items():
                plain = len(key) <= _RUN_KEY_MAX and re.fullmatch(
                    ASCII_IDENTIFIER_PATTERN, key
                )
                base = name = key if plain else marked(key, _RUN_KEY_MAX)
                copies = 1
                while name in labelled:  # two keys that sanitize to one text
                    copies += 1
                    name = f"{base} ({copies})"
                labelled[name] = label(item)
            return labelled
        if isinstance(value, list):
            return [label(item) for item in value]
        return value

    clean = filter_context({"payload": payload})["payload"]
    taken = label(clean)
    if entry.get("notice") == NOTICE_CALL_DONE and isinstance(clean, dict):
        taken.update(_engine_fields(clean, entry.get("correlation")))
    return taken


def _engine_fields(payload: Mapping[str, Any], correlation: Any) -> dict[str, Any]:
    """The fields of a ``call_done`` *payload* that are engine vocabulary: the ``handle`` that is
    its own *correlation*, a ``status`` of ``Status`` and a ``reason`` of ``Reason``. A field that
    holds anything else is left out, so it stays labelled as sender text."""
    kept: dict[str, Any] = {}
    handle, status, reason = (payload.get(k) for k in ("handle", "status", "reason"))
    if isinstance(handle, str) and handle == correlation:
        kept["handle"] = handle
    if isinstance(status, str) and status in _STATUS_VALUES:
        kept["status"] = status
    if isinstance(reason, str) and reason in _REASON_VALUES:
        kept["reason"] = reason
    return kept
