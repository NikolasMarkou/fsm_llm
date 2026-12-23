"""``raw_state``: a raw state written with one flat table of keyword settings, for the state
helpers of the test modules (``_state("a", purpose=..., transitions=...)``)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from fsm_llm.core.definitions import ConversationStateConfig

_OTHER_FORMS = ("llm", "call", "parallel", "wait", "synthesize", "retry")
_SETTINGS = tuple(ConversationStateConfig.model_fields)


def raw_state(settings: Mapping[str, Any]) -> dict[str, Any]:
    """The raw state of *settings*, those of a conversation gathered in its form (over the
    ``conversation`` it may already hold).

    A state of another form that asks for no reply and no extraction gets no conversation, so
    a helper may give every state a ``purpose``.
    """
    form = dict(settings.get("conversation") or {})
    form.update((k, v) for k, v in settings.items() if k in _SETTINGS)
    state = {
        k: v for k, v in settings.items() if k not in _SETTINGS and k != "conversation"
    }
    other = any(state.get(name) is not None for name in _OTHER_FORMS)
    if form and not (other and not any(form[key] for key in form if key != "purpose")):
        state["conversation"] = form
    return state
