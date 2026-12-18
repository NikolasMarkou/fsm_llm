"""The ``llm`` kind's hooks: the lint of its raw state, its result-key and declared-tool
readers, its state check and its ``say`` text.

A leaf core module beside ``kind_call``: standard library only, never logs, imports nothing
from ``fsm_llm``. ``state_kinds`` builds the ``LLM`` spec from these hooks; the contract of
each (``lint_raw``, ``raw_result_key``, ``declared_tools``, ``raw_declared_tools``,
``check_state``, ``say_text``) is in its module docstring.
"""

from __future__ import annotations

from typing import Any


def _llm_lint_raw(
    state_id: str, state: dict[str, Any], fsm_data: dict[str, Any], services: Any
) -> list[str]:
    """An llm state whose transitions do not cover every result kind it
    can produce (``calls``, ``final``, ``malformed`` with tools; ``final``,
    ``malformed`` for a structured turn): no unconditional transition and a kind
    no condition names as a string literal. An uncovered kind stalls the state,
    and skip-if-set makes no further call, so the step budget burns."""
    kinds = (
        services.result_kinds
        if state["llm"].get("tools")
        else tuple(k for k in services.result_kinds if k != "calls")
    )
    transitions = state.get("transitions") or []
    if any(not t.get("conditions") for t in transitions):
        return []
    named: set[str] = set()
    for transition in transitions:
        for condition in transition.get("conditions") or []:
            named |= services.string_literals(condition.get("logic"))
    missing = [kind for kind in kinds if kind not in named]
    if not missing:
        return []
    return [
        f"LLM state '{state_id}' has no transition for result "
        f"kind(s) {missing} and no unconditional transition: such a "
        "turn stays in the state and makes no further call"
    ]


def _llm_raw_result_key(state: dict[str, Any], services: Any) -> str | None:
    key: str = state["llm"].get("result_key") or services.default_result_key
    return key


def _tool_names(tools: object) -> tuple[str | None, ...]:
    """One entry per declared tool: its function name, or ``None`` for an entry
    with no readable (string, non-empty) name. ``tools`` is read as given, so a
    raw value (absent, a single dict, a string) never raises."""
    entries = () if tools is None else tools if isinstance(tools, list) else (tools,)
    names: list[str | None] = []
    for tool in entries:
        function = tool.get("function") if isinstance(tool, dict) else None
        name = function.get("name") if isinstance(function, dict) else None
        names.append(name if isinstance(name, str) and name else None)
    return tuple(names)


def _llm_declared_tools(state: Any) -> tuple[str, ...]:
    config = getattr(state, "llm", None)
    names = _tool_names(getattr(config, "tools", None))
    return tuple(name for name in names if name is not None)


def _llm_raw_declared_tools(state: dict[str, Any]) -> tuple[str | None, ...]:
    return _tool_names(state["llm"].get("tools"))


def _llm_check_state(state: Any) -> str | None:
    # A terminal state runs no turn, so its llm call would never run.
    if not getattr(state, "transitions", None):
        return "an llm state needs a transition (a terminal state runs no turn)"
    return None


def _llm_say_text(state: Any, data: Any) -> str | None:
    """The reply text an ``llm`` state with ``say`` speaks, else ``None``.

    ``state.llm.say`` true and the record under ``state.llm.result_key`` a ``final`` with a
    non-empty ``text``: that text. ``None`` for any other state, a ``say`` false, a record that
    is not such a ``final`` or a ``result_key`` with no value. Read by ``Pass2Mixin`` through
    ``KindSpec.say_text``, so the turn never reads ``state.llm``. Never raises.
    """
    config = getattr(state, "llm", None)
    if config is None or not getattr(config, "say", False):
        return None
    if not isinstance(data, dict):
        return None
    record = data.get(getattr(config, "result_key", None))
    if not isinstance(record, dict) or record.get("kind") != "final":
        return None
    text = record.get("text")
    return text if isinstance(text, str) and text else None
