"""The ``llm`` kind's hooks: its lint, declared-tool readers, state check and ``say`` text.

A leaf: standard library only, never logs, imports nothing from ``fsm_llm``.
``state_kinds`` builds the ``LLM`` spec from these hooks; the contract of each is
beside its ``KindSpec`` field.
"""

from __future__ import annotations

from typing import Any


def _string_literals(node: Any) -> set[str]:
    """Every ``str`` leaf of a JsonLogic expression (keys excluded)."""
    # Never make this recursive: a condition's data list is not depth-checked.
    found: set[str] = set()
    seen: set[int] = set()
    stack = [node]
    while stack:
        item = stack.pop()
        if isinstance(item, str):
            found.add(item)
        elif isinstance(item, (dict, list)) and id(item) not in seen:
            seen.add(id(item))
            stack.extend(item.values() if isinstance(item, dict) else item)
    return found


def _llm_lint(state: Any, definition: Any) -> list[str]:
    """Warn when the transitions do not cover both statuses of the record.

    Covered means an unconditional transition, or ``ok`` and ``failed`` each named as a
    string literal in some condition. An uncovered status stalls the state: skip-if-set
    makes no further call, so the step budget burns.
    """
    if any(not t.conditions for t in state.transitions):
        return []
    named = {
        literal
        for t in state.transitions
        for condition in t.conditions
        for literal in _string_literals(condition.logic)
    }
    missing = [status for status in ("ok", "failed") if status not in named]
    if not missing:
        return []
    return [
        f"LLM state '{state.id}' has no transition for result "
        f"status(es) {missing} and no unconditional transition: such a "
        "turn stays in the state and makes no further call"
    ]


def _tool_names(tools: object) -> tuple[str | None, ...]:
    """One entry per declared tool: its function name, or ``None`` when unreadable.

    ``tools`` is read as given: a raw value (absent, one dict, a string) never raises.
    """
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

    The text is the non-empty ``value.text`` of the ``ok`` record with no calls under the
    state's ``result_key``, and only when ``llm.say`` is true. Never raises.
    """
    config = getattr(state, "llm", None)
    if config is None or not getattr(config, "say", False):
        return None
    if not isinstance(data, dict):
        return None
    record = data.get(getattr(config, "result_key", None))
    if not isinstance(record, dict) or record.get("status") != "ok":
        return None
    value = record.get("value")
    if not isinstance(value, dict) or value.get("calls"):
        return None
    text = value.get("text")
    return text if isinstance(text, str) and text else None
