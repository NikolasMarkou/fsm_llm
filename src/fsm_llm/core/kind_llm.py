"""The ``llm`` kind's hooks: the lint of its raw state, its result-key and declared-tool
readers and its state check.

A leaf core module beside ``kind_call``: standard library only, never logs, imports nothing
from ``fsm_llm``. ``state_kinds`` builds the ``LLM`` spec from these hooks; the contract of
each (``lint_raw``, ``raw_result_key``, ``declared_tools``, ``raw_declared_tools``,
``check_state``) is in its module docstring.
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
