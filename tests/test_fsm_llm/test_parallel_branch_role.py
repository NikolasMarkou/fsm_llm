"""A role on a ``parallel`` branch with the fields of a ``call`` state's role (gospel 2.10).

A branch applied IN PLACE narrows the name it may apply by the role's ``tools`` and asks the role's
``approval`` in addition to the API's, exactly as a ``call`` state to a tool does
(``settle_primitive``). A branch that is a RUN wears the role through the ``Runner`` (pinned by
``test_parallel_spawned.py``). Before this, a tool branch accepted a role and ignored it: the role
did not narrow and its ``approval`` was never asked (fail open). Each row names the mutant it
kills.
"""

from __future__ import annotations

from typing import Any

from fsm_llm import API, RoleCatalog
from fsm_llm.policy import HumanInTheLoop
from fsm_llm.testing import ScriptedLLM
from fsm_llm.tools import ToolRegistry

CALLS: list[str] = []


def _t() -> str:
    """The tool a branch applies."""
    CALLS.append("t")
    return "ran"


def _other() -> str:
    """A tool the role may apply instead."""
    CALLS.append("other")
    return "other"


def _registry(*, flagged: bool = False) -> ToolRegistry:
    tools = ToolRegistry()
    tools.register_function(_t, name="t", description="t", requires_approval=flagged)
    tools.register_function(_other, name="other", description="other")
    return tools


def _ask(answer: Any) -> HumanInTheLoop:
    return HumanInTheLoop(approval_callback=lambda request: answer)


def _fsm(
    branch: dict[str, Any],
    *,
    roles: dict[str, Any] | None = None,
    second: dict[str, Any] | None = None,
) -> dict[str, Any]:
    branches = [branch] if second is None else [branch, second]
    definition: dict[str, Any] = {
        "name": "P",
        "description": "d",
        "initial_state": "p",
        "states": {
            "p": {
                "id": "p",
                "description": "x",
                "purpose": "p",
                "parallel": {
                    "branches": branches,
                    "on_failure": "f",
                    "result_key": "pr",
                },
                "transitions": [
                    {
                        "target_state": "done",
                        "description": "ok",
                        "priority": 1,
                        "conditions": [
                            {
                                "description": "ok",
                                "requires_context_keys": ["pr"],
                                "logic": {"==": [{"var": "pr.status"}, "ok"]},
                            }
                        ],
                    },
                    {
                        "target_state": "f",
                        "description": "bad",
                        "priority": 2,
                        "conditions": [
                            {
                                "description": "bad",
                                "requires_context_keys": ["pr"],
                                "logic": {
                                    "in": [
                                        {"var": "pr.status"},
                                        ["failed", "aborted"],
                                    ]
                                },
                            }
                        ],
                    },
                ],
            },
            "done": {
                "id": "done",
                "description": "d",
                "purpose": "p",
                "say": "done",
            },
            "f": {"id": "f", "description": "f", "purpose": "p", "say": "f"},
        },
    }
    if roles is not None:
        definition["roles"] = roles
    return definition


def _run(
    definition: dict[str, Any],
    *,
    flagged: bool = False,
    approvals: dict[str, Any] | None = None,
    context: dict[str, Any] | None = None,
) -> tuple[API, str]:
    CALLS.clear()
    tools = _registry(flagged=flagged)
    api = API.from_definition(
        definition,
        llm_interface=ScriptedLLM(default_response="r"),
        tools=tools,
        roles=RoleCatalog({}, tools=tools, approvals=approvals),
    )
    conversation_id, _ = api.start_conversation(context)
    api.run_until_terminal(conversation_id, max_steps=20)
    return api, conversation_id


def _entries(api: API, conversation_id: str) -> list[str | None]:
    record = api.get_data(conversation_id).get("pr", {})
    return [entry.get("reason") for entry in (record.get("value") or [])]


class TestTheRoleNarrowsTheToolABranchApplies:
    def test_an_off_list_tool_is_not_applied(self):
        """Kills: a tool branch whose role is ignored (the tool runs despite the role)."""
        api, cid = _run(
            _fsm({"target": "t", "role": "r"}, roles={"r": {"tools": ["other"]}})
        )
        assert CALLS == []
        assert api.get_current_state(cid) == "f"
        assert _entries(api, cid) == ["unknown_target"]

    def test_the_role_may_list_the_tool(self):
        api, cid = _run(
            _fsm(
                {"target": "t", "role": "r"},
                roles={"r": {"tools": ["t", "other"]}},
            )
        )
        assert CALLS == ["t"]
        assert api.get_current_state(cid) == "done"
        assert _entries(api, cid) == [None]

    def test_a_branch_with_no_role_is_unchanged(self):
        api, cid = _run(_fsm({"target": "t"}))
        assert CALLS == ["t"]
        assert api.get_current_state(cid) == "done"

    def test_a_refused_branch_does_not_stop_the_other(self):
        """Kills: a branch role that fails the whole state instead of its own entry."""
        api, cid = _run(
            _fsm(
                {"target": "t", "role": "r"},
                second={"target": "other"},
                roles={"r": {"tools": ["other"]}},
            )
        )
        assert CALLS == ["other"]  # the role-refused branch ran nothing
        assert _entries(api, cid) == ["unknown_target", None]

    def test_a_role_on_a_map_narrows_every_item(self):
        """Kills: a ``map`` role only honored for the first item, or ignored."""
        definition = _fsm({"target": "t"})
        definition["roles"] = {"r": {"tools": ["other"]}}
        definition["states"]["p"]["parallel"] = {
            "map": {"over": "items", "target": "t", "role": "r"},
            "on_failure": "f",
            "result_key": "pr",
        }
        api, cid = _run(
            definition,
            context={"items": [{"q": 1}, {"q": 2}]},
        )
        assert CALLS == []
        assert api.get_current_state(cid) == "f"
        assert _entries(api, cid) == ["unknown_target", "unknown_target"]


class TestTheRoleAsksItsApproval:
    def test_a_granted_role_approval_runs_the_tool(self):
        approvals = {"human": _ask(True)}
        api, cid = _run(
            _fsm(
                {"target": "t", "role": "r"},
                roles={"r": {"tools": ["t"], "approval": "human"}},
            ),
            flagged=True,
            approvals=approvals,
        )
        assert CALLS == ["t"]
        assert api.get_current_state(cid) == "done"
        assert _entries(api, cid) == [None]

    def test_a_denied_role_approval_runs_nothing(self):
        """Kills: a tool branch that runs a flagged tool without asking the role's approver."""
        approvals = {"human": _ask(False)}
        api, cid = _run(
            _fsm(
                {"target": "t", "role": "r"},
                roles={"r": {"tools": ["t"], "approval": "human"}},
            ),
            flagged=True,
            approvals=approvals,
        )
        assert CALLS == []
        assert api.get_current_state(cid) == "f"
        assert _entries(api, cid) == ["approval_denied"]
