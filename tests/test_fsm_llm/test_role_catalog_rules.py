"""The catalog rules of ``check_fsm`` and ``check_executable`` (plan 32019baf, step 8).

Given the facts of a host catalog (an object with ``facts()``, a ``RoleCatalog`` or a plain
mapping of the frozen shape), ``core/verify/roles.py`` judges every role of the table: a
connection, a tool or an approval the host does not have, a flagged tool with no approval (errors),
a tool that no approval gates and an open-world source feeding a side-effecting call (warnings).
With no catalog nothing about the host is judged, so every report is what it was before the
argument existed. Envelope rules: ``requires.tools`` lists every role tool (V3) and a role's text
sits under the V4 text keys. The planted-mutant proofs are in the step log.
"""

from __future__ import annotations

import copy
import json
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from fsm_llm.core.definitions.role import (
    ROLE_APPROVAL_MODE_FLAGGED,
    ROLE_APPROVAL_MODE_NONE,
    ROLE_APPROVAL_MODE_POLICY,
    ROLE_TOOL_NAME_PATTERN,
    Role,
)
from fsm_llm.core.verify.check import (
    _NOT_REPAIRED,
    CheckReport,
    check_executable,
    check_fsm,
)
from fsm_llm.core.verify.executable import load_executable
from fsm_llm.core.verify.roles import catalog_findings, read_facts, role_errors
from fsm_llm.engine.roles import RoleCatalog
from fsm_llm.policy import HumanInTheLoop
from fsm_llm.testing import ScriptedLLM
from fsm_llm.tools import ToolAnnotations, ToolRegistry
from fsm_llm.tools.models import _TOOL_NAME_PATTERN
from tests.test_fsm_llm import kind_corpus as kc

REPO = Path(__file__).resolve().parents[2]

CODES = (
    "role-connection-unknown",
    "role-tool-unknown",
    "role-approval-unknown",
    "role-flagged-tool-no-approval",
    "role-approval-without-tools",
    "role-side-effect-unapproved",
    "role-taint",
)


def _facts(
    connections: tuple[str, ...] = ("fast", "slow"),
    tools: dict[str, tuple[bool, bool | None, bool | None]] | None = None,
    approvals: dict[str, str] | None = None,
) -> dict[str, Any]:
    """The frozen facts shape; a tool is ``(requires_approval, read_only, open_world)``."""
    return {
        "connections": list(connections),
        "tools": {
            name: {
                "requires_approval": flags[0],
                "read_only": flags[1],
                "open_world": flags[2],
            }
            for name, flags in (tools or {}).items()
        },
        "approvals": dict(approvals or {}),
    }


# reader, sender (side-effecting, no flag), flagged (requires approval), guess (unannotated),
# web (an open-world source that only reads)
TOOLS = {
    "reader": (False, True, False),
    "sender": (False, False, False),
    "flagged": (True, False, False),
    "guess": (False, None, None),
    "web": (False, True, True),
}
APPROVALS = {
    "asks": ROLE_APPROVAL_MODE_FLAGGED,
    "policy": ROLE_APPROVAL_MODE_POLICY,
    "inert": ROLE_APPROVAL_MODE_NONE,
}


def _catalog_facts() -> dict[str, Any]:
    return _facts(tools=TOOLS, approvals=APPROVALS)


def _go(target: str, **extra: Any) -> dict[str, Any]:
    return {"target_state": target, "description": f"to {target}", **extra}


def _failed_edge() -> dict[str, Any]:
    return _go(
        "end",
        conditions=[
            {
                "description": "failed or aborted",
                "requires_context_keys": ["call_result"],
                "logic": {"in": [{"var": "call_result.status"}, ["failed", "aborted"]]},
            }
        ],
    )


def _ok_edge(target: str) -> dict[str, Any]:
    return _go(
        target,
        priority=200,
        conditions=[
            {
                "description": "ok",
                "requires_context_keys": ["call_result"],
                "logic": {"==": [{"var": "call_result.status"}, "ok"]},
            }
        ],
    )


def _call(
    sid: str,
    nxt: str | None = None,
    *,
    role: str | None = None,
    inputs: tuple[str, ...] = (),
    returns: dict[str, str] | None = None,
) -> dict[str, Any]:
    state: dict[str, Any] = {
        "id": sid,
        "description": f"{sid} state",
        "purpose": f"{sid} purpose",
        "call": {
            "target": "reasoning.analytical",
            "on_failure": "end",
            "inputs": list(inputs),
            "returns": returns or {},
        },
        "transitions": [_failed_edge(), *([_ok_edge(nxt)] if nxt else [])],
    }
    if role:
        state["role"] = role
    return state


def _fsm(
    roles: dict[str, Any] | None = None, **states: dict[str, Any]
) -> dict[str, Any]:
    """``start`` (a conversation state) -> ``end``, plus the given states; a call state is
    reached through the edge ``start`` -> the first of them."""
    first = next(iter(states), "end")
    body: dict[str, Any] = {
        "name": "Rules",
        "description": "d",
        "initial_state": "start",
        "states": {
            "start": {
                "id": "start",
                "description": "start",
                "purpose": "p",
                "response_instructions": "Say hi",
                "transitions": [_go(first)],
            },
            **states,
            "end": {
                "id": "end",
                "description": "end",
                "purpose": "p",
                "response_instructions": "Bye",
            },
        },
    }
    if roles is not None:
        body["roles"] = roles
    return body


def _one_role(**role: Any) -> dict[str, Any]:
    """A definition with one call state wearing the role ``r``."""
    return _fsm({"r": role}, work=_call("work", role="r"))


def _role_findings(report: CheckReport, *codes: str):
    return [f for f in report.findings if f.code in (codes or CODES)]


def _run(body: dict[str, Any], facts: Any = None, **kw: Any) -> CheckReport:
    return check_fsm(body, catalog=_catalog_facts() if facts is None else facts, **kw)


def _codes(report: CheckReport) -> list[str]:
    return [f.code for f in _role_findings(report)]


class TestFactsReader:
    def test_a_mapping_an_object_with_facts_and_a_real_catalog_read_the_same(self):
        registry = ToolRegistry()
        registry.register_function(
            lambda **_: "ok",
            name="reader",
            description="reads",
            parameter_schema={},
            annotations=ToolAnnotations(read_only=True),
        )
        catalog = RoleCatalog(
            {"fast": ScriptedLLM(["x"])},
            tools=registry,
            approvals={"asks": HumanInTheLoop(approval_callback=lambda r: True)},
        )
        as_dict = catalog.facts()

        by_catalog = read_facts(catalog)
        assert by_catalog == read_facts(as_dict)
        assert by_catalog == read_facts(SimpleNamespace(facts=lambda: as_dict))
        assert by_catalog.connections == ("fast",)
        assert by_catalog.approvals == {"asks": "flagged"}
        assert by_catalog.tools["reader"].read_only is True
        assert by_catalog.tools["reader"].open_world is None

    def test_what_it_returned_is_read_again_as_an_equal_value(self):
        # not the same object: a RoleFacts is public and hand-buildable, so it is validated
        # again on every read (test_role_facts.py proves a malformed one is refused)
        once = read_facts(_catalog_facts())
        again = read_facts(once)
        assert again == once and again.facts() == once.facts()

    @pytest.mark.parametrize("key", ["connections", "tools", "approvals"])
    def test_a_missing_top_level_key_is_refused_and_named(self, key):
        facts = _catalog_facts()
        del facts[key]
        with pytest.raises(ValueError, match=key):
            read_facts(facts)
        with pytest.raises(ValueError, match=key):
            check_fsm(_one_role(), catalog=facts)

    def test_an_unknown_top_level_key_is_refused_not_ignored(self):
        with pytest.raises(ValueError, match="'prompts'"):
            read_facts({**_catalog_facts(), "prompts": []})

    @pytest.mark.parametrize(
        ("mutate", "needle"),
        [
            (lambda f: f.update(connections="fast"), "connections"),
            (lambda f: f.update(connections=[1]), "connections"),
            (lambda f: f.update(tools=[]), "tools"),
            (lambda f: f.update(approvals=[]), "approvals"),
            (lambda f: f["tools"]["reader"].pop("open_world"), "open_world"),
            (lambda f: f["tools"]["reader"].update(extra=True), "extra"),
            (lambda f: f["tools"]["reader"].update(read_only="yes"), "read_only"),
            (lambda f: f["tools"]["reader"].update(requires_approval=None), "requires"),
            (lambda f: f["tools"].update(bad=True), "tools"),
            (lambda f: f["approvals"].update(odd="all"), "odd"),
        ],
    )
    def test_a_malformed_part_is_refused_and_named(self, mutate, needle):
        facts = _catalog_facts()
        mutate(facts)
        with pytest.raises(ValueError, match=needle):
            read_facts(facts)

    @pytest.mark.parametrize("source", [None, 3, "facts", object()])
    def test_a_source_with_no_facts_is_refused(self, source):
        with pytest.raises(ValueError, match="facts"):
            read_facts(source)

    def test_facts_that_are_not_a_mapping_are_refused(self):
        with pytest.raises(ValueError, match="mapping"):
            read_facts(SimpleNamespace(facts=lambda: ["x"]))

    def test_a_malformed_catalog_raises_before_the_document_is_looked_at(self):
        # a host bug, never a defect of the document: even a non-object reaches it first
        with pytest.raises(ValueError):
            check_fsm("not an object", catalog={"connections": []})
        with pytest.raises(ValueError):
            check_executable("not a document", catalog={})


class TestUnknownNames:
    def test_an_unknown_connection_is_an_error_that_names_it_and_lists_the_catalog(
        self,
    ):
        report = _run(_one_role(model="ghost"))
        (finding,) = _role_findings(report, "role-connection-unknown")
        assert finding.severity == "error" and finding.state == ""
        assert "role 'r'" in finding.message and "'ghost'" in finding.message
        assert "'fast'" in finding.fix and "'slow'" in finding.fix
        assert report.is_valid is False
        assert any("ghost" in e for e in report.errors)

    def test_a_known_connection_is_quiet(self):
        assert _codes(_run(_one_role(model="fast"))) == []

    def test_an_unknown_tool_is_an_error_once_per_tool(self):
        report = _run(_one_role(tools=["reader", "nope", "also_nope"]))
        found = _role_findings(report, "role-tool-unknown")
        assert [("'nope'" in f.message, "'also_nope'" in f.message) for f in found] == [
            (True, False),
            (False, True),
        ]
        assert all(f.severity == "error" for f in found)
        assert "'reader'" in found[0].fix  # the catalog's tools are listed

    def test_known_tools_and_an_empty_list_are_quiet(self):
        assert _codes(_run(_one_role(tools=["reader"]))) == []
        assert _codes(_run(_one_role(tools=[]))) == []

    def test_an_unknown_approval_is_an_error_and_its_tools_cover_is_not_judged(self):
        report = _run(_one_role(approval="ghost", tools=["flagged", "sender"]))
        assert _codes(report) == ["role-approval-unknown"]
        (finding,) = _role_findings(report)
        assert finding.severity == "error" and "'ghost'" in finding.message
        assert "'asks'" in finding.fix

    def test_a_known_approval_with_a_tool_list_is_quiet(self):
        assert _codes(_run(_one_role(approval="asks", tools=["reader"]))) == []
        assert _codes(_run(_one_role(approval="asks", tools=[]))) == []

    def test_an_approval_with_no_tool_list_is_an_error_with_a_plain_fix(self):
        """A-02: the approval would replace the host's own gate on the host's whole registry.
        Kills: the rule dropped (the finding list is empty on the parent)."""
        report = _run(_one_role(approval="policy"))
        assert _codes(report) == ["role-approval-without-tools"]
        (finding,) = _role_findings(report)
        assert finding.severity == "error" and finding.role == "r"
        assert finding.subject == "policy" and "'policy'" in finding.message
        assert "tools" in finding.fix and "remove approval" in finding.fix
        assert report.is_valid is False
        assert "role-approval-without-tools" in report.repair_text()

    def test_an_unknown_approval_is_said_once_not_twice(self):
        assert _codes(_run(_one_role(approval="ghost"))) == ["role-approval-unknown"]

    def test_the_run_time_rule_is_the_same_one(self):
        """``role_errors`` (read again at Pass 1 and settle) carries the rule too."""
        from fsm_llm.core.definitions import Role
        from fsm_llm.core.verify.roles import role_errors

        errors = role_errors("r", Role(approval="asks"), _catalog_facts())
        assert [e.code for e in errors] == ["role-approval-without-tools"]
        assert role_errors("r", Role(approval="asks", tools=[]), _catalog_facts()) == []

    def test_an_empty_catalog_refuses_every_name(self):
        report = _run(
            _one_role(model="fast", tools=["reader"], approval="asks"),
            _facts(connections=()),
        )
        assert _codes(report) == [
            "role-connection-unknown",
            "role-approval-unknown",
            "role-tool-unknown",
        ]
        assert "none" in _role_findings(report, "role-connection-unknown")[0].fix

    def test_a_role_no_state_names_is_judged_too(self):
        body = _fsm({"idle": {"model": "ghost"}})
        report = _run(body)
        assert _codes(report) == ["role-connection-unknown"]
        assert [f.code for f in report.findings if f.code == "unused-role"] == [
            "unused-role"
        ]

    def test_a_role_on_a_conversation_state_is_judged_by_its_model(self):
        body = _fsm({"voice": {"persona": "p", "model": "ghost"}})
        body["states"]["end"]["role"] = "voice"
        assert _codes(_run(body)) == ["role-connection-unknown"]


class TestFlaggedToolNoApproval:
    def test_a_flagged_tool_and_no_approval_is_an_error(self):
        report = _run(_one_role(tools=["flagged"]))
        (finding,) = _role_findings(report)
        assert finding.code == "role-flagged-tool-no-approval"
        assert finding.severity == "error" and finding.state == ""
        assert "requires approval" in finding.message
        assert "names no approval" in finding.message
        assert report.is_valid is False
        assert "'asks'" in finding.fix and "'policy'" in finding.fix
        assert (
            "'inert'" not in finding.fix
        )  # an approval that approves nothing is no fix

    def test_an_approval_of_mode_none_covers_nothing(self):
        report = _run(_one_role(tools=["flagged"], approval="inert"))
        (finding,) = _role_findings(report)
        assert finding.code == "role-flagged-tool-no-approval"
        assert "mode none" in finding.message

    def test_a_flagged_approval_covers_it(self):
        assert _codes(_run(_one_role(tools=["flagged"], approval="asks"))) == []

    def test_a_policy_is_host_decided_and_is_no_error(self):
        report = _run(_one_role(tools=["flagged"], approval="policy"))
        assert [f.code for f in _role_findings(report)] == [
            "role-side-effect-unapproved"
        ]
        assert report.is_valid is True

    def test_a_read_only_flagged_tool_still_needs_an_approval(self):
        facts = _facts(tools={"audit": (True, True, False)}, approvals=APPROVALS)
        report = _run(_one_role(tools=["audit"]), facts)
        assert _codes(report) == ["role-flagged-tool-no-approval"]

    def test_the_tool_is_said_once_not_as_an_error_and_a_warning(self):
        report = _run(_one_role(tools=["flagged"]))
        assert _codes(report) == ["role-flagged-tool-no-approval"]

    def test_it_is_repaired_with_a_defanged_line_carrying_the_fix(self):
        report = _run(_one_role(tools=["flagged"]))
        assert report.needs_repair is True
        (line,) = report.repair_text().splitlines()
        assert line.startswith("role-flagged-tool-no-approval []: role 'r' holds tool")
        assert "set approval to a catalog approval" in line


class TestRoleErrors:
    """``role_errors`` is the one-role, error-only view of ``_role_findings`` that the run-time
    check of a delegated role call reads (plan 32019baf step 16): the same rules and the same
    order as ``catalog_findings``, so ``API(roles=)`` and the run cannot disagree."""

    def test_it_returns_only_the_errors_of_the_one_role_in_the_rule_order(self):
        role = Role(model="ghost", tools=["flagged", "sender"], approval="inert")
        errors = role_errors("r", role, _catalog_facts())
        assert [f.code for f in errors] == [
            "role-connection-unknown",
            "role-flagged-tool-no-approval",
        ]
        assert all(f.severity == "error" for f in errors)
        assert all(f.role == "r" for f in errors)

    def test_it_agrees_with_catalog_findings_on_the_errors(self):
        body = _one_role(model="ghost", tools=["flagged", "nope"])
        report = _run(body, _catalog_facts())
        expected = [f.code for f in _role_findings(report) if f.severity == "error"]
        role = Role(**body["roles"]["r"])
        assert [f.code for f in role_errors("r", role, _catalog_facts())] == expected

    def test_a_clean_role_has_none_and_a_warning_is_not_an_error(self):
        assert role_errors("r", Role(tools=["reader"]), _catalog_facts()) == []
        assert role_errors("r", Role(tools=["sender"]), _catalog_facts()) == []

    def test_malformed_facts_raise_value_error(self):
        with pytest.raises(ValueError):
            role_errors("r", Role(tools=["reader"]), {"connections": []})


class TestSideEffectUnapproved:
    def test_a_side_effecting_tool_with_no_approval_is_a_warning(self):
        report = _run(_one_role(tools=["sender"]))
        (finding,) = _role_findings(report)
        assert finding.code == "role-side-effect-unapproved"
        assert finding.severity == "warning" and finding.state == ""
        assert "side-effecting" in finding.message
        assert "no approval gates it" in finding.message
        assert report.is_valid is True and report.errors == []

    def test_a_read_only_tool_is_quiet(self):
        assert _codes(_run(_one_role(tools=["reader", "web"]))) == []

    def test_an_unannotated_tool_is_worded_as_unannotated_not_as_side_effecting(self):
        (finding,) = _role_findings(_run(_one_role(tools=["guess"])))
        assert finding.code == "role-side-effect-unapproved"
        assert "unannotated" in finding.message
        assert "side-effecting" not in finding.message
        assert "annotate it read_only" in finding.fix

    def test_a_flagged_approval_asks_only_for_the_tools_that_require_approval(self):
        # `sender` carries no flag: the approval would never be asked about it
        (finding,) = _role_findings(_run(_one_role(tools=["sender"], approval="asks")))
        assert finding.code == "role-side-effect-unapproved"
        assert "asks only for tools that require approval" in finding.message

    def test_a_policy_approval_is_reported_as_host_decided_never_as_cover(self):
        (finding,) = _role_findings(
            _run(_one_role(tools=["sender"], approval="policy"))
        )
        assert finding.code == "role-side-effect-unapproved"
        assert "host-decided" in finding.message
        assert "cannot prove" in finding.message

    def test_an_approval_of_mode_none_gates_nothing(self):
        (finding,) = _role_findings(_run(_one_role(tools=["sender"], approval="inert")))
        assert finding.code == "role-side-effect-unapproved"
        assert "mode none" in finding.message

    def test_a_read_only_tool_under_any_approval_is_quiet(self):
        for approval in (None, *APPROVALS):
            assert _codes(_run(_one_role(tools=["reader"], approval=approval))) == []

    def test_it_is_repaired_and_the_fix_names_the_two_ways_out(self):
        report = _run(_one_role(tools=["sender"]))
        assert report.needs_repair is True
        (line,) = report.repair_text().splitlines()
        assert "name an approval for the role" in line
        assert "remove 'sender' from tools" in line

    def test_identical_findings_collapse(self):
        role = SimpleNamespace(model=None, approval=None, tools=["sender", "sender"])
        definition = SimpleNamespace(roles={"r": role}, states={})
        assert len(catalog_findings(definition, _catalog_facts())) == 1

    def test_the_same_tool_in_two_roles_is_one_finding_per_role(self):
        body = _fsm(
            {"one": {"tools": ["sender"]}, "two": {"tools": ["sender"]}},
            a=_call("a", "b", role="one"),
            b=_call("b", role="two"),
        )
        found = _role_findings(_run(body), "role-side-effect-unapproved")
        assert [("'one'" in f.message, "'two'" in f.message) for f in found] == [
            (True, False),
            (False, True),
        ]


class TestTaint:
    """An open-world source feeding a side-effecting call over a DIRECT edge (a named limit)."""

    @staticmethod
    def _chain(
        *,
        source_tools=("web",),
        sink_tools=("sender",),
        returns: dict[str, str] | None = None,
        inputs=("found",),
        hops: int = 0,
        approval: str | None = None,
    ) -> dict[str, Any]:
        returns = {"found": "answer"} if returns is None else returns
        names = ["fetch", *[f"hop{i}" for i in range(hops)], "act"]
        states = {}
        for i, sid in enumerate(names):
            nxt = names[i + 1] if i + 1 < len(names) else None
            states[sid] = _call(
                sid,
                nxt,
                role={"fetch": "src", "act": "sink"}.get(sid),
                inputs=inputs if sid == "act" else (),
                returns=returns if sid == "fetch" else {},
            )
        sink: dict[str, Any] = {"tools": list(sink_tools)}
        if approval:
            sink["approval"] = approval
        return _fsm({"src": {"tools": list(source_tools)}, "sink": sink}, **states)

    def test_a_direct_edge_from_an_open_world_source_to_a_side_effecting_call_fires(
        self,
    ):
        report = _run(self._chain())
        (finding,) = _role_findings(report, "role-taint")
        assert finding.severity == "warning"
        assert finding.state == "act"  # the state that takes the key
        assert "'fetch'" in finding.message and "'act'" in finding.message
        assert "'found'" in finding.message and "'web'" in finding.message
        assert "'sender'" in finding.message
        assert "direct edges only" in finding.message  # the named limit is stated
        assert report.is_valid is True

    def test_the_fix_names_what_clears_the_warning_and_each_of_those_clears_it(self):
        """Step 39.9 (C-05): the fix once told the user to put an approval on the sink role, which
        the rule never reads; every step the fix names now makes the warning go."""
        (finding,) = _role_findings(_run(self._chain()), "role-taint")
        assert "approval that asks" not in finding.fix
        assert "does not clear this note" in finding.fix  # said plainly, as the rule is
        assert "do not hand 'found'" in finding.fix
        assert "remove 'sender' from the tools of its role" in finding.fix
        # 1. stop handing the key
        assert _role_findings(_run(self._chain(inputs=())), "role-taint") == []
        # 2. remove the tool from the role (an empty tools list holds nothing)
        assert _role_findings(_run(self._chain(sink_tools=())), "role-taint") == []
        # 3. the host annotates a tool that only reads (named for an unannotated tool only)
        (guess,) = _role_findings(
            _run(self._chain(sink_tools=("guess",))), "role-taint"
        )
        assert "annotate it read_only in the host registry" in guess.fix
        assert (
            "annotate" not in finding.fix
        )  # sender is known side-effecting: no such hint
        annotated = _catalog_facts()
        annotated["tools"]["guess"]["read_only"] = True
        assert (
            _role_findings(
                _run(self._chain(sink_tools=("guess",)), annotated), "role-taint"
            )
            == []
        )

    def test_the_fix_names_every_acting_tool_so_one_pass_clears_the_warning(self):
        # R2-04: it named only the first tool, and the warning came back for the next
        (finding,) = _role_findings(
            _run(self._chain(sink_tools=("sender", "guess"))), "role-taint"
        )
        assert "remove 'sender', 'guess' from the tools of its role" in finding.fix
        assert "tool 'sender'" in finding.message and "tool 'guess'" in finding.message
        assert "if 'guess' only reads" in finding.fix
        assert _role_findings(_run(self._chain(sink_tools=())), "role-taint") == []

    def test_a_two_hop_chain_is_not_followed(self):
        report = _run(self._chain(hops=1))
        assert _role_findings(report, "role-taint") == []

    def test_no_open_world_tool_no_finding(self):
        assert (
            _role_findings(_run(self._chain(source_tools=("reader",))), "role-taint")
            == []
        )

    def test_a_read_only_sink_no_finding(self):
        assert (
            _role_findings(_run(self._chain(sink_tools=("reader",))), "role-taint")
            == []
        )

    def test_a_key_the_sink_does_not_take_no_finding(self):
        report = _run(self._chain(inputs=("other",)))
        assert _role_findings(report, "role-taint") == []

    def test_an_unannotated_sink_fires_and_is_worded_as_unannotated(self):
        (finding,) = _role_findings(
            _run(self._chain(sink_tools=("guess",))), "role-taint"
        )
        assert "unannotated" in finding.message

    def test_an_approval_on_the_sink_does_not_silence_it(self):
        report = _run(self._chain(approval="asks", sink_tools=("flagged",)))
        assert [f.code for f in _role_findings(report)] == ["role-taint"]

    def test_the_state_order_is_the_edge_not_the_table_position(self):
        # the sink listed BEFORE the source in the table still fires: the edge decides
        body = self._chain()
        states = body["states"]
        body["states"] = {
            "start": states["start"],
            "act": states["act"],
            "fetch": states["fetch"],
            "end": states["end"],
        }
        assert len(_role_findings(_run(body), "role-taint")) == 1

    def test_it_is_a_note_never_sent_to_a_repair_round(self):
        assert "role-taint" in _NOT_REPAIRED
        report = _run(self._chain())
        only = CheckReport("N", tuple(_role_findings(report, "role-taint")))
        assert only.needs_repair is False and only.repair_text() == ""
        assert "role-taint" not in report.repair_text()
        assert "role-taint" not in "".join(report.errors)

    def test_a_source_that_returns_nothing_no_finding(self):
        assert _role_findings(_run(self._chain(returns={})), "role-taint") == []

    def test_a_catalog_that_does_not_know_the_tool_no_finding(self):
        # an unknown tool is the error of its own code, never a taint source
        report = _run(self._chain(source_tools=("ghost",)))
        assert "role-tool-unknown" in _codes(report)
        assert "role-taint" not in _codes(report)


class TestNoCatalogChangesNothing:
    def _bodies(self) -> list[dict[str, Any]]:
        return [
            _one_role(model="ghost", approval="ghost", tools=["nope", "flagged"]),
            _one_role(tools=["sender"]),
            TestTaint._chain(),
            _fsm(),
            _fsm({}),
        ]

    @staticmethod
    def _shape(report: CheckReport):
        return (
            report.as_dict(),
            report.as_verdict(),
            report.repair_text(),
            [(f.severity, f.code, f.state, f.message, f.fix) for f in report.findings],
        )

    def test_no_catalog_emits_no_catalog_finding_whatever_the_roles_name(self):
        for body in self._bodies():
            report = check_fsm(body)
            assert _role_findings(report) == []
            assert self._shape(report) == self._shape(check_fsm(body, catalog=None))

    def test_a_catalog_adds_findings_and_moves_none_of_the_others(self):
        for body in self._bodies():
            plain = check_fsm(body)
            judged = _run(body)
            assert [f for f in judged.findings if f.code not in CODES] == list(
                plain.findings
            )

    def test_a_zero_role_definition_is_byte_identical_with_a_catalog(self):
        for body in self._bodies()[3:]:
            assert self._shape(_run(body)) == self._shape(check_fsm(body))
            assert self._shape(_run(body, _facts())) == self._shape(check_fsm(body))

    def test_every_shipped_fsm_is_byte_identical_with_a_catalog(self):
        seen = 0
        for path in sorted(
            [*REPO.glob("examples/**/*.json"), *REPO.glob("tests/fixtures/**/*.json")]
        ):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except ValueError:
                continue
            if not (
                isinstance(data, dict) and "states" in data and "initial_state" in data
            ):
                continue
            if data.get("roles"):
                continue
            seen += 1
            a, b = check_fsm(data), check_fsm(data, catalog=_catalog_facts())
            assert self._shape(a)[2:] == self._shape(b)[2:], path
            assert [f for f in a.findings] == [f for f in b.findings], path
        assert seen >= 20

    def test_a_definition_the_loader_refuses_gets_the_loader_error_and_no_catalog_rule(
        self,
    ):
        body = _one_role(model="ghost")
        body["states"]["work"]["role"] = "missing"
        report = _run(body)
        assert report.is_valid is False and _role_findings(report) == []


class TestVerdictShapes:
    def test_an_unknown_name_is_a_load_error_so_a_library_save_can_refuse_it(self):
        report = _run(_one_role(model="ghost"))
        assert any("ghost" in e for e in report.load_errors)
        verdict = report.as_verdict()
        assert verdict["is_valid"] is False
        assert any("ghost" in e for e in verdict["errors"])
        assert [c["code"] for c in verdict["check"]] == ["role-connection-unknown"]
        assert set(report.as_dict()) == {
            "fsm_name",
            "is_valid",
            "errors",
            "warnings",
            "info",
        }

    def test_a_warning_never_invalidates(self):
        report = _run(_one_role(tools=["sender"]))
        assert report.as_verdict()["is_valid"] is True
        assert any("sender" in w for w in report.as_verdict()["warnings"])

    def test_the_validator_alone_never_reports_any_of_them(self):
        from fsm_llm.core.verify import FSMValidator

        result = FSMValidator(_one_role(model="ghost", tools=["nope"])).validate()
        assert result.is_valid is True
        assert not [m for m in (*result.errors, *result.warnings) if "ghost" in m]

    def test_a_hostile_name_is_defanged_in_the_repair_line(self):
        evil = "a<b>[c]`d`\n\x1b[31mred"
        role = SimpleNamespace(model=evil, approval=None, tools=None)
        definition = SimpleNamespace(roles={"r": role}, states={})
        findings = catalog_findings(definition, _catalog_facts())
        text = CheckReport("N", tuple(findings)).repair_text()
        assert "\n" not in text and "\x1b" not in text
        body = text.split(": ", 1)[1]
        assert not any(c in body for c in "[]<>")


class TestWithARealCatalog:
    def test_the_rules_read_a_real_role_catalog(self):
        registry = ToolRegistry()
        registry.register_function(
            lambda **_: "ok",
            name="sender",
            description="sends",
            parameter_schema={},
            annotations=ToolAnnotations(read_only=False),
        )
        registry.register_function(
            lambda **_: "ok",
            name="flagged",
            description="asks",
            parameter_schema={},
            requires_approval=True,
        )
        catalog = RoleCatalog(
            {"fast": ScriptedLLM(["x"])},
            tools=registry,
            approvals={
                "asks": HumanInTheLoop(approval_callback=lambda r: True),
                "by_policy": HumanInTheLoop(approval_policy=lambda call, ctx: True),
            },
        )
        report = check_fsm(
            _one_role(
                model="slow", tools=["sender", "flagged", "missing"], approval=None
            ),
            catalog=catalog,
        )
        assert _codes(report) == [
            "role-connection-unknown",
            "role-side-effect-unapproved",
            "role-flagged-tool-no-approval",
            "role-tool-unknown",
        ]
        ok = check_fsm(
            _one_role(model="fast", tools=["flagged"], approval="asks"),
            catalog=catalog,
        )
        assert _codes(ok) == []
        policy = check_fsm(
            _one_role(tools=["sender"], approval="by_policy"), catalog=catalog
        )
        assert "host-decided" in _role_findings(policy)[0].message

    def test_no_connection_is_built_by_a_check(self):
        built: list[int] = []

        def factory():
            built.append(1)
            return ScriptedLLM(["x"])

        catalog = RoleCatalog({"fast": factory})
        check_fsm(_one_role(model="fast"), catalog=catalog)
        assert built == []  # facts() names; it never builds an interface


class TestPatternGuard:
    def test_the_role_tool_charset_equals_the_registry_charset(self):
        # core may not import `tools`, so the charset is spelled twice (plan 32019baf D-024):
        # this test is what keeps the two from drifting
        # the registry matches with `fullmatch` and so does `Role`; only the anchors differ
        bare = ROLE_TOOL_NAME_PATTERN.removeprefix("^").removesuffix("$")
        assert bare == _TOOL_NAME_PATTERN.pattern
        assert _TOOL_NAME_PATTERN.fullmatch("a-b_9") and re.fullmatch(
            ROLE_TOOL_NAME_PATTERN, "a-b_9"
        )


def _doc(fsm: dict[str, Any], **header: Any) -> dict[str, Any]:
    return {
        "schema": "fsm-llm/executable",
        "kind": "fsm",
        "id": "mini",
        "body": {"fsm": fsm},
        **header,
    }


def _exec_fsm(roles: dict[str, Any]) -> dict[str, Any]:
    fsm = kc._fsm(
        "Mini", "a", kc._state("a", transitions=[kc._go("b")], role="r"), kc._state("b")
    )
    fsm["roles"] = roles
    return fsm


class TestEnvelopeRequiresToolsCoversRoleTools:
    """V3: a role that holds a tool needs it in ``requires.tools``, every origin."""

    # a conversation state takes no tools, so a role with tools sits on a call state
    @staticmethod
    def _body(tools: list[str]) -> dict[str, Any]:
        body = _fsm({"r": {"tools": tools}}, work=_call("work", role="r"))
        return body

    def test_an_unlisted_role_tool_is_a_names_error_for_an_operator(self):
        envelope, result = load_executable(_doc(self._body(["search", "mail"])))
        assert envelope is None
        lines = [e for e in result.errors if e.startswith("[names]")]
        assert lines == [
            "[names] role tools 'mail', 'search' are not in requires.tools"
        ]

    def test_listing_them_loads(self):
        envelope, result = load_executable(
            _doc(self._body(["search", "mail"]), requires={"tools": ["search", "mail"]})
        )
        assert envelope is not None and result.is_valid, result.errors

    def test_a_partial_list_names_the_missing_one(self):
        _, result = load_executable(
            _doc(self._body(["search", "mail"]), requires={"tools": ["search"]})
        )
        assert [e for e in result.errors if e.startswith("[names]")] == [
            "[names] role tools 'mail' are not in requires.tools"
        ]

    def test_a_role_with_no_tools_and_a_roleless_body_are_unchanged(self):
        for fsm in (self._body([]), _fsm()):
            envelope, result = load_executable(_doc(fsm))
            assert envelope is not None and result.is_valid, result.errors

    def test_a_completion_tool_and_a_role_tool_are_judged_apart(self):
        body = _fsm({"r": {"tools": ["mail"]}}, work=_call("work", role="r"))
        _, result = load_executable(_doc(body, requires={"tools": ["mail"]}))
        assert result.is_valid, result.errors

    def test_it_holds_through_check_executable(self):
        report = check_executable(_doc(self._body(["mail"])), origin="operator")
        assert [f.code for f in report.findings if f.code == "names"] == ["names"]
        assert report.is_valid is False


class TestEnvelopeRoleTextIsUnderTheTextKeys:
    """V4: a role's ``persona`` and ``instructions`` are text a model reads, so a caller input
    or a free-text hole may not put text there; the keys are the ones the scan already has."""

    @staticmethod
    def _pattern() -> dict[str, Any]:
        from tests.test_fsm_llm.test_pattern_verify import _doc as pattern_doc

        doc = pattern_doc()
        doc["body"]["options_schema"]["properties"]["text"] = {"type": "string"}
        doc["body"]["options"]["text"] = "hello"
        return doc

    @pytest.mark.parametrize("key", ["persona", "instructions"])
    def test_a_free_text_hole_in_a_role_is_refused(self, key):
        doc = self._pattern()
        doc["body"]["fsm"]["roles"] = {"r": {key: {"$hole": "text"}}}
        envelope, result = load_executable(doc, resolver=lambda c, n: True)
        assert envelope is None
        lines = [e for e in result.errors if e.startswith("[inputs]")]
        assert len(lines) == 1 and f"sits under {key!r} in fsm" in lines[0], lines

    def test_a_declared_variable_may_stand_in_role_text(self):
        doc = self._pattern()
        doc["body"]["fsm"]["roles"] = {"r": {"persona": "A {{tone}} writer"}}
        envelope, result = load_executable(doc, resolver=lambda c, n: True)
        assert envelope is not None and result.is_valid, result.errors

    @pytest.mark.parametrize("key", ["persona", "instructions"])
    def test_a_caller_input_in_role_text_is_refused_in_an_fsm_body(self, key):
        fsm = _exec_fsm({"r": {key: "Work on {{task}}"}})
        envelope, result = load_executable(
            _doc(fsm, contract={"inputs": ["task"]}), origin="operator"
        )
        assert envelope is None
        assert any(
            e.startswith("[inputs]") and "{{task}}" in e and "caller input" in e
            for e in result.errors
        ), result.errors


class TestCheckExecutableCatalog:
    @staticmethod
    def _doc(**role: Any) -> dict[str, Any]:
        body = _fsm({"r": role}, work=_call("work", role="r"))
        return _doc(body, requires={"tools": list(role.get("tools") or [])})

    def test_given_a_catalog_the_roles_of_the_body_are_judged(self):
        report = check_executable(
            self._doc(model="ghost", tools=["flagged"]),
            origin="operator",
            catalog=_catalog_facts(),
        )
        found = [f for f in report.findings if f.code in CODES]
        assert [f.code for f in found] == [
            "role-connection-unknown",
            "role-flagged-tool-no-approval",
        ]
        assert report.is_valid is False

    def test_with_no_catalog_nothing_is_added(self):
        doc = self._doc(model="ghost", tools=["flagged"])
        plain = check_executable(doc, origin="operator")
        same = check_executable(doc, origin="operator", catalog=None)
        assert plain.findings == same.findings
        assert not [f for f in plain.findings if f.code in CODES]

    def test_the_unused_role_rule_is_not_run_on_a_body(self):
        body = _fsm({"idle": {"model": "ghost"}})
        report = check_executable(
            _doc(body), origin="operator", catalog=_catalog_facts()
        )
        assert [f.code for f in report.findings if f.code.startswith("role-")] == [
            "role-connection-unknown"
        ]
        assert "unused-role" not in [f.code for f in report.findings]

    def test_a_document_that_does_not_load_gets_no_catalog_finding(self):
        report = check_executable(
            {"kind": "fsm"}, origin="operator", catalog=_catalog_facts()
        )
        assert not [f for f in report.findings if f.code in CODES]

    def test_a_workflow_has_no_roles_to_judge(self):
        from tests.test_fsm_llm_meta.test_design_suggest import _workflow

        doc = _workflow()
        a = check_executable(doc, origin="operator")
        b = check_executable(doc, origin="operator", catalog=_catalog_facts())
        assert a.findings == b.findings

    def test_a_model_written_roles_table_is_still_refused_and_never_judged(self):
        body = _fsm({"r": {"model": "ghost"}}, work=_call("work", role="r"))
        report = check_executable(
            _doc(body), origin="model", allow={}, catalog=_catalog_facts()
        )
        assert report.is_valid is False
        assert not [f for f in report.findings if f.code in CODES]

    def test_the_given_document_is_not_changed(self):
        doc = self._doc(model="ghost")
        before = copy.deepcopy(doc)
        check_executable(doc, origin="operator", catalog=_catalog_facts())
        assert doc == before
