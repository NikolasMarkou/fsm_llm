"""Which procedures may be served: `admission` and the ``allowed_executables`` list.

The G5 policy admits a ``call`` state that names an executable ``allowed_executables`` lists
(the review of 2026-12-18, superseding D-003 of plan 8525c797). `admission` refused every
``supported_in_procedure=False`` kind, so such a compile passed G5 and was then refused at
``compile_review``/``compile_store``: a dead end. These rows pin that a listed ``call`` is
admitted and every other unsupported kind stays refused.
"""

from __future__ import annotations

import copy
from typing import Any

import pytest

from fsm_llm.core.definitions import FSMDefinition
from fsm_llm.synthesis import SynthesisPolicy, run_gates
from fsm_llm.synthesis.procedures import admission
from tests.test_fsm_llm_synthesis.conftest import good_fsm

REFUSED = "completion_unsupported"


def _with_call(target: str, *, on_failure: str = "done") -> dict[str, Any]:
    """`good_fsm` routing `ask` into a `call` state that names *target*.

    The edges read ``call_result.status``: the failure edge to ``on_failure`` (priority 1) passes
    only for ``failed``/``aborted`` and the ok edge (priority 1) only for ``ok``, so exactly one
    passes and the loader's result-edge rule holds. Neither passes before a result exists.
    """
    fsm = copy.deepcopy(good_fsm())
    fsm["states"]["use"] = {
        "id": "use",
        "description": "call the helper",
        "purpose": "call the helper",
        "call": {"target": target, "on_failure": on_failure},
        "transitions": [
            {
                "target_state": on_failure,
                "description": "the call failed",
                "priority": 1,
                "conditions": [
                    {
                        "description": "failed or aborted",
                        "requires_context_keys": ["call_result"],
                        "logic": {
                            "in": [
                                {"var": "call_result.status"},
                                ["failed", "aborted"],
                            ]
                        },
                    }
                ],
            },
            {
                "target_state": "done",
                "description": "the call succeeded",
                "priority": 1,
                "conditions": [
                    {
                        "description": "ok",
                        "requires_context_keys": ["call_result"],
                        "logic": {"==": [{"var": "call_result.status"}, "ok"]},
                    }
                ],
            },
        ],
    }
    fsm["states"]["ask"]["transitions"][0]["target_state"] = "use"
    return fsm


def _admit(data: FSMDefinition, policy: SynthesisPolicy) -> str | None:
    return admission(
        data,
        policy=policy,
        lifecycle="verified",
        min_lifecycle="verified",
        inputs=(),
        return_keys=("answer",),
        approved=True,
    )


def _loaded(data: dict[str, Any], policy: SynthesisPolicy) -> FSMDefinition:
    report = run_gates(data, policy, return_keys=("answer",))
    assert report.definition is not None, report.findings
    assert report.passed, report.findings
    return report.definition


def test_a_call_to_a_listed_executable_is_admitted():
    policy = SynthesisPolicy(allowed_executables=frozenset({"helper"}))
    assert _loaded(_with_call("helper"), policy) is not None
    assert _admit(_loaded(_with_call("helper"), policy), policy) is None


def test_a_call_to_an_unlisted_executable_is_refused():
    policy = SynthesisPolicy(allowed_executables=frozenset({"helper"}))
    # `admission` refuses on the kind check before `verify_stored`, so a raw definition is enough.
    assert _admit(FSMDefinition(**_with_call("other")), policy) == REFUSED


def test_a_call_with_no_target_never_loads():
    """A call with neither target nor choose nor eval is refused by the loader, so `admission`
    never sees it; `_call_targets` still answers ``None`` for the eval form it does see."""
    data = _with_call("helper")
    data["states"]["use"]["call"] = {
        "on_failure": "done"
    }  # no target, no choose, no eval
    with pytest.raises(Exception, match="exactly one of target or choose"):
        FSMDefinition(**data)


def test_a_call_that_evaluates_a_graph_is_refused():
    data = _with_call("helper")
    data["states"]["use"]["call"] = {
        "eval": {"graph": {"var": "g"}, "allow": []},
        "on_failure": "done",
    }
    policy = SynthesisPolicy(allowed_executables=frozenset({"g"}))
    assert _admit(FSMDefinition(**data), policy) == REFUSED


def test_an_llm_state_is_still_refused():
    data = _with_call("helper")
    data["states"]["use"].pop("call")
    data["states"]["use"]["llm"] = {
        "tools": [{"type": "function", "function": {"name": "f"}}]
    }
    assert _admit(FSMDefinition(**data), SynthesisPolicy()) == REFUSED


def test_a_chosen_call_needs_every_target_listed():
    data = _with_call("a")
    data["states"]["ask"]["field_extractions"].append(
        {
            "field_name": "which",
            "field_type": "str",
            "extraction_instructions": "which helper to use",
        }
    )
    data["states"]["use"]["call"] = {
        "choose": {"key": "which", "targets": ["a", "b"], "fallback": "a"},
        "on_failure": "done",
    }
    listed = SynthesisPolicy(allowed_executables=frozenset({"a", "b"}))
    assert _admit(_loaded(data, listed), listed) is None
    partial = SynthesisPolicy(allowed_executables=frozenset({"a"}))
    assert _admit(FSMDefinition(**data), partial) == REFUSED
