"""The instances of ``reflexion`` are pinned: the file is a preset over ``react`` and its graph is a variant.

Each case builds the FSM a run (or a preview, or a preset over it) instantiates and compares the
``definition_digest`` of the loaded definition, the 64 hex characters ``fsm_id`` is cut from, with
the value recorded when ``reflexion.json`` still held the whole graph. A digest that moves means the
``reflexion`` variant of ``react.json`` no longer rebuilds that graph.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest
from pydantic import BaseModel

from fsm_llm.agents import Agent
from fsm_llm.agents.executables import PatternExecutable
from fsm_llm.agents.pattern_files import load_envelope
from fsm_llm.agents.pattern_inputs import pattern_fsm, step_variants
from fsm_llm.agents.pattern_specs import SPECS, spec_of
from fsm_llm.core.definitions import (
    AgentError,
    FSMDefinition,
    definition_digest,
    fsm_id_of,
)
from fsm_llm.core.definitions.executable_instance import instantiate_envelope
from fsm_llm.core.verify.executable import load_executable
from tests import pattern_runs as runs
from tests.agent_reads import fsm_for_run


class _Answer(BaseModel):
    answer: str
    score: int


def _run(
    *,
    task: str = "a task",
    seed: dict[str, Any] | None = None,
    many: bool = False,
    flagged: bool = False,
    pattern: Any = "reflexion",
    **keywords: Any,
) -> dict[str, Any]:
    keywords.setdefault("max_iterations", 5)
    agent = Agent(
        pattern,
        runs._tools(flagged=flagged, many=many),
        model="mock-model",
        llm_interface=runs.ScriptedModel(),
        **keywords,
    )
    return fsm_for_run(agent, task, seed)


def _preset(**options: Any) -> Any:
    """A user preset over ``reflexion``: two ``extends`` links down to the template."""
    from fsm_llm.agents.pattern_files import _as_written

    document = {
        "schema": "fsm-llm/executable",
        "schema_version": "2.0",
        "id": "my-reflexion",
        "name": "my-reflexion",
        "description": "d",
        "body": {"extends": "reflexion", "options": options or {"max_reflections": 2}},
    }
    envelope, report = load_executable(document, bases=_as_written)
    assert report.is_valid, report.errors
    return envelope


def _direct(**keywords: Any) -> dict[str, Any]:
    tools = runs._tools(many=True)
    return pattern_fsm(
        load_envelope("reflexion"),
        tools=tools,
        variables={"tool_names": ", ".join(t.name for t in tools.list_tools())},
        **keywords,
    )


_CASES: dict[str, Callable[[], dict[str, Any] | None]] = {
    "plain": _run,
    "two_tools": lambda: _run(many=True),
    "approval_flagged_tool": lambda: _run(flagged=True, hitl=runs._hitl()),
    "approval_policy": lambda: _run(many=True, hitl=runs._hitl()),
    "structured": lambda: _run(output_schema=_Answer),
    "structured_approval": lambda: _run(
        output_schema=_Answer, flagged=True, hitl=runs._hitl()
    ),
    "caller_keys": lambda: _run(seed={"hint": "x", "notes": [1]}),
    "seeded_own_output": lambda: _run(seed={"episodic_memory": ["forged"], "hint": 1}),
    "three_iterations": lambda: _run(max_iterations=3),
    "one_reflection": lambda: _run(max_reflections=1),
    "reflections_by_options": lambda: _run(options={"max_reflections": 7}),
    "reflect_every_n_is_no_setting_of_it": lambda: _run(reflect_every_n=2),
    "instructions": lambda: _run(instructions="Be brief."),
    "preset_over_it": lambda: _run(pattern=_preset(), many=True),
    "preset_structured_approval": lambda: _run(
        pattern=_preset(), output_schema=_Answer, hitl=runs._hitl()
    ),
    "pattern_fsm_defaults": _direct,
    "pattern_fsm_approval_keys": lambda: _direct(
        approval=True, context_keys=("hint",), options={"max_iterations": 9}
    ),
    "preview": lambda: PatternExecutable("reflexion").preview_definition(),
}

#: case -> the digest of the definition ``reflexion.json`` instantiated as a whole graph
_PINNED: dict[str, str] = {
    "plain": "c50e49070f590588fffd3d13c95f3e0622dcbf36829de1f0a078012976c1d661",
    "two_tools": "f4f47b81b12742150f2c28d5989a58fc61bb6b93c58808fa42d032fc14e01965",
    "approval_flagged_tool": "2fa792835d1e35e264cb66b2c42c116198ae8c8084a1d9fca0e22954c7e7dee7",
    "approval_policy": "0354ccfaecf11a56609419fa653d54fa362be23c1aae3d734e271c63df478fc3",
    "structured": "6ac238980a89ad204f446bc7e3c0ec0663cacc9c11eb5aca4df8ae20687a4650",
    "structured_approval": "428b5b5208f9dfc7a93319477f75dd28138812bc8a158c7885099084413aa03b",
    "caller_keys": "3e376114baa8aa953d8e24d13a46177684b3b9360674861b46f73c708d63945f",
    "seeded_own_output": "4740d3d1baea9f4a92bea3fd84bb6cb20fc52c4a938ec63bb58f56c2ab91077c",
    "three_iterations": "f099262b3dd7ae39418d4797bbae0aebcd86262367580f1f970fda034e5ff4bf",
    "one_reflection": "24415c8ffcd54094f2a2c83d466c79baf49ac64b172d3af98aefe94d7e5f78a2",
    "reflections_by_options": "81c9f2a6589527103119ed3805d5f2b2c6cb9a5c154e53c7807eaa3786167a30",
    "reflect_every_n_is_no_setting_of_it": "c50e49070f590588fffd3d13c95f3e0622dcbf36829de1f0a078012976c1d661",
    "instructions": "c50e49070f590588fffd3d13c95f3e0622dcbf36829de1f0a078012976c1d661",
    "preset_over_it": "d7d076a77c7fb40960e8802a4fa8893f096d3a849cd0128cec4dcc95717b60fb",
    "preset_structured_approval": "d583890d64b1b77edde25cefe9dd93822df801ea1ce111c1fca1f2bcab00e3e0",
    "pattern_fsm_defaults": "f4f47b81b12742150f2c28d5989a58fc61bb6b93c58808fa42d032fc14e01965",
    "pattern_fsm_approval_keys": "eb9754e173b97d8cf4f678622cfabec43cca9ccab4579370ce09a1ad70c8c36d",
    "preview": "14dbd91dd85ce3f68805a93dc119416652fc1cc87957e78385ecf726c00bdca0",
}


@pytest.mark.parametrize("case", sorted(_CASES))
def test_an_instance_of_reflexion_is_the_recorded_graph(case: str) -> None:
    fsm = _CASES[case]()
    assert fsm is not None
    definition = FSMDefinition(**fsm)

    assert definition_digest(definition) == _PINNED[case]
    assert fsm_id_of(definition).startswith("fsm_reflexion_graph_")
    assert {state.origin for state in definition.states.values()} == {"reflexion_graph"}


def test_the_cases_are_different_graphs() -> None:
    # the table would prove little if its cases collapsed into one definition
    assert len(set(_PINNED.values())) >= 12
    assert set(_PINNED) == set(_CASES)


def _default_instance(name: str) -> str:
    envelope = load_envelope(name)
    definition, _ = instantiate_envelope(
        envelope,
        variables={v: "{{" + v + "}}" for v in envelope.variables},
        variants=step_variants(envelope),
    )
    return definition_digest(definition)


def test_the_default_instances_of_both_files_are_the_ones_recorded_before_the_merge() -> (
    None
):
    # the react graph did not move when its file gained the variant, and the variant is the old reflexion graph
    assert _default_instance("react") == (
        "9caf1430668f9bc51b292f09f433b54b2fe0084e3955c6875b4854bae0615e2d"
    )
    assert _default_instance("reflexion") == (
        "11bd3a25ffc59b22b39070c22c4c74d4a42669492f5117cd3001c85add2cd1a7"
    )


class TestWhatMarksAReflexionFile:
    def test_the_spec_follows_the_file_and_a_preset_over_it_never_the_template_id(
        self,
    ):
        assert spec_of(load_envelope("reflexion")) is SPECS["reflexion"]
        assert spec_of(_preset()) is SPECS["reflexion"]
        assert spec_of(load_envelope("react")) is not SPECS["reflexion"]
        assert spec_of(load_envelope("verified_react")) is not SPECS["reflexion"]

    def test_only_a_file_takes_the_variant_never_a_caller(self):
        # react declares no such option, and the mark of reflexion is its own default
        for pattern in ("react", "reflexion"):
            for given in ({"reflexion": True}, {"options": {"reflexion": False}}):
                with pytest.raises((AgentError, TypeError), match="reflexion"):
                    _run(pattern=pattern, **given)

    def test_classification_stays_refused_as_keyword_option_and_preset_default(self):
        with pytest.raises(AgentError, match="takes no classification"):
            _run(classification=True)
        with pytest.raises(AgentError, match="takes no classification"):
            _run(options={"classification": True})
        with pytest.raises(AgentError, match="takes no classification"):
            _run(pattern=_preset(classification=True))
