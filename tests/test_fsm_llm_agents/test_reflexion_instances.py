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
    "plain": "0b83950e6ce039e37c4b4606d3aeeac942b406c40f65105b36481ea55b48fae7",
    "two_tools": "5c8ab287d7845a30dffe28b03ee99b5ceab67f6301d6995a2fad9b47e14905ff",
    "approval_flagged_tool": "f277c5c29fda563770450bff9598409691d3fb9982b31cde79e07927d5899677",
    "approval_policy": "b98d3d3de31a3eda9f7186424adaedcce1f1855a4718372540e6a31474d31296",
    "structured": "5077a6b1139721ae912b6868f4e62edc4e784c36969f61f6b1ead9cdfcc398cf",
    "structured_approval": "322c000d131ba19710ddbfe433607fa92886e568082f412927d47880d55c86be",
    "caller_keys": "bf661023c48b256fe9e657792ca40f956ef10b76f652013b29f050d3ba65ed26",
    "seeded_own_output": "901667c8ae2bef5132e43363fe51c0262a42ef54962176d038cdd453b8421568",
    "three_iterations": "1d7a2ba6ef2fc0e98a0f529a782578c818c63a8fd30dbb0bd5ab5e90d333084e",
    "one_reflection": "81d8ada4fbcf4cbfdea0acfbc9b62059e0128ab14db3eb4dbe6705ea56f6fe06",
    "reflections_by_options": "c835f935074bac711f34fa0e0a4fa3957a4cb606b06d50538fca1e273b6a2e39",
    "reflect_every_n_is_no_setting_of_it": "0b83950e6ce039e37c4b4606d3aeeac942b406c40f65105b36481ea55b48fae7",
    "instructions": "0b83950e6ce039e37c4b4606d3aeeac942b406c40f65105b36481ea55b48fae7",
    "preset_over_it": "c4d87119960fef3049866a340cae9353738513169791bd8d9e09351949c7e27f",
    "preset_structured_approval": "1c53169a4781062604711556f43b885b7b115eb09a0acb0dcb99c8708a6bff88",
    "pattern_fsm_defaults": "5c8ab287d7845a30dffe28b03ee99b5ceab67f6301d6995a2fad9b47e14905ff",
    "pattern_fsm_approval_keys": "b68fbbd6a0a7c029ada41210e1fd48178b318df22a7b9babb28ea0630e3070c7",
    "preview": "fb19177891a2bb6719323615eba6b5875cac5fe391dca0b38e69634dc09acc1c",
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
        "5fb9e459a171865f3e7c54a47ef9858a7268f141a54eced80b2c0497dd4a955b"
    )
    assert _default_instance("reflexion") == (
        "08df1430d3566f17fa42f856ac8c1c7126433bbfe4defbe2b2d6b3e7ac00148d"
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
