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
    "plain": "b3750e31fa08ccab333d51122bfb41f403f4599ab1a4ff8ed2618df1194b609b",
    "two_tools": "3bcae6fb5cfedc30a4e28c460d7776bde57c0b4e3dc208516d309b47bcd8421c",
    "approval_flagged_tool": "5893ec7bf38bdb5232cb173259d5551555a76bc568adcbc49d161555d1b21b8f",
    "approval_policy": "69cb41e82c0258942f0bd6a9aace8e458aa704608f96c73dffa07120b9983319",
    "structured": "1eafb4f8deddc0e49cd58e63f25d210cbce9c790f91d835768217e9404082d38",
    "structured_approval": "7fd267f74782c47b315321d681963304535a798e47d725a6314731d8e2086e6e",
    "caller_keys": "f899a8567eeeea4a68c9bdb6dd5da7cd390cc474c1a88322f4a702999af2502d",
    "seeded_own_output": "53e26ab7aaa26785b126b3e487064134c1a48ecce14229f278cbf4aedfcb8ae9",
    "three_iterations": "a451f53c8aca5e848afc838590806c8f11240ca9d1f550a738ea171f09e8f876",
    "one_reflection": "114c595ca014de68340534ba2fa12c3902c0e8cc4fb4bded4a1fb155e0e0a774",
    "reflections_by_options": "80cbb1706021769a39afbac7ac1676438c7cd5fdb2c502245643386b60da6411",
    "reflect_every_n_is_no_setting_of_it": "b3750e31fa08ccab333d51122bfb41f403f4599ab1a4ff8ed2618df1194b609b",
    "instructions": "b3750e31fa08ccab333d51122bfb41f403f4599ab1a4ff8ed2618df1194b609b",
    "preset_over_it": "dcfe1173c90bf61d3497fde3f1492e16e5e31aa779fbbd5f37c0df44cab7234e",
    "preset_structured_approval": "7abf1a762ff6756efbcc3d09a3b6a65c1ccbb961d4b60b1544ee1644670baf08",
    "pattern_fsm_defaults": "3bcae6fb5cfedc30a4e28c460d7776bde57c0b4e3dc208516d309b47bcd8421c",
    "pattern_fsm_approval_keys": "b2e98fefca19826ea936d58e2a2fbd1515cb9644ae2eacf827fb8bec3b43831a",
    "preview": "5ba1dfda14db72bfd6e22933197417dc9075e4851ab23be10ba0bfe56ba905d6",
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
        "9e74f09f91435b0cf4b205cb6dcef71d02524d7230336a8646bb341c2f65bb6b"
    )
    assert _default_instance("reflexion") == (
        "8587e36051ffa3c8d4468273f2c5b29f67d9b75eece425ab44cdef8561ecae0a"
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
